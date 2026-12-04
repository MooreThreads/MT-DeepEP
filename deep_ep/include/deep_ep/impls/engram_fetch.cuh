#pragma once

#include <deep_ep/common/comm.cuh>
#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/layout.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/impls/engram_row.cuh>


namespace deep_ep::elastic {

template <int kNumQPs,
          int kNumEntriesPerRank,
          int kNumHiddenBytes,
          int kNumSFPacks,
          int kNumEntriesPerToken,
          int kNumRDMAPeers,
          int kNumRanksPerRDMAPeer,
          size_t kIntraRankStorageStride,
          int kNumThreads,
          typename team_t,
          int kNumWarps = kNumThreads / 32>
__global__ void __launch_bounds__(kNumThreads, 1)
engram_fetch_impl(const ncclDevComm_t nccl_dev_comm, const ncclWindow_t nccl_window,
                  void* window_base, void* storage, void* fetched, int* indices,
                  ncclGinRequest_t* last_gin_requests,
                  const sf_pack_t* sf_table, sf_pack_t* fetched_sf,
                  const int sf_token_stride, const int sf_hidden_stride,
                  const ncclWindow_t sf_window, void* sf_base, const int num_sf_shards,
                  const int num_tokens, const int* rep_index, char* cache_hit,
                  const unsigned long long* cache_keys, const void* cache_rows, const int cache_mask) {
    const auto qp_idx = static_cast<int>(blockIdx.x);
    const auto warp_idx = ptx::get_warp_idx();
    const auto global_warp_idx = qp_idx * kNumWarps + warp_idx;
    const auto thread_idx = static_cast<int>(threadIdx.x);

    // Gin handle
    const auto gin = handle::NCCLGin(nccl_dev_comm, nccl_window, qp_idx,
                                     NCCL_GIN_RESOURCE_SHARING_CTA, window_base);

    __shared__ int num_requests_per_peer[kNumRDMAPeers];
    EP_STATIC_ASSERT(kNumRDMAPeers <= kNumThreads, "Too many RDMA peers");
    if (thread_idx < kNumRDMAPeers)
        num_requests_per_peer[thread_idx] = 0;
    __syncthreads();

    // Issue RDMA
    const auto issue_rdma_get = [=](const int& token_idx, const int& peer_idx,
                                    const int64_t& src_byte_offset, const int& extra_options = 0) {
        gin.get<team_t, ncclCoopThread, ncclGin_SegmentMixed>(math::advance_ptr(storage, src_byte_offset),
                        math::advance_ptr(fetched, static_cast<int64_t>(token_idx) * kNumHiddenBytes),
                        kNumHiddenBytes, peer_idx, extra_options);
    };

    // Issue lanes post GETs. FP8 keeps the last 4 warps for scale factors:
    // those factors sit in an LSA window, one shard per local GPU, and are
    // loaded with get_sym_ptr. They never post a GIN descriptor.
    constexpr int kNumSFWarps = kNumSFPacks > 0 ? 4 : 0;
    constexpr int kNumIssueWarps = kNumWarps - kNumSFWarps;
    constexpr int kFlushWarps = kGinQPFlushDepth / 32 > 0 ? kGinQPFlushDepth / 32 : 1;
    constexpr int kNumCohorts = (kNumIssueWarps + kFlushWarps - 1) / kFlushWarps;
    const auto lane_idx = thread_idx & 31;
    const auto num_entries = num_tokens * kNumEntriesPerToken;
    const auto issue_thread = (qp_idx * kNumIssueWarps + warp_idx) * 32 + lane_idx;
    const auto issue_stride = kNumQPs * kNumIssueWarps * 32;
    const auto num_rounds = num_entries == 0 ? 0 : (num_entries + issue_stride - 1) / issue_stride;
    const auto sf_gin = handle::NCCLGin(nccl_dev_comm, sf_window, 0,
                                        NCCL_GIN_RESOURCE_SHARING_CTA, sf_base);
    (void)sf_gin;
    (void)num_sf_shards;

    for (int round = 0; round < num_rounds; ++round) {
        for (int cohort = 0; cohort < kNumCohorts; ++cohort) {
            if (warp_idx < kNumIssueWarps && warp_idx / kFlushWarps == cohort) {
                const auto i = issue_thread + round * issue_stride;
                if (i < num_entries && __ldg(rep_index + i) == i) {
                    const auto global_idx = __ldg(indices + i);
                    const auto cache_slot = engram_cache_find(cache_keys, cache_mask, engram_cache_key(0, global_idx));
                    if (cache_slot >= 0) {
                        engram_copy_bytes(math::advance_ptr(fetched, static_cast<int64_t>(i) * kNumHiddenBytes),
                                          static_cast<const char*>(cache_rows) + static_cast<int64_t>(cache_slot) * kNumHiddenBytes,
                                          kNumHiddenBytes);
                        cache_hit[i] = 1;
                    } else {
                        const auto owner_rank_idx = global_idx / kNumEntriesPerRank;
                        const auto local_entry_idx = global_idx % kNumEntriesPerRank;
                        const auto peer_idx = owner_rank_idx / kNumRanksPerRDMAPeer;
                        const auto intra_peer_rank_idx = owner_rank_idx % kNumRanksPerRDMAPeer;
                        const auto src_byte_offset = static_cast<int64_t>(intra_peer_rank_idx) * kIntraRankStorageStride +
                                                     static_cast<int64_t>(local_entry_idx) * kNumHiddenBytes;
                        atomicAdd_block(num_requests_per_peer + peer_idx, 1);
                        issue_rdma_get(i, peer_idx, src_byte_offset, ncclGinOptFlagsAggregateRequests);
                    }
                }
            } else if constexpr (kNumSFPacks > 0) {
                if (warp_idx >= kNumIssueWarps && round == 0 && cohort == 0) {
                    EP_STATIC_ASSERT(sizeof(sf_pack_t) == sizeof(int), "SF pack must be 4 bytes");
                    const auto sf_warp = warp_idx - kNumIssueWarps;
                    const auto sf_thread = (qp_idx * kNumSFWarps + sf_warp) * 32 + lane_idx;
                    const auto sf_stride = kNumQPs * kNumSFWarps * 32;
                    const auto owners_per_shard = (kNumRDMAPeers * kNumRanksPerRDMAPeer) / num_sf_shards;
                    const auto rows_per_shard = owners_per_shard * kNumEntriesPerRank;
                    for (int i = sf_thread; i < num_entries; i += sf_stride) {
                        const auto global_idx = __ldg(indices + i);
                        const auto shard_idx = global_idx / rows_per_shard;
                        const auto row = global_idx - shard_idx * rows_per_shard;
                        const auto* shard = sf_gin.get_sym_ptr<ncclTeamTagLsa>(
                            static_cast<sf_pack_t*>(sf_base), shard_idx);
                        EP_DEVICE_ASSERT(shard != nullptr);
                        const auto token_idx = i / kNumEntriesPerToken;
                        const auto entry_idx = i % kNumEntriesPerToken;
                        const auto* src = reinterpret_cast<const int*>(shard) + row * kNumSFPacks;
                        auto* dst = reinterpret_cast<int*>(fetched_sf)
                                  + token_idx * sf_token_stride + entry_idx * kNumSFPacks * sf_hidden_stride;
                        #pragma unroll
                        for (int p = 0; p < kNumSFPacks; ++p)
                            dst[p * sf_hidden_stride] = __ldg(src + p);
                    }
                }
            }
            __syncthreads();
            // Ring the doorbell without waiting. A blocking flush is only
            // needed so the next round fits in the QP depth.
            if (thread_idx == 0) {
                for (int peer = 0; peer < kNumRDMAPeers; ++peer) {
                    if (num_requests_per_peer[peer] > 0) {
                        gin.flush_async<team_t, ncclCoopThread>(
                            peer, last_gin_requests + qp_idx * kNumRDMAPeers + peer);
                    }
                }
            }
            __syncthreads();
        }
        if (round + 1 < num_rounds && thread_idx == 0)
            gin.flush<ncclCoopThread>();
        __syncthreads();
    }

    // Issue flush per peer we sent to; its unconditional DB ring flushes all
    // prior aggregated gets on the same QP.
    if (ptx::elect_one_sync()) {
        for (int i = warp_idx; i < kNumRDMAPeers; i += kNumWarps) {
            const auto request_ptr = last_gin_requests + qp_idx * kNumRDMAPeers + i;
            if (num_requests_per_peer[i] > 0) {
                gin.flush_async<team_t, ncclCoopThread>(i, request_ptr);
            } else {
                EP_STATIC_ASSERT(sizeof(ncclGinRequest_t) == sizeof(int4), "Invalid request size");
                *reinterpret_cast<int4*>(request_ptr) = make_int4(0, 0, 0, 0);
            }
        }
    }
}

} // namespace deep_ep::elastic
