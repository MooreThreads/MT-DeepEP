#pragma once

#include <deep_ep/comm/barrier.cuh>
#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/layout/ep/token.cuh>
#include <deep_ep/layout/ep/workspace.cuh>


namespace deep_ep::ep {

#if USE_MUSA
namespace musa_hybrid_dispatch_detail {
__device__ __forceinline__ void stream_store(uint4* dst, const uint4& val) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ == 310)
    __stcs(dst, val);
#else
    *dst = val;
#endif
}
}  // namespace musa_hybrid_dispatch_detail
#endif

template <bool kDoCPUSync,
          bool kReuseSlotIndices,
          int kNumSMs,
          int kNumNotifyWarps, int kNumScaleoutWarps, int kNumForwardWarps,
          int kNumScaleoutRanks, int kNumScaleupRanks,
          int kNumHiddenBytes, int kNumSFPacks,
          int kNumMaxTokensPerRank,
          int kNumExperts, int kNumTopk, int kExpertAlignment,
          int kNumQPs, int64_t kNumTimeoutCycles,
          #if USE_MUSA
          int kScaleoutUpdateInterval = 12,
#else
          int kScaleoutUpdateInterval = 6,
#endif
          int kNumScaleupRanksPerLane = math::constexpr_ceil_div(kNumScaleupRanks, 32),
          int kNumChannelsPerSM = kNumScaleoutWarps,
          int kNumChannels = kNumScaleoutWarps * kNumSMs,
          int kNumMaxTokensPerChannel = math::constexpr_ceil_div(kNumMaxTokensPerRank, kNumChannels),
          int kNumSlotsPerForwardChunk = kScaleoutUpdateInterval,
          int kNumRanks = kNumScaleoutRanks * kNumScaleupRanks,
          int kNumNotifyThreads = kNumNotifyWarps * 32,
          int kNumScaleoutSendThreads = kNumScaleoutWarps * 32,
          int kNumForwardThreads = kNumForwardWarps * 32,
          int kNumThreads = kNumNotifyThreads + kNumScaleoutSendThreads + kNumForwardThreads>
__global__ void __launch_bounds__(kNumThreads, 1)
hybrid_dispatch_impl(
    void* x, sf_pack_t* sf, topk_idx_t* topk_idx, float* topk_weights,
    int* cumulative_local_expert_recv_stats,
    int* psum_num_recv_tokens_per_scaleup_rank,
    int* psum_num_recv_tokens_per_expert,
    int* num_unaligned_recv_tokens_per_expert,
    int* dst_buffer_slot_idx,
    int* token_metadata_at_forward,
    const int num_tokens,
    const int sf_token_stride, const int sf_hidden_stride,
    // TODO(NCCL): so many params, plans to optimize?
    const ncclDevComm_t nccl_dev_comm, const ncclWindow_t nccl_window,
    void* buffer,
    void* workspace, void* mapped_host_workspace,
    const int scaleout_rank_idx, const int scaleup_rank_idx) {
#if USE_MUSA

    constexpr int kNumExpertsPerRank = kNumExperts / kNumRanks;
    constexpr int kNumExpertsPerScaleout = kNumExperts / kNumScaleoutRanks;
    EP_STATIC_ASSERT(kNumExperts % kNumScaleupRanks == 0, "Invalid number of experts or ranks");
    EP_STATIC_ASSERT(kNumNotifyWarps % 4 == 0, "Invalid warpgroup size");
    EP_STATIC_ASSERT(kNumScaleoutWarps == kNumForwardWarps, "Invalid warp size");

    // Utils
    // NOTES: a warp is a channel (different channels may share QPs)
    const auto sm_idx = static_cast<int>(blockIdx.x), thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = ptx::get_warp_idx(), lane_idx = ptx::get_lane_idx();
    const auto rank_idx = scaleout_rank_idx * kNumScaleupRanks + scaleup_rank_idx;

    // Workspaces
    const auto workspace_layout = layout::EPWorkspaceLayout(workspace, kNumScaleoutRanks, kNumScaleupRanks, kNumExperts);
    const auto host_workspace_layout = layout::EPWorkspaceLayout(mapped_host_workspace, kNumScaleoutRanks, kNumScaleupRanks, kNumExperts);

    // The kernel uses a fixed space of dynamic shared memory (no static shared memory)
    extern __shared__ __align__(kNumTMAAlignmentBytes) int8_t smem[];
    constexpr int kNumSmemBytesForNotify = kNumNotifyThreads > 0 ?
        math::constexpr_align(kNumRanks + kNumExperts, kNumNotifyThreads) * sizeof(int) : 0;
    EP_STATIC_ASSERT(kNumSmemBytesForNotify % kNumTMAAlignmentBytes == 0, "Invalid TMA alignment");

    // Dense scale-out batching: contiguous SM-level RDMA PUTs have >=90% token hit rate when N==2 or (N<=4 && K>=2*N).
    // Larger/sparser multi-node topologies use deduplicated per-destination PUTs to avoid RDMA traffic amplification.
    constexpr bool kDenseScaleoutBatch =
        (kNumScaleoutRanks == 2) or (kNumScaleoutRanks <= 4 and kNumTopk >= 2 * kNumScaleoutRanks);

    // Named barrier indices
    constexpr int kNotifyBarrierIndex = 1;
    constexpr int kScaleoutBarrierIndex = 30;
    constexpr int kForwardBarrierIndex = 31;
    ptx::named_barrier_init<kNumNotifyThreads>(kNotifyBarrierIndex);
    if constexpr (kDenseScaleoutBatch) {
        ptx::named_barrier_init<kNumScaleoutSendThreads>(kScaleoutBarrierIndex);
        ptx::named_barrier_init<kNumForwardThreads>(kForwardBarrierIndex);
    }

    // NCCL Gin handle
    // Each warp is a channel
    const auto [qp_idx, sharing_mode] = comm::get_qp_mode<kNumSMs, kNumQPs, kNumChannelsPerSM, (kNumNotifyWarps > 0)>(
        sm_idx, (warp_idx - kNumNotifyWarps) % kNumChannelsPerSM, warp_idx < kNumNotifyWarps);
    const auto gin = comm::NCCLGin(nccl_dev_comm, nccl_window, qp_idx, sharing_mode);

    // Global parallel barriers for scale-out subteam and scale-up subteam
    comm::gpu_barrier<true, kNumScaleoutRanks, kNumScaleupRanks,
                      kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kHybridDispatchTag0, false, false, true>(
        gin, workspace_layout.get_barrier_signals(), scaleout_rank_idx, scaleup_rank_idx, sm_idx, thread_idx);

    // On MUSA Hybrid (all N>=2), scale-out warps stage directly via registers (0 SMEM);
    // only forward warps index tma_buffer [0..kNumForwardWarps-1].
    const auto token_layout = layout::TokenLayout(kNumHiddenBytes, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, true);
    const int tma_warp_slot = warp_idx >= kNumNotifyWarps + kNumScaleoutWarps
        ? (warp_idx - kNumNotifyWarps - kNumScaleoutWarps) : 0;
    const auto tma_buffer = layout::BufferLayout<true>(
            token_layout, kNumForwardWarps, 1,
            math::advance_ptr<int>(smem, kNumSmemBytesForNotify)).get_rank_buffer(tma_warp_slot).get_token_buffer(0);

    // All the buffers
    auto scaleup_buffer = layout::BufferLayout<false>(
        token_layout, kNumScaleupRanks, kNumScaleoutRanks * kNumMaxTokensPerRank, buffer);
    auto scaleout_send_buffer = layout::BufferLayout<false>(
        token_layout, 1, kNumMaxTokensPerRank, scaleup_buffer.get_buffer_end_ptr());
    auto scaleout_recv_buffer = layout::BufferLayout<false>(
        token_layout, kNumScaleoutRanks, kNumChannels * kNumMaxTokensPerChannel, scaleout_send_buffer.get_buffer_end_ptr());

    // Init mbarrier only for forward warps on the sparse multi-node path (dense path uses direct warp copies)
    ptx::arrival_phase phase = 0;
    const auto mbarrier_ptr = tma_buffer.get_mbarrier_ptr();
    if constexpr (not kDenseScaleoutBatch) {
        if (warp_idx >= kNumNotifyWarps + kNumScaleoutWarps and ptx::elect_one_sync())
            ptx::hybrid_mbarrier_init_with_fence(mbarrier_ptr, 1);
#if USE_MUSA && EP_HYBRID_MUSA_TME
        __syncthreads();
#else
        __syncwarp();
#endif
    }


    const auto run_notify_warps = [&]() {
        // Assign shared memory
        constexpr int kNumAlignedElems = kNumSmemBytesForNotify / sizeof(int);
        const auto rank_expert_count = math::advance_ptr<int>(smem, 0);

        // Clean initial counts
        // NOTES: if you want to change the order of different warp roles, please take care of the `thread_idx`
        int *rank_count = rank_expert_count, *expert_count = rank_expert_count + kNumRanks;
        #pragma unroll
        for (int i = 0; i < kNumAlignedElems / kNumNotifyThreads; ++ i)
            rank_expert_count[i * kNumNotifyThreads + thread_idx] = 0;
        ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

        // Atomic add on shared memory
        EP_STATIC_ASSERT(kNumTopk <= 32, "Insufficient lanes");
        const auto global_warp_idx = sm_idx * kNumNotifyWarps + warp_idx;
        for (int i = global_warp_idx; i < num_tokens; i += kNumNotifyWarps * kNumSMs) {
            // Expert choice can not be redundant
            // NOTES: no assertions here as they are expensive
            const auto dst_expert_idx = lane_idx < kNumTopk ?
                static_cast<int>(__ldg(topk_idx + i * kNumTopk + lane_idx)) : -1;
            if (dst_expert_idx >= 0)
                atomicAdd_block(expert_count + dst_expert_idx, 1);

            // Rank choice should do deduplication here
            const auto dst_rank_idx = dst_expert_idx >= 0 ? dst_expert_idx / kNumExpertsPerRank : -1;
            if (ptx::deduplicate(dst_rank_idx, lane_idx) and dst_rank_idx >= 0)
                atomicAdd_block(rank_count + dst_rank_idx, 1);
        }
        ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

        // Do full-grid reduction
        #pragma unroll
        for (int i = thread_idx; i < kNumRanks + kNumExperts; i += kNumNotifyThreads) {
            const int64_t counter = (1ll << 32ll) | rank_expert_count[i];
            ptx::red_add(workspace_layout.get_notify_reduction_workspace_ptr() + i, counter);
        }

        // Do the remaining work by SM 0
        if (sm_idx == 0) {
            // Reduce all SM's count
            // Wait all SMs' arrival
            #pragma unroll
            for (int i = thread_idx; i < kNumRanks + kNumExperts; i += kNumNotifyThreads) {
                comm::timeout_while<kNumTimeoutCycles>([=](const bool& is_last_check) {
                    const auto status = ptx::ld_volatile<int64_t>(workspace_layout.get_notify_reduction_workspace_ptr() + i);
                    if ((status >> 32) == kNumSMs) {
                        // Encode and write into the send buffer
                        workspace_layout.get_scaleout_rank_expert_count_ptr<true>()[i] =
                            math::encode_decode_positive<int>(status & 0xffffffffll);

                        // Clean for the next usage
                        workspace_layout.get_notify_reduction_workspace_ptr()[i] = 0;
                        return true;
                    }

                    if (is_last_check) {
                        printf("DeepEP hybrid notify (GPU reduction) timeout, scale-out: %d/%d, scale-up: %d/%d, "
                               "thread: %d, status: %d | %d, expected: %d\n",
                               scaleout_rank_idx, kNumScaleoutRanks, scaleup_rank_idx, kNumScaleupRanks, thread_idx,
                               static_cast<int>(status >> 32), static_cast<int>(status & 0xffffffff), kNumSMs);
                    }
                    return false;
                });
            }
            ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

            // Issue scaleout writes to peers
            EP_STATIC_ASSERT(kReuseSlotIndices or kNumScaleoutRanks <= kNumNotifyThreads,
                             "kNumScaleoutRanks must be less than kNumNotifyThreads");
            if (thread_idx < kNumScaleoutRanks) {
                const auto dst_scaleout_rank_idx = thread_idx;
                gin.put<ncclTeamTagRail>(
                    workspace_layout.get_scaleout_rank_count_ptr<false>(scaleout_rank_idx),
                    workspace_layout.get_scaleout_rank_count_ptr<true>(dst_scaleout_rank_idx),
                    kNumScaleupRanks * sizeof(int), dst_scaleout_rank_idx,
                    ncclGinOptFlagsAggregateRequests);
                gin.put<ncclTeamTagRail>(
                    workspace_layout.get_scaleout_expert_count_ptr<false>(scaleout_rank_idx),
                    workspace_layout.get_scaleout_expert_count_ptr<true>(dst_scaleout_rank_idx),
                    kNumExpertsPerScaleout * sizeof(int), dst_scaleout_rank_idx);
            }
            __syncwarp();
            gin.flush<ncclCoopWarp>();
            __syncwarp();

            // Util functions to get metadata from scale-out peers
            // NOTES: this is correct as RDMA operations has a minimum write granularity of 1024 bytes (a whole integer write is atomic)
            const auto recv_and_reduce = [=](const auto& get_ptr_func, const bool& is_expert_reduction = false) -> int {
                int count = 0;
                #pragma unroll
                for (int j = 0; j < kNumScaleoutRanks; ++ j) {
                    const auto ptr = get_ptr_func(j);
                    int decoded;
                    comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check){
                        decoded = math::encode_decode_positive(ptx::ld_acquire_sys<int>(ptr));
                        if (math::is_decoded_positive_ready(decoded))
                            return true;

                        if (is_last_check) {
                            printf("DeepEP hybrid notify (scale-out %s reduction) timeout, "
                                   "scale-out: %d, scale-up: %d, "
                                   "thread: %d, wait scale-out: %d, decoded: %d\n",
                                   is_expert_reduction ? "expert" : "rank",
                                   scaleout_rank_idx, scaleup_rank_idx, thread_idx, j,
                                   decoded);
                        }
                        return false;
                    });

                    // Add and clean for next usages
                    count += decoded, *ptr = 0;
                }
                return count;
            };

            // Write into all scale-up peers' rank-level counters
            #pragma unroll
            for (int i = thread_idx; i < kNumScaleupRanks; i += kNumNotifyThreads) {
                // Wait scale-out arrival and reduce
                const auto count = recv_and_reduce([=](const int& scaleout_peer_idx) {
                    return workspace_layout.get_scaleout_rank_count_ptr<false>(scaleout_peer_idx, i);
                });

                // Write into the remote scale-up peer
                const int64_t counter = (static_cast<int64_t>(kNumScaleupRanks) << 32ll) | count;
                gin.put_value<ncclTeamTagLsa>(
                    workspace_layout.get_scaleup_rank_count_ptr<false>() + scaleup_rank_idx,
                    counter, i);
            }
            __syncwarp();

            // Atomic add into all scale-up peers' expert-level counters
            #pragma unroll
            for (int i = thread_idx; i < kNumExpertsPerScaleout; i += kNumNotifyThreads) {
                // Wait scale-out arrival and reduce
                const auto count = recv_and_reduce([=](const int& scaleout_peer_idx) {
                    return workspace_layout.get_scaleout_expert_count_ptr<false>(scaleout_peer_idx, i);
                }, true);

                // Write into the remote scale-up peer
                const int64_t counter = (1ll << 32ll) | count;
                const auto dst_scaleup_rank_idx = i / kNumExpertsPerRank;
                const auto expert_idx_in_dst_rank = i % kNumExpertsPerRank;
                gin.red_add_rel<ncclTeamTagLsa>(
                    workspace_layout.get_scaleup_expert_count_ptr<false>() + expert_idx_in_dst_rank,
                    counter, dst_scaleup_rank_idx);
            }
            // There are shared memory reads above, a barrier is necessary
            ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

            // NOTES: from now on, the `rank` and `expert`s size change into the local size
            expert_count = rank_expert_count + kNumScaleupRanks;

            // Wait local counters to be ready
            // NOTES: here we only care the prefix sum by scale-up peers (used for later epilogue), not all ranks
            EP_STATIC_ASSERT(kNumNotifyWarps == 0 or kNumScaleupRanks + kNumExpertsPerRank <= kNumNotifyWarps * 32,
                             "Insufficient notify threads");
            comm::timeout_while<kNumTimeoutCycles>(thread_idx < kNumScaleupRanks + kNumExpertsPerRank,
                [&](const bool& is_last_check) {
                const auto status = ptx::ld_volatile<int64_t>(workspace_layout.get_scaleup_rank_expert_count_ptr<false>() + thread_idx);
                if ((status >> 32ull) == kNumScaleupRanks) {
                    // Clean GPU workspace and write into host workspace
                    const auto count = static_cast<int>(status & 0xffffffffll);
                    const auto aligned_count = math::align<int>(
                        count, thread_idx < kNumScaleupRanks ? 1 : kExpertAlignment);

                    workspace_layout.get_scaleup_rank_expert_count_ptr<false>()[thread_idx] = 0;
                    if constexpr (kDoCPUSync) {
                        host_workspace_layout.get_scaleup_rank_expert_count_ptr<false>()[thread_idx] =
                            math::encode_decode_positive(aligned_count);
                    }

                    // Update statistics counters
                    if (cumulative_local_expert_recv_stats != nullptr and thread_idx >= kNumScaleupRanks)
                        atomicAdd(cumulative_local_expert_recv_stats + (thread_idx - kNumScaleupRanks), count);

                    // Write unaligned count before aligning
                    if (num_unaligned_recv_tokens_per_expert != nullptr and thread_idx >= kNumScaleupRanks)
                        num_unaligned_recv_tokens_per_expert[thread_idx - kNumScaleupRanks] = count;

                    // Save for later prefix sum calculation
                    rank_expert_count[thread_idx] = aligned_count;
                    return true;
                }

                if (is_last_check) {
                    printf("DeepEP hybrid notify (scale-up reduction) timeout,"
                           "scale-out: %d/%d, scale-up: %d/%d, "
                           "thread: %d, status: %d | %d, expected: %d\n",
                           scaleout_rank_idx, kNumScaleoutRanks, scaleup_rank_idx, kNumScaleupRanks, thread_idx,
                           static_cast<int>(status >> 32), static_cast<int>(status & 0xffffffff), kNumScaleupRanks);
                }
                return false;
            });
            ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

            // Do prefix sum by the warps of the first SM
            // NOTES: we may have fast implementation with `cub::BlockScan`, but it is too heavy to use
            const auto do_psum = [=](const int* count, int* out, const int n, const int is_exclusive) {
                int psum = 0;
                #pragma unroll
                for (int i = 0; i < math::ceil_div(n + is_exclusive, 32); ++ i) {
                    const auto idx = i * 32 + lane_idx;
                    const auto mem_idx = idx - is_exclusive;
                    const auto value = (0 <= mem_idx and mem_idx < n) ? count[mem_idx] : 0;
                    const auto sum = psum + ptx::warp_inclusive_sum(value, lane_idx);

                    // Store into global memory
                    if (idx < n + is_exclusive)
                        out[idx] = sum;

                    // Update `psum` by using the last lane's value
                    psum = ptx::exchange(sum, 31);
                }
            };
            if (warp_idx == 0) {
                // Inclusive prefix sum
                do_psum(rank_count, psum_num_recv_tokens_per_scaleup_rank, kNumScaleupRanks, 0);
            } else if (warp_idx == 1) {
                // Exclusive prefix sum for later expanding
                do_psum(expert_count, psum_num_recv_tokens_per_expert, kNumExpertsPerRank, 1);
            }
        }
    };

    const auto copy_vec_warp = [&](void* dst_a, void* dst_b, const void* src_p, int nbytes, bool stream_a = false) {
        const int nvecs = nbytes / static_cast<int>(sizeof(uint4));
        const auto* __restrict__ vsrc = static_cast<const uint4*>(src_p);
        auto* __restrict__ va = static_cast<uint4*>(dst_a);
        auto* __restrict__ vb = static_cast<uint4*>(dst_b);
        const bool use_stream_a = stream_a or (vb != nullptr);
        int v = lane_idx;
        for (; v + 96 < nvecs; v += 128) {
            const uint4 r0 = vsrc[v], r1 = vsrc[v + 32], r2 = vsrc[v + 64], r3 = vsrc[v + 96];
            if (va) {
                if (use_stream_a) {
                    musa_hybrid_dispatch_detail::stream_store(va + v, r0);
                    musa_hybrid_dispatch_detail::stream_store(va + v + 32, r1);
                    musa_hybrid_dispatch_detail::stream_store(va + v + 64, r2);
                    musa_hybrid_dispatch_detail::stream_store(va + v + 96, r3);
                } else {
                    va[v] = r0; va[v + 32] = r1; va[v + 64] = r2; va[v + 96] = r3;
                }
            }
            if (vb) { vb[v] = r0; vb[v + 32] = r1; vb[v + 64] = r2; vb[v + 96] = r3; }
        }
        for (; v < nvecs; v += 32) {
            const uint4 r0 = vsrc[v];
            if (va) {
                if (use_stream_a)
                    musa_hybrid_dispatch_detail::stream_store(va + v, r0);
                else
                    va[v] = r0;
            }
            if (vb) vb[v] = r0;
        }
        const int rem_off = nvecs * static_cast<int>(sizeof(uint4));
        if (rem_off + lane_idx < nbytes) {
            const uint8_t b = static_cast<const uint8_t*>(src_p)[rem_off + lane_idx];
            if (va) static_cast<uint8_t*>(dst_a)[rem_off + lane_idx] = b;
            if (vb) static_cast<uint8_t*>(dst_b)[rem_off + lane_idx] = b;
        }
    };

    // Fast Dense Multi-Node Batched Scale-Out path for MUSA (N==2 or dense N<=4 with K>=2*N):
    // - Small payloads (T <= 512): 1 fused PUT+Signal per remote peer across the rail, overlapped with local forwarding.
    // - Large payloads (T > 512): SM-level contiguous RDMA PUTs + signals per remote peer with local-then-remote ordering.
    if constexpr (kDenseScaleoutBatch) {
        constexpr int kSliceBase = kNumMaxTokensPerRank / kNumChannels;
        constexpr int kSliceRem = kNumMaxTokensPerRank % kNumChannels;
        const auto ch_start_fn = [](int c) -> int {
            return c * kSliceBase + (c < kSliceRem ? c : kSliceRem);
        };
        const auto ch_end_fn = [](int c) -> int {
            return (c + 1) * kSliceBase + ((c + 1) < kSliceRem ? (c + 1) : kSliceRem);
        };

        auto local_so_recv = scaleout_recv_buffer.get_rank_buffer(scaleout_rank_idx);
        auto su_buf = scaleup_buffer.get_rank_buffer(scaleup_rank_idx);

        // Helper: stage token `tok` directly from x/sf/topk into scaleout_send_buffer[tok] (if remote)
        // and local_so_recv[tok] (if local), writing src_token_global_idx = -1 when not sent.
        const auto stage_token_warp = [&](int tok) {
            auto send_tb = scaleout_send_buffer.get_token_buffer(tok);
            auto loc_tb = local_so_recv.get_token_buffer(tok);
            if (tok >= num_tokens) {
                if (lane_idx == 0) {
                    *send_tb.get_src_token_global_idx_ptr() = -1;
                    *loc_tb.get_src_token_global_idx_ptr() = -1;
                }
                return;
            }
            int dst_expert_idx = -1;
            int dst_so = -1;
            float w = 0.0f;
            if (lane_idx < kNumTopk) {
                dst_expert_idx = static_cast<int>(__ldg(topk_idx + tok * kNumTopk + lane_idx));
                dst_so = dst_expert_idx >= 0 ? (dst_expert_idx / kNumExpertsPerScaleout) : -1;
                if (topk_weights != nullptr)
                    w = __ldg(topk_weights + tok * kNumTopk + lane_idx);
            }
            const uint32_t so_mask = ptx::reduce_or(dst_so >= 0 ? (1u << dst_so) : 0u);
            const bool send_rem = (so_mask & ~(1u << scaleout_rank_idx)) != 0u;
            const bool send_loc = (so_mask >> scaleout_rank_idx) & 1u;

            if (send_rem or send_loc) {
                const auto tok_i64 = static_cast<int64_t>(tok);
                copy_vec_warp(
                    send_rem ? send_tb.get_hidden_ptr() : nullptr,
                    send_loc ? loc_tb.get_hidden_ptr() : nullptr,
                    math::advance_ptr(x, tok_i64 * kNumHiddenBytes),
                    kNumHiddenBytes);
                if constexpr (kNumSFPacks > 0) {
                    const auto* sf_src = math::advance_ptr<sf_pack_t>(sf, tok_i64 * sf_token_stride * sizeof(sf_pack_t));
                    auto* sf_rem = send_rem ? send_tb.get_sf_ptr() : nullptr;
                    auto* sf_loc = send_loc ? loc_tb.get_sf_ptr() : nullptr;
                    for (int k = lane_idx; k < kNumSFPacks; k += 32) {
                        const sf_pack_t val = sf_src[k * sf_hidden_stride];
                        if (sf_rem) sf_rem[k] = val;
                        if (sf_loc) sf_loc[k] = val;
                    }
                }
                if (lane_idx < kNumTopk) {
                    if (send_rem) {
                        send_tb.get_topk_idx_ptr()[lane_idx] = dst_expert_idx;
                        if (topk_weights != nullptr)
                            send_tb.get_topk_weights_ptr()[lane_idx] = w;
                    }
                    if (send_loc) {
                        loc_tb.get_topk_idx_ptr()[lane_idx] = dst_expert_idx;
                        if (topk_weights != nullptr)
                            loc_tb.get_topk_weights_ptr()[lane_idx] = w;
                    }
                }
            }
            if (lane_idx == 0) {
                *send_tb.get_src_token_global_idx_ptr() = send_rem ? (rank_idx * kNumMaxTokensPerRank + tok) : -1;
                *loc_tb.get_src_token_global_idx_ptr() = send_loc ? (rank_idx * kNumMaxTokensPerRank + tok) : -1;
            }
        };

        // Helper: forward all valid tokens in [t_start, t_end) from `src_so_buf` (for `recv_so`) over MTLink
        const auto forward_slice_warp = [&](
            const int channel_idx, const int recv_so, const int t_start, const int t_end,
            auto& src_so_buf, int* ch_meta_base, int* ch_dst_slot_base,
            int (&stored_su_cnt)[kNumScaleupRanksPerLane], int& num_tokens_processed) {
            constexpr int kNumForwardMetadataDims = 2 + kNumTopk * 2;
            constexpr int kNumTokensInLinkedList = kNumMaxTokensPerChannel * kNumScaleoutRanks + 1;
            const auto transform_ll = [&](int idx) -> int {
                return channel_idx * (kNumTokensInLinkedList * kNumScaleupRanks) +
                    idx * kNumScaleupRanks + scaleup_rank_idx;
            };
            const int token_bytes = token_layout.get_num_bytes<false>();
            for (int tok = t_start; tok < t_end; ++tok) {
                const auto src_tb = src_so_buf.get_token_buffer(tok);
                const int src_tok_global = ptx::exchange(
                    lane_idx == 0 ? *src_tb.get_src_token_global_idx_ptr() : 0, 0);
                if (src_tok_global < 0)
                    continue;
                const int slot_idx = tok - t_start;

                int dst_expert_idx = lane_idx < kNumTopk ? __ldg(src_tb.get_topk_idx_ptr() + lane_idx) : -1;
                dst_expert_idx -= scaleout_rank_idx * kNumExpertsPerScaleout;
                const int stored_dst_su = (0 <= dst_expert_idx and dst_expert_idx < kNumExpertsPerScaleout)
                    ? (dst_expert_idx / kNumExpertsPerRank) : -1;
                if constexpr (kNumScaleoutRanks > 2) {
                    if (ptx::all(stored_dst_su < 0))
                        continue;
                }

                // Load token once into SMEM `tma_buffer` (amortizes HBM read across NVLink peers)
                copy_vec_warp(tma_buffer.get_base_ptr(), nullptr, src_tb.get_base_ptr(), token_bytes);
                __syncwarp();

                int linked_list_idx = -1;
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++j) {
                    const int src_lane = stored_dst_su - j * 32;
                    const bool valid = 0 <= src_lane and src_lane < 32;
                    const int ex = ptx::exchange(stored_su_cnt[j], valid ? src_lane : 0);
                    linked_list_idx = valid ? ex : linked_list_idx;
                }
                if (not kReuseSlotIndices and lane_idx < kNumTopk)
                    tma_buffer.get_linked_list_idx_ptr()[lane_idx] = transform_ll(linked_list_idx);
                __syncwarp();

                int stored_dst_slot_idx = -1;
                const auto dst_slot_idx_ptr = ch_dst_slot_base +
                    recv_so * (kNumMaxTokensPerChannel * kNumTopk) + slot_idx * kNumTopk;
                if constexpr (kReuseSlotIndices) {
                    if (lane_idx < kNumTopk)
                        stored_dst_slot_idx = __ldg(dst_slot_idx_ptr + lane_idx);
                } else {
                    if (ptx::deduplicate(stored_dst_su, lane_idx) and stored_dst_su >= 0)
                        stored_dst_slot_idx = atomicAdd(workspace_layout.get_scaleup_atomic_sender_counter() + stored_dst_su, 1);
                }
                __syncwarp();

                auto pending_mask = ptx::gather(stored_dst_slot_idx >= 0);
                while (pending_mask) {
                    const int owner = ptx::get_master_lane_idx(pending_mask);
                    const int dst_slot = ptx::exchange(stored_dst_slot_idx, owner);
                    const int dst_su = ptx::exchange(stored_dst_su, owner);
                    void* dst_ptr = gin.get_sym_ptr<ncclTeamTagLsa>(
                        su_buf.get_token_buffer(dst_slot).get_base_ptr(), dst_su);
                    copy_vec_warp(dst_ptr, nullptr, tma_buffer.get_base_ptr(), token_bytes, dst_su != scaleup_rank_idx);
                    __syncwarp();
                    pending_mask &= ~(1u << owner);
                }

                using mask_t = std::conditional_t<kNumScaleupRanks <= 32, unsigned, unsigned long long>;
                const auto su_send_mask = ptx::reduce_or(
                    stored_dst_su >= 0 ? (mask_t(1) << stored_dst_su) : mask_t(0));
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++j)
                    stored_su_cnt[j] += (su_send_mask >> (j * 32 + lane_idx)) & 1;

                if constexpr (not kReuseSlotIndices) {
                    const auto metadata_ptr = ch_meta_base + num_tokens_processed * kNumForwardMetadataDims;
                    if (lane_idx == 0) {
                        metadata_ptr[0] = src_tok_global;
                        metadata_ptr[1] = (tok == t_end - 1);
                    }
                    if (lane_idx < kNumTopk) {
                        metadata_ptr[2 + lane_idx] = stored_dst_su;
                        metadata_ptr[2 + kNumTopk + lane_idx] = stored_dst_slot_idx;
                        dst_slot_idx_ptr[lane_idx] = stored_dst_slot_idx;
                    }
                }
                num_tokens_processed += 1;
                __syncwarp();
            }
        };

        if constexpr (kNumMaxTokensPerRank <= 512) {
            // SMALL PAYLOAD (T <= 512): 1 SINGLE Fused PUT+Signal over the rail!
            if (warp_idx < kNumNotifyWarps) {
                // Run standard Notify warps in parallel with staging!
                run_notify_warps();
            } else {
                // Stage ALL kNumMaxTokensPerRank tokens across all worker warps (448 warps!)
                constexpr int kNumWorkerWarps = kNumScaleoutWarps + kNumForwardWarps;
                const int global_worker = sm_idx * kNumWorkerWarps + (warp_idx - kNumNotifyWarps);
                for (int tok = global_worker; tok < kNumMaxTokensPerRank; tok += kNumSMs * kNumWorkerWarps)
                    stage_token_warp(tok);
            }

            // Grid barrier: guarantees all staging & notify writes are globally visible (includes __threadfence_system!)
            comm::local_grid_barrier<kNumTimeoutCycles>(workspace_layout.get_barrier_signals());

            // Forward warps prepare channel state and forward LOCAL tokens IN PARALLEL with the 1-shot remote RDMA PUT!
            const bool is_fwd = warp_idx >= kNumNotifyWarps + kNumScaleoutWarps;
            const int fwd_ch = is_fwd ? (sm_idx * kNumChannelsPerSM + (warp_idx - (kNumNotifyWarps + kNumScaleoutWarps))) : 0;
            constexpr int kNumForwardMetadataDims = 2 + kNumTopk * 2;
            int* ch_meta_base = token_metadata_at_forward +
                fwd_ch * ((kNumScaleoutRanks * kNumMaxTokensPerChannel + 1) * kNumForwardMetadataDims);
            int* ch_dst_slot_base = dst_buffer_slot_idx +
                fwd_ch * (kNumScaleoutRanks * kNumMaxTokensPerChannel * kNumTopk);
            int stored_su_cnt[kNumScaleupRanksPerLane] = {};
            int num_tokens_processed = 0;

            if (sm_idx == 0 and warp_idx == 0) {
                if (lane_idx == 0) {
                    const comm::NCCLGin rail_gin(nccl_dev_comm, nccl_window, 0, NCCL_GIN_RESOURCE_SHARING_CTA);
                    const size_t total_bytes = static_cast<size_t>(kNumMaxTokensPerRank) * token_layout.get_num_bytes<false>();
                    for (int off = 1; off < kNumScaleoutRanks; ++off) {
                        const int r = (scaleout_rank_idx + off) % kNumScaleoutRanks;
                        rail_gin.put<ncclTeamTagRail>(
                            local_so_recv.get_token_buffer(0).get_base_ptr(),
                            scaleout_send_buffer.get_token_buffer(0).get_base_ptr(),
                            total_bytes, r, 0,
                            ncclGin_SignalInc{static_cast<ncclGinSignal_t>(scaleout_rank_idx)});
                    }
                    for (int off = 1; off < kNumScaleoutRanks; ++off) {
                        const int r = (scaleout_rank_idx + off) % kNumScaleoutRanks;
                        rail_gin.wait_signal<ncclTeamTagRail, kNumTimeoutCycles>(r, scaleout_rank_idx);
                    }
                }
            } else if (is_fwd and fwd_ch < kNumMaxTokensPerRank) {
                forward_slice_warp(fwd_ch, scaleout_rank_idx, ch_start_fn(fwd_ch), ch_end_fn(fwd_ch),
                                   local_so_recv, ch_meta_base, ch_dst_slot_base,
                                   stored_su_cnt, num_tokens_processed);
            }

            // Release all 56 SMs once the single remote RDMA PUT has arrived!
            comm::local_grid_barrier<kNumTimeoutCycles>(workspace_layout.get_barrier_signals());

            if (is_fwd) {
                if (fwd_ch < kNumMaxTokensPerRank) {
                    __musa_fence_acq();
                    for (int off = 1; off < kNumScaleoutRanks; ++off) {
                        const int r = (scaleout_rank_idx + off) % kNumScaleoutRanks;
                        auto remote_so_recv = scaleout_recv_buffer.get_rank_buffer(r);
                        forward_slice_warp(fwd_ch, r, ch_start_fn(fwd_ch), ch_end_fn(fwd_ch),
                                           remote_so_recv, ch_meta_base, ch_dst_slot_base,
                                           stored_su_cnt, num_tokens_processed);
                    }
                    __threadfence_system();
                }
                if (not kReuseSlotIndices and lane_idx == 0)
                    ch_meta_base[num_tokens_processed * kNumForwardMetadataDims] = -1;
                __syncwarp();
                if constexpr (not kReuseSlotIndices) {
                    constexpr int kNumTokensInLinkedList = kNumMaxTokensPerChannel * kNumScaleoutRanks + 1;
                    const auto tail_ptr = workspace_layout.get_channel_scaleup_tail_ptr(fwd_ch, scaleup_rank_idx);
                    #pragma unroll
                    for (int i = 0; i < kNumScaleupRanksPerLane; ++i) {
                        if (const auto j = i * 32 + lane_idx; i < (kNumScaleupRanksPerLane - 1) or j < kNumScaleupRanks) {
                            const int ll_end = fwd_ch * (kNumTokensInLinkedList * kNumScaleupRanks) +
                                stored_su_cnt[i] * kNumScaleupRanks + scaleup_rank_idx;
                            ptx::st_relaxed_sys(gin.get_sym_ptr<ncclTeamTagLsa>(tail_ptr, j), ll_end);
                        }
                    }
                }
                __syncwarp();
            }
        } else {
            EP_STATIC_ASSERT(kNumChannelsPerSM >= 2, "2-wave SM-level pipelining requires kNumChannelsPerSM >= 2");
            // LARGE PAYLOAD (T > 512): SM-level contiguous RDMA PUT(s) + signal(s) (1 wave for BF16 H>=3584 or T<=1536, 2 waves otherwise)
            constexpr bool kSingleWaveRDMA =
                (kNumHiddenBytes >= 14336) or (kNumSFPacks == 0 and kNumHiddenBytes >= 7168) or (kNumMaxTokensPerRank <= 1536);
            if (warp_idx < kNumNotifyWarps) {
                run_notify_warps();
            } else if (warp_idx < kNumNotifyWarps + kNumScaleoutWarps) {
                // 2-wave SM-level pipelining (wave 0: first half of each SM's tokens -> immediate RDMA PUT + signal;
                // wave 1: second half -> immediate RDMA PUT + signal). Halves initial RDMA bubble & overlaps forward!
                const int so_warp_idx = warp_idx - kNumNotifyWarps;
                const int sm_ch_base = sm_idx * kNumChannelsPerSM;
                const int sm_t_start = ch_start_fn(sm_ch_base);
                const int sm_t_end = ch_start_fn(sm_ch_base + kNumChannelsPerSM);
                const int sm_t_mid = ch_start_fn(sm_ch_base + kNumChannelsPerSM / 2);

                // Stage wave 0 and immediately release local channels [0..kNumChannelsPerSM/2) for zero local bubble.
                for (int tok = sm_t_start + so_warp_idx; tok < sm_t_mid; tok += kNumScaleoutWarps)
                    stage_token_warp(tok);
                ptx::named_barrier<kNumScaleoutSendThreads>(kScaleoutBarrierIndex);
                if (so_warp_idx == 0 and lane_idx == 0) {
                    if constexpr (kSingleWaveRDMA) {
                        __threadfence();
                    } else {
                        __threadfence_system();
                    }
                    for (int c = 0; c < kNumChannelsPerSM / 2; ++c) {
                        ptx::st_release_sys(
                            workspace_layout.get_scaleout_channel_signaled_tail_ptr(sm_ch_base + c, scaleout_rank_idx),
                            int64_t{1});
                    }
                    const auto issue_remote_wave = [&](const int wave_ch, const int t_beg, const int t_cnt) {
                        for (int off = 1; off < kNumScaleoutRanks; ++off) {
                            const int r = (scaleout_rank_idx + off) % kNumScaleoutRanks;
                            if (t_cnt > 0) {
                                gin.put<ncclTeamTagRail>(
                                    local_so_recv.get_token_buffer(t_beg).get_base_ptr(),
                                    scaleout_send_buffer.get_token_buffer(t_beg).get_base_ptr(),
                                    static_cast<size_t>(t_cnt) * token_layout.get_num_bytes<false>(),
                                    r, 0);
                            }
                            gin.red_add_rel<ncclTeamTagRail>(
                                workspace_layout.get_scaleout_channel_signaled_tail_ptr(wave_ch, scaleout_rank_idx),
                                int64_t{1}, r);
                        }
                    };
                    if constexpr (not kSingleWaveRDMA)
                        issue_remote_wave(sm_ch_base, sm_t_start, sm_t_mid - sm_t_start);
                }

                for (int tok = sm_t_mid + so_warp_idx; tok < sm_t_end; tok += kNumScaleoutWarps)
                    stage_token_warp(tok);
                ptx::named_barrier<kNumScaleoutSendThreads>(kScaleoutBarrierIndex);
                if (so_warp_idx == 0 and lane_idx == 0) {
                    __threadfence_system();
                    for (int c = kNumChannelsPerSM / 2; c < kNumChannelsPerSM; ++c) {
                        ptx::st_release_sys(
                            workspace_layout.get_scaleout_channel_signaled_tail_ptr(sm_ch_base + c, scaleout_rank_idx),
                            int64_t{1});
                    }
                    const int wave_ch = kSingleWaveRDMA ? sm_ch_base : (sm_ch_base + 1);
                    const int t_beg = kSingleWaveRDMA ? sm_t_start : sm_t_mid;
                    const int t_cnt = sm_t_end - t_beg;
                    for (int off = 1; off < kNumScaleoutRanks; ++off) {
                        const int r = (scaleout_rank_idx + off) % kNumScaleoutRanks;
                        if (t_cnt > 0) {
                            gin.put<ncclTeamTagRail>(
                                local_so_recv.get_token_buffer(t_beg).get_base_ptr(),
                                scaleout_send_buffer.get_token_buffer(t_beg).get_base_ptr(),
                                static_cast<size_t>(t_cnt) * token_layout.get_num_bytes<false>(),
                                r, 0);
                        }
                        gin.red_add_rel<ncclTeamTagRail>(
                            workspace_layout.get_scaleout_channel_signaled_tail_ptr(wave_ch, scaleout_rank_idx),
                            int64_t{1}, r);
                    }
                }
            } else {
                const int fwd_warp_idx = warp_idx - (kNumNotifyWarps + kNumScaleoutWarps);
                const int channel_idx = sm_idx * kNumChannelsPerSM + fwd_warp_idx;
                const int t_start = ch_start_fn(channel_idx);
                const int t_end = ch_end_fn(channel_idx);
                constexpr int kNumForwardMetadataDims = 2 + kNumTopk * 2;
                int* ch_meta_base = token_metadata_at_forward +
                    channel_idx * ((kNumScaleoutRanks * kNumMaxTokensPerChannel + 1) * kNumForwardMetadataDims);
                int* ch_dst_slot_base = dst_buffer_slot_idx +
                    channel_idx * (kNumScaleoutRanks * kNumMaxTokensPerChannel * kNumTopk);
                int stored_su_cnt[kNumScaleupRanksPerLane] = {};
                int num_tokens_processed = 0;

                // 1) Wait for own channel local staging (very fast, same SM) and forward local tokens FIRST!
                auto* loc_flag_ptr = workspace_layout.get_scaleout_channel_signaled_tail_ptr(channel_idx, scaleout_rank_idx);
                comm::timeout_while<kNumTimeoutCycles>([&](const bool&) {
                    if (ptx::exchange(lane_idx == 0 ? static_cast<int>(ptx::ld_acquire_sys<int64_t>(loc_flag_ptr)) : 0, 0) > 0)
                        return true;
                    const auto _t = clock64();
                    while (clock64() - _t < 128) {}
                    return false;
                });
                __musa_fence_acq();
                if (lane_idx == 0)
                    *loc_flag_ptr = 0;
                forward_slice_warp(channel_idx, scaleout_rank_idx, t_start, t_end,
                                   local_so_recv, ch_meta_base, ch_dst_slot_base,
                                   stored_su_cnt, num_tokens_processed);

                // 2) Wait for each remote peer's SM RDMA chunk (1 wave for BF16 H>=3584 or T<=1536, 2 waves otherwise)
                const int wave_id = (not kSingleWaveRDMA and fwd_warp_idx >= kNumChannelsPerSM / 2) ? 1 : 0;
                for (int off = 1; off < kNumScaleoutRanks; ++off) {
                    const int r = (scaleout_rank_idx + off) % kNumScaleoutRanks;
                    auto* rem_flag_ptr = workspace_layout.get_scaleout_channel_signaled_tail_ptr(sm_idx * kNumChannelsPerSM + wave_id, r);
                    comm::timeout_while<kNumTimeoutCycles>([&](const bool&) {
                        if (ptx::exchange(lane_idx == 0 ? static_cast<int>(ptx::ld_acquire_sys<int64_t>(rem_flag_ptr)) : 0, 0) > 0)
                            return true;
                        const auto _t = clock64();
                        while (clock64() - _t < 256) {}
                        return false;
                    });
                    __musa_fence_acq();
                    auto remote_so_recv = scaleout_recv_buffer.get_rank_buffer(r);
                    forward_slice_warp(channel_idx, r, t_start, t_end,
                                       remote_so_recv, ch_meta_base, ch_dst_slot_base,
                                       stored_su_cnt, num_tokens_processed);
                }

                __threadfence_system();
                if (not kReuseSlotIndices and lane_idx == 0)
                    ch_meta_base[num_tokens_processed * kNumForwardMetadataDims] = -1;
                __syncwarp();
                if constexpr (not kReuseSlotIndices) {
                    constexpr int kNumTokensInLinkedList = kNumMaxTokensPerChannel * kNumScaleoutRanks + 1;
                    const auto tail_ptr = workspace_layout.get_channel_scaleup_tail_ptr(channel_idx, scaleup_rank_idx);
                    #pragma unroll
                    for (int i = 0; i < kNumScaleupRanksPerLane; ++i) {
                        if (const auto j = i * 32 + lane_idx; i < (kNumScaleupRanksPerLane - 1) or j < kNumScaleupRanks) {
                            const int ll_end = channel_idx * (kNumTokensInLinkedList * kNumScaleupRanks) +
                                stored_su_cnt[i] * kNumScaleupRanks + scaleup_rank_idx;
                            ptx::st_relaxed_sys(gin.get_sym_ptr<ncclTeamTagLsa>(tail_ptr, j), ll_end);
                        }
                    }
                }
                // Sync all forward warps on this SM before clearing SM remote flag(s)!
                ptx::named_barrier<kNumForwardThreads>(kForwardBarrierIndex);
                if (fwd_warp_idx == 0 and lane_idx == 0) {
                    for (int off = 1; off < kNumScaleoutRanks; ++off) {
                        const int r = (scaleout_rank_idx + off) % kNumScaleoutRanks;
                        atomicExch(reinterpret_cast<unsigned long long*>(
                            workspace_layout.get_scaleout_channel_signaled_tail_ptr(sm_idx * kNumChannelsPerSM, r)), 0ULL);
                        if constexpr (not kSingleWaveRDMA) {
                            atomicExch(reinterpret_cast<unsigned long long*>(
                                workspace_layout.get_scaleout_channel_signaled_tail_ptr(sm_idx * kNumChannelsPerSM + 1, r)), 0ULL);
                        }
                    }
                }
                __syncwarp();
            }
        }
    } else {
    // Different warp roles
    if (warp_idx < kNumNotifyWarps) {
        run_notify_warps();
    } else if (warp_idx < kNumNotifyWarps + kNumScaleoutWarps) {
        const int scaleout_warp_idx = warp_idx - kNumNotifyWarps;
        const int channel_idx = sm_idx * kNumChannelsPerSM + scaleout_warp_idx;
        scaleout_recv_buffer = scaleout_recv_buffer.get_rank_buffer(scaleout_rank_idx);
        scaleout_recv_buffer = scaleout_recv_buffer.get_channel_buffer<kNumMaxTokensPerChannel>(channel_idx);

        // Channel metadata maintenance (0-SMEM direct warp staging for sparse multi-node topologies)
        EP_STATIC_ASSERT(kNumScaleoutRanks <= 32, "Invalid number of scale-out ranks");
        int stored_scaleout_tail = 0, stored_old_scaleout_tail = 0;
        const auto update_scaleout_tail = [&](const bool& finish_flag = false) {
            if (lane_idx < kNumScaleoutRanks and
                (stored_scaleout_tail >= stored_old_scaleout_tail + kScaleoutUpdateInterval or finish_flag)) {
                const auto signaled_tail = math::pack2<int, int64_t>(finish_flag, stored_scaleout_tail);
                const auto ptr = workspace_layout.get_scaleout_channel_signaled_tail_ptr(channel_idx, scaleout_rank_idx);
                const auto old_signaled_tail = math::pack2<int, int64_t>(0, stored_old_scaleout_tail);

                gin.red_add_rel<ncclTeamTagRail>(ptr, signaled_tail - old_signaled_tail, lane_idx);
                stored_old_scaleout_tail = stored_scaleout_tail;
            }
            __syncwarp();
        };

        // Iterate all tokens with 0-SMEM register staging + deduplicated per-destination RDMA PUTs
        for (int token_idx = channel_idx; token_idx < num_tokens; token_idx += kNumChannels) {
            EP_STATIC_ASSERT(kNumTopk <= 32, "Insufficient lanes for loading top-k indices");
            int dst_expert_idx = -1, stored_dst_scaleout_rank_idx = -1;
            float w = 0.0f;
            if (lane_idx < kNumTopk) {
                dst_expert_idx = static_cast<int>(__ldg(topk_idx + token_idx * kNumTopk + lane_idx));
                stored_dst_scaleout_rank_idx = dst_expert_idx >= 0 ? dst_expert_idx / kNumExpertsPerScaleout : -1;
                if (topk_weights != nullptr)
                    w = __ldg(topk_weights + token_idx * kNumTopk + lane_idx);
            }
            __syncwarp();

            // Deduplicate scale-out ranks and assign per-peer slots
            int stored_dst_slot_idx = -1;
            const auto stored_old_slot_idx = ptx::exchange(
                stored_scaleout_tail, stored_dst_scaleout_rank_idx >= 0 ? stored_dst_scaleout_rank_idx : 0);
            if (ptx::deduplicate(stored_dst_scaleout_rank_idx, lane_idx) and stored_dst_scaleout_rank_idx >= 0)
                stored_dst_slot_idx = stored_old_slot_idx;

            const auto scaleout_rank_mask = ptx::reduce_or(stored_dst_scaleout_rank_idx >= 0 ? (1u << stored_dst_scaleout_rank_idx) : 0u);
            stored_scaleout_tail += (scaleout_rank_mask >> lane_idx) & 1;

            const bool send_rem = (scaleout_rank_mask & ~(1u << scaleout_rank_idx)) != 0u;
            const uint32_t loc_mask = ptx::gather(stored_dst_slot_idx >= 0 and stored_dst_scaleout_rank_idx == scaleout_rank_idx);
            const bool send_loc = (loc_mask != 0u);
            const int loc_slot = send_loc ? ptx::exchange(stored_dst_slot_idx, ptx::get_master_lane_idx(loc_mask)) : 0;

            if (send_rem or send_loc) {
                auto send_tb = scaleout_send_buffer.get_token_buffer(token_idx);
                auto loc_tb = scaleout_recv_buffer.get_token_buffer(loc_slot);
                const auto tok_i64 = static_cast<int64_t>(token_idx);
                copy_vec_warp(
                    send_rem ? send_tb.get_hidden_ptr() : nullptr,
                    send_loc ? loc_tb.get_hidden_ptr() : nullptr,
                    math::advance_ptr(x, tok_i64 * kNumHiddenBytes),
                    kNumHiddenBytes);
                if constexpr (kNumSFPacks > 0) {
                    const auto* sf_src = math::advance_ptr<sf_pack_t>(sf, tok_i64 * sf_token_stride * sizeof(sf_pack_t));
                    auto* sf_rem = send_rem ? send_tb.get_sf_ptr() : nullptr;
                    auto* sf_loc = send_loc ? loc_tb.get_sf_ptr() : nullptr;
                    for (int k = lane_idx; k < kNumSFPacks; k += 32) {
                        const sf_pack_t val = sf_src[k * sf_hidden_stride];
                        if (sf_rem) sf_rem[k] = val;
                        if (sf_loc) sf_loc[k] = val;
                    }
                }
                if (lane_idx < kNumTopk) {
                    if (send_rem) {
                        send_tb.get_topk_idx_ptr()[lane_idx] = dst_expert_idx;
                        if (topk_weights != nullptr) send_tb.get_topk_weights_ptr()[lane_idx] = w;
                    }
                    if (send_loc) {
                        loc_tb.get_topk_idx_ptr()[lane_idx] = dst_expert_idx;
                        if (topk_weights != nullptr) loc_tb.get_topk_weights_ptr()[lane_idx] = w;
                    }
                }
                if (lane_idx == 0) {
                    const int gidx = rank_idx * kNumMaxTokensPerRank + token_idx;
                    if (send_rem) *send_tb.get_src_token_global_idx_ptr() = gidx;
                    if (send_loc) *loc_tb.get_src_token_global_idx_ptr() = gidx;
                }
                __syncwarp();
                __threadfence_system();
                __syncwarp();
            }

            // Issue deduplicated per-destination RDMA PUTs (only to remote nodes hit by this token)
            if (stored_dst_slot_idx >= 0 and stored_dst_scaleout_rank_idx != scaleout_rank_idx) {
                gin.put<ncclTeamTagRail>(
                    scaleout_recv_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(),
                    scaleout_send_buffer.get_token_buffer(token_idx).get_base_ptr(),
                    token_layout.get_num_bytes<false>(),
                    stored_dst_scaleout_rank_idx,
                    ncclGinOptFlagsAggregateRequests);
            }
            __syncwarp();

            // Issue scale-out tail update
            update_scaleout_tail();
        }

        // Flush unflushed tails
        gin.flush<ncclCoopWarp>();
        __syncwarp();
        update_scaleout_tail(true);
    } else {
        const int forward_warp_idx = warp_idx - (kNumNotifyWarps + kNumScaleoutWarps);
        const int channel_idx = sm_idx * kNumChannelsPerSM + forward_warp_idx;
        scaleout_recv_buffer = scaleout_recv_buffer.get_channel_buffer<kNumMaxTokensPerChannel>(channel_idx);
        scaleup_buffer = scaleup_buffer.get_rank_buffer(scaleup_rank_idx);

        // Shape of `token_metadata_at_forward`: `[kNumChannels, kNumScaleoutRanks * kNumMaxTokensPerChannel + 1, kNumForwardMetadataDims]`
        constexpr int kNumForwardMetadataDims = 2 + kNumTopk * 2;
        token_metadata_at_forward += channel_idx * ((kNumScaleoutRanks * kNumMaxTokensPerChannel + 1) * kNumForwardMetadataDims);

        // Shape of `dst_buffer_slot_idx`: `[kNumChannels, kNumScaleoutRanks, kNumMaxTokensPerChannel, kNumTopk]`
        dst_buffer_slot_idx += channel_idx * (kNumScaleoutRanks * kNumMaxTokensPerChannel * kNumTopk);

        // Transform linked list index
        const auto transform_linked_list_idx = [=](const int& idx) {
            constexpr int kNumTokensInLinkedList = kNumMaxTokensPerChannel * kNumScaleoutRanks + 1;
            return channel_idx * (kNumTokensInLinkedList * kNumScaleupRanks) +
                idx * kNumScaleupRanks + scaleup_rank_idx;
        };

        // Forward tokens from scale-out ranks
        EP_STATIC_ASSERT(kNumScaleoutRanks <= 32, "Too many scale-out ranks");
        int num_tokens_processed = 0;
        int stored_scaleout_old_tail_idx = 0;
        int stored_scaleup_send_counters[kNumScaleupRanksPerLane] = {};
        int stored_finish_flag = lane_idx >= kNumScaleoutRanks;
        int stored_scaleout_tail_idx = 0;
        int recv_scaleout_rank_idx = channel_idx % kNumScaleoutRanks;
        uint32_t wip_mask;
        while ((wip_mask = ptx::gather(stored_scaleout_tail_idx > stored_scaleout_old_tail_idx or stored_finish_flag == 0))) {
            // Pick next rank in round-robin
            const auto offset = (recv_scaleout_rank_idx + 1) % kNumScaleoutRanks;
            const auto hi_mask = (wip_mask >> offset) << offset;
            recv_scaleout_rank_idx = hi_mask ? ptx::ffs(hi_mask) : ptx::ffs(wip_mask);

            // Wait for this rank to have data (or finish)
            comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
                const uint32_t arrived_or_finished =
                    stored_scaleout_tail_idx > stored_scaleout_old_tail_idx or stored_finish_flag > 0;
                if (ptx::exchange(arrived_or_finished, recv_scaleout_rank_idx))
                    return true;

                // Timeout
                if (is_last_check) {
                    if (lane_idx < kNumScaleoutRanks) {
                        printf("DeepEP hybrid dispatch (forwarding) timeout, scale-out: %d, scale-up: %d, "
                               "channel: %d, lane: %d, old scale-out tail: %d, scale-out tail: (%d, %d)\n",
                               scaleout_rank_idx, scaleup_rank_idx,
                               channel_idx, lane_idx, stored_scaleout_old_tail_idx,
                               stored_finish_flag, stored_scaleout_tail_idx);
                    }
                    return false;
                }

                // Read new signaled tails
                if (lane_idx < kNumScaleoutRanks) {
                    const auto signaled_tail = ptx::ld_acquire_sys<int64_t>(
                        workspace_layout.get_scaleout_channel_signaled_tail_ptr(channel_idx, lane_idx));
                    math::unpack2<int, int64_t>(signaled_tail, stored_finish_flag, stored_scaleout_tail_idx);
                }
                __syncwarp();
                return false;
            });

            // Process one chunk from the current rank
            const auto start_slot_idx = ptx::exchange(stored_scaleout_old_tail_idx, recv_scaleout_rank_idx);
            const auto end_slot_idx = std::min(
                ptx::exchange(stored_scaleout_tail_idx, recv_scaleout_rank_idx),
                start_slot_idx + kNumSlotsPerForwardChunk
            );
            if (lane_idx == recv_scaleout_rank_idx)
                stored_scaleout_old_tail_idx = end_slot_idx;

            const auto recv_buffer = scaleout_recv_buffer.get_rank_buffer(recv_scaleout_rank_idx);
            for (int slot_idx = start_slot_idx; slot_idx < end_slot_idx; ++ slot_idx) {
                const auto token_buffer = recv_buffer.get_token_buffer(slot_idx);

                // Wait TMA arrival
                ptx::hybrid_smem_reuse_wait();
                __syncwarp();

                // TMA load into shared memory
                if (ptx::elect_one_sync()) {
                    ptx::hybrid_load_1d<true>(tma_buffer.get_base_ptr(), token_buffer.get_base_ptr(),
                                     mbarrier_ptr, token_layout.get_num_bytes<false>());
                    ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, token_layout.get_num_bytes<false>());
                    ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
                }
                __syncwarp();

                // Read top-k indices
                EP_STATIC_ASSERT(kNumTopk <= 32, "Too many top-k selections");
                int stored_dst_scaleup_rank_idx = -1;
                auto dst_expert_idx = lane_idx < kNumTopk ? tma_buffer.get_topk_idx_ptr()[lane_idx] : -1;
                dst_expert_idx -= scaleout_rank_idx * kNumExpertsPerScaleout;
                stored_dst_scaleup_rank_idx = 0 <= dst_expert_idx and dst_expert_idx < kNumExpertsPerScaleout ?
                    dst_expert_idx / kNumExpertsPerRank : -1;

                // Write the per-scaleup channel index for this token
                int linked_list_idx = -1;
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                    const auto src_lane_idx = stored_dst_scaleup_rank_idx - j * 32;
                    const bool valid = 0 <= src_lane_idx and src_lane_idx < 32;
                    const auto exchanged = ptx::exchange(
                        stored_scaleup_send_counters[j], valid ? src_lane_idx : 0);
                    linked_list_idx = valid ? exchanged : linked_list_idx;
                }
                if (not kReuseSlotIndices and lane_idx < kNumTopk) {
                    tma_buffer.get_linked_list_idx_ptr()[lane_idx] = transform_linked_list_idx(linked_list_idx);
                    ptx::hybrid_smem_store_fence();
                }
                __syncwarp();

                // Deduplicate for scale-up ranks
                int stored_dst_slot_idx = -1;
                const auto dst_slot_idx_ptr = dst_buffer_slot_idx +
                    recv_scaleout_rank_idx * (kNumMaxTokensPerChannel * kNumTopk) + slot_idx * kNumTopk;
                if constexpr (kReuseSlotIndices) {
                    if (lane_idx < kNumTopk)
                        stored_dst_slot_idx = __ldg(dst_slot_idx_ptr + lane_idx);
                } else {
                    // Deduplicate for NVLink ranks
                    if (ptx::deduplicate(stored_dst_scaleup_rank_idx, lane_idx) and stored_dst_scaleup_rank_idx >= 0)
                        stored_dst_slot_idx = atomicAdd(workspace_layout.get_scaleup_atomic_sender_counter() + stored_dst_scaleup_rank_idx, 1);
                }
                __syncwarp();

                // Issue TMAs
#if USE_MUSA && EP_HYBRID_MUSA_TME
                auto pending_store_mask = ptx::gather(stored_dst_slot_idx >= 0);
                while (pending_store_mask) {
                    const auto owner_lane_idx = ptx::get_master_lane_idx(pending_store_mask);
                    const auto dst_slot_idx = ptx::exchange(stored_dst_slot_idx, owner_lane_idx);
                    const auto dst_scaleup_rank_idx = ptx::exchange(stored_dst_scaleup_rank_idx, owner_lane_idx);
                    const auto dst_ptr = gin.get_sym_ptr<ncclTeamTagLsa>(
                        scaleup_buffer.get_token_buffer(dst_slot_idx).get_base_ptr(), dst_scaleup_rank_idx);
                    ptx::hybrid_store_1d_warp<true>(
                        dst_ptr, tma_buffer.get_base_ptr(), tma_buffer.get_num_bytes<false>(),
                        dst_scaleup_rank_idx == scaleup_rank_idx, lane_idx);
                    if (ptx::elect_one_sync())
                        ptx::tma_store_commit();
                    __syncwarp();
                    pending_store_mask &= ~(1u << owner_lane_idx);
                }
#else
                if (stored_dst_slot_idx >= 0) {
                    const auto dst_ptr = gin.get_sym_ptr<ncclTeamTagLsa>(
                        scaleup_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(),
                        stored_dst_scaleup_rank_idx);
                    ptx::hybrid_store_1d(dst_ptr, tma_buffer.get_base_ptr(), tma_buffer.get_num_bytes<false>(),
                                        stored_dst_scaleup_rank_idx == scaleup_rank_idx);
                    ptx::tma_store_commit();
                }
#endif
                __syncwarp();

                // Add per-scale-up counter
                EP_STATIC_ASSERT(kNumScaleupRanks <= 64, "Invalid number of scale-up peers");
                using mask_t = std::conditional_t<kNumScaleupRanks <= 32, unsigned, unsigned long long>;
                const auto scaleup_send_mask = ptx::reduce_or(
                    stored_dst_scaleup_rank_idx >= 0 ?
                    (mask_t(1) << stored_dst_scaleup_rank_idx) : mask_t(0));
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                    stored_scaleup_send_counters[j] += (scaleup_send_mask >> (j * 32 + lane_idx)) & 1;

                // Record metadata at forward
                if constexpr (not kReuseSlotIndices) {
                    EP_STATIC_ASSERT(kNumTopk <= 32, "Invalid number of selections");
                    const auto metadata_ptr = token_metadata_at_forward +
                        num_tokens_processed * kNumForwardMetadataDims;

                    // Source token index and last token index flag
                    if (ptx::elect_one_sync()) {
                        metadata_ptr[0] = tma_buffer.get_src_token_global_idx_ptr()[0];
                        metadata_ptr[1] = slot_idx == (end_slot_idx - 1);
                    }

                    // Second, original top-k indices and destination slots
                    if (lane_idx < kNumTopk) {
                        metadata_ptr[2 + lane_idx] = stored_dst_scaleup_rank_idx;
                        metadata_ptr[2 + kNumTopk + lane_idx] = stored_dst_slot_idx;
                        dst_slot_idx_ptr[lane_idx] = stored_dst_slot_idx;
                    }
                }
                num_tokens_processed += 1;
                __syncwarp();
            }
        }

#if USE_MUSA && EP_HYBRID_MUSA_TME
        __threadfence_system();
        __syncwarp();
#endif

        // Assign the source token index part of the metadata into `-1` as an ending mark
        if (not kReuseSlotIndices and ptx::elect_one_sync())
            token_metadata_at_forward[num_tokens_processed * kNumForwardMetadataDims] = -1;
        __syncwarp();

        // Update linked list's ending position
        if constexpr (not kReuseSlotIndices) {
            const auto tail_ptr = workspace_layout.get_channel_scaleup_tail_ptr(channel_idx, scaleup_rank_idx);
            #pragma unroll
            for (int i = 0; i < kNumScaleupRanksPerLane; ++ i) {
                if (const auto j = i * 32 + lane_idx; i < (kNumScaleupRanksPerLane - 1) or j < kNumScaleupRanks) {
                    ptx::st_relaxed_sys(
                        gin.get_sym_ptr<ncclTeamTagLsa>(tail_ptr, j),
                        transform_linked_list_idx(stored_scaleup_send_counters[i]));
                }
            }
        }
        __syncwarp();

        // Clean tails for next usages
        if (lane_idx < kNumScaleoutRanks)
            *workspace_layout.get_scaleout_channel_signaled_tail_ptr(channel_idx, lane_idx) = 0;
        __syncwarp();
    }

    }

    // Scale-up barrier to ensure data arrival
    // As scale-out tokens have already been consumed by forwarders, no need to do scale-out barrier again
    comm::gpu_barrier<true, kNumScaleoutRanks, kNumScaleupRanks,
                      kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kHybridDispatchTag1, true, true, false>(
        gin, workspace_layout.get_barrier_signals(), scaleout_rank_idx, scaleup_rank_idx, sm_idx, thread_idx, /* do not scale-out */ false, true);

    // Trigger the copy epilogue kernel
    cudaTriggerProgrammaticLaunchCompletion();

    // Clean scale-up counters
    // All scale-out counters should be cleaned before
    EP_STATIC_ASSERT(kNumScaleupRanks <= kNumThreads, "Insufficient threads");
    if (not kReuseSlotIndices and sm_idx == 0 and thread_idx < kNumScaleupRanks)
        workspace_layout.get_scaleup_atomic_sender_counter()[thread_idx] = 0;
#else

    constexpr int kNumExpertsPerRank = kNumExperts / kNumRanks;
    constexpr int kNumExpertsPerScaleout = kNumExperts / kNumScaleoutRanks;
    EP_STATIC_ASSERT(kNumExperts % kNumScaleupRanks == 0, "Invalid number of experts or ranks");
    EP_STATIC_ASSERT(kNumNotifyWarps % 4 == 0, "Invalid warpgroup size");
    EP_STATIC_ASSERT(kNumScaleoutWarps == kNumForwardWarps, "Invalid warp size");

    // Utils
    // NOTES: a warp is a channel (different channels may share QPs)
    const auto sm_idx = static_cast<int>(blockIdx.x), thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = ptx::get_warp_idx(), lane_idx = ptx::get_lane_idx();
    const auto rank_idx = scaleout_rank_idx * kNumScaleupRanks + scaleup_rank_idx;

    // Workspaces
    const auto workspace_layout = layout::EPWorkspaceLayout(workspace, kNumScaleoutRanks, kNumScaleupRanks, kNumExperts);
    const auto host_workspace_layout = layout::EPWorkspaceLayout(mapped_host_workspace, kNumScaleoutRanks, kNumScaleupRanks, kNumExperts);

    // The kernel uses a fixed space of dynamic shared memory (no static shared memory)
    extern __shared__ __align__(kNumTMAAlignmentBytes) int8_t smem[];
    constexpr int kNumSmemBytesForNotify = kNumNotifyThreads > 0 ?
        math::constexpr_align(kNumRanks + kNumExperts, kNumNotifyThreads) * sizeof(int) : 0;
    EP_STATIC_ASSERT(kNumSmemBytesForNotify % kNumTMAAlignmentBytes == 0, "Invalid TMA alignment");

    // Named barrier indices
    constexpr int kNotifyBarrierIndex = 1;

    // NCCL Gin handle
    // Each warp is a channel
    const auto [qp_idx, sharing_mode] = comm::get_qp_mode<kNumSMs, kNumQPs, kNumChannelsPerSM, (kNumNotifyWarps > 0)>(
        sm_idx, (warp_idx - kNumNotifyWarps) % kNumChannelsPerSM, warp_idx < kNumNotifyWarps);
    const auto gin = comm::NCCLGin(nccl_dev_comm, nccl_window, qp_idx, sharing_mode);

    // Global parallel barriers for scale-out subteam and scale-up subteam
    comm::gpu_barrier<true, kNumScaleoutRanks, kNumScaleupRanks,
                      kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kHybridDispatchTag0, false, false, true>(
        gin, workspace_layout.get_barrier_signals(), scaleout_rank_idx, scaleup_rank_idx, sm_idx, thread_idx);

    // The golden layout during the whole process for both scale-out and forward warps
    const auto token_layout = layout::TokenLayout(kNumHiddenBytes, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, true);
    const auto tma_buffer = layout::BufferLayout<true>(token_layout, kNumScaleoutWarps + kNumForwardWarps, 1,
            math::advance_ptr<int>(smem, kNumSmemBytesForNotify)).get_rank_buffer(warp_idx - kNumNotifyWarps).get_token_buffer(0);

    // All the buffers
    auto scaleup_buffer = layout::BufferLayout<false>(
        token_layout, kNumScaleupRanks, kNumScaleoutRanks * kNumMaxTokensPerRank, buffer);
    auto scaleout_send_buffer = layout::BufferLayout<false>(
        token_layout, 1, kNumMaxTokensPerRank, scaleup_buffer.get_buffer_end_ptr());
    auto scaleout_recv_buffer = layout::BufferLayout<false>(
        token_layout, kNumScaleoutRanks, kNumChannels * kNumMaxTokensPerChannel, scaleout_send_buffer.get_buffer_end_ptr());

    // Init TMA for scale-out and forward warps
    ptx::arrival_phase phase = 0;
    const auto mbarrier_ptr = tma_buffer.get_mbarrier_ptr();
    if (warp_idx >= kNumNotifyWarps and ptx::elect_one_sync())
        ptx::mbarrier_init_with_fence(mbarrier_ptr, 1);
    __syncwarp();

    // Different warp roles
    if (warp_idx < kNumNotifyWarps) {
        // Assign shared memory
        constexpr int kNumAlignedElems = kNumSmemBytesForNotify / sizeof(int);
        const auto rank_expert_count = math::advance_ptr<int>(smem, 0);

        // Clean initial counts
        // NOTES: if you want to change the order of different warp roles, please take care of the `thread_idx`
        int *rank_count = rank_expert_count, *expert_count = rank_expert_count + kNumRanks;
        #pragma unroll
        for (int i = 0; i < kNumAlignedElems / kNumNotifyThreads; ++ i)
            rank_expert_count[i * kNumNotifyThreads + thread_idx] = 0;
        ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

        // Atomic add on shared memory
        EP_STATIC_ASSERT(kNumTopk <= 32, "Insufficient lanes");
        const auto global_warp_idx = sm_idx * kNumNotifyWarps + warp_idx;
        for (int i = global_warp_idx; i < num_tokens; i += kNumNotifyWarps * kNumSMs) {
            // Expert choice can not be redundant
            // NOTES: no assertions here as they are expensive
            const auto dst_expert_idx = lane_idx < kNumTopk ?
                static_cast<int>(__ldg(topk_idx + i * kNumTopk + lane_idx)) : -1;
            if (dst_expert_idx >= 0)
                atomicAdd_block(expert_count + dst_expert_idx, 1);

            // Rank choice should do deduplication here
            const auto dst_rank_idx = dst_expert_idx >= 0 ? dst_expert_idx / kNumExpertsPerRank : -1;
            if (ptx::deduplicate(dst_rank_idx, lane_idx) and dst_rank_idx >= 0)
                atomicAdd_block(rank_count + dst_rank_idx, 1);
        }
        ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

        // Do full-grid reduction
        #pragma unroll
        for (int i = thread_idx; i < kNumRanks + kNumExperts; i += kNumNotifyThreads) {
            const int64_t counter = (1ll << 32ll) | rank_expert_count[i];
            ptx::red_add(workspace_layout.get_notify_reduction_workspace_ptr() + i, counter);
        }

        // Do the remaining work by SM 0
        if (sm_idx == 0) {
            // Reduce all SM's count
            // Wait all SMs' arrival
            #pragma unroll
            for (int i = thread_idx; i < kNumRanks + kNumExperts; i += kNumNotifyThreads) {
                comm::timeout_while<kNumTimeoutCycles>([=](const bool& is_last_check) {
                    const auto status = ptx::ld_volatile<int64_t>(workspace_layout.get_notify_reduction_workspace_ptr() + i);
                    if ((status >> 32) == kNumSMs) {
                        // Encode and write into the send buffer
                        workspace_layout.get_scaleout_rank_expert_count_ptr<true>()[i] =
                            math::encode_decode_positive<int>(status & 0xffffffffll);

                        // Clean for the next usage
                        workspace_layout.get_notify_reduction_workspace_ptr()[i] = 0;
                        return true;
                    }

                    if (is_last_check) {
                        printf("DeepEP hybrid notify (GPU reduction) timeout, scale-out: %d/%d, scale-up: %d/%d, "
                               "thread: %d, status: %d | %d, expected: %d\n",
                               scaleout_rank_idx, kNumScaleoutRanks, scaleup_rank_idx, kNumScaleupRanks, thread_idx,
                               static_cast<int>(status >> 32), static_cast<int>(status & 0xffffffff), kNumSMs);
                    }
                    return false;
                });
            }
            ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

            // Issue scaleout writes to peers
            EP_STATIC_ASSERT(kReuseSlotIndices or kNumScaleoutRanks <= kNumNotifyThreads,
                             "kNumScaleoutRanks must be less than kNumNotifyThreads");
            if (thread_idx < kNumScaleoutRanks) {
                const auto dst_scaleout_rank_idx = thread_idx;
                gin.put<ncclTeamTagRail>(
                    workspace_layout.get_scaleout_rank_count_ptr<false>(scaleout_rank_idx),
                    workspace_layout.get_scaleout_rank_count_ptr<true>(dst_scaleout_rank_idx),
                    kNumScaleupRanks * sizeof(int), dst_scaleout_rank_idx,
                    ncclGinOptFlagsAggregateRequests);
                gin.put<ncclTeamTagRail>(
                    workspace_layout.get_scaleout_expert_count_ptr<false>(scaleout_rank_idx),
                    workspace_layout.get_scaleout_expert_count_ptr<true>(dst_scaleout_rank_idx),
                    kNumExpertsPerScaleout * sizeof(int), dst_scaleout_rank_idx);
            }
            __syncwarp();

            // Util functions to get metadata from scale-out peers
            // NOTES: this is correct as RDMA operations has a minimum write granularity of 1024 bytes (a whole integer write is atomic)
            const auto recv_and_reduce = [=](const auto& get_ptr_func, const bool& is_expert_reduction = false) -> int {
                int count = 0;
                #pragma unroll
                for (int j = 0; j < kNumScaleoutRanks; ++ j) {
                    const auto ptr = get_ptr_func(j);
                    int decoded;
                    comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check){
                        decoded = math::encode_decode_positive(ptx::ld_acquire_sys<int>(ptr));
                        if (math::is_decoded_positive_ready(decoded))
                            return true;

                        if (is_last_check) {
                            printf("DeepEP hybrid notify (scale-out %s reduction) timeout, "
                                   "scale-out: %d, scale-up: %d, "
                                   "thread: %d, wait scale-out: %d, decoded: %d\n",
                                   is_expert_reduction ? "expert" : "rank",
                                   scaleout_rank_idx, scaleup_rank_idx, thread_idx, j,
                                   decoded);
                        }
                        return false;
                    });

                    // Add and clean for next usages
                    count += decoded, *ptr = 0;
                }
                return count;
            };

            // Write into all scale-up peers' rank-level counters
            #pragma unroll
            for (int i = thread_idx; i < kNumScaleupRanks; i += kNumNotifyThreads) {
                // Wait scale-out arrival and reduce
                const auto count = recv_and_reduce([=](const int& scaleout_peer_idx) {
                    return workspace_layout.get_scaleout_rank_count_ptr<false>(scaleout_peer_idx, i);
                });

                // Write into the remote scale-up peer
                const int64_t counter = (static_cast<int64_t>(kNumScaleupRanks) << 32ll) | count;
                gin.put_value<ncclTeamTagLsa>(
                    workspace_layout.get_scaleup_rank_count_ptr<false>() + scaleup_rank_idx,
                    counter, i);
            }
            __syncwarp();

            // Atomic add into all scale-up peers' expert-level counters
            #pragma unroll
            for (int i = thread_idx; i < kNumExpertsPerScaleout; i += kNumNotifyThreads) {
                // Wait scale-out arrival and reduce
                const auto count = recv_and_reduce([=](const int& scaleout_peer_idx) {
                    return workspace_layout.get_scaleout_expert_count_ptr<false>(scaleout_peer_idx, i);
                }, true);

                // Write into the remote scale-up peer
                const int64_t counter = (1ll << 32ll) | count;
                const auto dst_scaleup_rank_idx = i / kNumExpertsPerRank;
                const auto expert_idx_in_dst_rank = i % kNumExpertsPerRank;
                gin.red_add_rel<ncclTeamTagLsa>(
                    workspace_layout.get_scaleup_expert_count_ptr<false>() + expert_idx_in_dst_rank,
                    counter, dst_scaleup_rank_idx);
            }
            // There are shared memory reads above, a barrier is necessary
            ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

            // NOTES: from now on, the `rank` and `expert`s size change into the local size
            expert_count = rank_expert_count + kNumScaleupRanks;

            // Wait local counters to be ready
            // NOTES: here we only care the prefix sum by scale-up peers (used for later epilogue), not all ranks
            EP_STATIC_ASSERT(kNumNotifyWarps == 0 or kNumScaleupRanks + kNumExpertsPerRank <= kNumNotifyWarps * 32,
                             "Insufficient notify threads");
            comm::timeout_while<kNumTimeoutCycles>(thread_idx < kNumScaleupRanks + kNumExpertsPerRank,
                [&](const bool& is_last_check) {
                const auto status = ptx::ld_volatile<int64_t>(workspace_layout.get_scaleup_rank_expert_count_ptr<false>() + thread_idx);
                if ((status >> 32ull) == kNumScaleupRanks) {
                    // Clean GPU workspace and write into host workspace
                    const auto count = static_cast<int>(status & 0xffffffffll);
                    const auto aligned_count = math::align<int>(
                        count, thread_idx < kNumScaleupRanks ? 1 : kExpertAlignment);

                    workspace_layout.get_scaleup_rank_expert_count_ptr<false>()[thread_idx] = 0;
                    if constexpr (kDoCPUSync) {
                        host_workspace_layout.get_scaleup_rank_expert_count_ptr<false>()[thread_idx] =
                            math::encode_decode_positive(aligned_count);
                    }

                    // Update statistics counters
                    if (cumulative_local_expert_recv_stats != nullptr and thread_idx >= kNumScaleupRanks)
                        atomicAdd(cumulative_local_expert_recv_stats + (thread_idx - kNumScaleupRanks), count);

                    // Write unaligned count before aligning
                    if (num_unaligned_recv_tokens_per_expert != nullptr and thread_idx >= kNumScaleupRanks)
                        num_unaligned_recv_tokens_per_expert[thread_idx - kNumScaleupRanks] = count;

                    // Save for later prefix sum calculation
                    rank_expert_count[thread_idx] = aligned_count;
                    return true;
                }

                if (is_last_check) {
                    printf("DeepEP hybrid notify (scale-up reduction) timeout,"
                           "scale-out: %d/%d, scale-up: %d/%d, "
                           "thread: %d, status: %d | %d, expected: %d\n",
                           scaleout_rank_idx, kNumScaleoutRanks, scaleup_rank_idx, kNumScaleupRanks, thread_idx,
                           static_cast<int>(status >> 32), static_cast<int>(status & 0xffffffff), kNumScaleupRanks);
                }
                return false;
            });
            ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

            // Do prefix sum by the warps of the first SM
            // NOTES: we may have fast implementation with `cub::BlockScan`, but it is too heavy to use
            const auto do_psum = [=](const int* count, int* out, const int n, const int is_exclusive) {
                int psum = 0;
                #pragma unroll
                for (int i = 0; i < math::ceil_div(n + is_exclusive, 32); ++ i) {
                    const auto idx = i * 32 + lane_idx;
                    const auto mem_idx = idx - is_exclusive;
                    const auto value = (0 <= mem_idx and mem_idx < n) ? count[mem_idx] : 0;
                    const auto sum = psum + ptx::warp_inclusive_sum(value, lane_idx);

                    // Store into global memory
                    if (idx < n + is_exclusive)
                        out[idx] = sum;

                    // Update `psum` by using the last lane's value
                    psum = ptx::exchange(sum, 31);
                }
            };
            if (warp_idx == 0) {
                // Inclusive prefix sum
                do_psum(rank_count, psum_num_recv_tokens_per_scaleup_rank, kNumScaleupRanks, 0);
            } else if (warp_idx == 1) {
                // Exclusive prefix sum for later expanding
                do_psum(expert_count, psum_num_recv_tokens_per_expert, kNumExpertsPerRank, 1);
            }
        }
    } else if (warp_idx < kNumNotifyWarps + kNumScaleoutWarps) {
        const int scaleout_warp_idx = warp_idx - kNumNotifyWarps;
        const int channel_idx = sm_idx * kNumChannelsPerSM + scaleout_warp_idx;
        scaleout_recv_buffer = scaleout_recv_buffer.get_rank_buffer(scaleout_rank_idx);
        scaleout_recv_buffer = scaleout_recv_buffer.get_channel_buffer<kNumMaxTokensPerChannel>(channel_idx);

        // Channel metadata maintenance
        EP_STATIC_ASSERT(kNumScaleoutRanks <= 32, "Invalid number of scale-out ranks");
        int stored_scaleout_tail = 0, stored_old_scaleout_tail = 0;
        const auto update_scaleout_tail = [&](const bool& finish_flag = false) {
            if (lane_idx < kNumScaleoutRanks and
                (stored_scaleout_tail >= stored_old_scaleout_tail + kScaleoutUpdateInterval or finish_flag)) {
                const auto signaled_tail = math::pack2<int, int64_t>(finish_flag, stored_scaleout_tail);
                const auto ptr = workspace_layout.get_scaleout_channel_signaled_tail_ptr(channel_idx, scaleout_rank_idx);
                const auto old_signaled_tail = math::pack2<int, int64_t>(0, stored_old_scaleout_tail);

                // NOTES: the "release" scope will be `sys` for the local rank (we may involve NVLink so not `gpu`)
                // For RDMA requests, "release" is ensured by "atomic"
                gin.red_add_rel<ncclTeamTagRail>(ptr, signaled_tail - old_signaled_tail, lane_idx);
                stored_old_scaleout_tail = stored_scaleout_tail;
            }
            __syncwarp();
        };

        // Preload next token
        const auto preload_next_token = [&](const int& token_idx) {
            if (token_idx >= num_tokens)
                return;

            // Issue TMA load
            const auto token_i64_idx = static_cast<int64_t>(token_idx);
            if (ptx::elect_one_sync()) {
                ptx::tma_load_1d(tma_buffer.get_hidden_ptr(), math::advance_ptr(x, token_i64_idx * kNumHiddenBytes),
                                 mbarrier_ptr, kNumHiddenBytes);
            }
            __syncwarp();

            // Issue SF `cp.async`
            if constexpr (kNumSFPacks > 0) {
                EP_STATIC_ASSERT(sizeof(sf_pack_t) % 4 == 0, "Unaligned SF element type");
                const auto gmem_src_ptr = math::advance_ptr<sf_pack_t>(sf, token_i64_idx * sf_token_stride * sizeof(sf_pack_t));
                const auto smem_dst_ptr = tma_buffer.get_sf_ptr();

                constexpr auto kNumFullIters = kNumSFPacks / 32;
                #pragma unroll
                for (int k = 0; k < kNumFullIters; ++ k) {
                    ptx::cp_async_ca(gmem_src_ptr + (k * 32 + lane_idx) * sf_hidden_stride,
                                     smem_dst_ptr + k * 32 + lane_idx);
                }
                if (kNumFullIters * 32 + lane_idx < kNumSFPacks) {
                    ptx::cp_async_ca(gmem_src_ptr + (kNumFullIters * 32 + lane_idx) * sf_hidden_stride,
                                     smem_dst_ptr + kNumFullIters * 32 + lane_idx);
                }
                ptx::cp_async_mbarrier_arrive(mbarrier_ptr);
                __syncwarp();
            }
        };

        // Iterate all tokens
        preload_next_token(channel_idx);
        for (int token_idx = channel_idx; token_idx < num_tokens; token_idx += kNumChannels) {
            // Load top-k indices and weights
            EP_STATIC_ASSERT(kNumTopk <= 32, "Insufficient lanes for loading top-k indices");
            int stored_dst_scaleout_rank_idx = -1;
            if (lane_idx < kNumTopk) {
                const auto dst_expert_idx = static_cast<int>(__ldg(topk_idx + token_idx * kNumTopk + lane_idx));
                stored_dst_scaleout_rank_idx = dst_expert_idx >= 0 ? dst_expert_idx / kNumExpertsPerScaleout : -1;
                tma_buffer.get_topk_idx_ptr()[lane_idx] = dst_expert_idx;
                if (topk_weights != nullptr)
                    tma_buffer.get_topk_weights_ptr()[lane_idx] = __ldg(topk_weights + token_idx * kNumTopk + lane_idx);
            }
            __syncwarp();

            // Add source metadata (rank index and token index)
            if (ptx::elect_one_sync())
                *tma_buffer.get_src_token_global_idx_ptr() = rank_idx * kNumMaxTokensPerRank + token_idx;
            ptx::tma_store_fence();
            __syncwarp();

            // Deduplicate ranks and assign slots
            int stored_dst_slot_idx = -1;
            const auto stored_old_slot_idx = ptx::exchange(
                stored_scaleout_tail, stored_dst_scaleout_rank_idx >= 0 ? stored_dst_scaleout_rank_idx : 0);
            if (ptx::deduplicate(stored_dst_scaleout_rank_idx, lane_idx) and stored_dst_scaleout_rank_idx >= 0)
                stored_dst_slot_idx = stored_old_slot_idx;

            // Update scale-out tail
            const auto scaleout_rank_mask = ptx::reduce_or(stored_dst_scaleout_rank_idx >= 0 ? (1u << stored_dst_scaleout_rank_idx) : 0u);
            stored_scaleout_tail += (scaleout_rank_mask >> lane_idx) & 1;

            // Wait TMA arrival and issue the TMA store into send buffer
            if (ptx::elect_one_sync()) {
                ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, kNumHiddenBytes);
                ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);

                // So if no ranks will go by RDMA, we skip the send buffer stores
                if (scaleout_rank_mask ^ (1 << scaleout_rank_idx)) {
                    ptx::tma_store_1d(scaleout_send_buffer.get_token_buffer(token_idx).get_base_ptr(),
                                      tma_buffer.get_base_ptr(), tma_buffer.get_num_bytes<false>());
                }
            }
            __syncwarp();

            // Local rank can be bypassed
            if (stored_dst_slot_idx >= 0 and stored_dst_scaleout_rank_idx == scaleout_rank_idx) {
                ptx::tma_store_1d(scaleout_recv_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(),
                                  tma_buffer.get_base_ptr(), tma_buffer.get_num_bytes<false>());
            }
            ptx::tma_store_commit();
            ptx::tma_store_wait();
            __syncwarp();

            // Preload the next token (overlapping with the IBGDA issues)
            preload_next_token(token_idx + kNumChannels);

            // Issue IBGDA requests
            if (stored_dst_slot_idx >= 0 and stored_dst_scaleout_rank_idx != scaleout_rank_idx) {
                gin.put<ncclTeamTagRail>(
                        scaleout_recv_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(),
                        scaleout_send_buffer.get_token_buffer(token_idx).get_base_ptr(),
                        tma_buffer.get_num_bytes<false>(),
                        stored_dst_scaleout_rank_idx,
                        ncclGinOptFlagsAggregateRequests);
            }
            __syncwarp();

            // Issue scale-out tail update
            update_scaleout_tail();
        }

        // Flush unflushed tails
        update_scaleout_tail(true);
    } else {
        const int forward_warp_idx = warp_idx - (kNumNotifyWarps + kNumScaleoutWarps);
        const int channel_idx = sm_idx * kNumChannelsPerSM + forward_warp_idx;
        scaleout_recv_buffer = scaleout_recv_buffer.get_channel_buffer<kNumMaxTokensPerChannel>(channel_idx);
        scaleup_buffer = scaleup_buffer.get_rank_buffer(scaleup_rank_idx);

        // Shape of `token_metadata_at_forward`: `[kNumChannels, kNumScaleoutRanks * kNumMaxTokensPerChannel + 1, kNumForwardMetadataDims]`
        constexpr int kNumForwardMetadataDims = 2 + kNumTopk * 2;
        token_metadata_at_forward += channel_idx * ((kNumScaleoutRanks * kNumMaxTokensPerChannel + 1) * kNumForwardMetadataDims);

        // Shape of `dst_buffer_slot_idx`: `[kNumChannels, kNumScaleoutRanks, kNumMaxTokensPerChannel, kNumTopk]`
        dst_buffer_slot_idx += channel_idx * (kNumScaleoutRanks * kNumMaxTokensPerChannel * kNumTopk);

        // Transform linked list index
        const auto transform_linked_list_idx = [=](const int& idx) {
            constexpr int kNumTokensInLinkedList = kNumMaxTokensPerChannel * kNumScaleoutRanks + 1;
            return channel_idx * (kNumTokensInLinkedList * kNumScaleupRanks) +
                idx * kNumScaleupRanks + scaleup_rank_idx;
        };

        // Forward tokens from scale-out ranks
        EP_STATIC_ASSERT(kNumScaleoutRanks <= 32, "Too many scale-out ranks");
        int num_tokens_processed = 0;
        int stored_scaleout_old_tail_idx = 0;
        int stored_scaleup_send_counters[kNumScaleupRanksPerLane] = {};
        int stored_finish_flag = lane_idx >= kNumScaleoutRanks;
        int stored_scaleout_tail_idx = 0;
        int recv_scaleout_rank_idx = channel_idx % kNumScaleoutRanks;
        uint32_t wip_mask;
        while ((wip_mask = ptx::gather(stored_scaleout_tail_idx > stored_scaleout_old_tail_idx or stored_finish_flag == 0))) {
            // Pick next rank in round-robin
            const auto offset = (recv_scaleout_rank_idx + 1) % kNumScaleoutRanks;
            const auto hi_mask = (wip_mask >> offset) << offset;
            recv_scaleout_rank_idx = hi_mask ? ptx::ffs(hi_mask) : ptx::ffs(wip_mask);

            // Wait for this rank to have data (or finish)
            comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
                const uint32_t arrived_or_finished =
                    stored_scaleout_tail_idx > stored_scaleout_old_tail_idx or stored_finish_flag > 0;
                if (ptx::exchange(arrived_or_finished, recv_scaleout_rank_idx))
                    return true;

                // Timeout
                if (is_last_check) {
                    if (lane_idx < kNumScaleoutRanks) {
                        printf("DeepEP hybrid dispatch (forwarding) timeout, scale-out: %d, scale-up: %d, "
                               "channel: %d, lane: %d, old scale-out tail: %d, scale-out tail: (%d, %d)\n",
                               scaleout_rank_idx, scaleup_rank_idx,
                               channel_idx, lane_idx, stored_scaleout_old_tail_idx,
                               stored_finish_flag, stored_scaleout_tail_idx);
                    }
                    return false;
                }

                // Read new signaled tails
                if (lane_idx < kNumScaleoutRanks) {
                    const auto signaled_tail = ptx::ld_acquire_sys<int64_t>(
                        workspace_layout.get_scaleout_channel_signaled_tail_ptr(channel_idx, lane_idx));
                    math::unpack2<int, int64_t>(signaled_tail, stored_finish_flag, stored_scaleout_tail_idx);
                }
                __syncwarp();
                return false;
            });

            // Process one chunk from the current rank
            const auto start_slot_idx = ptx::exchange(stored_scaleout_old_tail_idx, recv_scaleout_rank_idx);
            const auto end_slot_idx = std::min(
                ptx::exchange(stored_scaleout_tail_idx, recv_scaleout_rank_idx),
                start_slot_idx + kNumSlotsPerForwardChunk
            );
            if (lane_idx == recv_scaleout_rank_idx)
                stored_scaleout_old_tail_idx = end_slot_idx;

            const auto recv_buffer = scaleout_recv_buffer.get_rank_buffer(recv_scaleout_rank_idx);
            for (int slot_idx = start_slot_idx; slot_idx < end_slot_idx; ++ slot_idx) {
                const auto token_buffer = recv_buffer.get_token_buffer(slot_idx);

                // Wait TMA arrival
                ptx::tma_store_wait();
                __syncwarp();

                // TMA load into shared memory
                if (ptx::elect_one_sync()) {
                    ptx::tma_load_1d(tma_buffer.get_base_ptr(), token_buffer.get_base_ptr(),
                                     mbarrier_ptr, token_layout.get_num_bytes<false>());
                    ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, token_layout.get_num_bytes<false>());
                    ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
                }
                __syncwarp();

                // Read top-k indices
                EP_STATIC_ASSERT(kNumTopk <= 32, "Too many top-k selections");
                int stored_dst_scaleup_rank_idx = -1;
                auto dst_expert_idx = lane_idx < kNumTopk ? tma_buffer.get_topk_idx_ptr()[lane_idx] : -1;
                dst_expert_idx -= scaleout_rank_idx * kNumExpertsPerScaleout;
                stored_dst_scaleup_rank_idx = 0 <= dst_expert_idx and dst_expert_idx < kNumExpertsPerScaleout ?
                    dst_expert_idx / kNumExpertsPerRank : -1;

                // Write the per-scaleup channel index for this token
                int linked_list_idx = -1;
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                    const auto src_lane_idx = stored_dst_scaleup_rank_idx - j * 32;
                    const bool valid = 0 <= src_lane_idx and src_lane_idx < 32;
                    const auto exchanged = ptx::exchange(
                        stored_scaleup_send_counters[j], valid ? src_lane_idx : 0);
                    linked_list_idx = valid ? exchanged : linked_list_idx;
                }
                if (not kReuseSlotIndices and lane_idx < kNumTopk) {
                    tma_buffer.get_linked_list_idx_ptr()[lane_idx] = transform_linked_list_idx(linked_list_idx);
                    ptx::tma_store_fence();
                }
                __syncwarp();

                // Deduplicate for scale-up ranks
                int stored_dst_slot_idx = -1;
                const auto dst_slot_idx_ptr = dst_buffer_slot_idx +
                    recv_scaleout_rank_idx * (kNumMaxTokensPerChannel * kNumTopk) + slot_idx * kNumTopk;
                if constexpr (kReuseSlotIndices) {
                    if (lane_idx < kNumTopk)
                        stored_dst_slot_idx = __ldg(dst_slot_idx_ptr + lane_idx);
                } else {
                    // Deduplicate for NVLink ranks
                    if (ptx::deduplicate(stored_dst_scaleup_rank_idx, lane_idx) and stored_dst_scaleup_rank_idx >= 0)
                        stored_dst_slot_idx = atomicAdd(workspace_layout.get_scaleup_atomic_sender_counter() + stored_dst_scaleup_rank_idx, 1);
                }
                __syncwarp();

                // Issue TMAs
                if (stored_dst_slot_idx >= 0) {
                    const auto dst_ptr = gin.get_sym_ptr<ncclTeamTagLsa>(
                        scaleup_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(),
                        stored_dst_scaleup_rank_idx);
                    ptx::tma_store_1d(dst_ptr, tma_buffer.get_base_ptr(), tma_buffer.get_num_bytes<false>());
                    ptx::tma_store_commit();
                }
                __syncwarp();

                // Add per-scale-up counter
                EP_STATIC_ASSERT(kNumScaleupRanks <= 64, "Invalid number of scale-up peers");
                using mask_t = std::conditional_t<kNumScaleupRanks <= 32, unsigned, unsigned long long>;
                const auto scaleup_send_mask = ptx::reduce_or(
                    stored_dst_scaleup_rank_idx >= 0 ?
                    (mask_t(1) << stored_dst_scaleup_rank_idx) : mask_t(0));
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                    stored_scaleup_send_counters[j] += (scaleup_send_mask >> (j * 32 + lane_idx)) & 1;

                // Record metadata at forward
                if constexpr (not kReuseSlotIndices) {
                    EP_STATIC_ASSERT(kNumTopk <= 32, "Invalid number of selections");
                    const auto metadata_ptr = token_metadata_at_forward +
                        num_tokens_processed * kNumForwardMetadataDims;

                    // Source token index and last token index flag
                    if (ptx::elect_one_sync()) {
                        metadata_ptr[0] = tma_buffer.get_src_token_global_idx_ptr()[0];
                        metadata_ptr[1] = slot_idx == (end_slot_idx - 1);
                    }

                    // Second, original top-k indices and destination slots
                    if (lane_idx < kNumTopk) {
                        metadata_ptr[2 + lane_idx] = stored_dst_scaleup_rank_idx;
                        metadata_ptr[2 + kNumTopk + lane_idx] = stored_dst_slot_idx;
                        dst_slot_idx_ptr[lane_idx] = stored_dst_slot_idx;
                    }
                }
                num_tokens_processed += 1;
                __syncwarp();
            }
        }

        // Assign the source token index part of the metadata into `-1` as an ending mark
        if (not kReuseSlotIndices and ptx::elect_one_sync())
            token_metadata_at_forward[num_tokens_processed * kNumForwardMetadataDims] = -1;
        __syncwarp();

        // Update linked list's ending position
        if constexpr (not kReuseSlotIndices) {
            const auto tail_ptr = workspace_layout.get_channel_scaleup_tail_ptr(channel_idx, scaleup_rank_idx);
            #pragma unroll
            for (int i = 0; i < kNumScaleupRanksPerLane; ++ i) {
                if (const auto j = i * 32 + lane_idx; i < (kNumScaleupRanksPerLane - 1) or j < kNumScaleupRanks) {
                    ptx::st_relaxed_sys(
                        gin.get_sym_ptr<ncclTeamTagLsa>(tail_ptr, j),
                        transform_linked_list_idx(stored_scaleup_send_counters[i]));
                }
            }
        }
        __syncwarp();

        // Clean tails for next usages
        if (lane_idx < kNumScaleoutRanks)
            *workspace_layout.get_scaleout_channel_signaled_tail_ptr(channel_idx, lane_idx) = 0;
        __syncwarp();
    }

    // Scale-up barrier to ensure data arrival
    // As scale-out tokens have already been consumed by forwarders, no need to do scale-out barrier again
    comm::gpu_barrier<true, kNumScaleoutRanks, kNumScaleupRanks,
                      kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kHybridDispatchTag1, true, true, false>(
        gin, workspace_layout.get_barrier_signals(), scaleout_rank_idx, scaleup_rank_idx, sm_idx, thread_idx, /* do not scale-out */ false, true);

    // Trigger the copy epilogue kernel
    cudaTriggerProgrammaticLaunchCompletion();

    // Clean scale-up counters
    // All scale-out counters should be cleaned before
    EP_STATIC_ASSERT(kNumScaleupRanks <= kNumThreads, "Insufficient threads");
    if (not kReuseSlotIndices and sm_idx == 0 and thread_idx < kNumScaleupRanks)
        workspace_layout.get_scaleup_atomic_sender_counter()[thread_idx] = 0;
#endif
}

}  // namespace deep_ep::ep
