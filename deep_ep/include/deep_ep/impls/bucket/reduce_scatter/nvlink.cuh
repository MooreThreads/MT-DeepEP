#pragma once

#include <deep_ep/comm/barrier.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/common/utils.cuh>
#include <deep_ep/layout/bucket/workspace.cuh>

namespace deep_ep::bucket {

template <int kNumRanks, int kNumSMs, int kNumThreads,
          int64_t kNumTimeoutCycles, bool kWithScale, int kContextIdx>
__global__ void __launch_bounds__(kNumThreads, 1)
nvlink_reduce_scatter(const ncclDevComm_t nccl_dev_comm, const ncclWindow_t window,
                      void* workspace_ptr,
                      void* buffer, void* buffer_multimem,
                      const float scale,
                      const int num_buckets,
                      const __grid_constant__ comm::BucketList buckets) {
    // Indices
    const auto sm_idx = static_cast<int>(blockIdx.x);
    const auto thread_idx = static_cast<int>(threadIdx.x);
    const auto global_thread_idx = sm_idx * kNumThreads + thread_idx;
    const auto rank_idx = ncclTeamLsa(nccl_dev_comm).rank;

    // Barrier to ensure data is arrived
    auto& workspace = *static_cast<layout::BucketWorkspace*>(workspace_ptr);
    auto& barrier_signals = workspace.signals[kContextIdx].barrier;
    const comm::NCCLGin gin(nccl_dev_comm, window, 0);
    comm::gpu_barrier<true, 1, kNumRanks,
                      kNumSMs, kNumThreads, 1,
                      kNumTimeoutCycles, comm::kKernelBarrierTag, false, true, true>(
        gin, barrier_signals, 0, rank_idx, sm_idx, thread_idx);

#if USE_MUSA
    constexpr int kNumWarps = kNumThreads / 32;
    constexpr int kNumGlobalWarps = kNumSMs * kNumWarps;
    constexpr int kUnroll = 2;
    constexpr int kChunkVecs = 32 * kUnroll;
    const int warp_idx = thread_idx >> 5;
    const int lane_idx = thread_idx & 31;
    const int global_warp_idx = sm_idx * kNumWarps + warp_idx;

    // Precompute peer base pointers once outside the inner loop and stagger peer order per SM
    // so all (kNumRanks - 1) MTLinks stay saturated simultaneously.
    const uint8_t* peer_bases[kNumRanks];
    peer_bases[0] = static_cast<const uint8_t*>(buffer);
    if constexpr (kNumRanks > 1) {
        #pragma unroll
        for (int i = 0; i < kNumRanks - 1; ++i) {
            const int offset = 1 + ((sm_idx + i) % (kNumRanks - 1));
            const int peer = (rank_idx + offset) % kNumRanks;
            peer_bases[1 + i] = static_cast<const uint8_t*>(
                gin.get_sym_ptr<ncclTeamTagLsa>(buffer, peer));
        }
    }

    for (int bucket_idx = 0; bucket_idx < num_buckets; ++bucket_idx) {
        const auto& bucket = buckets[bucket_idx];
        const auto src_offset = bucket.offset + rank_idx * bucket.num_bytes;
        const int64_t num_vecs = bucket.get_num_elems<float4>();
        auto* __restrict__ dst = math::advance_ptr<float4>(buffer, src_offset);

        const float4* peer_ptrs[kNumRanks];
        #pragma unroll
        for (int i = 0; i < kNumRanks; ++i)
            peer_ptrs[i] = reinterpret_cast<const float4*>(peer_bases[i] + src_offset);

        const int64_t num_full_chunks = num_vecs / kChunkVecs;
        for (int64_t c = global_warp_idx; c < num_full_chunks; c += kNumGlobalWarps) {
            const int64_t base = c * kChunkVecs + lane_idx;
            float4 acc[kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u)
                acc[u] = peer_ptrs[0][base + u * 32];

            #pragma unroll
            for (int p = 1; p < kNumRanks; ++p) {
                const float4* __restrict__ sp = peer_ptrs[p] + base;
                float4 tmp[kUnroll];
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u)
                    tmp[u] = sp[u * 32];
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u)
                    acc[u] = ptx::fadd4(acc[u], tmp[u]);
            }

            #pragma unroll
            for (int u = 0; u < kUnroll; ++u)
                dst[base + u * 32] = kWithScale ? ptx::fmul4(acc[u], scale) : acc[u];
        }

        const int64_t tail_start = num_full_chunks * kChunkVecs;
        for (int64_t idx = tail_start + global_thread_idx; idx < num_vecs; idx += kNumSMs * kNumThreads) {
            float4 acc = peer_ptrs[0][idx];
            #pragma unroll
            for (int p = 1; p < kNumRanks; ++p)
                acc = ptx::fadd4(acc, peer_ptrs[p][idx]);
            dst[idx] = kWithScale ? ptx::fmul4(acc, scale) : acc;
        }
    }
#else
    // Reduce scatter
    for (int bucket_idx = 0; bucket_idx < num_buckets; ++ bucket_idx) {
        const auto& bucket = buckets[bucket_idx];
        const auto src_offset = bucket.offset + rank_idx * bucket.num_bytes;
        const auto src = math::advance_ptr<const float4>(buffer_multimem, src_offset);
        const auto dst = math::advance_ptr<float4>(buffer, src_offset);

        // TODO: merge iterations between buckets
        utils::iterate_ld_st<kNumSMs, kNumThreads, 8>(
            global_thread_idx,
            bucket.get_num_elems<float4>(),
            src, dst,
            [&](const float4* src_ptr, const int& lhs = 1, const int& rhs = 0) {
                return ptx::multimem_ld_reduce_add_f32_with_gt_pred(src_ptr, lhs, rhs);
            },
            [](float4* dst_ptr, const float4& value, const int& lhs = 1, const int& rhs = 0) { ptx::st_with_gt_pred(dst_ptr, value, lhs, rhs); },
            [&](const float4& v) { return kWithScale ? ptx::fmul4(v, scale) : v; });
    }
#endif

    // Ensure no overlapping writes
    comm::gpu_barrier<true, 1, kNumRanks,
                      kNumSMs, kNumThreads, 1,
                      kNumTimeoutCycles, comm::kKernelBarrierTag, true, true, false>(
        gin, barrier_signals, 0, rank_idx, sm_idx, thread_idx);
}

}  // namespace deep_ep::bucket
