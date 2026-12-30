#pragma once

#include <nccl.h>
#include <nccl_device.h>

#include <deep_ep/comm/barrier.cuh>
#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/layout/ep/workspace.cuh>
#include <deep_ep/layout/ep/eplb.cuh>


namespace deep_ep::ep {

template <int kNumSMs,
          int kNumWarps,
          int kNumRanks,
          int kNumLocalExperts,
          int kNumRedundantExperts,
          int kNumWeights,
          int kNumChunkBytes,
          int64_t kNumTimeoutCycles>
__global__ void __launch_bounds__(kNumWarps * 32, 1)
lb_prefetch_weights(const int* redundancy_mapping,
                    const ncclDevComm_t nccl_dev_comm, const ncclWindow_t nccl_window,
                    void* workspace,
                    const __grid_constant__ layout::EPWeightList weights) {
    // Indices
    const auto sm_idx = static_cast<int>(blockIdx.x), thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = ptx::get_warp_idx();

    // Checks
    constexpr int kNumThreads = kNumWarps * 32;
    EP_STATIC_ASSERT(kNumWarps > 0 and kNumWarps <= 32, "Invalid number of warps");

    // Shared memory
    extern __shared__ __align__(kNumTMAAlignmentBytes) int8_t smem[];
    auto& smem_layout = *reinterpret_cast<layout::EPLBSharedMemoryLayout*>(smem);
    auto* task_scan_workspace = math::advance_ptr(smem, sizeof(smem_layout));
#if USE_MUSA
    constexpr int kTaskScanBytes = kNumWarps * sizeof(int);
#else
    constexpr int kTaskScanBytes = kNumWarps * kNumChunkBytes;
    auto* tma_buffer = math::advance_ptr(task_scan_workspace, warp_idx * kNumChunkBytes);
    auto* mbarrier = math::advance_ptr<ptx::mbarrier>(task_scan_workspace, kTaskScanBytes) + warp_idx;
#endif

    // Communication
    const auto gin = comm::NCCLGin(nccl_dev_comm, nccl_window, 0);
    const auto workspace_layout = layout::EPWorkspaceLayout(workspace, 1, kNumRanks, kNumRanks * kNumLocalExperts);

    // Build tasks
    const int rank_idx = ncclTeamLsa(nccl_dev_comm).rank;
    smem_layout.build_tasks<kNumRanks, kNumLocalExperts, kNumRedundantExperts, kNumThreads, kTaskScanBytes>(
        redundancy_mapping, rank_idx, thread_idx, task_scan_workspace);

    // Initialize barriers and chunk counter
    // NOTES: Initialize mbarriers after shared workspace reuse because they have a dedicated cache
    if (ptx::elect_one_sync()) {
#if !USE_MUSA
        ptx::mbarrier_init_with_fence(mbarrier, 1);
#endif

        // Cleanup task fetch
        if (sm_idx == 0 and warp_idx == 0)
            *workspace_layout.get_lb_chunk_idx_counter_ptr() = 0;
    }
    __syncwarp();

    // Entry barrier
    comm::gpu_barrier<true, 1, kNumRanks,
                      kNumSMs, kNumThreads, 1, kNumTimeoutCycles, comm::kKernelBarrierTag, false, false, true>(
        gin, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);

    // Prefetch
#if USE_MUSA
    auto iterator = layout::EPWeightIterator<kNumWeights, kNumChunkBytes>(
        gin, smem_layout, weights.weights, workspace_layout.get_lb_chunk_idx_counter_ptr());
    const int lane_idx = ptx::get_lane_idx();
    while (iterator.next_warp()) {
        const auto* source = static_cast<const char*>(iterator.src_ptr);
        auto* destination = static_cast<char*>(iterator.dst_ptr);
        int bytes_copied = 0;
        if ((reinterpret_cast<uintptr_t>(source) | reinterpret_cast<uintptr_t>(destination)) % alignof(uint4) == 0) {
            const auto* __restrict__ source_vectors = reinterpret_cast<const uint4*>(source);
            auto* __restrict__ destination_vectors = reinterpret_cast<uint4*>(destination);
            const int num_vectors = iterator.num_chunk_bytes / sizeof(uint4);
#pragma unroll 8
            for (int vector_idx = lane_idx; vector_idx < num_vectors; vector_idx += 32)
                __stcs(destination_vectors + vector_idx, source_vectors[vector_idx]);
            bytes_copied = num_vectors * sizeof(uint4);
        }
        for (int byte_idx = bytes_copied + lane_idx; byte_idx < iterator.num_chunk_bytes; byte_idx += 32)
            destination[byte_idx] = source[byte_idx];
    }
#else
    if (ptx::elect_one_sync()) {
        auto iterator = layout::EPWeightIterator<kNumWeights, kNumChunkBytes>(
            gin, smem_layout, weights.weights, workspace_layout.get_lb_chunk_idx_counter_ptr());
        ptx::arrival_phase phase = 0;
        while (iterator.next()) {
            // Load
            ptx::mbarrier_arrive_and_set_tx(mbarrier, iterator.num_chunk_bytes);
            ptx::tma_load_1d(tma_buffer, iterator.src_ptr, mbarrier, iterator.num_chunk_bytes);
            ptx::mbarrier_wait_and_flip_phase(mbarrier, phase);

            // Store and release the shared buffer
            ptx::tma_store_1d(iterator.dst_ptr, tma_buffer, iterator.num_chunk_bytes);
            ptx::tma_store_commit();
            ptx::tma_store_wait_read<0>();
        }
    }
#endif
    __syncwarp();

    // Completion barrier
    comm::gpu_barrier<true, 1, kNumRanks,
                      kNumSMs, kNumThreads, 1, kNumTimeoutCycles, comm::kKernelBarrierTag, true, true, false>(
        gin, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);
}

}  // namespace deep_ep::ep
