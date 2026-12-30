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

#if USE_MUSA
__forceinline__ __device__ float4 add_float4(const float4& a, const float4& b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__forceinline__ __device__ void stcs_float4(float4* dst, const float4& val) {
    __stcs(reinterpret_cast<uint4*>(dst), *reinterpret_cast<const uint4*>(&val));
}
#endif

template <int kNumSMs,
          int kNumWarps,
          int kNumRanks,
          int kNumLocalExperts,
          int kNumRedundantExperts,
          int kNumChunkBytes,
          int64_t kNumTimeoutCycles>
__global__ void __launch_bounds__(kNumWarps * 32, 1)
lb_reduce_grads(const int* redundancy_mapping,
                const ncclDevComm_t nccl_dev_comm, const ncclWindow_t nccl_window,
                void* workspace,
                const __grid_constant__ layout::EPWeight weight) {
    // Indices
    const auto sm_idx = static_cast<int>(blockIdx.x), thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = ptx::get_warp_idx();

    // Checks
    constexpr int kNumThreads = kNumWarps * 32;
    EP_STATIC_ASSERT(kNumWarps > 0 and kNumWarps <= 32, "Invalid number of warps");

    // Shared memory
    extern __shared__ __align__(kNumTMAAlignmentBytes) int8_t smem[];
    auto& smem_layout = *reinterpret_cast<layout::EPLBSharedMemoryLayout*>(smem);
    auto* task_workspace = math::advance_ptr(smem, sizeof(smem_layout));
#if USE_MUSA
    constexpr int kTaskWorkspaceBytes = sizeof(layout::EPLBGradientTasks);
    auto& gradient_tasks = *reinterpret_cast<layout::EPLBGradientTasks*>(task_workspace);
#else
    constexpr int kTaskWorkspaceBytes = kNumWarps * kNumChunkBytes;
    auto* tma_buffer = math::advance_ptr(task_workspace, warp_idx * kNumChunkBytes);
    auto* mbarrier = math::advance_ptr<ptx::mbarrier>(task_workspace, kTaskWorkspaceBytes) + warp_idx;
#endif

    // Communication
    const auto gin = comm::NCCLGin(nccl_dev_comm, nccl_window, 0);
    const auto workspace_layout = layout::EPWorkspaceLayout(workspace, 1, kNumRanks, kNumRanks * kNumLocalExperts);

    // Build tasks
    const int rank_idx = ncclTeamLsa(nccl_dev_comm).rank;
    smem_layout.build_tasks<kNumRanks, kNumLocalExperts, kNumRedundantExperts, kNumThreads, kTaskWorkspaceBytes>(
        redundancy_mapping, rank_idx, thread_idx, task_workspace);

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

    // Reduce
#if USE_MUSA
    EP_STATIC_ASSERT(kNumLocalExperts <= layout::EPSignals::kNumMaxExpertsPerRank, "Too many local experts");
    const int64_t grads_per_expert = weight.num_bytes_per_expert / sizeof(float);
    auto* local_grads = static_cast<float*>(weight.expert_weights);
    const auto* redundant_grads = static_cast<const float*>(weight.redundant_expert_weights);

    for (int task_idx = thread_idx; task_idx < smem_layout.num_tasks; task_idx += kNumThreads) {
        const auto& task = smem_layout.tasks[task_idx];
        gradient_tasks.peer_grads[task_idx] = gin.get_sym_ptr<ncclTeamTagLsa>(
            redundant_grads + task.redundant_expert_idx * grads_per_expert, task.dst_nvl_rank_idx);
    }
    __syncthreads();

    __shared__ int active_experts[layout::EPSignals::kNumMaxExpertsPerRank];
    __shared__ int active_degrees[layout::EPSignals::kNumMaxExpertsPerRank];
    __shared__ uint8_t active_aligned[layout::EPSignals::kNumMaxExpertsPerRank];
    __shared__ int num_active_experts;

    if (thread_idx == 0) {
        for (int expert_idx = 0; expert_idx < kNumLocalExperts; ++expert_idx)
            gradient_tasks.first_task[expert_idx] = -1;
        for (int task_idx = smem_layout.num_tasks - 1; task_idx >= 0; --task_idx) {
            auto& first_task = gradient_tasks.first_task[smem_layout.tasks[task_idx].local_expert_idx];
            gradient_tasks.next_task[task_idx] = first_task;
            first_task = task_idx;
        }
        int active_cnt = 0;
        for (int expert_idx = 0; expert_idx < kNumLocalExperts; ++expert_idx) {
            int task_idx = gradient_tasks.first_task[expert_idx];
            if (task_idx >= 0) {
                int degree = 0;
                uintptr_t align_mask = reinterpret_cast<uintptr_t>(local_grads + expert_idx * grads_per_expert);
                for (; task_idx >= 0; task_idx = gradient_tasks.next_task[task_idx]) {
                    align_mask |= reinterpret_cast<uintptr_t>(gradient_tasks.peer_grads[task_idx]);
                    ++degree;
                }
                active_experts[active_cnt] = expert_idx;
                active_degrees[active_cnt] = degree;
                active_aligned[active_cnt] = ((align_mask % alignof(float4)) == 0) ? 1 : 0;
                ++active_cnt;
            }
        }
        num_active_experts = active_cnt;
    }
    __syncthreads();

    if (num_active_experts > 0) {
        constexpr int kGradsPerChunk = kNumChunkBytes / sizeof(float);
        constexpr int kVectorElements = sizeof(float4) / sizeof(float);
        EP_STATIC_ASSERT(kGradsPerChunk % kVectorElements == 0, "Gradient tiles must start on vector boundaries");

        const int64_t chunks_per_expert = math::ceil_div<int64_t>(grads_per_expert, kGradsPerChunk);
        const int64_t total_tiles = chunks_per_expert * num_active_experts;
        int* chunk_idx_counter = workspace_layout.get_lb_chunk_idx_counter_ptr();
        const int lane_idx = ptx::get_lane_idx();

        // Dynamic work-stealing across active experts in chunk-major order:
        // all active experts advance at the same chunk rate so warps automatically
        // distribute in proportion to each expert's degree and link latency, while
        // guaranteeing exclusive ownership of each tile without float atomics.
        while (true) {
            int tile_idx = 0;
            if (lane_idx == 0)
                tile_idx = atomicAdd(chunk_idx_counter, 1);
            tile_idx = ptx::exchange(tile_idx, 0);
            if (static_cast<int64_t>(tile_idx) >= total_tiles)
                break;

            const int active_idx = tile_idx % num_active_experts;
            const int64_t chunk_idx = static_cast<int64_t>(tile_idx / num_active_experts);
            const int expert_idx = active_experts[active_idx];
            const int degree = active_degrees[active_idx];
            const int first_task = gradient_tasks.first_task[expert_idx];

            const int64_t grad_begin = chunk_idx * kGradsPerChunk;
            const int64_t grad_end = min(grad_begin + kGradsPerChunk, grads_per_expert);
            auto* expert_grads = local_grads + expert_idx * grads_per_expert;

            int64_t scalar_begin = grad_begin;
            if (active_aligned[active_idx]) {
                auto* expert_vectors = reinterpret_cast<float4*>(expert_grads);
                const int64_t vector_begin = grad_begin / kVectorElements;
                const int64_t vector_end = grad_end / kVectorElements;

                // Use __stcs for local write-back so store cache policy (chrnt=l1, slc=new)
                // matches the preceding local load and avoids RMW cache-policy stalls on MUSA.
                if (degree == 1) {
                    const auto* p0 = reinterpret_cast<const float4*>(gradient_tasks.peer_grads[first_task]);
                    int64_t i = vector_begin + lane_idx;
                    for (; i + 32 < vector_end; i += 64) {
                        const float4 a0 = p0[i], a1 = p0[i + 32];
                        const float4 l0 = expert_vectors[i], l1 = expert_vectors[i + 32];
                        stcs_float4(expert_vectors + i,      add_float4(l0, a0));
                        stcs_float4(expert_vectors + i + 32, add_float4(l1, a1));
                    }
                    for (; i < vector_end; i += 32)
                        stcs_float4(expert_vectors + i, add_float4(expert_vectors[i], p0[i]));
                } else if (degree == 2) {
                    const int t1 = gradient_tasks.next_task[first_task];
                    const auto* p0 = reinterpret_cast<const float4*>(gradient_tasks.peer_grads[first_task]);
                    const auto* p1 = reinterpret_cast<const float4*>(gradient_tasks.peer_grads[t1]);
                    int64_t i = vector_begin + lane_idx;
                    for (; i + 32 < vector_end; i += 64) {
                        const float4 a0 = p0[i],      b0 = p1[i];
                        const float4 a1 = p0[i + 32], b1 = p1[i + 32];
                        const float4 l0 = expert_vectors[i], l1 = expert_vectors[i + 32];
                        stcs_float4(expert_vectors + i,      add_float4(add_float4(l0, a0), b0));
                        stcs_float4(expert_vectors + i + 32, add_float4(add_float4(l1, a1), b1));
                    }
                    for (; i < vector_end; i += 32)
                        stcs_float4(expert_vectors + i, add_float4(add_float4(expert_vectors[i], p0[i]), p1[i]));
                } else if (degree == 3) {
                    const int t1 = gradient_tasks.next_task[first_task];
                    const int t2 = gradient_tasks.next_task[t1];
                    const auto* p0 = reinterpret_cast<const float4*>(gradient_tasks.peer_grads[first_task]);
                    const auto* p1 = reinterpret_cast<const float4*>(gradient_tasks.peer_grads[t1]);
                    const auto* p2 = reinterpret_cast<const float4*>(gradient_tasks.peer_grads[t2]);
                    int64_t i = vector_begin + lane_idx;
                    for (; i + 32 < vector_end; i += 64) {
                        const float4 a0 = p0[i],      b0 = p1[i],      c0 = p2[i];
                        const float4 a1 = p0[i + 32], b1 = p1[i + 32], c1 = p2[i + 32];
                        const float4 l0 = expert_vectors[i], l1 = expert_vectors[i + 32];
                        stcs_float4(expert_vectors + i,      add_float4(add_float4(add_float4(l0, a0), b0), c0));
                        stcs_float4(expert_vectors + i + 32, add_float4(add_float4(add_float4(l1, a1), b1), c1));
                    }
                    for (; i < vector_end; i += 32)
                        stcs_float4(expert_vectors + i, add_float4(add_float4(add_float4(expert_vectors[i], p0[i]), p1[i]), p2[i]));
                } else if (degree == 4) {
                    const int t1 = gradient_tasks.next_task[first_task];
                    const int t2 = gradient_tasks.next_task[t1];
                    const int t3 = gradient_tasks.next_task[t2];
                    const auto* p0 = reinterpret_cast<const float4*>(gradient_tasks.peer_grads[first_task]);
                    const auto* p1 = reinterpret_cast<const float4*>(gradient_tasks.peer_grads[t1]);
                    const auto* p2 = reinterpret_cast<const float4*>(gradient_tasks.peer_grads[t2]);
                    const auto* p3 = reinterpret_cast<const float4*>(gradient_tasks.peer_grads[t3]);
                    int64_t i = vector_begin + lane_idx;
                    for (; i + 32 < vector_end; i += 64) {
                        const float4 a0 = p0[i],      b0 = p1[i],      c0 = p2[i],      d0 = p3[i];
                        const float4 a1 = p0[i + 32], b1 = p1[i + 32], c1 = p2[i + 32], d1 = p3[i + 32];
                        const float4 l0 = expert_vectors[i], l1 = expert_vectors[i + 32];
                        stcs_float4(expert_vectors + i,      add_float4(add_float4(l0, add_float4(a0, b0)), add_float4(c0, d0)));
                        stcs_float4(expert_vectors + i + 32, add_float4(add_float4(l1, add_float4(a1, b1)), add_float4(c1, d1)));
                    }
                    for (; i < vector_end; i += 32)
                        stcs_float4(expert_vectors + i, add_float4(add_float4(expert_vectors[i], add_float4(p0[i], p1[i])), add_float4(p2[i], p3[i])));
                } else {
                    for (int task_idx = first_task; task_idx >= 0; task_idx = gradient_tasks.next_task[task_idx]) {
                        const auto* peer_vectors = reinterpret_cast<const float4*>(gradient_tasks.peer_grads[task_idx]);
                        int64_t i = vector_begin + lane_idx;
                        for (; i + 32 < vector_end; i += 64) {
                            const float4 a0 = peer_vectors[i], a1 = peer_vectors[i + 32];
                            const float4 l0 = expert_vectors[i], l1 = expert_vectors[i + 32];
                            stcs_float4(expert_vectors + i,      add_float4(l0, a0));
                            stcs_float4(expert_vectors + i + 32, add_float4(l1, a1));
                        }
                        for (; i < vector_end; i += 32)
                            stcs_float4(expert_vectors + i, add_float4(expert_vectors[i], peer_vectors[i]));
                    }
                }
                scalar_begin = vector_end * kVectorElements;
            }
#pragma unroll 8
            for (int64_t grad_idx = scalar_begin + lane_idx; grad_idx < grad_end; grad_idx += 32) {
                float local = expert_grads[grad_idx];
                for (int task_idx = first_task; task_idx >= 0; task_idx = gradient_tasks.next_task[task_idx])
                    local += gradient_tasks.peer_grads[task_idx][grad_idx];
                expert_grads[grad_idx] = local;
            }
        }
    }
#else
    if (ptx::elect_one_sync()) {
        auto iterator = layout::EPWeightIterator<1, kNumChunkBytes>(
            gin, smem_layout, &weight, workspace_layout.get_lb_chunk_idx_counter_ptr());
        ptx::arrival_phase phase = 0;
        while (iterator.next()) {
            // Load redundant gradients
            ptx::mbarrier_arrive_and_set_tx(mbarrier, iterator.num_chunk_bytes);
            ptx::tma_load_1d(tma_buffer, iterator.dst_ptr, mbarrier, iterator.num_chunk_bytes,
                             /* TODO: why this is faster? */ ptx::L2CacheHint::kEvictNormal);
            ptx::mbarrier_wait_and_flip_phase(mbarrier, phase);

            // Accumulate and release the shared buffer
            ptx::tma_store_reduce_add_f32(static_cast<float*>(iterator.src_ptr), tma_buffer, iterator.num_chunk_bytes);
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
