#pragma once

#include <nccl.h>
#include <nccl_device.h>

#include <deep_ep/comm/barrier.cuh>
#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/layout/ep/token.cuh>
#include <deep_ep/layout/ep/workspace.cuh>


#if USE_MUSA
namespace deep_ep::ep::musa_dispatch_detail {
template <bool kStreaming = false, bool kUnroll4 = true>
__device__ __forceinline__ void copy_bytes_warp(
    uint8_t* dst, const uint8_t* src, int64_t num_bytes, int lane_idx) {
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15) == 0) {
        auto* __restrict__ dst_vec = reinterpret_cast<uint4*>(dst);
        const auto* __restrict__ src_vec = reinterpret_cast<const uint4*>(src);
        const int64_t num_vec = num_bytes / 16;
        int64_t i = lane_idx;
        if constexpr (kUnroll4) {
            for (; i + 96 < num_vec; i += 128) {
                const uint4 v0 = src_vec[i];
                const uint4 v1 = src_vec[i + 32];
                const uint4 v2 = src_vec[i + 64];
                const uint4 v3 = src_vec[i + 96];
                if constexpr (kStreaming) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ == 310)
                    __stcs(dst_vec + i, v0);
                    __stcs(dst_vec + i + 32, v1);
                    __stcs(dst_vec + i + 64, v2);
                    __stcs(dst_vec + i + 96, v3);
#else
                    dst_vec[i] = v0;
                    dst_vec[i + 32] = v1;
                    dst_vec[i + 64] = v2;
                    dst_vec[i + 96] = v3;
#endif
                } else {
                    dst_vec[i] = v0;
                    dst_vec[i + 32] = v1;
                    dst_vec[i + 64] = v2;
                    dst_vec[i + 96] = v3;
                }
            }
        }
        for (; i < num_vec; i += 32) {
            const uint4 v = src_vec[i];
            if constexpr (kStreaming) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ == 310)
                __stcs(dst_vec + i, v);
#else
                dst_vec[i] = v;
#endif
            } else {
                dst_vec[i] = v;
            }
        }
        for (int64_t b = num_vec * 16 + lane_idx; b < num_bytes; b += 32)
            dst[b] = src[b];
    } else {
        for (int64_t i = lane_idx; i < num_bytes; i += 32)
            dst[i] = src[i];
    }
}
}  // namespace deep_ep::ep::musa_dispatch_detail


#endif

namespace deep_ep::ep {

template <bool kIsScaleupNVLink,
          bool kDoCPUSync,
          bool kReuseSlotIndices,
          int kNumSMs,
          int kNumNotifyWarps, int kNumDispatchWarps,
          int kNumRanks,
          int kNumHiddenBytes, int kNumSFPacks,
          int kNumMaxTokensPerRank,
          int kNumExperts, int kNumTopk, int kExpertAlignment,
          int kNumQPs, int64_t kNumTimeoutCycles,
          bool kBatchGIN = false,
          int kNumNotifyThreads = kNumNotifyWarps * 32,
          int kNumDispatchThreads = kNumDispatchWarps * 32,
          int kNumThreads = kNumNotifyThreads + kNumDispatchThreads,
          typename team_t = std::conditional_t<kIsScaleupNVLink, ncclTeamTagLsa, ncclTeamTagWorld>>
__global__ void __launch_bounds__(kNumThreads, 1)
dispatch_impl(
    void* x, sf_pack_t* sf, topk_idx_t* topk_idx, float* topk_weights,
    int* cumulative_local_expert_recv_stats,
    int* psum_num_recv_tokens_per_scaleup_rank,
    int* psum_num_recv_tokens_per_expert,
    int* num_unaligned_recv_tokens_per_expert,
    int* dst_buffer_slot_idx,
    const int num_tokens,
    const int sf_token_stride, const int sf_hidden_stride,
    const ncclDevComm_t nccl_dev_comm, const ncclWindow_t nccl_window, void* buffer,
    void* workspace, void* mapped_host_workspace,
    const int rank_idx
) {
#if USE_MUSA
constexpr int kNumExpertsPerRank = kNumExperts / kNumRanks;
    EP_STATIC_ASSERT(kNumExperts % kNumRanks == 0, "Invalid number of experts or ranks");
    EP_STATIC_ASSERT(kNumNotifyWarps % 4 == 0, "Invalid warpgroup size");

    // Utils
    const auto sm_idx = static_cast<int>(blockIdx.x), thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = ptx::get_warp_idx(), lane_idx = ptx::get_lane_idx();

    // Workspaces
    const auto workspace_layout = layout::EPWorkspaceLayout(workspace, 1, kNumRanks, kNumExperts);
    const auto host_workspace_layout = layout::EPWorkspaceLayout(mapped_host_workspace, 1, kNumRanks, kNumExperts);

    // Only the notify warps use shared memory, and it is static: the kernel is launched without dynamic shared memory
    constexpr int kNumSmemBytesForNotify = kNumNotifyThreads > 0 ?
        math::constexpr_align(kNumRanks + kNumExperts, kNumNotifyThreads) * sizeof(int) : 0;
    EP_STATIC_ASSERT(kNumSmemBytesForNotify % kNumTMAAlignmentBytes == 0, "Invalid TMA alignment");
    __shared__ int8_t smem[kNumSmemBytesForNotify];

    // Named barrier indices
    constexpr int kNotifyBarrierIndex = 1;

    ptx::named_barrier_init<kNumNotifyThreads>(kNotifyBarrierIndex);

    // Gin handle
    // We treat each warp as a "channel"
    const auto [qp_idx, sharing_mode] = comm::get_qp_mode<kNumSMs, kNumQPs, kNumDispatchWarps, (kNumNotifyWarps > 0)>(
        sm_idx, warp_idx - kNumNotifyWarps, warp_idx < kNumNotifyWarps);
    const auto gin = comm::NCCLGin(nccl_dev_comm, nccl_window, qp_idx, sharing_mode);

    // Fast path for Full-GIN small-payload dispatch (T <= 512):
    // Overlaps prologue remote GIN barrier with ping-pong remote staging & local notify reduction,
    // runs data Fused PUT+Signal in parallel with notify RDMA, and uses one-way SM arrival.
    constexpr bool kFusedSmallPut = kBatchGIN and not kIsScaleupNVLink and kNumMaxTokensPerRank <= 512 and kNumDispatchWarps >= 4;
    if constexpr (kFusedSmallPut) {
        const auto token_layout = layout::TokenLayout(kNumHiddenBytes, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, true);
        const auto all_recv = layout::BufferLayout<false>(token_layout, kNumRanks, kNumMaxTokensPerRank, buffer);
        const auto recv_buffer = all_recv.get_rank_buffer(rank_idx);
        const auto send_buffer = layout::BufferLayout<false>(token_layout, kNumRanks, kNumMaxTokensPerRank, all_recv.get_buffer_end_ptr());
        auto* sender_counts = workspace_layout.get_scaleup_atomic_sender_counter();

        const int nvl_n = gin.team_lsa.nRanks;
        const int nvl_start = gin.team_rail.rank * nvl_n;
        const bool can_overlap = (nvl_n > 1 and nvl_n * 2 == kNumRanks and kNumSMs >= 2);
        EP_STATIC_ASSERT(kNumRanks + 3 <= kNumMaxRanks, "Insufficient sender_counts scratch slots");
        auto* pp_counter = sender_counts + kNumRanks;
        auto* stage_done_counter = sender_counts + kNumRanks + 1;
        auto* nvl_pro_phase_ptr = sender_counts + kNumRanks + 2;

        __shared__ int sm0_dispatch_cnt;
        __shared__ volatile int sm0_remote_pro_done;
        __shared__ volatile int sm0_nvl_pro_done;
        __shared__ volatile int sm0_all_staged;
        if (sm_idx == 0) {
            if (thread_idx == 0) {
                sm0_dispatch_cnt = 0;
                sm0_remote_pro_done = 0;
                sm0_nvl_pro_done = 0;
                sm0_all_staged = 0;
            }
            __syncthreads();
        }

        const int pp = can_overlap ? (ptx::ld_volatile<int>(pp_counter) & 1) : 0;
        // nvl_pro_phase_ptr is a clean 0/1 flag reset to 0 only after all SMs complete staging

        if (not can_overlap) {
            comm::gpu_barrier<kIsScaleupNVLink, 1, kNumRanks,
                              kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kDispatchTag0, false, false, true>(
                gin, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);
        }

        constexpr int kNumWarpsTotal = kNumThreads / 32;
        constexpr int kRemoteBarWarp = kNumWarpsTotal - 1;
        constexpr int kNvlBarWarp = kNumWarpsTotal - 2;

        if (can_overlap and sm_idx == 0 and warp_idx == kRemoteBarWarp) {
            const comm::NCCLGin barrier_gin(nccl_dev_comm, nccl_window, 0, NCCL_GIN_RESOURCE_SHARING_CTA);
            // Prologue remote GIN barrier in parallel with staging & local notify
            for (int i = lane_idx; i < kNumRanks; i += 32) {
                if (not barrier_gin.is_nvlink_accessible<team_t>(i))
                    barrier_gin.signal<team_t>(i, ncclGin_SignalInc{static_cast<ncclGinSignal_t>(rank_idx)});
            }
            for (int i = lane_idx; i < kNumRanks; i += 32) {
                if (not barrier_gin.is_nvlink_accessible<team_t>(i))
                    barrier_gin.wait_signal<team_t, kNumTimeoutCycles>(i, rank_idx);
            }
            __syncwarp();
            if (lane_idx == 0) {
                __threadfence_block();
                sm0_remote_pro_done = 1;
            }
            __syncwarp();

            // Wait for SM 0 dispatch warps and SM 1..kNumSMs-1 to finish staging
            if (lane_idx == 0) {
                comm::timeout_while<kNumTimeoutCycles>([&](const bool&) {
                    if (sm0_nvl_pro_done != 0 and
                        *const_cast<volatile int*>(&sm0_dispatch_cnt) == (kNumDispatchWarps - 2) and
                        ptx::ld_volatile<int>(stage_done_counter) == (kNumSMs - 1))
                        return true;
                    const auto wait_start = clock64();
                    while (clock64() - wait_start < 256) {}
                    return false;
                });
                atomicExch(stage_done_counter, 0);
                atomicExch(nvl_pro_phase_ptr, 0);
                __threadfence_system();
                __threadfence_block();
                sm0_all_staged = 1;
            }
            __syncwarp();

            // Issue Fused PUT+Signal for all remote peers on QP 0
            for (int i = lane_idx; i < kNumRanks; i += 32) {
                const int peer = (i + rank_idx) % kNumRanks;
                if (barrier_gin.is_nvlink_accessible<team_t>(peer))
                    continue;
                const int count = ptx::ld_acquire_sys<int>(sender_counts + peer);
                if (count > 0) {
                    const int remote_idx = peer < nvl_start ? peer : (peer - nvl_n);
                    const int buf_slot = pp * nvl_n + remote_idx;
                    barrier_gin.put<team_t>(
                        recv_buffer.get_token_buffer(0).get_base_ptr(),
                        send_buffer.get_rank_buffer(buf_slot).get_token_buffer(0).get_base_ptr(),
                        static_cast<int64_t>(count) * token_layout.get_num_bytes<false>(),
                        peer, 0,
                        ncclGin_SignalInc{static_cast<ncclGinSignal_t>(rank_idx)});
                } else {
                    barrier_gin.signal<team_t>(peer, ncclGin_SignalInc{static_cast<ncclGinSignal_t>(rank_idx)});
                }
            }
            __syncwarp();
            if (lane_idx == 0)
                barrier_gin.flush();
            for (int i = lane_idx; i < kNumRanks; i += 32) {
                const int peer = (i + rank_idx) % kNumRanks;
                if (barrier_gin.is_nvlink_accessible<team_t>(peer))
                    continue;
                barrier_gin.wait_signal<team_t, kNumTimeoutCycles>(peer, rank_idx);
            }
            __syncwarp();

        } else if (can_overlap and sm_idx == 0 and warp_idx == kNvlBarWarp) {
            const comm::NCCLGin barrier_gin(nccl_dev_comm, nccl_window, 0, NCCL_GIN_RESOURCE_SHARING_CTA);
            // Prologue NVLink barrier (~3 us) -> release local MTLink writes!
            comm::nvlink_barrier_warp<kNumTimeoutCycles>(
                barrier_gin, workspace_layout.get_barrier_signals(), nvl_n, lane_idx);
            if (lane_idx == 0) {
                ptx::st_release_sys(nvl_pro_phase_ptr, 1);
                __threadfence_block();
                sm0_nvl_pro_done = 1;
            }
            __syncwarp();

            // Wait for all SMs to finish local MTLink writes, then run Epilogue NVLink barrier!
            if (lane_idx == 0) {
                comm::timeout_while<kNumTimeoutCycles>([&](const bool&) {
                    return sm0_all_staged != 0;
                });
            }
            __syncwarp();
            comm::nvlink_barrier_warp<kNumTimeoutCycles>(
                barrier_gin, workspace_layout.get_barrier_signals(), nvl_n, lane_idx);
        } else if (warp_idx < kNumNotifyWarps) {
            constexpr int kNumAlignedElems = kNumSmemBytesForNotify / sizeof(int);
            const auto rank_expert_count = math::advance_ptr<int>(smem, 0);
            int *rank_count = rank_expert_count, *expert_count = rank_expert_count + kNumRanks;
            #pragma unroll
            for (int i = 0; i < kNumAlignedElems / kNumNotifyThreads; ++ i)
                rank_expert_count[i * kNumNotifyThreads + thread_idx] = 0;
            ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

            const auto global_warp_idx = warp_idx * kNumSMs + sm_idx;
            for (int i = global_warp_idx; i < num_tokens; i += kNumNotifyWarps * kNumSMs) {
                const auto dst_expert_idx = lane_idx < kNumTopk ?
                    static_cast<int>(__ldg(topk_idx + i * kNumTopk + lane_idx)) : -1;
                if (dst_expert_idx >= 0)
                    atomicAdd_block(expert_count + dst_expert_idx, 1);
                const auto dst_rank_idx = dst_expert_idx >= 0 ? dst_expert_idx / kNumExpertsPerRank : -1;
                if (ptx::deduplicate(dst_rank_idx, lane_idx) and dst_rank_idx >= 0)
                    atomicAdd_block(rank_count + dst_rank_idx, 1);
            }
            ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

            for (int i = thread_idx; i < kNumRanks + kNumExperts; i += kNumNotifyThreads) {
                const int64_t counter = (1ll << 32ll) | rank_expert_count[i];
                ptx::red_add(workspace_layout.get_notify_reduction_workspace_ptr() + i, counter);
            }

            if (sm_idx == 0) {
                for (int i = thread_idx; i < kNumRanks + kNumExperts; i += kNumNotifyThreads) {
                    comm::timeout_while<kNumTimeoutCycles>(true, [=](const bool&) {
                        const auto status = ptx::ld_volatile<int64_t>(workspace_layout.get_notify_reduction_workspace_ptr() + i);
                        if ((status >> 32) == kNumSMs) {
                            const auto encoded = math::encode_decode_positive(static_cast<int>(status & 0xffffffffll));
                            rank_expert_count[i] = encoded;
                            workspace_layout.get_scaleup_rank_expert_count_ptr<true>()[i] = encoded;
                            atomicExch(reinterpret_cast<unsigned long long*>(workspace_layout.get_notify_reduction_workspace_ptr() + i), 0ULL);
                            return true;
                        }
                        return false;
                    });
                }
                __threadfence_system();
                ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

                if (can_overlap) {
                    if (thread_idx == 0) {
                        comm::timeout_while<kNumTimeoutCycles>([&](const bool&) { return sm0_nvl_pro_done != 0; });
                    }
                    ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);
                }
                for (int i = thread_idx; i < kNumRanks; i += kNumNotifyThreads) {
                    const auto dst_rank_counter = workspace_layout.get_scaleup_rank_count_ptr<false>() + rank_idx;
                    const auto lsa_dst = gin.get_sym_ptr<team_t>(dst_rank_counter, i);
                    if (lsa_dst != nullptr)
                        ptx::st_relaxed_sys(lsa_dst, static_cast<int64_t>(rank_count[i]));
                }
                for (int i = thread_idx; i < kNumExperts; i += kNumNotifyThreads) {
                    const int peer = i / kNumExpertsPerRank;
                    const auto dst_base = workspace_layout.get_scaleup_expert_count_ptr<false>() +
                                          kNumExpertsPerRank * rank_idx + (i % kNumExpertsPerRank);
                    const auto lsa_dst = gin.get_sym_ptr<team_t>(dst_base, peer);
                    if (lsa_dst != nullptr)
                        ptx::st_relaxed_sys(lsa_dst, static_cast<int64_t>(expert_count[i]));
                }

                if (can_overlap) {
                    if (thread_idx == 0) {
                        comm::timeout_while<kNumTimeoutCycles>([&](const bool&) { return sm0_remote_pro_done != 0; });
                    }
                    ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);
                }
                const comm::NCCLGin notify_gin(nccl_dev_comm, nccl_window, kNumQPs >= 2 ? 1 : 0, NCCL_GIN_RESOURCE_SHARING_CTA);
                for (int i = thread_idx; i < kNumRanks; i += kNumNotifyThreads) {
                    const auto dst_rank_counter = workspace_layout.get_scaleup_rank_count_ptr<false>() + rank_idx;
                    if (notify_gin.get_sym_ptr<team_t>(dst_rank_counter, i) == nullptr) {
                        const auto src_rank_counter = workspace_layout.get_scaleup_rank_count_ptr<true>() + i;
                        notify_gin.put<team_t>(dst_rank_counter, src_rank_counter, sizeof(int64_t), i);
                    }
                }
                for (int i = thread_idx; i < kNumRanks; i += kNumNotifyThreads) {
                    const auto dst_ptr = workspace_layout.get_scaleup_expert_count_ptr<false>() + kNumExpertsPerRank * rank_idx;
                    if (notify_gin.get_sym_ptr<team_t>(dst_ptr, i) == nullptr) {
                        const auto src_ptr = workspace_layout.get_scaleup_expert_count_ptr<true>() + kNumExpertsPerRank * i;
                        notify_gin.put<team_t>(dst_ptr, src_ptr, kNumExpertsPerRank * sizeof(int64_t), i);
                    }
                }
                ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);
                if (thread_idx == 0)
                    notify_gin.flush();

                const auto start_clock = clock64();
                for (int i = thread_idx; i < kNumRanks + kNumExperts; i += kNumNotifyThreads) {
                    comm::timeout_while<kNumTimeoutCycles>([=](const bool&) {
                        const auto count = static_cast<int>(
                            ptx::ld_volatile<int64_t>(workspace_layout.get_scaleup_rank_expert_count_ptr<false>() + i));
                        const auto decoded = math::encode_decode_positive(count);
                        if (math::is_decoded_positive_ready(decoded)) {
                            atomicExch(reinterpret_cast<unsigned long long*>(workspace_layout.get_scaleup_rank_expert_count_ptr<false>() + i), 0ULL);
                            rank_expert_count[i] = decoded;
                            return true;
                        }
                        return false;
                    }, start_clock);
                }
                ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

                for (int i = thread_idx; i < kNumExpertsPerRank; i += kNumNotifyThreads) {
                    int sum = 0;
                    #pragma unroll
                    for (int j = 0; j < kNumRanks; ++ j)
                        sum += expert_count[j * kNumExpertsPerRank + i];
                    if (num_unaligned_recv_tokens_per_expert != nullptr)
                        num_unaligned_recv_tokens_per_expert[i] = sum;
                    expert_count[i] = math::align(sum, kExpertAlignment);
                    if (cumulative_local_expert_recv_stats != nullptr)
                        atomicAdd(cumulative_local_expert_recv_stats + i, sum);
                }
                ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

                if constexpr (kDoCPUSync) {
                    for (int i = thread_idx; i < kNumRanks + kNumExpertsPerRank; i += kNumNotifyThreads) {
                        host_workspace_layout.get_scaleup_rank_expert_count_ptr<false>()[i] =
                            math::encode_decode_positive(rank_expert_count[i]);
                    }
                    __syncwarp();
                }

                const auto do_psum = [=](const int* count, int* out, const int n, const int is_exclusive) {
                    int psum = 0;
                    for (int i = 0; i < math::ceil_div(n + is_exclusive, 32); ++ i) {
                        const auto idx = i * 32 + lane_idx;
                        const auto mem_idx = idx - is_exclusive;
                        const auto value = (0 <= mem_idx and mem_idx < n) ? count[mem_idx] : 0;
                        const auto sum = psum + ptx::warp_inclusive_sum(value, lane_idx);
                        if (idx < n + is_exclusive)
                            out[idx] = sum;
                        psum = ptx::exchange(sum, 31);
                    }
                };
                if (warp_idx == 0) {
                    do_psum(rank_count, psum_num_recv_tokens_per_scaleup_rank, kNumRanks, 0);
                } else if (warp_idx == 1) {
                    do_psum(expert_count, psum_num_recv_tokens_per_expert, kNumExpertsPerRank, 1);
                }
            }
        } else {
            // Dispatch warps
            const int dispatch_warp_idx = warp_idx - kNumNotifyWarps;
            const int active_warps_per_sm = can_overlap ? (kNumDispatchWarps - 2) : kNumDispatchWarps;
            if (dispatch_warp_idx < active_warps_per_sm) {
                const auto task_start = dispatch_warp_idx * kNumSMs + sm_idx;
                const auto task_stride = active_warps_per_sm * kNumSMs;
                bool nvl_ready_cached = not can_overlap;
                for (int token_idx = task_start; token_idx < num_tokens; token_idx += task_stride) {
                    const auto token_i64_idx = static_cast<int64_t>(token_idx);
                    const auto* src_hidden_ptr = reinterpret_cast<const uint8_t*>(math::advance_ptr(x, token_i64_idx * kNumHiddenBytes));
                    const auto write_token = [&](auto&& token_buffer) {
                        auto* dst_hidden = reinterpret_cast<uint8_t*>(token_buffer.get_hidden_ptr());
                        musa_dispatch_detail::copy_bytes_warp(dst_hidden, src_hidden_ptr, kNumHiddenBytes, lane_idx);
                        if constexpr (kNumSFPacks > 0) {
                            const auto src_sf_ptr = math::advance_ptr<sf_pack_t>(sf, token_i64_idx * sf_token_stride * sizeof(sf_pack_t));
                            auto dst_sf_ptr = token_buffer.get_sf_ptr();
                            for (int i = lane_idx; i < kNumSFPacks; i += 32)
                                dst_sf_ptr[i] = src_sf_ptr[i * sf_hidden_stride];
                        }
                        if (lane_idx < kNumTopk) {
                            const auto dst_expert_idx = static_cast<int>(__ldg(topk_idx + token_idx * kNumTopk + lane_idx));
                            token_buffer.get_topk_idx_ptr()[lane_idx] = dst_expert_idx;
                            if (topk_weights != nullptr)
                                token_buffer.get_topk_weights_ptr()[lane_idx] = __ldg(topk_weights + token_idx * kNumTopk + lane_idx);
                        }
                        if (ptx::elect_one_sync())
                            *token_buffer.get_src_token_global_idx_ptr() = rank_idx * kNumMaxTokensPerRank + token_idx;
                    };

                    int stored_dst_rank_idx = -1;
                    if (lane_idx < kNumTopk) {
                        const auto dst_expert_idx = static_cast<int>(__ldg(topk_idx + token_idx * kNumTopk + lane_idx));
                        stored_dst_rank_idx = dst_expert_idx >= 0 ? dst_expert_idx / kNumExpertsPerRank : -1;
                    }
                    __syncwarp();

                    int stored_dst_slot_idx = -1;
                    if constexpr (kReuseSlotIndices) {
                        if (lane_idx < kNumTopk)
                            stored_dst_slot_idx = __ldg(dst_buffer_slot_idx + token_idx * kNumTopk + lane_idx);
                        stored_dst_slot_idx = stored_dst_slot_idx >= 0 ?
                            (stored_dst_slot_idx - rank_idx * kNumMaxTokensPerRank) : -1;
                    } else {
                        if (ptx::deduplicate(stored_dst_rank_idx, lane_idx) and stored_dst_rank_idx >= 0)
                            stored_dst_slot_idx = atomicAdd(sender_counts + stored_dst_rank_idx, 1);
                        if (lane_idx < kNumTopk) {
                            const auto value = stored_dst_slot_idx >= 0 ?
                                rank_idx * kNumMaxTokensPerRank + stored_dst_slot_idx : -1;
                            dst_buffer_slot_idx[token_idx * kNumTopk + lane_idx] = value;
                        }
                    }
                    __syncwarp();

                    const auto send_dst_mask = ptx::gather(stored_dst_slot_idx >= 0);
                    // Pass 1: Stage REMOTE peers FIRST into ping-pong send_buffer (zero barrier wait!)
                    int rem = send_dst_mask;
                    while (rem != 0) {
                        const auto sl = ptx::ffs(rem);
                        const auto dst_slot_idx = ptx::exchange(stored_dst_slot_idx, sl);
                        const auto dst_rank_idx = ptx::exchange(stored_dst_rank_idx, sl);
                        if (not gin.is_nvlink_accessible<team_t>(dst_rank_idx)) {
                            const int buf_slot = can_overlap
                                ? (pp * nvl_n + (dst_rank_idx < nvl_start ? dst_rank_idx : (dst_rank_idx - nvl_n)))
                                : dst_rank_idx;
                            write_token(send_buffer.get_rank_buffer(buf_slot).get_token_buffer(dst_slot_idx));
                            __syncwarp();
                            if constexpr (kReuseSlotIndices) {
                                if (ptx::elect_one_sync())
                                    atomicMax(sender_counts + dst_rank_idx, dst_slot_idx + 1);
                                __syncwarp();
                            }
                        }
                        rem ^= 1u << sl;
                    }

                    // Pass 2: Write LOCAL NVLink peers after ~3 us NVLink prologue barrier!
                    rem = send_dst_mask;
                    while (rem != 0) {
                        const auto sl = ptx::ffs(rem);
                        const auto dst_slot_idx = ptx::exchange(stored_dst_slot_idx, sl);
                        const auto dst_rank_idx = ptx::exchange(stored_dst_rank_idx, sl);
                        if (gin.is_nvlink_accessible<team_t>(dst_rank_idx)) {
                            if (not nvl_ready_cached) {
                                if (lane_idx == 0) {
                                    comm::timeout_while<kNumTimeoutCycles>([&](const bool&) {
                                        if (ptx::ld_acquire_sys<int>(nvl_pro_phase_ptr) != 0) return true; const auto _t = clock64(); while (clock64() - _t < 256) {} return false;
                                    });
                                }
                                __syncwarp();
                                nvl_ready_cached = true;
                            }
                            auto recv_token_buffer = recv_buffer.get_token_buffer(dst_slot_idx);
                            recv_token_buffer.set_base_ptr(
                                gin.get_sym_ptr<team_t>(recv_token_buffer.get_base_ptr(), dst_rank_idx));
                            write_token(recv_token_buffer);
                            __syncwarp();
                        }
                        rem ^= 1u << sl;
                    }
                }
                if (can_overlap and sm_idx == 0) {
                    __threadfence_block();
                    __syncwarp();
                    if (lane_idx == 0) {
                        __threadfence_system();
                        atomicAdd_block(&sm0_dispatch_cnt, 1);
                    }
                }
            }
        }

        if (can_overlap) {
            if (sm_idx > 0) {
                // SM 1..kNumSMs-1: one-way arrival and IMMEDIATE EXIT!
                __syncthreads();
                if (thread_idx == 0) {
                    __threadfence_system();
                    atomicAdd(stage_done_counter, 1);
                }
                cudaTriggerProgrammaticLaunchCompletion();
                return;
            }
            // SM 0: wait for all warps (remote data PUT+Signal wait, epilogue NVLink barrier, AND notify psum)
            __syncthreads();
            if (thread_idx < kNumRanks)
                atomicExch(sender_counts + thread_idx, 0);
            if (thread_idx == 0)
                ptx::st_release_sys(pp_counter, pp ^ 1);
            __threadfence_system();
            cudaTriggerProgrammaticLaunchCompletion();
            return;
        }

        // Fallback when not 2xN overlap topology: standard grid sync + fused PUT+Signal
        comm::local_grid_barrier<kNumTimeoutCycles>(workspace_layout.get_barrier_signals());
        if (sm_idx == 0) {
            const comm::NCCLGin barrier_gin(nccl_dev_comm, nccl_window, 0, NCCL_GIN_RESOURCE_SHARING_CTA);
            const bool split_nvl = (nvl_n > 1 and nvl_n < kNumRanks);
            if (warp_idx == 0) {
                for (int i = lane_idx; i < kNumRanks; i += 32) {
                    const int peer = (i + rank_idx) % kNumRanks;
                    if (split_nvl and barrier_gin.is_nvlink_accessible<team_t>(peer))
                        continue;
                    const int count = ptx::ld_acquire_sys<int>(sender_counts + peer);
                    if (count > 0 and not barrier_gin.is_nvlink_accessible<team_t>(peer)) {
                        barrier_gin.put<team_t>(
                            recv_buffer.get_token_buffer(0).get_base_ptr(),
                            send_buffer.get_rank_buffer(peer).get_token_buffer(0).get_base_ptr(),
                            static_cast<int64_t>(count) * token_layout.get_num_bytes<false>(),
                            peer, 0,
                            ncclGin_SignalInc{static_cast<ncclGinSignal_t>(rank_idx)});
                    } else {
                        barrier_gin.signal<team_t>(peer, ncclGin_SignalInc{static_cast<ncclGinSignal_t>(rank_idx)});
                    }
                }
                __syncwarp();
                if (lane_idx == 0)
                    barrier_gin.flush();
                for (int i = lane_idx; i < kNumRanks; i += 32) {
                    const int peer = (i + rank_idx) % kNumRanks;
                    if (split_nvl and barrier_gin.is_nvlink_accessible<team_t>(peer))
                        continue;
                    barrier_gin.wait_signal<team_t, kNumTimeoutCycles>(peer, rank_idx);
                }
            } else if (split_nvl and warp_idx == 1) {
                comm::nvlink_barrier_warp<kNumTimeoutCycles>(
                    barrier_gin, workspace_layout.get_barrier_signals(), nvl_n, lane_idx);
            }
            __syncthreads();
        }
        cudaTriggerProgrammaticLaunchCompletion();
        if (sm_idx == 0 and thread_idx < kNumRanks)
            atomicExch(sender_counts + thread_idx, 0);
        return;
    }

    // Barrier without TMA store flush, without prologue grid sync
    comm::gpu_barrier<kIsScaleupNVLink, 1, kNumRanks,
                      kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kDispatchTag0, false, false, true>(
        gin, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);

    const auto token_layout = layout::TokenLayout(kNumHiddenBytes, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, true);
    const auto all_recv = layout::BufferLayout<false>(token_layout, kNumRanks, kNumMaxTokensPerRank, buffer);
    const auto recv_buffer = all_recv.get_rank_buffer(rank_idx);
    const auto send_buffer = layout::BufferLayout<false>(token_layout, kBatchGIN ? kNumRanks : 1,
                                                        kNumMaxTokensPerRank, all_recv.get_buffer_end_ptr());
    auto* sender_counts = workspace_layout.get_scaleup_atomic_sender_counter();
    // Adaptive RDMA chunk size for Full-GIN batched PUTs: 32 tokens for small T (<=1536),
    // 128 tokens (~480 KiB) for narrow payloads (<6 KiB, e.g. Kimi FP8), else 64 tokens.
    constexpr int kPipeTokensPerPut =
        (kNumMaxTokensPerRank <= 1536) ? 32 :
        (kNumHiddenBytes < 6144) ? 128 : 64;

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
        const auto global_warp_idx = warp_idx * kNumSMs + sm_idx;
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

        for (int i = thread_idx; i < kNumRanks + kNumExperts; i += kNumNotifyThreads) {
            const int64_t counter = (1ll << 32ll) | rank_expert_count[i];
            ptx::red_add(workspace_layout.get_notify_reduction_workspace_ptr() + i, counter);
        }

        // Do the remaining work by SM 0
        if (sm_idx == 0) {
            // Reduce all SM's count
            // Wait all SMs' arrival

            for (int i = thread_idx; i < kNumRanks + kNumExperts; i += kNumNotifyThreads) {
                comm::timeout_while<kNumTimeoutCycles>(true, [=](const bool& is_last_check) {
                    const auto status = ptx::ld_volatile<int64_t>(workspace_layout.get_notify_reduction_workspace_ptr() + i);
                    if ((status >> 32) == kNumSMs) {
                        // Write into shared memory
                        // Write into send buffer if with RDMA
                        const auto encoded =
                            math::encode_decode_positive(static_cast<int>(status & 0xffffffffll));
                        rank_expert_count[i] = encoded;
                        if constexpr (not kIsScaleupNVLink)
                            workspace_layout.get_scaleup_rank_expert_count_ptr<true>()[i] = encoded;

                        // Clean for the next usage
                        atomicExch(reinterpret_cast<unsigned long long*>(workspace_layout.get_notify_reduction_workspace_ptr() + i), 0ULL);
                        return true;
                    }
                    return false;
                });
            }
            if constexpr (not kIsScaleupNVLink)
                __threadfence_system();
            ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

            for (int i = thread_idx; i < kNumRanks; i += kNumNotifyThreads) {
                const auto dst_rank_counter = workspace_layout.get_scaleup_rank_count_ptr<false>() + rank_idx;
                if constexpr (kIsScaleupNVLink) {
                    gin.put_value<team_t>(dst_rank_counter, static_cast<int64_t>(rank_count[i]), i,
                                          ncclGinOptFlagsAggregateRequests);
                } else {
                    const auto lsa_dst = gin.get_sym_ptr<team_t>(dst_rank_counter, i);
                    if (lsa_dst != nullptr) {
                        ptx::st_relaxed_sys(lsa_dst, static_cast<int64_t>(rank_count[i]));
                    } else {
                        const auto src_rank_counter = workspace_layout.get_scaleup_rank_count_ptr<true>() + i;
                        gin.put<team_t>(dst_rank_counter, src_rank_counter, sizeof(int64_t), i);
                    }
                }
            }
            __syncwarp();

            if constexpr (kIsScaleupNVLink) {
                for (int i = thread_idx; i < kNumExperts; i += kNumNotifyThreads) {
                    const auto idx = kNumExpertsPerRank * rank_idx + (i % kNumExpertsPerRank);
                    gin.put_value<team_t>(
                        workspace_layout.get_scaleup_expert_count_ptr<false>() + idx,
                        static_cast<int64_t>(expert_count[i]), i / kNumExpertsPerRank);
                }
            } else {
                for (int i = thread_idx; i < kNumExperts; i += kNumNotifyThreads) {
                    const int peer = i / kNumExpertsPerRank;
                    const auto dst_base = workspace_layout.get_scaleup_expert_count_ptr<false>() +
                                          kNumExpertsPerRank * rank_idx + (i % kNumExpertsPerRank);
                    const auto lsa_dst = gin.get_sym_ptr<team_t>(dst_base, peer);
                    if (lsa_dst != nullptr)
                        ptx::st_relaxed_sys(lsa_dst, static_cast<int64_t>(expert_count[i]));
                }
                for (int i = thread_idx; i < kNumRanks; i += kNumNotifyThreads) {
                    const auto dst_ptr = workspace_layout.get_scaleup_expert_count_ptr<false>() + kNumExpertsPerRank * rank_idx;
                    if (gin.get_sym_ptr<team_t>(dst_ptr, i) == nullptr) {
                        const auto src_ptr = workspace_layout.get_scaleup_expert_count_ptr<true>() + kNumExpertsPerRank * i;
                        gin.put<team_t>(dst_ptr, src_ptr, kNumExpertsPerRank * sizeof(int64_t), i);
                    }
                }
            }

            // This is necessary, as the waited results will rewrite the shared memory
            ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

            // Wait for rank and expert count
            const auto start_clock = clock64();
            for (int i = thread_idx; i < kNumRanks + kNumExperts; i += kNumNotifyThreads) {
                comm::timeout_while<kNumTimeoutCycles>([=](const bool& is_last_check) {
                    // NOTES: the global memory type has 64 bits
                    const auto count = static_cast<int>(
                        ptx::ld_volatile<int64_t>(workspace_layout.get_scaleup_rank_expert_count_ptr<false>() + i));
                    const auto decoded = math::encode_decode_positive(count);
                    if (math::is_decoded_positive_ready(decoded)) {
                        atomicExch(reinterpret_cast<unsigned long long*>(workspace_layout.get_scaleup_rank_expert_count_ptr<false>() + i), 0ULL);
                        rank_expert_count[i] = decoded;
                        return true;
                    }
                    return false;
                }, start_clock);
            }
            ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

            // Reduce expert count and add stats
            for (int i = thread_idx; i < kNumExpertsPerRank; i += kNumNotifyThreads) {
                int sum = 0;
                #pragma unroll
                for (int j = 0; j < kNumRanks; ++ j)
                    sum += expert_count[j * kNumExpertsPerRank + i];

                // Write unaligned count before aligning
                if (num_unaligned_recv_tokens_per_expert != nullptr)
                    num_unaligned_recv_tokens_per_expert[i] = sum;

                expert_count[i] = math::align(sum, kExpertAlignment);

                // Update statistics counters
                if (cumulative_local_expert_recv_stats != nullptr)
                    atomicAdd(cumulative_local_expert_recv_stats + i, sum);
            }
            ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

            // Write host workspace
            if constexpr (kDoCPUSync) {
                for (int i = thread_idx; i < kNumRanks + kNumExpertsPerRank; i += kNumNotifyThreads) {
                    host_workspace_layout.get_scaleup_rank_expert_count_ptr<false>()[i] =
                        math::encode_decode_positive(rank_expert_count[i]);
                }
                __syncwarp();
            }

            // Do prefix sum by the warps
            // NOTES: we may have fast implementation with `cub::BlockScan`, but it is too heavy to use
            const auto do_psum = [=](const int* count, int* out, const int n, const int is_exclusive) {
                int psum = 0;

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
                do_psum(rank_count, psum_num_recv_tokens_per_scaleup_rank, kNumRanks, 0);
            } else if (warp_idx == 1) {
                // Exclusive prefix sum for later expanding
                do_psum(expert_count, psum_num_recv_tokens_per_expert, kNumExpertsPerRank, 1);
            }
        }
    } else {
        const int dispatch_warp_idx = warp_idx - kNumNotifyWarps;

        // Iterate all tokens
        constexpr bool kStreamSmallCached = kIsScaleupNVLink && kNumRanks == 8 && kReuseSlotIndices &&
            kNumSFPacks == 0 && kNumHiddenBytes >= 8192 && kNumHiddenBytes % 512 == 0 &&
            kNumMaxTokensPerRank >= 64 && kNumMaxTokensPerRank <= 256;
        constexpr bool kParallelSmallCached =
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ == 310)
            kStreamSmallCached ||
            (kIsScaleupNVLink && kNumRanks == 8 && kReuseSlotIndices && kNumSFPacks > 0 &&
             kNumHiddenBytes >= 4096 && kNumMaxTokensPerRank == 64);
#else
            false;
#endif
        const auto task_start = dispatch_warp_idx * kNumSMs + sm_idx;
        const auto task_stride = kNumDispatchWarps * kNumSMs;
        const auto num_tasks = kParallelSmallCached ? num_tokens * kNumTopk : num_tokens;
        for (int task_idx = task_start; task_idx < num_tasks; task_idx += task_stride) {
            const auto token_idx = kParallelSmallCached ? task_idx / kNumTopk : task_idx;
            const auto token_i64_idx = static_cast<int64_t>(token_idx);
            EP_STATIC_ASSERT(kNumHiddenBytes % sizeof(int4) == 0, "Unaligned hidden bytes");
            const auto* src_hidden_ptr = reinterpret_cast<const uint8_t*>(math::advance_ptr(x, token_i64_idx * kNumHiddenBytes));
            constexpr bool kCachePayload = not kParallelSmallCached and kIsScaleupNVLink and kNumHiddenBytes >= 4096 and
                kNumMaxTokensPerRank >= 512;
            const bool cache_payload = kCachePayload and num_tokens >= 512 and
                (reinterpret_cast<uintptr_t>(x) & 15) == 0;
            uint4* remote_payload_dsts[kNumTopk];
            uint4* local_payload_dst = nullptr;
            int num_remote_payload_dsts = 0;
            const auto write_token = [&](auto&& token_buffer, bool is_remote = false) {
                auto* dst_hidden = reinterpret_cast<uint8_t*>(token_buffer.get_hidden_ptr());
                constexpr bool kSkipStreamSmallFP8Cached = kParallelSmallCached and kNumSFPacks > 0;
                if (cache_payload) {
                    auto* dst_vec = static_cast<uint4*>(token_buffer.get_hidden_ptr());
                    if (not is_remote and local_payload_dst == nullptr)
                        local_payload_dst = dst_vec;
                    else
                        remote_payload_dsts[num_remote_payload_dsts++] = dst_vec;
                } else if (is_remote and not kSkipStreamSmallFP8Cached) {
                    musa_dispatch_detail::copy_bytes_warp<true, true>(
                        dst_hidden, src_hidden_ptr, kNumHiddenBytes, lane_idx);
                } else {
                    musa_dispatch_detail::copy_bytes_warp<false, not kSkipStreamSmallFP8Cached>(
                        dst_hidden, src_hidden_ptr, kNumHiddenBytes, lane_idx);
                }

                if constexpr (kNumSFPacks > 0) {
                    if (not cache_payload) {
                        const auto src_sf_ptr = math::advance_ptr<sf_pack_t>(sf, token_i64_idx * sf_token_stride * sizeof(sf_pack_t));
                        auto dst_sf_ptr = token_buffer.get_sf_ptr();
                        for (int i = lane_idx; i < kNumSFPacks; i += 32)
                            dst_sf_ptr[i] = src_sf_ptr[i * sf_hidden_stride];
                    }
                }

                if (lane_idx < kNumTopk) {
                    const auto uncasted_dst_expert_idx = __ldg(topk_idx + token_idx * kNumTopk + lane_idx);
                    const auto dst_expert_idx = static_cast<int>(uncasted_dst_expert_idx);
                    token_buffer.get_topk_idx_ptr()[lane_idx] = dst_expert_idx;
                    if (topk_weights != nullptr)
                        token_buffer.get_topk_weights_ptr()[lane_idx] = __ldg(topk_weights + token_idx * kNumTopk + lane_idx);
                }

                if (ptx::elect_one_sync())
                    *token_buffer.get_src_token_global_idx_ptr() = rank_idx * kNumMaxTokensPerRank + token_idx;
            };

            if constexpr (kParallelSmallCached && kNumMaxTokensPerRank > 64) {
                const auto topk_offset = token_idx * kNumTopk + task_idx % kNumTopk;
                const auto dst_slot = __ldg(dst_buffer_slot_idx + topk_offset) - rank_idx * kNumMaxTokensPerRank;
                if (dst_slot >= 0) {
                    const auto dst_rank = static_cast<int>(__ldg(topk_idx + topk_offset)) / kNumExpertsPerRank;
                    auto dst_token = recv_buffer.get_token_buffer(dst_slot);
                    const auto dst_ptr = gin.get_sym_ptr<team_t>(dst_token.get_base_ptr(), dst_rank);
                    if (dst_ptr != nullptr) {
                        dst_token.set_base_ptr(dst_ptr);
                        write_token(dst_token, dst_rank != rank_idx);
                    }
                }
                continue;
            }

            EP_STATIC_ASSERT(kNumTopk <= 32, "Insufficient lanes for loading top-k indices");
            int stored_dst_rank_idx = -1;
            if (lane_idx < kNumTopk) {
                const auto dst_expert_idx = static_cast<int>(__ldg(topk_idx + token_idx * kNumTopk + lane_idx));
                stored_dst_rank_idx = dst_expert_idx >= 0 ? dst_expert_idx / kNumExpertsPerRank : -1;
            }
            __syncwarp();

            int stored_dst_slot_idx = -1;
            if constexpr (kReuseSlotIndices) {
                if (lane_idx < kNumTopk)
                    stored_dst_slot_idx = __ldg(dst_buffer_slot_idx + token_idx * kNumTopk + lane_idx);
                stored_dst_slot_idx = stored_dst_slot_idx >= 0 ?
                    (stored_dst_slot_idx - rank_idx * kNumMaxTokensPerRank) : -1;
            } else {
                if (ptx::deduplicate(stored_dst_rank_idx, lane_idx) and stored_dst_rank_idx >= 0)
                    stored_dst_slot_idx = atomicAdd(sender_counts + stored_dst_rank_idx, 1);
                if (lane_idx < kNumTopk) {
                    const auto value = stored_dst_slot_idx >= 0 ?
                        rank_idx * kNumMaxTokensPerRank + stored_dst_slot_idx : -1;
                    dst_buffer_slot_idx[token_idx * kNumTopk + lane_idx] = value;
                }
            }
            __syncwarp();

            const auto send_token_buffer = send_buffer.get_rank_buffer(0).get_token_buffer(token_idx);
            if constexpr (not kIsScaleupNVLink and not kBatchGIN)
                write_token(send_token_buffer);

            const auto send_dst_mask = ptx::gather(stored_dst_slot_idx >= 0 &&
                (!kParallelSmallCached || lane_idx == task_idx % kNumTopk));
            int remaining_send_dst_mask = send_dst_mask;
            while (remaining_send_dst_mask != 0) {
                const auto sender_lane_idx = ptx::ffs(remaining_send_dst_mask);
                const auto dst_slot_idx = ptx::exchange(stored_dst_slot_idx, sender_lane_idx);
                const auto dst_rank_idx = ptx::exchange(stored_dst_rank_idx, sender_lane_idx);
                if constexpr (kBatchGIN) {
                    EP_DEVICE_ASSERT(dst_slot_idx < kNumMaxTokensPerRank);
                    EP_DEVICE_ASSERT(0 <= dst_rank_idx and dst_rank_idx < kNumRanks);
                }
                const auto dst_ptr = gin.get_sym_ptr<team_t>(
                    recv_buffer.get_token_buffer(dst_slot_idx).get_base_ptr(), dst_rank_idx);

                if (dst_ptr != nullptr) {
                    auto recv_token_buffer = recv_buffer.get_token_buffer(dst_slot_idx);
                    recv_token_buffer.set_base_ptr(dst_ptr);
                    write_token(recv_token_buffer, dst_rank_idx != rank_idx);
                } else if constexpr (kBatchGIN) {
                    write_token(send_buffer.get_rank_buffer(dst_rank_idx).get_token_buffer(dst_slot_idx));
                    __syncwarp();
                    if (ptx::elect_one_sync()) {
                        if constexpr (kReuseSlotIndices)
                            atomicMax(sender_counts + dst_rank_idx, dst_slot_idx + 1);
                        const int chunk_idx = dst_slot_idx / kPipeTokensPerPut;
                        if (chunk_idx < layout::EPSignals::kNumMaxChannels) {
                            __threadfence_system();
                            auto* cnt_ptr = workspace_layout.get_channel_scaleup_tail_ptr(chunk_idx, dst_rank_idx);
                            if (atomicAdd(cnt_ptr, 1) == kPipeTokensPerPut - 1) {
                                atomicExch(cnt_ptr, 0);
                                const int first_slot = chunk_idx * kPipeTokensPerPut;
                                gin.put<team_t>(
                                    recv_buffer.get_token_buffer(first_slot).get_base_ptr(),
                                    send_buffer.get_rank_buffer(dst_rank_idx).get_token_buffer(first_slot).get_base_ptr(),
                                    static_cast<int64_t>(kPipeTokensPerPut) * token_layout.get_num_bytes<false>(),
                                    dst_rank_idx);
                            }
                        }
                    }
                }
                __syncwarp();

                if constexpr (not kIsScaleupNVLink and not kBatchGIN) {
                    if (dst_ptr == nullptr and ptx::elect_one_sync()) {
                        gin.put<team_t>(recv_buffer.get_token_buffer(dst_slot_idx).get_base_ptr(),
                                        send_token_buffer.get_base_ptr(), send_token_buffer.get_num_bytes<false>(), dst_rank_idx);
                    }
                    __syncwarp();
                }

                remaining_send_dst_mask ^= 1u << sender_lane_idx;
            }
            if (cache_payload and (num_remote_payload_dsts > 0 or local_payload_dst != nullptr)) {
                // Reuse each loaded warp tile across peers; stream remote MTLink writes via __stcs.
                const auto* __restrict__ source = reinterpret_cast<const uint4*>(src_hidden_ptr);
                constexpr int kNumVec = kNumHiddenBytes / sizeof(uint4);
                int i = lane_idx;
                for (; i + 32 < kNumVec; i += 64) {
                    const auto v0 = source[i];
                    const auto v1 = source[i + 32];
                    if (local_payload_dst != nullptr) {
                        local_payload_dst[i] = v0;
                        local_payload_dst[i + 32] = v1;
                    }
                    for (int peer = 0; peer < num_remote_payload_dsts; ++ peer) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ == 310)
                        __stcs(remote_payload_dsts[peer] + i, v0);
                        __stcs(remote_payload_dsts[peer] + i + 32, v1);
#else
                        remote_payload_dsts[peer][i] = v0;
                        remote_payload_dsts[peer][i + 32] = v1;
#endif
                    }
                }
                for (; i < kNumVec; i += 32) {
                    const auto value = source[i];
                    if (local_payload_dst != nullptr)
                        local_payload_dst[i] = value;
                    for (int peer = 0; peer < num_remote_payload_dsts; ++ peer) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ == 310)
                        __stcs(remote_payload_dsts[peer] + i, value);
#else
                        remote_payload_dsts[peer][i] = value;
#endif
                    }
                }
                if constexpr (kNumSFPacks > 0) {
                    const auto src_sf_ptr = math::advance_ptr<sf_pack_t>(sf, token_i64_idx * sf_token_stride * sizeof(sf_pack_t));
                    for (int j = lane_idx; j < kNumSFPacks; j += 32) {
                        const auto value = src_sf_ptr[j * sf_hidden_stride];
                        if (local_payload_dst != nullptr) {
                            auto dst_token = token_layout;
                            dst_token.set_base_ptr(local_payload_dst);
                            dst_token.get_sf_ptr()[j] = value;
                        }
                        for (int peer = 0; peer < num_remote_payload_dsts; ++ peer) {
                            auto dst_token = token_layout;
                            dst_token.set_base_ptr(remote_payload_dsts[peer]);
                            dst_token.get_sf_ptr()[j] = value;
                        }
                    }
                }
                __syncwarp();
            }
        }
    }

    if constexpr (kBatchGIN) {
        EP_STATIC_ASSERT(not kIsScaleupNVLink, "Batched PUT requires Full-GIN");
        comm::local_grid_barrier<kNumTimeoutCycles>(workspace_layout.get_barrier_signals());
        if (warp_idx >= kNumNotifyWarps and ptx::elect_one_sync()) {
            const auto dispatch_warp = (warp_idx - kNumNotifyWarps) * kNumSMs + sm_idx;
            // Issue ONLY the partial tail chunk per remote peer (full chunks were already pipelined during staging!)
            for (int i = dispatch_warp; i < kNumRanks; i += kNumDispatchWarps * kNumSMs) {
                const int peer = (i + rank_idx) % kNumRanks;
                const int count = ptx::ld_acquire_sys<int>(sender_counts + peer);
                if (count <= 0 or gin.is_nvlink_accessible<team_t>(peer))
                    continue;
                const int full_chunks = count / kPipeTokensPerPut;
                const int tail_start = full_chunks * kPipeTokensPerPut;
                if (tail_start < count) {
                    if (full_chunks < layout::EPSignals::kNumMaxChannels)
                        atomicExch(workspace_layout.get_channel_scaleup_tail_ptr(full_chunks, peer), 0);
                    const int tail_tokens = count - tail_start;
                    gin.put<team_t>(
                        recv_buffer.get_token_buffer(tail_start).get_base_ptr(),
                        send_buffer.get_rank_buffer(peer).get_token_buffer(tail_start).get_base_ptr(),
                        static_cast<int64_t>(tail_tokens) * token_layout.get_num_bytes<false>(),
                        peer);
                }
                // Handle any overflow chunks beyond kNumMaxChannels (never hit for T <= 81920)
                for (int c = layout::EPSignals::kNumMaxChannels; c < full_chunks; ++c) {
                    const int fs = c * kPipeTokensPerPut;
                    gin.put<team_t>(
                        recv_buffer.get_token_buffer(fs).get_base_ptr(),
                        send_buffer.get_rank_buffer(peer).get_token_buffer(fs).get_base_ptr(),
                        static_cast<int64_t>(kPipeTokensPerPut) * token_layout.get_num_bytes<false>(),
                        peer);
                }
            }
        }
    }

    // Barrier to ensure data arrival
    comm::gpu_barrier<kIsScaleupNVLink, 1, kNumRanks,
                      kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kDispatchTag1, true, true, false>(
        gin, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);

    // Trigger the copy epilogue kernel
    cudaTriggerProgrammaticLaunchCompletion();

    // Clean atomic counters
    EP_STATIC_ASSERT(kNumRanks <= kNumThreads, "Insufficient threads");
    if ((not kReuseSlotIndices or kBatchGIN) and sm_idx == 0 and thread_idx < kNumRanks)
        atomicExch(sender_counts + thread_idx, 0);
#else

    constexpr int kNumExpertsPerRank = kNumExperts / kNumRanks;
    EP_STATIC_ASSERT(kNumExperts % kNumRanks == 0, "Invalid number of experts or ranks");
    EP_STATIC_ASSERT(kNumNotifyWarps % 4 == 0, "Invalid warpgroup size");

    // Utils
    const auto sm_idx = static_cast<int>(blockIdx.x), thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = ptx::get_warp_idx(), lane_idx = ptx::get_lane_idx();

    // Workspaces
    const auto workspace_layout = layout::EPWorkspaceLayout(workspace, 1, kNumRanks, kNumExperts);
    const auto host_workspace_layout = layout::EPWorkspaceLayout(mapped_host_workspace, 1, kNumRanks, kNumExperts);

    // The kernel uses a fixed space of dynamic shared memory (no static shared memory)
    extern __shared__ __align__(kNumTMAAlignmentBytes) int8_t smem[];
    constexpr int kNumSmemBytesForNotify = kNumNotifyThreads > 0 ?
        math::constexpr_align(kNumRanks + kNumExperts, kNumNotifyThreads) * sizeof(int) : 0;
    EP_STATIC_ASSERT(kNumSmemBytesForNotify % kNumTMAAlignmentBytes == 0, "Invalid TMA alignment");

    // Named barrier indices
    constexpr int kNotifyBarrierIndex = 1;

    // Gin handle
    // We treat each warp as a "channel"
    const auto [qp_idx, sharing_mode] = comm::get_qp_mode<kNumSMs, kNumQPs, kNumDispatchWarps, (kNumNotifyWarps > 0)>(
        sm_idx, warp_idx - kNumNotifyWarps, warp_idx < kNumNotifyWarps);
    const auto gin = comm::NCCLGin(nccl_dev_comm, nccl_window, qp_idx, sharing_mode);

    // Barrier without TMA store flush, without prologue grid sync
    comm::gpu_barrier<kIsScaleupNVLink, 1, kNumRanks,
                      kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kDispatchTag0, false, false, true>(
        gin, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);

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
        const auto global_warp_idx = warp_idx * kNumSMs + sm_idx;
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
                comm::timeout_while<kNumTimeoutCycles>(true, [=](const bool& is_last_check) {
                    const auto status = ptx::ld_volatile<int64_t>(workspace_layout.get_notify_reduction_workspace_ptr() + i);
                    if ((status >> 32) == kNumSMs) {
                        // Write into shared memory
                        // Write into send buffer if with RDMA
                        const auto encoded =
                            math::encode_decode_positive(static_cast<int>(status & 0xffffffffll));
                        rank_expert_count[i] = encoded;
                        if constexpr (not kIsScaleupNVLink)
                            workspace_layout.get_scaleup_rank_expert_count_ptr<true>()[i] = encoded;

                        // Clean for the next usage
                        workspace_layout.get_notify_reduction_workspace_ptr()[i] = 0;
                        return true;
                    }

                    if (is_last_check) {
                        printf("DeepEP notify (GPU reduction) timeout, rank: %d/%d, "
                               "thread: %d, status: %d | %d, expected: %d\n",
                               rank_idx, kNumRanks, thread_idx,
                               static_cast<int>(status >> 32), static_cast<int>(status & 0xffffffff), kNumSMs);
                    }
                    return false;
                });
            }
            ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

            // TODO: for further optimization, we can fuse rank and expert counters
            // Issue scaleup rank count writes to peers
            for (int i = thread_idx; i < kNumRanks; i += kNumNotifyThreads) {
                // Rank counters
                const auto dst_rank_counter =
                    workspace_layout.get_scaleup_rank_count_ptr<false>() + rank_idx;
                gin.put_value<team_t>(dst_rank_counter, static_cast<int64_t>(rank_count[i]), i,
                                      ncclGinOptFlagsAggregateRequests);
            }
            __syncwarp();

            // Issue scaleup expert count writes to peers
            if constexpr (kIsScaleupNVLink) {
                // NVLink per-element copy
                // We don't use TMA as the dtype of shared memory and global is different
                for (int i = thread_idx; i < kNumExperts; i += kNumNotifyThreads) {
                    const auto idx = kNumExpertsPerRank * rank_idx + (i % kNumExpertsPerRank);
                    gin.put_value<team_t>(
                        workspace_layout.get_scaleup_expert_count_ptr<false>() + idx,
                        static_cast<int64_t>(expert_count[i]), i / kNumExpertsPerRank);
                }
            } else {
                // RDMA bulk copy
                for (int i = thread_idx; i < kNumRanks; i += kNumNotifyThreads) {
                    const auto src_ptr = workspace_layout.get_scaleup_expert_count_ptr<true>() + kNumExpertsPerRank * i;
                    const auto dst_ptr = workspace_layout.get_scaleup_expert_count_ptr<false>() + kNumExpertsPerRank * rank_idx;
                    gin.put<team_t>(dst_ptr, src_ptr, kNumExpertsPerRank * sizeof(int64_t), i);
                }
            }

            // This is necessary, as the waited results will rewrite the shared memory
            ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

            // Wait for rank and expert count
            const auto start_clock = clock64();
            for (int i = thread_idx; i < kNumRanks + kNumExperts; i += kNumNotifyThreads) {
                comm::timeout_while<kNumTimeoutCycles>([=](const bool& is_last_check) {
                    // NOTES: the global memory type has 64 bits
                    const auto count = static_cast<int>(
                        ptx::ld_volatile<int64_t>(workspace_layout.get_scaleup_rank_expert_count_ptr<false>() + i));
                    const auto decoded = math::encode_decode_positive(count);
                    if (math::is_decoded_positive_ready(decoded)) {
                        workspace_layout.get_scaleup_rank_expert_count_ptr<false>()[i] = 0;
                        rank_expert_count[i] = decoded;
                        return true;
                    }

                    if (is_last_check)
                        printf("DeepEP notify timeout, rank: %d, thread: %d, count: %d\n", rank_idx, i, decoded);
                    return false;
                }, start_clock);
            }
            ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

            // Reduce expert count and add stats
            for (int i = thread_idx; i < kNumExpertsPerRank; i += kNumNotifyThreads) {
                int sum = 0;
                #pragma unroll
                for (int j = 0; j < kNumRanks; ++ j)
                    sum += expert_count[j * kNumExpertsPerRank + i];

                // Write unaligned count before aligning
                if (num_unaligned_recv_tokens_per_expert != nullptr)
                    num_unaligned_recv_tokens_per_expert[i] = sum;

                expert_count[i] = math::align(sum, kExpertAlignment);

                // Update statistics counters
                if (cumulative_local_expert_recv_stats != nullptr)
                    atomicAdd(cumulative_local_expert_recv_stats + i, sum);
            }
            ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);

            // Write host workspace
            if constexpr (kDoCPUSync) {
                for (int i = thread_idx; i < kNumRanks + kNumExpertsPerRank; i += kNumNotifyThreads) {
                    host_workspace_layout.get_scaleup_rank_expert_count_ptr<false>()[i] =
                        math::encode_decode_positive(rank_expert_count[i]);
                }
                __syncwarp();
            }

            // Do prefix sum by the warps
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
                do_psum(rank_count, psum_num_recv_tokens_per_scaleup_rank, kNumRanks, 0);
            } else if (warp_idx == 1) {
                // Exclusive prefix sum for later expanding
                do_psum(expert_count, psum_num_recv_tokens_per_expert, kNumExpertsPerRank, 1);
            }
        }
    } else {
        const int dispatch_warp_idx = warp_idx - kNumNotifyWarps;

        // Buffer layouts
        const auto token_layout = layout::TokenLayout(kNumHiddenBytes, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, true);
        const auto tma_buffer = layout::BufferLayout<true>(token_layout, kNumDispatchWarps, 1,
            math::advance_ptr<int>(smem, kNumSmemBytesForNotify)).get_rank_buffer(dispatch_warp_idx).get_token_buffer(0);
        auto recv_buffer = layout::BufferLayout<false>(token_layout, kNumRanks, kNumMaxTokensPerRank, buffer);
        auto send_buffer = layout::BufferLayout<false>(token_layout, 1, kNumMaxTokensPerRank, recv_buffer.get_buffer_end_ptr());
        recv_buffer = recv_buffer.get_rank_buffer(rank_idx);

        // Init TMA
        ptx::arrival_phase phase = 0;
        const auto mbarrier_ptr = tma_buffer.get_mbarrier_ptr();
        if (ptx::elect_one_sync())
            ptx::mbarrier_init_with_fence(mbarrier_ptr, 1);
        __syncwarp();

        // Iterate all tokens
        const auto token_start = dispatch_warp_idx * kNumSMs + sm_idx;
        const auto token_stride = kNumDispatchWarps * kNumSMs;
        for (int token_idx = token_start; token_idx < num_tokens; token_idx += token_stride) {
            const auto token_i64_idx = static_cast<int64_t>(token_idx);

            // Wait TMA store arrivals
            ptx::tma_store_wait();
            __syncwarp();

            // Issue data TMA
            if (ptx::elect_one_sync()) {
                ptx::tma_load_1d(tma_buffer.get_hidden_ptr(), math::advance_ptr(x, token_i64_idx * kNumHiddenBytes),
                                 mbarrier_ptr, kNumHiddenBytes);
            }
            __syncwarp();

            // Issue SF TMA or cp.async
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

            // Load top-k indices and weights
            EP_STATIC_ASSERT(kNumTopk <= 32, "Insufficient lanes for loading top-k indices");
            int stored_dst_rank_idx = -1;
            if (lane_idx < kNumTopk) {
                const auto dst_expert_idx = static_cast<int>(__ldg(topk_idx + token_idx * kNumTopk + lane_idx));
                stored_dst_rank_idx = dst_expert_idx >= 0 ? dst_expert_idx / kNumExpertsPerRank : -1;
                tma_buffer.get_topk_idx_ptr()[lane_idx] = dst_expert_idx;
                if (topk_weights != nullptr)
                    tma_buffer.get_topk_weights_ptr()[lane_idx] = __ldg(topk_weights + token_idx * kNumTopk + lane_idx);
            }
            __syncwarp();

            // Add source metadata (rank index and token index)
            // Please ensure no TMA buffer shared memory writes after this part
            if (ptx::elect_one_sync())
                *tma_buffer.get_src_token_global_idx_ptr() = rank_idx * kNumMaxTokensPerRank + token_idx;
            ptx::tma_store_fence();
            __syncwarp();

            // Deduplicate ranks and assign slots
            int stored_dst_slot_idx = -1;
            if constexpr (kReuseSlotIndices) {
                if (lane_idx < kNumTopk)
                    stored_dst_slot_idx = __ldg(dst_buffer_slot_idx + token_idx * kNumTopk + lane_idx);
                stored_dst_slot_idx = stored_dst_slot_idx >= 0 ?
                    (stored_dst_slot_idx - rank_idx * kNumMaxTokensPerRank) : -1;
            } else {
                if (ptx::deduplicate(stored_dst_rank_idx, lane_idx) and stored_dst_rank_idx >= 0)
                    stored_dst_slot_idx = atomicAdd(workspace_layout.get_scaleup_atomic_sender_counter() + stored_dst_rank_idx, 1);
                if (lane_idx < kNumTopk) {
                    const auto value = stored_dst_slot_idx >= 0 ?
                        rank_idx * kNumMaxTokensPerRank + stored_dst_slot_idx : -1;
                    dst_buffer_slot_idx[token_idx * kNumTopk + lane_idx] = value;
                }
            }
            __syncwarp();

            // Wait TMA load arrival
            // NOTES: this arrive must be after the `ptx::cp_async_mbarrier_arrive`
            if (ptx::elect_one_sync()) {
                ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, kNumHiddenBytes);
                ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
            }
            __syncwarp();

            // TMA store to send buffer
            auto send_buffer_ptr = send_buffer.get_token_buffer(token_idx).get_base_ptr();
            if constexpr (not kIsScaleupNVLink) {
                if (ptx::elect_one_sync())
                    ptx::tma_store_1d(send_buffer_ptr, tma_buffer.get_base_ptr(), tma_buffer.get_num_bytes<false>());
                ptx::tma_store_commit();
                __syncwarp();
            }

            // Issue TMA NVLink stores
            EP_STATIC_ASSERT(kNumTopk <= 32, "Invalid top-k selection");
            const auto dst_ptr = stored_dst_slot_idx >= 0 ?
                gin.get_sym_ptr<team_t>(recv_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(), stored_dst_rank_idx) :
                nullptr;
            if (dst_ptr != nullptr)
                ptx::tma_store_1d(dst_ptr, tma_buffer.get_base_ptr(), tma_buffer.get_num_bytes<false>());
            ptx::tma_store_commit();
            __syncwarp();

            // Issue RDMA put
            if constexpr (not kIsScaleupNVLink) {
                // Wait the send buffer store to arrive
                ptx::tma_store_wait<1>();
                __syncwarp();

                // NOTES: we should skip the NVLink accessible ranks
                if (stored_dst_slot_idx >= 0 and dst_ptr == nullptr) {
                    gin.put<team_t>(recv_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(),
                                    send_buffer_ptr, tma_buffer.get_num_bytes<false>(), stored_dst_rank_idx);
                }
                __syncwarp();
            }
        }
    }

    // Barrier to ensure data arrival
    comm::gpu_barrier<kIsScaleupNVLink, 1, kNumRanks,
                      kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kDispatchTag1, true, true, false>(
        gin, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);

    // Trigger the copy epilogue kernel
    cudaTriggerProgrammaticLaunchCompletion();

    // Clean atomic counters
    EP_STATIC_ASSERT(kNumRanks <= kNumThreads, "Insufficient threads");
    if (not kReuseSlotIndices and sm_idx == 0 and thread_idx < kNumRanks)
        workspace_layout.get_scaleup_atomic_sender_counter()[thread_idx] = 0;
#endif
}

}  // namespace deep_ep::ep
