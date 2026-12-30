#pragma once

#include <nccl_device.h>

#include <deep_ep/comm/barrier.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/layout/ep/token.cuh>
#include <deep_ep/layout/ep/workspace.cuh>

#include <deep_ep/impls/ep/combine_utils.cuh>


#if USE_MUSA
namespace deep_ep::ep::musa_combine_detail {
template <bool kStreaming = false>
__device__ __forceinline__ void copy_bytes_warp(
    uint8_t* dst, const uint8_t* src, int64_t num_bytes, int lane_idx) {
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15) == 0) {
        auto* __restrict__ dst_vec = reinterpret_cast<uint4*>(dst);
        const auto* __restrict__ src_vec = reinterpret_cast<const uint4*>(src);
        const int64_t num_vec = num_bytes / 16;
        if constexpr (kStreaming) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ == 310)
            for (int64_t i = lane_idx; i < num_vec; i += 32)
                __stcs(dst_vec + i, src_vec[i]);
#else
            for (int64_t i = lane_idx; i < num_vec; i += 32)
                dst_vec[i] = src_vec[i];
#endif
        } else {
            int64_t i = lane_idx;
            for (; i + 96 < num_vec; i += 128) {
                const uint4 v0 = src_vec[i];
                const uint4 v1 = src_vec[i + 32];
                const uint4 v2 = src_vec[i + 64];
                const uint4 v3 = src_vec[i + 96];
                dst_vec[i] = v0;
                dst_vec[i + 32] = v1;
                dst_vec[i + 64] = v2;
                dst_vec[i + 96] = v3;
            }
            for (; i < num_vec; i += 32)
                dst_vec[i] = src_vec[i];
        }
        for (int64_t b = num_vec * 16 + lane_idx; b < num_bytes; b += 32)
            dst[b] = src[b];
    } else {
        for (int64_t i = lane_idx; i < num_bytes; i += 32)
            dst[i] = src[i];
    }
}
}  // namespace deep_ep::ep::musa_combine_detail


#endif

namespace deep_ep::ep {

template <bool kIsScaleupNVLink,
          bool kUseExpandedLayout, bool kAllowMultipleReduction,
          int kNumSMs, int kNumWarps,
          int kNumRanks,
          int kHidden,
          int kNumMaxTokensPerRank,
          int kNumExperts, int kNumTopk,
          int kNumQPs, int64_t kNumTimeoutCycles,
          bool kSeparatePayload,
          int kNumThreads = kNumWarps * 32,
          int kNumHiddenBytes = kHidden * sizeof(nv_bfloat16),
          bool kUseRankLayout = use_rank_layout<kAllowMultipleReduction, kNumRanks, kNumTopk>(),
          int kNumTokensInLayout = get_num_tokens_in_layout<kAllowMultipleReduction, kNumRanks, kNumTopk>(),
          typename team_t = std::conditional_t<kIsScaleupNVLink, ncclTeamTagLsa, ncclTeamTagWorld>>
__global__ void __launch_bounds__(kNumThreads, 1)
combine_impl(nv_bfloat16* x,
             float* topk_weights,
             int* src_metadata, int* psum_num_recv_tokens_per_scaleup_rank,
             const ncclDevComm_t nccl_dev_comm, const ncclWindow_t nccl_window,
             void* buffer, void* workspace,
             const int rank_idx,
             int num_reduced_tokens) {
#if USE_MUSA
    // Utils
    const auto sm_idx = static_cast<int>(blockIdx.x);
    const auto thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = (ptx::get_warp_idx() + rank_idx) % kNumWarps;
    const auto lane_idx = ptx::get_lane_idx();
    const auto global_warp_idx = warp_idx * kNumSMs + sm_idx;
    constexpr bool kDoExpandedSend = not kAllowMultipleReduction and kUseExpandedLayout;
    constexpr bool kSmallPayload = kNumTopk >= 2 && kNumMaxTokensPerRank >= 64 && kNumMaxTokensPerRank <= 256;
    using receive_planes_t = CombineReceivePlanes<kNumHiddenBytes, kNumTopk, kNumTokensInLayout, kNumMaxTokensPerRank>;

    // We should assign the real number of received tokens if without CPU sync
    if (num_reduced_tokens == kNumMaxTokensPerRank * kNumRanks)
        num_reduced_tokens = __ldg(psum_num_recv_tokens_per_scaleup_rank + kNumRanks - 1);

    // Buffer layouts
    extern __shared__ __align__(kNumTMAAlignmentBytes) int8_t smem[];
    const auto token_layout = layout::TokenLayout(kNumHiddenBytes, 0, kNumTopk, false);

    const auto recv_buffer = layout::BufferLayout<false>(
        token_layout, kNumTokensInLayout, kNumMaxTokensPerRank, buffer);
    const auto send_buffer = layout::BufferLayout<false>(
        token_layout, kNumRanks,
        kNumMaxTokensPerRank * (kDoExpandedSend ? kNumTopk : 1),
        recv_buffer.get_buffer_end_ptr());

    // Expanding send mode must not be backward
    if constexpr (kDoExpandedSend)
        EP_DEVICE_ASSERT(topk_weights == nullptr);

    // Gin handle
    // We treat each warp as a "channel"
    const auto [qp_idx, sharing_mode] = comm::get_qp_mode<kNumSMs, kNumQPs, kNumWarps>(sm_idx, warp_idx);
    const auto gin = comm::NCCLGin(nccl_dev_comm, nccl_window, qp_idx, sharing_mode);

    // Full barrier to ensure the remote buffer is available
    const auto workspace_layout = layout::EPWorkspaceLayout(workspace, 1, kNumRanks, kNumExperts);

    constexpr bool kPackedBatchedCombine = not kIsScaleupNVLink and not kDoExpandedSend;
    if constexpr (kPackedBatchedCombine) {
        const int nvl_n = gin.team_lsa.nRanks;
        const int my_nvl = gin.team_lsa.rank;
        const int nvl_start = gin.team_rail.rank * nvl_n;
        if (nvl_n > 1 and nvl_n * 2 == kNumRanks) {
            constexpr bool kSmallCombine = kNumMaxTokensPerRank <= 512;
            constexpr bool kEmbedSmallCount = kSmallCombine and kNumTopk >= 2;
            constexpr int kPipeTokensPerPut = 64;
            const auto token_bytes = token_layout.get_num_bytes<false, int64_t>();
            const int total_warps = kNumSMs * kNumWarps;
            auto* count_recv_base = workspace_layout.get_scaleout_channel_signaled_tail_ptr(0, 0);

            __shared__ int smem_peer_starts[kNumRanks];
            __shared__ int smem_peer_ends[kNumRanks];
            __shared__ int smem_remote_peers[kNumRanks];
            __shared__ int smem_remote_counts[kNumRanks];
            __shared__ int smem_num_remote_peers;
            __shared__ int smem_total_remote_recv;

            for (int r = thread_idx; r < kNumRanks; r += kNumThreads) {
                smem_peer_starts[r] = (r == 0) ? 0 : __ldg(psum_num_recv_tokens_per_scaleup_rank + r - 1);
                smem_peer_ends[r] = __ldg(psum_num_recv_tokens_per_scaleup_rank + r);
            }

            // Helper lambda to process a single token `i` into `dst_token_buf`
            const auto process_token = [&](int i, bool nvlink_bypass, int out_rank_slot, int packed_idx, int peer_count = 0) {
                constexpr int kMetadataStride = 2 + kNumTopk;
                const int src_token_idx = __ldg(src_metadata + i * kMetadataStride) % kNumMaxTokensPerRank;
                const int src_rank_topk_idx = __ldg(src_metadata + i * kMetadataStride + 1);
                const int src_rank_idx = src_rank_topk_idx / kNumTopk;
                const int src_topk_idx = src_rank_topk_idx % kNumTopk;
                const int dst_slot_in_recv = kUseRankLayout ? rank_idx : src_topk_idx;

                layout::TokenLayout dst_token_buf = [&]() {
                    if (nvlink_bypass) {
                        auto tb = recv_buffer.get_rank_buffer(dst_slot_in_recv).get_token_buffer(src_token_idx);
                        tb.set_base_ptr(gin.get_sym_ptr<team_t>(tb.get_base_ptr(), src_rank_idx));
                        return tb;
                    }
                    return send_buffer.get_rank_buffer(out_rank_slot).get_token_buffer(packed_idx);
                }();

                void* dst_hidden = dst_token_buf.get_hidden_ptr();
                float* dst_weights = dst_token_buf.get_topk_weights_ptr();

                EP_STATIC_ASSERT(kHidden % (32 * sizeof(int4) / sizeof(nv_bfloat16)) == 0, "Invalid hidden");
                using combine_vec_t = typename CombineVecTraits<kHidden * sizeof(nv_bfloat16)>::vec_t;
                constexpr int kHiddenVec = kHidden * sizeof(nv_bfloat16) / sizeof(combine_vec_t);

                int stored_topk_slot_idx = -1;
                if constexpr (kUseExpandedLayout) {
                    if (lane_idx < kNumTopk)
                        stored_topk_slot_idx = __ldg(src_metadata + i * kMetadataStride + (2 + lane_idx));
                    __syncwarp();
                }

                auto reduce_valid_mask = ptx::gather(stored_topk_slot_idx >= 0);
                auto no_local_reduce = not kUseExpandedLayout or (kAllowMultipleReduction and __popc(reduce_valid_mask) == 1);
                if (no_local_reduce) {
                    int token_idx_in_tensor = i;
                    if constexpr (kUseExpandedLayout)
                        token_idx_in_tensor = ptx::exchange(stored_topk_slot_idx, ptx::get_master_lane_idx(reduce_valid_mask));
                    const auto* src_token_ptr = reinterpret_cast<const uint8_t*>(
                        math::advance_ptr<int4>(x, static_cast<int64_t>(token_idx_in_tensor) * kNumHiddenBytes));
                    musa_combine_detail::copy_bytes_warp(
                        reinterpret_cast<uint8_t*>(dst_hidden), src_token_ptr, kNumHiddenBytes, lane_idx);
                } else {
                    int topk_slot_idx[kNumTopk];
                    compute_topk_slots(
                        topk_slot_idx, reduce_valid_mask,
                        [=](const int& idx) { return ptx::exchange(stored_topk_slot_idx, idx); });
                    constexpr int kUnrollFactor = get_max_unroll_factor<kHiddenVec, 4>();
                    combine_reduce<kHiddenVec, kUnrollFactor, math::constexpr_ceil_div(kNumTopk, kNumRanks), false>(
                        lane_idx, topk_slot_idx, static_cast<combine_vec_t*>(dst_hidden),
                        [=](const int& slot_idx) {
                            return math::advance_ptr<combine_vec_t>(x, slot_idx * static_cast<int64_t>(kNumHiddenBytes));
                        },
                        [=]() { __syncwarp(); },
                        static_cast<combine_vec_t*>(nullptr), static_cast<combine_vec_t*>(nullptr), false);
                    __syncwarp();
                }

                if (topk_weights != nullptr and lane_idx < kNumTopk) {
                    float value = 0;
                    if constexpr (kUseExpandedLayout) {
                        if (stored_topk_slot_idx >= 0)
                            value = __ldg(topk_weights + stored_topk_slot_idx);
                    } else {
                        value = __ldg(topk_weights + (i * kNumTopk + lane_idx));
                    }
                    dst_weights[lane_idx] = value;
                }

                if (not nvlink_bypass) {
                    EP_STATIC_ASSERT(kNumMaxTokensPerRank <= (1 << 24), "Packed src_token_idx exceeds 24 bits");
                    EP_DEVICE_ASSERT(dst_slot_in_recv < 128);
                    if (lane_idx == 0)
                        dst_token_buf.get_topk_idx_ptr()[0] = (dst_slot_in_recv << 24) | src_token_idx;
                    else if constexpr (kEmbedSmallCount) {
                        if (lane_idx == 1 and packed_idx == 0)
                            dst_token_buf.get_topk_idx_ptr()[1] = peer_count;
                    }
                }
                __syncwarp();
            };

            if constexpr (kSmallCombine) {
                // 1) Clean split NVLink + remote GIN prologue barrier (with backoff in local_grid_barrier!)
                comm::gpu_barrier<kIsScaleupNVLink, 1, kNumRanks,
                                  kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kCombineTag0, false, false, true>(
                    gin, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);

                // 2) Flat strided staging + local NVLink writes across ALL 728 warps (perfect load balance for reduced combine!)
                const int remote_start_rank = (nvl_start == 0) ? nvl_n : 0;
                for (int i = global_warp_idx; i < num_reduced_tokens; i += total_warps) {
                    int peer = 0;
                    while (peer < kNumRanks - 1 and i >= smem_peer_ends[peer])
                        ++peer;
                    const bool is_local = gin.is_nvlink_accessible<team_t>(peer);
                    if (is_local) {
                        process_token(i, true, 0, 0, 0);
                    } else {
                        const int out_rank_slot = peer - remote_start_rank;
                        const int p_start = smem_peer_starts[peer];
                        const int p_cnt = smem_peer_ends[peer] - p_start;
                        process_token(i, false, out_rank_slot, i - p_start, p_cnt);
                    }
                }

                // 3) Sync grid after staging (includes __threadfence_system!)
                comm::local_grid_barrier<kNumTimeoutCycles>(workspace_layout.get_barrier_signals());

                // 4) SM 0: Fused PUT+Signals (count embedded in token[0].topk_idx[1] when kNumTopk >= 2)
                //    + parallel epilogue NVLink barrier on warp 1!
                if (sm_idx == 0) {
                    const comm::NCCLGin barrier_gin(nccl_dev_comm, nccl_window, 0, NCCL_GIN_RESOURCE_SHARING_CTA);
                    if (warp_idx == 0) {
                        for (int i = lane_idx; i < kNumRanks; i += 32) {
                            const int peer = (i + rank_idx) % kNumRanks;
                            if (barrier_gin.is_nvlink_accessible<team_t>(peer))
                                continue;
                            const int count = smem_peer_ends[peer] - smem_peer_starts[peer];
                            const int out_rank_slot = peer < nvl_start ? peer : (peer - nvl_n);
                            auto src_tb0 = send_buffer.get_rank_buffer(out_rank_slot).get_token_buffer(0);
                            auto dst_tb0 = send_buffer.get_rank_buffer(nvl_n + my_nvl).get_token_buffer(0);
                            if constexpr (kEmbedSmallCount) {
                                if (count > 0) {
                                    barrier_gin.put<team_t>(
                                        dst_tb0.get_base_ptr(), src_tb0.get_base_ptr(), count * token_bytes, peer, 0,
                                        ncclGin_SignalInc{static_cast<ncclGinSignal_t>(rank_idx)});
                                } else {
                                    src_tb0.get_topk_idx_ptr()[1] = 0;
                                    __threadfence_system();
                                    barrier_gin.put<team_t>(
                                        dst_tb0.get_topk_idx_ptr() + 1, src_tb0.get_topk_idx_ptr() + 1, sizeof(int), peer, 0,
                                        ncclGin_SignalInc{static_cast<ncclGinSignal_t>(rank_idx)});
                                }
                            } else {
                                barrier_gin.put_value<team_t>(count_recv_base + rank_idx, static_cast<int64_t>(count), peer);
                                if (count > 0) {
                                    barrier_gin.put<team_t>(
                                        dst_tb0.get_base_ptr(), src_tb0.get_base_ptr(), count * token_bytes, peer, 0,
                                        ncclGin_SignalInc{static_cast<ncclGinSignal_t>(rank_idx)});
                                } else {
                                    barrier_gin.signal<team_t>(peer, ncclGin_SignalInc{static_cast<ncclGinSignal_t>(rank_idx)});
                                }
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
                    } else if (warp_idx == 1) {
                        comm::nvlink_barrier_warp<kNumTimeoutCycles>(
                            barrier_gin, workspace_layout.get_barrier_signals(), nvl_n, lane_idx);
                    }
                    __syncthreads();
                }

                // 5) Release all 56 SMs to scatter in parallel!
                comm::local_grid_barrier<kNumTimeoutCycles>(workspace_layout.get_barrier_signals());
            } else {
                // LARGE COMBINE (T > 512, e.g., T4096):
                // CTA-chunked pipelined staging + immediate gin.put (ZERO grid barrier before RDMA!)
                // Prologue barrier
                comm::gpu_barrier<kIsScaleupNVLink, 1, kNumRanks,
                                  kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kCombineTag0, false, false, true>(
                    gin, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);

                // Send remote counts early on SM 0 thread 0 using `gin` (matches QP sharing_mode with Phase 1!)
                if (sm_idx == 0 and thread_idx == 0) {
                    for (int i = 0; i < kNumRanks; ++i) {
                        if (not gin.is_nvlink_accessible<team_t>(i)) {
                            const int count = smem_peer_ends[i] - smem_peer_starts[i];
                            gin.put_value<team_t>(count_recv_base + rank_idx, static_cast<int64_t>(count), i);
                        }
                    }
                }

                // Phase 1: Remote peers chunked per-CTA!
                // Every CTA takes a 64-token chunk `(peer, chunk_idx)`, stages all tokens with all kNumWarps in parallel,
                // `__syncthreads()`, and thread 0 IMMEDIATELY issues `gin.put` for that 64-token chunk!!
                // NIC starts transmitting the VERY FIRST 64-token chunk (~920 KB) within ~30 us while GPU stages the rest!
                int total_remote_chunks = 0;
                int chunk_peer_prefix[kNumRanks + 1];
                chunk_peer_prefix[0] = 0;
                for (int step = 0; step < kNumRanks; ++step) {
                    const int peer = (step + rank_idx) % kNumRanks;
                    int chunks = 0;
                    if (not gin.is_nvlink_accessible<team_t>(peer)) {
                        const int cnt = smem_peer_ends[peer] - smem_peer_starts[peer];
                        chunks = (cnt + kPipeTokensPerPut - 1) / kPipeTokensPerPut;
                    }
                    total_remote_chunks += chunks;
                    chunk_peer_prefix[step + 1] = total_remote_chunks;
                }

                // Round-robin chunks across SMs: interleave peers so all 8 remote peers start transmitting IMMEDIATELY!
                int max_chunks_per_peer = 0;
                for (int step = 0; step < kNumRanks; ++step) {
                    const int c = chunk_peer_prefix[step + 1] - chunk_peer_prefix[step];
                    if (c > max_chunks_per_peer) max_chunks_per_peer = c;
                }

                for (int task = sm_idx; task < max_chunks_per_peer * kNumRanks; task += kNumSMs) {
                    const int step = task % kNumRanks;
                    const int chunk_idx = task / kNumRanks;
                    const int peer = (step + rank_idx) % kNumRanks;
                    if (gin.is_nvlink_accessible<team_t>(peer))
                        continue;
                    const int p_start = smem_peer_starts[peer];
                    const int p_cnt = smem_peer_ends[peer] - p_start;
                    const int first_slot = chunk_idx * kPipeTokensPerPut;
                    if (first_slot >= p_cnt)
                        continue;
                    const int remaining = p_cnt - first_slot;
                    const int chunk_tokens = remaining < kPipeTokensPerPut ? remaining : kPipeTokensPerPut;
                    const int out_rank_slot = peer < nvl_start ? peer : (peer - nvl_n);

                    for (int off = warp_idx; off < chunk_tokens; off += kNumWarps)
                        process_token(p_start + first_slot + off, false, out_rank_slot, first_slot + off, 0);

                    __syncthreads();
                    if (thread_idx == 0) {
                        __threadfence_system();
                        const auto src_ptr = send_buffer.get_rank_buffer(out_rank_slot).get_token_buffer(first_slot).get_base_ptr();
                        const auto dst_ptr = send_buffer.get_rank_buffer(nvl_n + my_nvl).get_token_buffer(first_slot).get_base_ptr();
                        gin.put<team_t>(dst_ptr, src_ptr, chunk_tokens * token_bytes, peer);
                    }
                    __syncthreads();
                }

                // Phase 2: Local NVLink writes (runs IN PARALLEL while NIC is transmitting remote chunks over RoCE!)
                // Strided across all warps -> PERFECT load balance for reduced combine!
                for (int step = 0; step < kNumRanks; ++step) {
                    const int peer = (step + rank_idx) % kNumRanks;
                    if (not gin.is_nvlink_accessible<team_t>(peer))
                        continue;
                    const int p_start = smem_peer_starts[peer];
                    const int p_cnt = smem_peer_ends[peer] - p_start;
                    for (int off = global_warp_idx; off < p_cnt; off += total_warps)
                        process_token(p_start + off, true, 0, 0, 0);
                }

                // Epilogue barrier: flush all QPs + wait for remote chunks + release all 56 SMs for scatter!
                comm::gpu_barrier<kIsScaleupNVLink, 1, kNumRanks,
                                  kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kCombineTag1, true, true, true>(
                    gin, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);
            }

            // Step 3: Fast parallel local HBM scatter from send_buffer[nvl_n + remote_idx] -> recv_buffer[dst_slot][src_token_idx]
            if (thread_idx == 0) {
                int nr = 0, tot = 0;
                for (int r = 0; r < kNumRanks; ++r) {
                    if (not gin.is_nvlink_accessible<team_t>(r)) {
                        const int rc = kEmbedSmallCount
                            ? ptx::ld_acquire_sys<int>(send_buffer.get_rank_buffer(nvl_n + (r % nvl_n)).get_token_buffer(0).get_topk_idx_ptr() + 1)
                            : static_cast<int>(ptx::ld_acquire_sys<int64_t>(count_recv_base + r));
                        smem_remote_peers[nr] = r;
                        smem_remote_counts[nr] = rc;
                        tot += rc;
                        ++nr;
                    }
                }
                smem_num_remote_peers = nr;
                smem_total_remote_recv = tot;
                if (tot > 0)
                    ptx::fence_acq_rel_sys();
            }
            __syncthreads();

            const int num_remote_peers = smem_num_remote_peers;
            const int total_remote_recv = smem_total_remote_recv;
            for (int idx = global_warp_idx; idx < total_remote_recv; idx += total_warps) {
                int rem = idx;
                int p_idx = 0;
                while (p_idx < num_remote_peers - 1 and rem >= smem_remote_counts[p_idx]) {
                    rem -= smem_remote_counts[p_idx];
                    ++p_idx;
                }
                const int sender_rank = smem_remote_peers[p_idx];
                const int sender_nvl = sender_rank % nvl_n;
                const auto src_tb = send_buffer.get_rank_buffer(nvl_n + sender_nvl).get_token_buffer(rem);
                const int packed_meta = ptx::ld_volatile<int>(src_tb.get_topk_idx_ptr());
                const int src_token_idx = packed_meta & 0xffffff;
                const int dst_slot = (packed_meta >> 24) & 0xff;
                const auto dst_tb = recv_buffer.get_rank_buffer(dst_slot).get_token_buffer(src_token_idx);
                musa_combine_detail::copy_bytes_warp(
                    reinterpret_cast<uint8_t*>(dst_tb.get_hidden_ptr()),
                    reinterpret_cast<const uint8_t*>(src_tb.get_hidden_ptr()),
                    kNumHiddenBytes, lane_idx);
                if (topk_weights != nullptr and lane_idx < kNumTopk)
                    dst_tb.get_topk_weights_ptr()[lane_idx] = src_tb.get_topk_weights_ptr()[lane_idx];
                __syncwarp();
            }
            return;
        }
    }

    comm::gpu_barrier<kIsScaleupNVLink, 1, kNumRanks,
                      kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kCombineTag0, false, false, true>(
        gin, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);

    // Do TMA writes into the remote buffers
    int num_tokens_per_warp = math::ceil_div(num_reduced_tokens, kNumSMs * kNumWarps);
    const int token_start_idx = num_tokens_per_warp * global_warp_idx;
    const int token_end_idx = min(token_start_idx + num_tokens_per_warp, num_reduced_tokens);
    for (int i = token_start_idx; i < token_end_idx; ++ i) {
        // The master slot index during dispatch
        constexpr int kMetadataStride = 2 + kNumTopk;
        const int src_token_idx = __ldg(src_metadata + i * kMetadataStride) % kNumMaxTokensPerRank;
        const int src_rank_topk_idx = __ldg(src_metadata + i * kMetadataStride + 1);
        const int src_rank_idx = src_rank_topk_idx / kNumTopk;
        const int src_topk_idx = src_rank_topk_idx % kNumTopk;

        // Directly to the remote or via RDMA
        const bool nvlink_bypass = gin.is_nvlink_accessible<team_t>(src_rank_idx);
        layout::TokenLayout master_token_buffer = [=]() {
            if constexpr (kSeparatePayload)
                return token_layout;
            // NVLink bypass
            if (nvlink_bypass) {
                auto token_buffer = recv_buffer.get_rank_buffer(kUseRankLayout ? rank_idx : src_topk_idx).get_token_buffer(src_token_idx);
                token_buffer.set_base_ptr(gin.get_sym_ptr<team_t>(token_buffer.get_base_ptr(), src_rank_idx));
                return token_buffer;
            }

            // Use RDMA
            return send_buffer.get_rank_buffer(src_rank_idx).get_token_buffer(src_token_idx);
        }();
        void* dst_hidden;
        float* dst_weights;
        if constexpr (kSeparatePayload) {
            const auto receive = receive_planes_t(gin.get_sym_ptr<team_t>(buffer, src_rank_idx));
            const int slot = kUseRankLayout ? rank_idx : src_topk_idx;
            dst_hidden = receive.hidden(slot, src_token_idx);
            dst_weights = receive.weights(slot, src_token_idx);
        } else {
            dst_hidden = master_token_buffer.get_hidden_ptr();
            dst_weights = master_token_buffer.get_topk_weights_ptr();
        }

        // Hidden requirements
        EP_STATIC_ASSERT(kHidden % (32 * sizeof(int4) / sizeof(nv_bfloat16)) == 0, "Invalid hidden");
        using combine_vec_t = typename CombineVecTraits<kHidden * sizeof(nv_bfloat16)>::vec_t;
        constexpr int kHiddenVec = kHidden * sizeof(nv_bfloat16) / sizeof(combine_vec_t);
        __syncwarp();

        // Read source indices for expand mode
        int stored_topk_slot_idx = -1;
        if constexpr (kUseExpandedLayout) {
            if (lane_idx < kNumTopk)
                stored_topk_slot_idx = __ldg(src_metadata + i * kMetadataStride + (2 + lane_idx));
            __syncwarp();
        }

        // 3 cases:
        //  - no expand + no reduce, or expand + no reduce
        //  - expand + reduce
        //  - expand + send all
        auto reduce_valid_mask = ptx::gather(stored_topk_slot_idx >= 0);
        auto no_local_reduce = not kUseExpandedLayout or (kAllowMultipleReduction and __popc(reduce_valid_mask) == 1);
        const bool stream_remote_copy = nvlink_bypass && src_rank_idx != rank_idx &&
            ((kSeparatePayload && kSmallPayload) || num_reduced_tokens >= kNumSMs * kNumWarps * 2);
        if (no_local_reduce) {
            int token_idx_in_tensor = i;
            if constexpr (kUseExpandedLayout)
                token_idx_in_tensor = ptx::exchange(stored_topk_slot_idx, ptx::get_master_lane_idx(reduce_valid_mask));

            // No reduce
            const auto* src_token_ptr = reinterpret_cast<const uint8_t*>(
                math::advance_ptr<int4>(x, static_cast<int64_t>(token_idx_in_tensor) * kNumHiddenBytes));
            if (stream_remote_copy)
                musa_combine_detail::copy_bytes_warp<true>(
                    reinterpret_cast<uint8_t*>(dst_hidden),
                    src_token_ptr, kNumHiddenBytes, lane_idx);
            else
                musa_combine_detail::copy_bytes_warp<false>(
                    reinterpret_cast<uint8_t*>(dst_hidden),
                    src_token_ptr, kNumHiddenBytes, lane_idx);
        } else if constexpr (kAllowMultipleReduction) {
            // Do local reduction
            // Sort valid top-k indices to front
            int topk_slot_idx[kNumTopk];
            compute_topk_slots(
                topk_slot_idx, reduce_valid_mask,
                [=](const int& idx) {
                    return ptx::exchange(stored_topk_slot_idx, idx);
                }
            );

            // Reduce into shared memory
            constexpr int kUnrollFactor = get_max_unroll_factor<kHiddenVec, 4>();
            combine_reduce<kHiddenVec, kUnrollFactor, math::constexpr_ceil_div(kNumTopk, kNumRanks), true>(
                lane_idx, topk_slot_idx, static_cast<combine_vec_t*>(dst_hidden),
                /* Get source base */ [=](const int& slot_idx) {
                    return math::advance_ptr<combine_vec_t>(
                        x, slot_idx * static_cast<int64_t>(kNumHiddenBytes));
                },
                /* Wait buffer release */ [=]() {
                    __syncwarp();
                },
                static_cast<combine_vec_t*>(nullptr), static_cast<combine_vec_t*>(nullptr), stream_remote_copy
            );
            __syncwarp();
        } else {
            // No local reduction, send all data (expanded send)

            for (int k = 0; k < kNumTopk; ++ k) {
                const auto slot_idx = ptx::exchange(stored_topk_slot_idx, k);
                if (slot_idx >= 0) {
                    const auto* src_token_ptr = reinterpret_cast<const uint8_t*>(
                        math::advance_ptr<int4>(x, slot_idx * static_cast<int64_t>(kNumHiddenBytes)));
                    const auto token_buffer = recv_buffer.get_rank_buffer(k).get_token_buffer(src_token_idx);
                    if (nvlink_bypass) {
                        auto* dst_ptr = reinterpret_cast<uint8_t*>(
                            gin.get_sym_ptr<team_t>(token_buffer.get_base_ptr(), src_rank_idx));
                        if (stream_remote_copy)
                            musa_combine_detail::copy_bytes_warp<true>(
                                dst_ptr, src_token_ptr, kNumHiddenBytes, lane_idx);
                        else
                            musa_combine_detail::copy_bytes_warp<false>(
                                dst_ptr, src_token_ptr, kNumHiddenBytes, lane_idx);
                    } else {
                        const auto send_token_buffer =
                            send_buffer.get_rank_buffer(src_rank_idx).get_token_buffer(src_token_idx * kNumTopk + k);
                        musa_combine_detail::copy_bytes_warp(
                            reinterpret_cast<uint8_t*>(send_token_buffer.get_hidden_ptr()),
                            src_token_ptr, kNumHiddenBytes, lane_idx);
                        if (ptx::elect_one_sync()) {
                            gin.put<team_t>(token_buffer.get_base_ptr(), send_token_buffer.get_base_ptr(),
                                            kNumHiddenBytes, src_rank_idx);
                        }
                    }
                    __syncwarp();
                }
            }
        }

        // Write topk weights
        if (not kDoExpandedSend and topk_weights != nullptr and lane_idx < kNumTopk) {
            float value = 0;
            if constexpr (kUseExpandedLayout) {
                if (stored_topk_slot_idx >= 0)
                    value = __ldg(topk_weights + stored_topk_slot_idx);
            } else {
                value = __ldg(topk_weights + (i * kNumTopk + lane_idx));
            }
            dst_weights[lane_idx] = value;
        }
        __syncwarp();

        // Wait send buffer's TMA store and issue RDMA send
        // NOTES: `kDoExpandedSend` mode has already issued
        if (not kDoExpandedSend and not nvlink_bypass and ptx::elect_one_sync()) {
            const auto dst_ptr = recv_buffer.get_rank_buffer(kUseRankLayout ? rank_idx : src_topk_idx)
                .get_token_buffer(src_token_idx).get_base_ptr();
            gin.put<team_t>(dst_ptr, master_token_buffer.get_base_ptr(),
                            master_token_buffer.get_num_bytes<false>(), src_rank_idx);
        }
    }

    // Final barrier to ensure data arrival
    comm::gpu_barrier<kIsScaleupNVLink, 1, kNumRanks,
                      kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kCombineTag1, true, true, false>(
        gin, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);

#else

    // Utils
    const auto sm_idx = static_cast<int>(blockIdx.x);
    const auto thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = (ptx::get_warp_idx() + rank_idx) % kNumWarps;
    const auto lane_idx = ptx::get_lane_idx();
    const auto global_warp_idx = warp_idx * kNumSMs + sm_idx;
    constexpr bool kDoExpandedSend = not kAllowMultipleReduction and kUseExpandedLayout;

    // We should assign the real number of received tokens if without CPU sync
    if (num_reduced_tokens == kNumMaxTokensPerRank * kNumRanks)
        num_reduced_tokens = __ldg(psum_num_recv_tokens_per_scaleup_rank + kNumRanks - 1);

    // Buffer layouts
    extern __shared__ __align__(kNumTMAAlignmentBytes) int8_t smem[];
    const auto token_layout = layout::TokenLayout(kNumHiddenBytes, 0, kNumTopk, false);
    const auto tma_buffer = layout::BufferLayout<true>(token_layout, kNumWarps, 1, smem)
        .get_rank_buffer(warp_idx).get_token_buffer(0);
    const auto recv_buffer = layout::BufferLayout<false>(
        token_layout, kNumTokensInLayout, kNumMaxTokensPerRank, buffer);
    const auto send_buffer = layout::BufferLayout<false>(
        token_layout, kNumRanks,
        kNumMaxTokensPerRank * (kDoExpandedSend ? kNumTopk : 1),
        recv_buffer.get_buffer_end_ptr());

    // Init TMA
    ptx::arrival_phase phase = 0;
    const auto mbarrier_ptr = tma_buffer.get_mbarrier_ptr();
    if (ptx::elect_one_sync())
        ptx::mbarrier_init_with_fence(mbarrier_ptr, 1);
    __syncwarp();

    // Expanding send mode must not be backward
    if constexpr (kDoExpandedSend)
        EP_DEVICE_ASSERT(topk_weights == nullptr);

    // Gin handle
    // We treat each warp as a "channel"
    const auto [qp_idx, sharing_mode] = comm::get_qp_mode<kNumSMs, kNumQPs, kNumWarps>(sm_idx, warp_idx);
    const auto gin = comm::NCCLGin(nccl_dev_comm, nccl_window, qp_idx, sharing_mode);

    // Full barrier to ensure the remote buffer is available
    const auto workspace_layout = layout::EPWorkspaceLayout(workspace, 1, kNumRanks, kNumExperts);
    comm::gpu_barrier<kIsScaleupNVLink, 1, kNumRanks,
                      kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kCombineTag0, false, false, true>(
        gin, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);

    // Do TMA writes into the remote buffers
    int num_tokens_per_warp = math::ceil_div(num_reduced_tokens, kNumSMs * kNumWarps);
    const int token_start_idx = num_tokens_per_warp * global_warp_idx;
    const int token_end_idx = min(token_start_idx + num_tokens_per_warp, num_reduced_tokens);
    for (int i = token_start_idx; i < token_end_idx; ++ i) {
        // The master slot index during dispatch
        constexpr int kMetadataStride = 2 + kNumTopk;
        const int src_token_idx = __ldg(src_metadata + i * kMetadataStride) % kNumMaxTokensPerRank;
        const int src_rank_topk_idx = __ldg(src_metadata + i * kMetadataStride + 1);
        const int src_rank_idx = src_rank_topk_idx / kNumTopk;
        const int src_topk_idx = src_rank_topk_idx % kNumTopk;

        // Directly to the remote or via RDMA
        const bool nvlink_bypass = gin.is_nvlink_accessible<team_t>(src_rank_idx);
        layout::TokenLayout master_token_buffer = [=]() {
            // NVLink bypass
            if (nvlink_bypass) {
                auto token_buffer = recv_buffer.get_rank_buffer(kUseRankLayout ? rank_idx : src_topk_idx).get_token_buffer(src_token_idx);
                token_buffer.set_base_ptr(gin.get_sym_ptr<team_t>(token_buffer.get_base_ptr(), src_rank_idx));
                return token_buffer;
            }

            // Use RDMA
            return send_buffer.get_rank_buffer(src_rank_idx).get_token_buffer(src_token_idx);
        }();

        // Hidden requirements
        EP_STATIC_ASSERT(kHidden % (32 * sizeof(int4) / sizeof(nv_bfloat16)) == 0, "Invalid hidden");
        using combine_vec_t = typename CombineVecTraits<kHidden * sizeof(nv_bfloat16)>::vec_t;
        constexpr int kHiddenVec = kHidden * sizeof(nv_bfloat16) / sizeof(combine_vec_t);

        // Read source indices for expand mode
        int stored_topk_slot_idx = -1;
        if constexpr (kUseExpandedLayout) {
            if (lane_idx < kNumTopk)
                stored_topk_slot_idx = __ldg(src_metadata + i * kMetadataStride + (2 + lane_idx));
            __syncwarp();
        }

        // 3 cases:
        //  - no expand + no reduce, or expand + no reduce
        //  - expand + reduce
        //  - expand + send all
        auto reduce_valid_mask = ptx::gather(stored_topk_slot_idx >= 0);
        auto no_local_reduce = not kUseExpandedLayout or (kAllowMultipleReduction and __popc(reduce_valid_mask) == 1);
        if (no_local_reduce) {
            int token_idx_in_tensor = i;
            if constexpr (kUseExpandedLayout)
                token_idx_in_tensor = ptx::exchange(stored_topk_slot_idx, ptx::get_master_lane_idx(reduce_valid_mask));

            // No reduce
            if (ptx::elect_one_sync()) {
                const auto load_ptr =
                    math::advance_ptr(x, static_cast<int64_t>(token_idx_in_tensor) * kNumHiddenBytes);
                ptx::tma_store_wait();
                ptx::tma_load_1d(tma_buffer.get_base_ptr(), load_ptr, mbarrier_ptr, kNumHiddenBytes);
                ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, kNumHiddenBytes);
                ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
                ptx::tma_store_1d(master_token_buffer.get_base_ptr(), tma_buffer.get_base_ptr(), kNumHiddenBytes);
                ptx::tma_store_commit();
            }
            __syncwarp();
        } else if constexpr (kAllowMultipleReduction) {
            // Do local reduction
            // Sort valid top-k indices to front
            int topk_slot_idx[kNumTopk];
            compute_topk_slots(
                topk_slot_idx, reduce_valid_mask,
                [=](const int& idx) {
                    return ptx::exchange(stored_topk_slot_idx, idx);
                }
            );

            // Reduce into shared memory
            constexpr int kUnrollFactor = get_max_unroll_factor<kHiddenVec, 4>();
            combine_reduce<kHiddenVec, kUnrollFactor, math::constexpr_ceil_div(kNumTopk, kNumRanks)>(
                lane_idx, topk_slot_idx, static_cast<combine_vec_t*>(tma_buffer.get_base_ptr()),
                /* Get source base */ [=](const int& slot_idx) {
                    return math::advance_ptr<combine_vec_t>(
                        x, slot_idx * static_cast<int64_t>(kNumHiddenBytes));
                },
                /* Wait buffer release */ [=]() {
                    ptx::tma_store_wait();
                    __syncwarp();
                }
            );
            ptx::tma_store_fence();
            __syncwarp();

            // Issue TMA stores
            if (ptx::elect_one_sync()) {
                ptx::tma_store_1d(master_token_buffer.get_base_ptr(), tma_buffer.get_base_ptr(), kNumHiddenBytes);
                ptx::tma_store_commit();
            }
            __syncwarp();
        } else {
            // No local reduction, send all data (expanded send)
            #pragma unroll
            for (int k = 0; k < kNumTopk; ++ k) {
                const auto slot_idx = ptx::exchange(stored_topk_slot_idx, k);
                if (slot_idx >= 0) {
                    const auto src_token_ptr = math::advance_ptr<int4>(x, slot_idx * static_cast<int64_t>(kNumHiddenBytes));
                    const auto token_buffer = recv_buffer.get_rank_buffer(k).get_token_buffer(src_token_idx);
                    if (ptx::elect_one_sync()) {
                        // Load
                        ptx::tma_store_wait();
                        ptx::tma_load_1d(tma_buffer.get_base_ptr(), src_token_ptr, mbarrier_ptr, kNumHiddenBytes);
                        ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, kNumHiddenBytes);
                        ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);

                        if (nvlink_bypass) {
                            // Write into the same position
                            ptx::tma_store_1d(gin.get_sym_ptr<team_t>(token_buffer.get_base_ptr(), src_rank_idx),
                                              tma_buffer.get_base_ptr(), kNumHiddenBytes);
                            ptx::tma_store_commit();
                        } else {
                            // Write to the RDMA send buffer
                            const auto send_token_buffer =
                                send_buffer.get_rank_buffer(src_rank_idx).get_token_buffer(src_token_idx * kNumTopk + k);
                            ptx::tma_store_1d(send_token_buffer.get_base_ptr(), tma_buffer.get_base_ptr(), kNumHiddenBytes);
                            ptx::tma_store_commit();
                            ptx::tma_store_wait();

                            // Issue RDMA
                            gin.put<team_t>(token_buffer.get_base_ptr(), send_token_buffer.get_base_ptr(),
                                            kNumHiddenBytes, src_rank_idx);
                        }
                    }
                    __syncwarp();
                }
            }
        }

        // Write topk weights
        if (not kDoExpandedSend and topk_weights != nullptr and lane_idx < kNumTopk) {
            float value = 0;
            if constexpr (kUseExpandedLayout) {
                if (stored_topk_slot_idx >= 0)
                    value = __ldg(topk_weights + stored_topk_slot_idx);
            } else {
                value = __ldg(topk_weights + (i * kNumTopk + lane_idx));
            }
            master_token_buffer.get_topk_weights_ptr()[lane_idx] = value;
        }
        __syncwarp();

        // Wait send buffer's TMA store and issue RDMA send
        // NOTES: `kDoExpandedSend` mode has already issued
        if (not kDoExpandedSend and not nvlink_bypass and ptx::elect_one_sync()) {
            ptx::tma_store_wait();
            const auto dst_ptr = recv_buffer.get_rank_buffer(kUseRankLayout ? rank_idx : src_topk_idx)
                .get_token_buffer(src_token_idx).get_base_ptr();
            gin.put<team_t>(dst_ptr, master_token_buffer.get_base_ptr(),
                            master_token_buffer.get_num_bytes<false>(), src_rank_idx);
        }
    }

    // Final barrier to ensure data arrival
    comm::gpu_barrier<kIsScaleupNVLink, 1, kNumRanks,
                      kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kCombineTag1, true, true, false>(
        gin, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);
#endif
}

}  // namespace deep_ep::ep
