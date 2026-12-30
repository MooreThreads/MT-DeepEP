#pragma once

#include <deep_ep/comm/barrier.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/layout/ep/token.cuh>
#include <deep_ep/layout/ep/workspace.cuh>
#include <deep_ep/impls/ep/combine_utils.cuh>

namespace deep_ep::ep {

#if USE_MUSA
namespace musa_hybrid_combine_detail {
__device__ __forceinline__ void stream_store(uint4* dst, const uint4& val) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ == 310)
    __stcs(dst, val);
#else
    *dst = val;
#endif
}

template <int kNumHiddenBytes, bool kUnroll4>
__device__ __forceinline__ void warp_copy_hidden(void* dst, const void* src, int lane_idx, bool streaming) {
    constexpr int kNVecs = kNumHiddenBytes / static_cast<int>(sizeof(uint4));
    const auto* __restrict__ vsrc = static_cast<const uint4*>(src);
    auto* __restrict__ vdst = static_cast<uint4*>(dst);
    if constexpr (kUnroll4) {
        int v = lane_idx;
        if (streaming) {
            for (; v + 96 < kNVecs; v += 128) {
                const uint4 r0 = vsrc[v], r1 = vsrc[v + 32], r2 = vsrc[v + 64], r3 = vsrc[v + 96];
                stream_store(vdst + v, r0);
                stream_store(vdst + v + 32, r1);
                stream_store(vdst + v + 64, r2);
                stream_store(vdst + v + 96, r3);
            }
            for (; v < kNVecs; v += 32)
                stream_store(vdst + v, vsrc[v]);
        } else {
            for (; v + 96 < kNVecs; v += 128) {
                const uint4 r0 = vsrc[v], r1 = vsrc[v + 32], r2 = vsrc[v + 64], r3 = vsrc[v + 96];
                vdst[v] = r0; vdst[v + 32] = r1; vdst[v + 64] = r2; vdst[v + 96] = r3;
            }
            for (; v < kNVecs; v += 32)
                vdst[v] = vsrc[v];
        }
    } else {
        if (streaming) {
            for (int v = lane_idx; v < kNVecs; v += 32)
                stream_store(vdst + v, vsrc[v]);
        } else {
            int v = lane_idx;
            for (; v + 96 < kNVecs; v += 128) {
                const uint4 r0 = vsrc[v], r1 = vsrc[v + 32], r2 = vsrc[v + 64], r3 = vsrc[v + 96];
                vdst[v] = r0; vdst[v + 32] = r1; vdst[v + 64] = r2; vdst[v + 96] = r3;
            }
            for (; v < kNVecs; v += 32)
                vdst[v] = vsrc[v];
        }
    }
}
}  // namespace musa_hybrid_combine_detail
#endif

template <bool kUseExpandedLayout, bool kAllowMultipleReduction,
          int kNumSMs,
          int kNumScaleupWarps, int kNumForwardWarps,
          int kNumScaleoutRanks, int kNumScaleupRanks,
          int kHidden,
          int kNumMaxTokensPerRank,
          int kNumExperts, int kNumTopk,
          int kNumQPs, int64_t kNumTimeoutCycles,
          int kNumScaleupRanksPerLane = math::constexpr_ceil_div(kNumScaleupRanks, 32),
          int kNumScaleupUpdateInterval = 3,
          int kNumChannelsPerSM = kNumForwardWarps,
          int kNumChannels = kNumChannelsPerSM * kNumSMs,
          int kNumMaxTokensPerChannel = math::constexpr_ceil_div(kNumMaxTokensPerRank, kNumChannels),
          int kNumRanks = kNumScaleoutRanks * kNumScaleupRanks,
          int kNumWarps = kNumScaleupWarps + kNumForwardWarps,
          int kNumThreads = kNumWarps * 32,
          int kNumHiddenBytes = kHidden * sizeof(nv_bfloat16),
          bool kUseScaleoutRankLayout = use_rank_layout<kAllowMultipleReduction, kNumScaleoutRanks, kNumTopk>(),
          bool kUseScaleupRankLayout = use_rank_layout<kAllowMultipleReduction, kNumScaleupRanks, kNumTopk>(),
          int kNumTokensInScaleoutLayout = get_num_tokens_in_layout<kAllowMultipleReduction, kNumScaleoutRanks, kNumTopk>(),
          int kNumTokensInScaleupLayout = get_num_tokens_in_layout<kAllowMultipleReduction, kNumScaleupRanks, kNumTopk>()>
__global__ void __launch_bounds__(kNumThreads, 1)
hybrid_combine_impl(nv_bfloat16* x,
                    float* topk_weights,
                    int* src_metadata,
                    int* psum_num_recv_tokens_per_scaleup_rank,
                    int* token_metadata_at_forward,
                    int* channel_linked_list,
                    const ncclDevComm_t nccl_dev_comm, const ncclWindow_t nccl_window,
                    void* buffer, void* workspace,
                    const int scaleout_rank_idx, const int scaleup_rank_idx,
                    int num_reduced_tokens) {
#if USE_MUSA

    // Utils
    const auto sm_idx = static_cast<int>(blockIdx.x);
    const auto thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = ptx::get_warp_idx();
    const auto lane_idx = ptx::get_lane_idx();
    constexpr bool kDoExpandedSend = not kAllowMultipleReduction and kUseExpandedLayout;

    // Combine vector type selection
    using combine_vec_t = typename CombineVecTraits<kNumHiddenBytes>::vec_t;
    constexpr int kHiddenVec = kNumHiddenBytes / sizeof(combine_vec_t);

    // Workspaces
    const auto workspace_layout = layout::EPWorkspaceLayout(workspace, kNumScaleoutRanks, kNumScaleupRanks, kNumExperts);

    // We should assign the real number of received tokens if without CPU sync
    if (num_reduced_tokens == kNumMaxTokensPerRank * kNumRanks)
        num_reduced_tokens = __ldg(psum_num_recv_tokens_per_scaleup_rank + kNumScaleupRanks - 1);

    // Token layouts
    const auto token_layout = layout::TokenLayout(kNumHiddenBytes, 0, kNumTopk, false);

    // TMA buffers
    extern __shared__ __align__(kNumTMAAlignmentBytes) int8_t smem[];
    const auto tma_buffer = layout::BufferLayout<true>(
        token_layout, kNumWarps, 1, smem).get_rank_buffer(warp_idx).get_token_buffer(0);

    // All the buffer layouts
    auto scaleup_buffer = layout::BufferLayout<false>(
        token_layout, kNumTokensInScaleupLayout, kNumScaleoutRanks * kNumMaxTokensPerRank,
        buffer);
    // 512B-aligned separate hidden/weights planes for scaleup_buffer (eliminates 64B-unaligned 14400B stride L2/DRAM bank conflicts!)
    constexpr bool kSeparateScaleupPlane =
        kAllowMultipleReduction and (kNumHiddenBytes >= 4096) and (kNumHiddenBytes % 512 == 0) and (kNumTopk >= 1);
    using ScaleupPlanes = CombineReceivePlanes<
        kSeparateScaleupPlane ? kNumHiddenBytes : 512,
        kSeparateScaleupPlane ? kNumTopk : 1,
        kNumTokensInScaleupLayout,
        kNumScaleoutRanks * kNumMaxTokensPerRank>;
    const auto scaleup_planes = ScaleupPlanes(buffer);
    auto scaleout_recv_buffer = layout::BufferLayout<false>(
        token_layout, kNumTokensInScaleoutLayout, kNumMaxTokensPerRank,
        scaleup_buffer.get_buffer_end_ptr());
    auto scaleout_send_buffer = layout::BufferLayout<false>(
        token_layout, kAllowMultipleReduction ? 1 : kNumTopk, kNumChannels * (kNumScaleoutRanks * kNumMaxTokensPerChannel),
        scaleout_recv_buffer.get_buffer_end_ptr());

    // Dense scale-out batching predicate (matches hybrid_dispatch.cuh):
    // contiguous SM-level RDMA PUTs when N==2 or (N<=4 && K>=2*N); larger/sparser N use exact per-token PUTs.
    constexpr bool kDenseScaleoutBatch =
        (kNumScaleoutRanks == 2) or (kNumScaleoutRanks <= 4 and kNumTopk >= 2 * kNumScaleoutRanks);
    constexpr bool kSMCoalescedSO =
        kDenseScaleoutBatch and kAllowMultipleReduction and
        kUseScaleoutRankLayout and kNumMaxTokensPerRank > 512 and
        kNumMaxTokensPerRank >= kNumChannels;
    // 32-warp 2-phase bulk-synchronous pipeline supports ALL multi-node topologies (N>=2, both N<=K and N>K).
    constexpr bool kBulkSync2Phase =
        kNumScaleoutRanks >= 2 and kAllowMultipleReduction and
        kNumMaxTokensPerRank > 1536 and kNumTopk >= 8 and
        kNumMaxTokensPerRank >= kNumChannels;
    constexpr int kForwardBarrierIndex0 = 30;
    if constexpr (kSMCoalescedSO and not kBulkSync2Phase)
        ptx::named_barrier_init<kNumForwardWarps * 32>(kForwardBarrierIndex0);

    // Init TMA for scale-up and forward warps (only needed when kAllowMultipleReduction == false)
    ptx::arrival_phase phase = 0;
    const auto mbarrier_ptr = tma_buffer.get_mbarrier_ptr();
    if constexpr (not kAllowMultipleReduction) {
        if (ptx::elect_one_sync())
            ptx::hybrid_mbarrier_init_with_fence(mbarrier_ptr, 1);
#if USE_MUSA && EP_HYBRID_MUSA_TME
        __syncthreads();
#else
        __syncwarp();
#endif
    }

    // NCCL Gin handle
    // Each warp is a channel
    const auto [qp_idx, sharing_mode] =
        comm::get_qp_mode<kNumSMs, kNumQPs, kNumChannelsPerSM>(sm_idx, warp_idx % kNumChannelsPerSM);
    const auto gin = comm::NCCLGin(nccl_dev_comm, nccl_window, qp_idx, sharing_mode);

    // Global parallel barriers for scale-out subteam and scale-up subteam
    // NOTES: this barrier needs a grid sync, as there are channel scale-up tail cleaning before
    comm::gpu_barrier<true, kNumScaleoutRanks, kNumScaleupRanks,
                      kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kHybridCombineTag0, false, true, true>(
        gin, workspace_layout.get_barrier_signals(), scaleout_rank_idx, scaleup_rank_idx, sm_idx, thread_idx);

    // Adjust register count at certain cases
    // TODO: support more cases, or try to make channel count more aligned
    const bool kAdjustRegisters = (kNumChannelsPerSM == 4 or kNumChannelsPerSM == 8) and not kUseExpandedLayout;
    constexpr int kNumRegistersForScaleupWarps = 40;
    constexpr int kNumRegistersForForwardWarps = 256 - kNumRegistersForScaleupWarps;

    // Shared scale-up plane / SM RDMA helpers reused by both bulk-sync and warp-specialized paths
    const auto resolve_su_dst_ptrs = [&](const int meta1, const int src_so, const int src_tok,
                                         const int dst_su, void*& dst_hidden, float*& dst_weights) {
        if constexpr (kSeparateScaleupPlane) {
            int layout_slot, token_slot;
            if constexpr (kUseScaleupRankLayout) {
                layout_slot = scaleup_rank_idx;
                token_slot = meta1 / kNumTopk;
            } else {
                layout_slot = meta1 % kNumTopk;
                token_slot = src_so * kNumMaxTokensPerRank + src_tok;
            }
            dst_hidden = gin.get_sym_ptr<ncclTeamTagLsa>(scaleup_planes.hidden(layout_slot, token_slot), dst_su);
            dst_weights = gin.get_sym_ptr<ncclTeamTagLsa>(scaleup_planes.weights(layout_slot, token_slot), dst_su);
        } else {
            auto tb = [&]() {
                if constexpr (kUseScaleupRankLayout) {
                    return scaleup_buffer.get_rank_buffer(scaleup_rank_idx).get_token_buffer(meta1 / kNumTopk);
                } else {
                    return scaleup_buffer.get_rank_buffer(meta1 % kNumTopk)
                        .get_token_buffer(src_so * kNumMaxTokensPerRank + src_tok);
                }
            }();
            tb.set_base_ptr(gin.get_sym_ptr<ncclTeamTagLsa>(tb.get_base_ptr(), dst_su));
            dst_hidden = tb.get_hidden_ptr();
            dst_weights = tb.get_topk_weights_ptr();
        }
    };
    const auto get_su_src_hidden = [=](const int& slot_idx) {
        if constexpr (kSeparateScaleupPlane)
            return reinterpret_cast<combine_vec_t*>(
                scaleup_planes.hidden_base + static_cast<int64_t>(slot_idx) * kNumHiddenBytes);
        else
            return static_cast<combine_vec_t*>(scaleup_buffer.get_token_buffer(slot_idx, true).get_base_ptr());
    };
    const auto merge_su_topk_weights = [&](auto& dst_tb, const int su_rank_idx, int src_buf_idx) {
        src_buf_idx = ptx::exchange(src_buf_idx, ptx::get_master_lane_idx(ptx::match(su_rank_idx)));
        if (su_rank_idx >= 0) {
            if constexpr (kSeparateScaleupPlane) {
                const auto* w_base = reinterpret_cast<const float*>(
                    scaleup_planes.hidden_base + ScaleupPlanes::kNumSlots * kNumHiddenBytes);
                dst_tb.get_topk_weights_ptr()[lane_idx] =
                    w_base[static_cast<int64_t>(src_buf_idx) * kNumTopk + lane_idx];
            } else {
                dst_tb.get_topk_weights_ptr()[lane_idx] =
                    scaleup_buffer.get_token_buffer(src_buf_idx, true).get_topk_weights_ptr()[lane_idx];
            }
        }
    };
    const auto get_flat_send_idx = [](const int dst_so, const int tok_idx) -> int {
        if constexpr (kNumScaleoutRanks == 2)
            return tok_idx;
        else
            return dst_so * kNumMaxTokensPerRank + tok_idx;
    };
    const auto issue_sm_rdma_slice = [&]() {
        __threadfence_system();
        constexpr int kSliceBase = kNumMaxTokensPerRank / kNumChannels;
        constexpr int kSliceRem = kNumMaxTokensPerRank % kNumChannels;
        const auto ch_start_fn = [](int c) -> int {
            return c * kSliceBase + (c < kSliceRem ? c : kSliceRem);
        };
        const int sm_ch_base = sm_idx * kNumChannelsPerSM;
        const int w_t_start = ch_start_fn(sm_ch_base);
        const int w_t_end = ch_start_fn(sm_ch_base + kNumChannelsPerSM);
        const int w_cnt = w_t_end - w_t_start;
        if (w_cnt > 0) {
            // Bound data PUTs to min(8, kNumQPs-1) QPs so the final rail barrier flushes <= 9 QPs.
            constexpr int kDataQPs = (kNumQPs > 9) ? 8 : ((kNumQPs > 1) ? (kNumQPs - 1) : 1);
            const int put_qp = (kNumQPs > 1) ? (1 + (sm_idx % kDataQPs)) : 0;
            const comm::NCCLGin put_gin(nccl_dev_comm, nccl_window, put_qp, NCCL_GIN_RESOURCE_SHARING_GPU);
            #pragma unroll
            for (int off = 1; off < kNumScaleoutRanks; ++off) {
                const int r = (scaleout_rank_idx + off) % kNumScaleoutRanks;
                put_gin.put<ncclTeamTagRail>(
                    scaleout_recv_buffer.get_rank_buffer(scaleout_rank_idx).get_token_buffer(w_t_start).get_base_ptr(),
                    scaleout_send_buffer.get_token_buffer(get_flat_send_idx(r, w_t_start)).get_base_ptr(),
                    static_cast<size_t>(w_cnt) * token_layout.get_num_bytes<false>(),
                    r, 0);
            }
        }
    };

    // 32-warp 2-phase bulk-synchronous pipeline for large multi-node MUSA Hybrid Combine (N>=2, T>1536, K>=8):
    //   phase=0: all warps send remote tokens -> scale-up barrier -> reduce remote -> SM fires bounded-QP RDMA PUT(s)
    //   phase=1: all warps send local tokens in parallel with RoCE RDMA -> scale-up barrier -> reduce local -> final rail barrier
    if constexpr (kBulkSync2Phase) {
        constexpr int kMetadataStride = 2 + kNumTopk;
        constexpr int kNumForwardMetadataDims = 2 + kNumTopk * 2;
        constexpr int kNumTotalWarps = kNumSMs * kNumWarps;
        const int global_warp_idx = ((warp_idx + scaleup_rank_idx) % kNumWarps) * kNumSMs + sm_idx;

        __shared__ int s_su_psum[kNumScaleupRanks];
        if (thread_idx < kNumScaleupRanks)
            s_su_psum[thread_idx] = __ldg(psum_num_recv_tokens_per_scaleup_rank + thread_idx);

        __shared__ int s_ch_len[kNumChannelsPerSM];
        __shared__ int s_ch_psum[kNumChannelsPerSM + 1];
        constexpr int kMetaChanStride = (kNumScaleoutRanks * kNumMaxTokensPerChannel + 1) * kNumForwardMetadataDims;
        if (warp_idx < kNumChannelsPerSM) {
            const int ch = sm_idx * kNumChannelsPerSM + warp_idx;
            int cnt = 0;
            if (ch < kNumMaxTokensPerRank and lane_idx == 0) {
                const int* base = token_metadata_at_forward + ch * kMetaChanStride;
                while (__ldg(base + cnt * kNumForwardMetadataDims) >= 0)
                    ++cnt;
            }
            if (lane_idx == 0)
                s_ch_len[warp_idx] = cnt;
        }
        __syncthreads();
        if (thread_idx == 0) {
            int acc = 0;
            for (int c = 0; c < kNumChannelsPerSM; ++c) {
                s_ch_psum[c] = acc;
                acc += s_ch_len[c];
            }
            s_ch_psum[kNumChannelsPerSM] = acc;
        }
        __syncthreads();
        const int sm_total_meta = s_ch_psum[kNumChannelsPerSM];

        // Strided per-peer warp assignment:
        // Divide 32 warps/SM evenly across 8 scale-up peers (4 warps/peer/SM = 224 warps/peer), rotated by scaleup_rank_idx,
        // and stride across each peer segment [seg_beg, seg_end) by total_w_in_peer (224):
        //   - Single flat loop (zero extra registers)
        //   - Every warp visits both local and remote regions uniformly -> 100% load balance in BOTH Phase 0 and Phase 1!
        //   - All 8 MTLink peers active simultaneously on every SM with zero while-search overhead!
        constexpr bool kUsePerPeerStride = kUseExpandedLayout and (kNumWarps % kNumScaleupRanks == 0);
        constexpr int kWarpsPerPeerSM = kUsePerPeerStride ? (kNumWarps / kNumScaleupRanks) : kNumWarps;
        const int my_peer = kUsePerPeerStride ? ((warp_idx + scaleup_rank_idx) % kNumScaleupRanks) : 0;
        const int my_w_in_peer = kUsePerPeerStride
            ? ((warp_idx / kNumScaleupRanks) * kNumSMs + sm_idx)
            : global_warp_idx;
        constexpr int kStepStride = kUsePerPeerStride ? (kWarpsPerPeerSM * kNumSMs) : 1;
        const int tokens_per_warp = math::ceil_div(num_reduced_tokens, kNumTotalWarps);
        const int seg_beg = kUsePerPeerStride
            ? (my_peer == 0 ? 0 : s_su_psum[my_peer - 1])
            : (global_warp_idx * tokens_per_warp);
        const int seg_end = kUsePerPeerStride
            ? s_su_psum[my_peer]
            : min(seg_beg + tokens_per_warp, num_reduced_tokens);

        #pragma unroll 1
        for (int su_phase = 0; su_phase < 2; ++su_phase) {
            const bool want_local = (su_phase == 1);

            // Step A: Scale-up MTLink send (all 32 warps/SM, 1x streaming store matching MTLink combine.cuh)
            int cur_su = my_peer;
            for (int token_idx = seg_beg + (kUsePerPeerStride ? my_w_in_peer : 0); token_idx < seg_end; token_idx += kStepStride) {
                if constexpr (not kUsePerPeerStride) {
                    while (cur_su < kNumScaleupRanks - 1 and token_idx >= s_su_psum[cur_su])
                        ++cur_su;
                }
                const int src_global_token_idx = __ldg(src_metadata + token_idx * kMetadataStride + 0);
                const int src_scaleout_rank_idx = src_global_token_idx / (kNumMaxTokensPerRank * kNumScaleupRanks);
                if ((src_scaleout_rank_idx == scaleout_rank_idx) != want_local)
                    continue;
                const int dst_scaleup_rank_idx = cur_su;
                const int src_token_idx = src_global_token_idx % kNumMaxTokensPerRank;
                const int meta1 = __ldg(src_metadata + token_idx * kMetadataStride + 1);

                void* su_dst_hidden_ptr = nullptr;
                float* su_dst_weights_ptr = nullptr;
                resolve_su_dst_ptrs(meta1, src_scaleout_rank_idx, src_token_idx, dst_scaleup_rank_idx,
                                    su_dst_hidden_ptr, su_dst_weights_ptr);

                int stored_topk_slot_idx = -1;
                if constexpr (kUseExpandedLayout) {
                    if (lane_idx < kNumTopk)
                        stored_topk_slot_idx = __ldg(src_metadata + token_idx * kMetadataStride + 2 + lane_idx);
                    __syncwarp();
                }
                const auto reduce_valid_mask = ptx::gather(stored_topk_slot_idx >= 0);
                const bool no_local_reduce = not kUseExpandedLayout or __popc(reduce_valid_mask) == 1;
                const bool is_remote_peer = (dst_scaleup_rank_idx != scaleup_rank_idx);
                if (no_local_reduce) {
                    int token_idx_in_tensor = token_idx;
                    if constexpr (kUseExpandedLayout)
                        token_idx_in_tensor = ptx::exchange(stored_topk_slot_idx, ptx::get_master_lane_idx(reduce_valid_mask));
                    musa_hybrid_combine_detail::warp_copy_hidden<kNumHiddenBytes, false>(
                        su_dst_hidden_ptr,
                        math::advance_ptr(x, static_cast<int64_t>(token_idx_in_tensor) * kNumHiddenBytes),
                        lane_idx, is_remote_peer);
                    __syncwarp();
                } else {
                    int topk_slot_idx[kNumTopk];
                    compute_topk_slots(
                        topk_slot_idx, reduce_valid_mask,
                        [=](const int& idx) { return ptx::exchange(stored_topk_slot_idx, idx); });
                    constexpr int kUnroll = get_max_unroll_factor<kHiddenVec, 2>();
                    combine_reduce<kHiddenVec, kUnroll, 0, true>(
                        lane_idx, topk_slot_idx, static_cast<combine_vec_t*>(su_dst_hidden_ptr),
                        [=](const int& slot_idx) {
                            return math::advance_ptr<combine_vec_t>(
                                x, static_cast<int64_t>(slot_idx) * kNumHiddenBytes);
                        },
                        [=]() { __syncwarp(); },
                        static_cast<combine_vec_t*>(nullptr), static_cast<combine_vec_t*>(nullptr),
                        is_remote_peer);
                    __syncwarp();
                }

                if (topk_weights != nullptr and lane_idx < kNumTopk) {
                    float value = 0;
                    if constexpr (kUseExpandedLayout) {
                        if (stored_topk_slot_idx >= 0)
                            value = __ldg(topk_weights + stored_topk_slot_idx);
                    } else {
                        value = __ldg(topk_weights + (token_idx * kNumTopk + lane_idx));
                    }
                    su_dst_weights_ptr[lane_idx] = value;
                }
                __syncwarp();
            }

            // Step B: Intra-node scale-up barrier (~15 us; internal local_grid_barrier flushes stores)
            comm::gpu_barrier<true, kNumScaleoutRanks, kNumScaleupRanks,
                              kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kHybridCombineTag0, true, true, true>(
                gin, workspace_layout.get_barrier_signals(), scaleout_rank_idx, scaleup_rank_idx, sm_idx, thread_idx,
                /* do_scaleout */ false, /* do_scaleup */ true);
            if (thread_idx == 0)
                ptx::fence_acq_rel_sys();
            __syncthreads();

            // Step C: Reduce this SM's remote (phase 0) or local (phase 1) tokens across all 32 warps/SM
            for (int idx = warp_idx; idx < sm_total_meta; idx += kNumWarps) {
                int c = 0;
                while (c + 1 < kNumChannelsPerSM and idx >= s_ch_psum[c + 1])
                    ++c;
                const int local_i = idx - s_ch_psum[c];
                const int ch = sm_idx * kNumChannelsPerSM + c;
                const int* meta_ptr = token_metadata_at_forward + ch * kMetaChanStride + local_i * kNumForwardMetadataDims;
                const int src_token_global_idx = __ldg(meta_ptr);
                const int src_rank_idx = src_token_global_idx / kNumMaxTokensPerRank;
                const int src_scaleout_rank_idx = src_rank_idx / kNumScaleupRanks;
                if ((src_scaleout_rank_idx == scaleout_rank_idx) != want_local)
                    continue;
                const int src_token_idx = src_token_global_idx % kNumMaxTokensPerRank;
                const int stored_src_scaleup_rank_idx = lane_idx < kNumTopk ? __ldg(meta_ptr + 2 + lane_idx) : -1;
                const int stored_src_slot_idx = lane_idx < kNumTopk ? __ldg(meta_ptr + 2 + kNumTopk + lane_idx) : -1;

                const auto reduce_valid_mask = ptx::gather(
                    ptx::deduplicate(stored_src_scaleup_rank_idx, lane_idx) and stored_src_scaleup_rank_idx >= 0);

                int stored_src_buffer_idx = 0;
                if constexpr (kUseScaleupRankLayout) {
                    stored_src_buffer_idx =
                        stored_src_scaleup_rank_idx * scaleup_buffer.num_max_tokens_per_rank + stored_src_slot_idx;
                } else {
                    const auto src_slot_idx = src_scaleout_rank_idx * kNumMaxTokensPerRank + src_token_idx;
                    stored_src_buffer_idx = stored_src_slot_idx == -1 ? -1 :
                        lane_idx * scaleup_buffer.num_max_tokens_per_rank + src_slot_idx;
                }

                int topk_slot_idx[kNumTokensInScaleupLayout];
                compute_topk_slots(
                    topk_slot_idx, reduce_valid_mask,
                    [=](const int& idx) { return ptx::exchange(stored_src_buffer_idx, idx); });

                int scaleout_recv_buffer_rank_idx;
                if constexpr (kUseScaleoutRankLayout) {
                    scaleout_recv_buffer_rank_idx = scaleout_rank_idx;
                } else {
                    scaleout_recv_buffer_rank_idx = ptx::get_master_lane_idx(ptx::gather(stored_src_scaleup_rank_idx >= 0));
                }
                const auto recv_token_buffer = scaleout_recv_buffer.get_rank_buffer(scaleout_recv_buffer_rank_idx).get_token_buffer(src_token_idx);
                const auto send_token_buffer = (src_scaleout_rank_idx == scaleout_rank_idx) ?
                    recv_token_buffer :
                    scaleout_send_buffer.get_token_buffer(get_flat_send_idx(src_scaleout_rank_idx, src_token_idx));

                if (__popc(reduce_valid_mask) == 1) {
                    musa_hybrid_combine_detail::warp_copy_hidden<kNumHiddenBytes, false>(
                        send_token_buffer.get_base_ptr(), get_su_src_hidden(topk_slot_idx[0]), lane_idx, true);
                } else {
                    constexpr int kUnrollFactor = get_max_unroll_factor<kHiddenVec, 2>();
                    combine_reduce<kHiddenVec, kUnrollFactor, 0, true>(
                        lane_idx, topk_slot_idx, static_cast<combine_vec_t*>(send_token_buffer.get_base_ptr()),
                        get_su_src_hidden,
                        [=]() { __syncwarp(); },
                        static_cast<combine_vec_t*>(nullptr), static_cast<combine_vec_t*>(nullptr),
                        true);
                }

                merge_su_topk_weights(send_token_buffer, stored_src_scaleup_rank_idx, stored_src_buffer_idx);
                __syncwarp();
            }

            if (su_phase == 0) {
                __syncthreads();
                if (thread_idx == 0) {
                    if constexpr (kSMCoalescedSO) {
                        issue_sm_rdma_slice();
                    } else {
                        // Sparse multi-node or N > K: one system fence per SM, then exact per-token PUTs on bounded QPs
                        __threadfence_system();
                        constexpr int kDataQPs = (kNumQPs > 9) ? 8 : ((kNumQPs > 1) ? (kNumQPs - 1) : 1);
                        const int put_qp = (kNumQPs > 1) ? (1 + (sm_idx % kDataQPs)) : 0;
                        const comm::NCCLGin put_gin(nccl_dev_comm, nccl_window, put_qp, NCCL_GIN_RESOURCE_SHARING_GPU);
                        int c = 0;
                        for (int idx = 0; idx < sm_total_meta; ++idx) {
                            while (c + 1 < kNumChannelsPerSM and idx >= s_ch_psum[c + 1])
                                ++c;
                            const int local_i = idx - s_ch_psum[c];
                            const int ch = sm_idx * kNumChannelsPerSM + c;
                            const int* meta_ptr = token_metadata_at_forward + ch * kMetaChanStride + local_i * kNumForwardMetadataDims;
                            const int src_token_global_idx = __ldg(meta_ptr);
                            const int src_scaleout_rank_idx = src_token_global_idx / (kNumMaxTokensPerRank * kNumScaleupRanks);
                            if (src_scaleout_rank_idx == scaleout_rank_idx)
                                continue;
                            const int src_token_idx = src_token_global_idx % kNumMaxTokensPerRank;
                            int recv_rank_slot = scaleout_rank_idx;
                            if constexpr (not kUseScaleoutRankLayout) {
                                for (int k = 0; k < kNumTopk; ++k) {
                                    if (__ldg(meta_ptr + 2 + k) >= 0) {
                                        recv_rank_slot = k;
                                        break;
                                    }
                                }
                            }
                            put_gin.put<ncclTeamTagRail>(
                                scaleout_recv_buffer.get_rank_buffer(recv_rank_slot).get_token_buffer(src_token_idx).get_base_ptr(),
                                scaleout_send_buffer.get_token_buffer(get_flat_send_idx(src_scaleout_rank_idx, src_token_idx)).get_base_ptr(),
                                token_layout.get_num_bytes<false>(),
                                src_scaleout_rank_idx,
                                ncclGinOptFlagsAggregateRequests);
                        }
                    }
                }
                __syncthreads();
            }
        }
    } else
    // Different warp roles
    if (warp_idx < kNumScaleupWarps) {
        EP_STATIC_ASSERT(kNumScaleupWarps % kNumChannelsPerSM == 0, "kNumScaleupWarps must be a multiple of kNumChannelsPerSM");
        constexpr int kScaleupWarpsPerChannel = kNumScaleupWarps / kNumChannelsPerSM;
        const int channel_idx = sm_idx * kNumChannelsPerSM + (warp_idx / kScaleupWarpsPerChannel);
        const int su_sub_idx = warp_idx % kScaleupWarpsPerChannel;
        const auto owns_peer = [&](int j) -> bool {
            return j < kNumScaleupRanks and (kScaleupWarpsPerChannel == 1 or (j % kScaleupWarpsPerChannel == su_sub_idx));
        };

        // Adjust registers
        if constexpr (kAdjustRegisters)
            ptx::warpgroup_reg_dealloc<kNumRegistersForScaleupWarps>();

        // Expanding send mode must not be backward
        if constexpr (kDoExpandedSend)
            EP_DEVICE_ASSERT(topk_weights == nullptr);

        // Tail issuer
        // `st.release.sys` is pretty slow, so do it by an interval
        int update_counter = 0;
        int stored_num_tokens_sent[kNumScaleupRanksPerLane] = {};
        int stored_old_num_tokens_sent[kNumScaleupRanksPerLane] = {};
        const auto tail_ptr = workspace_layout.get_channel_scaleup_tail_ptr(channel_idx, scaleup_rank_idx);
        const auto update_tails = [&](const bool& finish = false) {
            ++ update_counter;
            if (finish or update_counter == kNumScaleupUpdateInterval) {

                // Wait all TMA stores to finish (only needed when not using direct __stcs)
                if constexpr (not kAllowMultipleReduction)
                    ptx::tma_store_wait();
                __syncwarp();

                // Issue (each warp updates ONLY its owned disjoint scale-up peers)
                #pragma unroll
                for (int i = 0; i < kNumScaleupRanksPerLane; ++ i) {
                    if (const auto j = i * 32 + lane_idx; owns_peer(j)) {
                        if (stored_num_tokens_sent[i] != stored_old_num_tokens_sent[i]) {
                            ptx::st_release_sys(gin.get_sym_ptr<ncclTeamTagLsa>(tail_ptr, j), stored_num_tokens_sent[i]);
                            stored_old_num_tokens_sent[i] = stored_num_tokens_sent[i];
                        }
                    }
                }
                update_counter = 0;
            }
            __syncwarp();
        };

        // Shape of `channel_linked_list`: `[kNumChannels, kNumMaxTokensPerChannel + 1, kNumScaleupRanks]`
        // For dense multi-node hybrid, walk in reverse so remote tokens (appended after local by dispatch) go FIRST,
        // fully overlapping RDMA transmission with local token reduction!
        constexpr bool kReverseForOverlap = (kDenseScaleoutBatch and kAllowMultipleReduction and kNumMaxTokensPerRank > 512);
        int dst_scaleup_rank_idx = channel_idx + su_sub_idx;
        int stored_ll_idx[kNumScaleupRanksPerLane] = {}, stored_token_idx[kNumScaleupRanksPerLane] = {};
        if constexpr (kReverseForOverlap) {
            if (channel_idx < kNumMaxTokensPerRank) {
                #pragma unroll
                for (int i = 0; i < kNumScaleupRanksPerLane; ++ i) {
                    const auto j = i * 32 + lane_idx;
                    int len = 0;
                    if (owns_peer(j)) {
                        const int* base = channel_linked_list +
                            channel_idx * (kNumScaleoutRanks * kNumMaxTokensPerChannel + 1) * kNumScaleupRanks + j;
                        while (__ldg(base + len * kNumScaleupRanks) >= 0)
                            ++len;
                    }
                    stored_ll_idx[i] = len - 1;
                }
            }
        }
        // Two-phase scale-up decoupling for dense multi-node large combine (kSMCoalescedSO):
        // Phase 0 sends ONLY remote tokens across all owned peers (so ALL remote tokens finish in ~0.9ms
        // and fire RoCE RDMA immediately without waiting behind ANY local tokens!);
        // Phase 1 then sends all local tokens in parallel while RoCE transmits the ~58 MB over the wire!
        constexpr int kNumSuPhases = kSMCoalescedSO ? 2 : 1;
        constexpr int kMetadataStrideSu = 2 + kNumTopk;
        for (int su_phase = 0; su_phase < kNumSuPhases; ++su_phase) {
        #pragma unroll
        for (int i = 0; i < kNumScaleupRanksPerLane; ++ i)
            stored_token_idx[i] = -1;
        while (channel_idx < kNumMaxTokensPerRank) {
            // Load token indices in the list (in su_phase==0, mask out local tokens until Phase 1)
            #pragma unroll
            for (int i = 0; i < kNumScaleupRanksPerLane; ++ i) {
                const auto j = i * 32 + lane_idx;
                const bool valid_lane = owns_peer(j) and
                    (not kReverseForOverlap or stored_ll_idx[i] >= 0);
                int cand = valid_lane ?
                    __ldg(channel_linked_list +
                          channel_idx * (kNumScaleoutRanks * kNumMaxTokensPerChannel + 1) * kNumScaleupRanks +
                          stored_ll_idx[i] * kNumScaleupRanks + j) : -1;
                if constexpr (kSMCoalescedSO) {
                    if (su_phase == 0 and cand >= 0) {
                        const int gidx = __ldg(src_metadata + cand * kMetadataStrideSu + 0);
                        const int so = gidx / (kNumMaxTokensPerRank * kNumScaleupRanks);
                        if (so == scaleout_rank_idx)
                            cand = -1;
                    }
                }
                stored_token_idx[i] = cand;
            }
            __syncwarp();

            // Check whether all ranks are finished in this phase
            bool exited = true;
            #pragma unroll
            for (int i = 0; i < kNumScaleupRanksPerLane; ++ i)
                exited &= ptx::all(stored_token_idx[i] < 0);
            if (exited)
                break;

            // Process tokens for all ranks together using bitmask to skip inactive ranks
            EP_STATIC_ASSERT(kNumScaleupRanks <= 64, "Too many scale-up ranks for 64-bit mask");
            using mask_t = std::conditional_t<(kNumScaleupRanks <= 32), uint32_t, uint64_t>;
            mask_t wip_mask = 0;
            #pragma unroll
            for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                wip_mask |= static_cast<mask_t>(ptx::gather(stored_token_idx[j] >= 0)) << (j * 32);
            while (wip_mask) {
                // Find next active rank after `dst_scaleup_rank_idx` (round-robin)
                const auto start = (dst_scaleup_rank_idx + 1) % kNumScaleupRanks;
                const auto hi_mask = (wip_mask >> start) << start;
                dst_scaleup_rank_idx = hi_mask ? ptx::ffs(hi_mask) : ptx::ffs(wip_mask);
                wip_mask ^= static_cast<mask_t>(1) << dst_scaleup_rank_idx;

                // Exchange token index from the owning lane using static partition iteration
                int token_idx = -1;
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                    const auto src_lane_idx = dst_scaleup_rank_idx - j * 32;
                    token_idx = src_lane_idx == lane_idx ? stored_token_idx[j] : token_idx;
                }
                token_idx = ptx::exchange(token_idx, dst_scaleup_rank_idx % 32);

                // Get source metadata and decide the destination buffer
                constexpr int kMetadataStride = 2 + kNumTopk;
                const auto src_global_token_idx = __ldg(src_metadata + token_idx * kMetadataStride + 0);
                const auto src_token_idx = src_global_token_idx % kNumMaxTokensPerRank;
                const auto src_scaleout_rank_idx = src_global_token_idx / (kNumMaxTokensPerRank * kNumScaleupRanks);
                const int meta1 = __ldg(src_metadata + token_idx * kMetadataStride + 1);
                void* su_dst_hidden_ptr = nullptr;
                float* su_dst_weights_ptr = nullptr;
                resolve_su_dst_ptrs(meta1, src_scaleout_rank_idx, src_token_idx, dst_scaleup_rank_idx,
                                    su_dst_hidden_ptr, su_dst_weights_ptr);

                // Some checks
                EP_STATIC_ASSERT(kHidden % (32 * sizeof(int4) / sizeof(nv_bfloat16)) == 0, "Invalid hidden");

                // Read source indices for expand mode
                int stored_topk_slot_idx = -1;
                if constexpr (kUseExpandedLayout) {
                    if (lane_idx < kNumTopk)
                        stored_topk_slot_idx = __ldg(src_metadata + token_idx * kMetadataStride + (2 + lane_idx));
                    __syncwarp();
                }

                // 3 cases:
                //  - no-expand, expand + no-reduce
                //  - expand + reduce
                //  - expand + send all
                auto reduce_valid_mask = ptx::gather(stored_topk_slot_idx >= 0);
                auto no_local_reduce = not kUseExpandedLayout or (kAllowMultipleReduction and __popc(reduce_valid_mask) == 1);
                if (no_local_reduce) {
                    int token_idx_in_tensor = token_idx;
                    if constexpr (kUseExpandedLayout)
                        token_idx_in_tensor = ptx::exchange(stored_topk_slot_idx, ptx::get_master_lane_idx(reduce_valid_mask));

                    // Direct 32-lane streaming store straight from x to peer scaleup_buffer (zero SMEM/TME!)
                    musa_hybrid_combine_detail::warp_copy_hidden<kNumHiddenBytes, true>(
                        su_dst_hidden_ptr,
                        math::advance_ptr(x, static_cast<int64_t>(token_idx_in_tensor) * kNumHiddenBytes),
                        lane_idx, dst_scaleup_rank_idx != scaleup_rank_idx);
                    __syncwarp();
                } else if constexpr (kAllowMultipleReduction) {
                    // Direct local reduction straight into peer scaleup_buffer via __stcs (zero SMEM/TME!)
                    int topk_slot_idx[kNumTopk];
                    compute_topk_slots(
                        topk_slot_idx, reduce_valid_mask,
                        [=](const int& idx) {
                            return ptx::exchange(stored_topk_slot_idx, idx);
                        }
                    );

                    constexpr int kUnrollFactor = get_max_unroll_factor<kHiddenVec, 4>();
                    combine_reduce<kHiddenVec, kUnrollFactor, 0, true>(
                        lane_idx, topk_slot_idx, static_cast<combine_vec_t*>(su_dst_hidden_ptr),
                        /* Get source base */ [=](const int& slot_idx) {
                            return math::advance_ptr<combine_vec_t>(
                                x, slot_idx * static_cast<int64_t>(kNumHiddenBytes));
                        },
                        /* Wait buffer release */ [=]() { __syncwarp(); },
                        static_cast<combine_vec_t*>(nullptr), static_cast<combine_vec_t*>(nullptr),
                        dst_scaleup_rank_idx != scaleup_rank_idx
                    );
                    __syncwarp();
                } else {
                    // No local reduction, send all data (expanded send)
                    #pragma unroll
                    for (int k = 0; k < kNumTopk; ++ k) {
                        int topk_slot_idx = ptx::exchange(stored_topk_slot_idx, k);
                        if (topk_slot_idx < 0)
                            continue;

                        if (ptx::elect_one_sync()) {
                            // Load
                            const auto load_ptr = math::advance_ptr(x, static_cast<int64_t>(kDoExpandedSend ? topk_slot_idx : token_idx) * kNumHiddenBytes);
                            ptx::hybrid_smem_reuse_wait();
                            ptx::hybrid_load_1d<true>(tma_buffer.get_base_ptr(), load_ptr, mbarrier_ptr, kNumHiddenBytes);
                            ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, kNumHiddenBytes);
                            ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
                            // NOTES: We don't need to care about `topk_weights` since we are in expand mode
#if !(USE_MUSA && EP_HYBRID_MUSA_TME)
                            const auto dst_token_buffer = scaleup_buffer
                                .get_rank_buffer(k)
                                .get_token_buffer(src_scaleout_rank_idx * kNumMaxTokensPerRank + src_token_idx);
                            ptx::hybrid_store_1d(
                                gin.get_sym_ptr<ncclTeamTagLsa>(dst_token_buffer.get_base_ptr(), dst_scaleup_rank_idx),
                                tma_buffer.get_base_ptr(), token_layout.get_num_bytes<false>(),
                                dst_scaleup_rank_idx == scaleup_rank_idx);
                            ptx::tma_store_commit();
#endif
                        }
                        __syncwarp();
#if USE_MUSA && EP_HYBRID_MUSA_TME
                        const auto dst_token_buffer = scaleup_buffer
                            .get_rank_buffer(k)
                            .get_token_buffer(src_scaleout_rank_idx * kNumMaxTokensPerRank + src_token_idx);
                        ptx::hybrid_store_1d_warp<true, false>(
                            gin.get_sym_ptr<ncclTeamTagLsa>(dst_token_buffer.get_base_ptr(), dst_scaleup_rank_idx),
                            tma_buffer.get_base_ptr(), token_layout.get_num_bytes<false>(),
                            dst_scaleup_rank_idx == scaleup_rank_idx, lane_idx);
                        if (ptx::elect_one_sync())
                            ptx::tma_store_commit();
                        __syncwarp();
#endif
                    }
                }

                // Write topk_weights directly (hidden payload already written directly above)
                if constexpr (not kDoExpandedSend) {
                    if (topk_weights != nullptr and lane_idx < kNumTopk) {
                        float value = 0;
                        if constexpr (kUseExpandedLayout) {
                            if (stored_topk_slot_idx >= 0)
                                value = __ldg(topk_weights + stored_topk_slot_idx);
                        } else {
                            value = __ldg(topk_weights + (token_idx * kNumTopk + lane_idx));
                        }
                        su_dst_weights_ptr[lane_idx] = value;
                    }
                }
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                    stored_num_tokens_sent[j] += (j * 32 + lane_idx) == dst_scaleup_rank_idx;
                __syncwarp();
            }

            // Update the tails together
            // NOTES: TMA wait is inside
            update_tails();

            // Move linked list
            #pragma unroll
            for (int i = 0; i < kNumScaleupRanksPerLane; ++ i)
                stored_ll_idx[i] += kReverseForOverlap ? -(stored_token_idx[i] >= 0) : (stored_token_idx[i] >= 0);
        }

        // Flush tails at the end of each phase (critical: Phase 0 must publish all remote tails immediately!)
        if (channel_idx < kNumMaxTokensPerRank)
            update_tails(true);
        if constexpr (kSMCoalescedSO) {
            if (su_phase == 0)
                __syncthreads();
        }
        }
    } else {
        const auto forward_warp_idx = warp_idx - kNumScaleupWarps;
        const auto channel_idx = sm_idx * kNumChannelsPerSM + forward_warp_idx;

        // Adjust registers
        if constexpr (kAdjustRegisters)
            ptx::warpgroup_reg_alloc<kNumRegistersForForwardWarps>();

        constexpr bool kSingleShotSmallSO = (kDenseScaleoutBatch and kAllowMultipleReduction and kUseScaleoutRankLayout and kNumMaxTokensPerRank <= 512);
        constexpr bool kFlatSendBuffer = kSingleShotSmallSO or kSMCoalescedSO;
        // Shift into the right buffer (keep flat indexing for single-shot small or SM-coalesced dense multi-node combine)
        if constexpr (not kFlatSendBuffer)
            scaleout_send_buffer = scaleout_send_buffer.get_channel_buffer<kNumScaleoutRanks * kNumMaxTokensPerChannel>(channel_idx);

        // Shape of `token_metadata_at_forward`: `[kNumChannels, kNumScaleoutRanks * kNumMaxTokensPerChannel + 1, kNumForwardMetadataDims]`
        constexpr int kNumForwardMetadataDims = 2 + kNumTopk * 2;
        token_metadata_at_forward += channel_idx * ((kNumScaleoutRanks * kNumMaxTokensPerChannel + 1) * kNumForwardMetadataDims);

        // Overlap TMA stores and reduction, coalescing contiguous remote tokens into batched RDMA PUTs
        int batch_scaleout_rank_idx = -1;
        int batch_recv_rank_idx = -1;
        int batch_last_tok = -1;
        int batch_last_i = -1;
        int batch_count = 0;
        void* batch_recv_ptr = nullptr;
        void* batch_send_ptr = nullptr;
        bool has_pending_tma = false;
        const auto flush_rdma_batch = [&]() {
            if (batch_count > 0 and ptx::elect_one_sync()) {
                if (has_pending_tma) {
                    ptx::tma_store_wait();
                    has_pending_tma = false;
                }
                gin.put<ncclTeamTagRail>(
                    batch_recv_ptr,
                    batch_send_ptr,
                    token_layout.get_num_bytes<false>() * static_cast<size_t>(batch_count),
                    batch_scaleout_rank_idx,
                    0
                );
            }
            batch_count = 0;
            batch_scaleout_rank_idx = -1;
            __syncwarp();
        };
        const auto flush_last_tma_and_issue_rdma = [&]() {
            if (has_pending_tma and ptx::elect_one_sync()) {
                ptx::tma_store_wait();
                has_pending_tma = false;
            }
            __syncwarp();
        };

        // Full-SM contiguous GIN RAIL PUT helper for dense multi-node large combine fallback (kSMCoalescedSO and not kBulkSync2Phase):
        // All forward warps sync after Phase 0 remote tokens and issue one SM-level PUT before releasing Phase 1 local tokens.
        bool sm_rdma_sent = false;
        const auto issue_sm_rdma_put = [&]() {
            if constexpr (kSMCoalescedSO) {
                if (sm_rdma_sent)
                    return;
                sm_rdma_sent = true;
                ptx::named_barrier<kNumForwardWarps * 32>(kForwardBarrierIndex0);
                if (forward_warp_idx == 0 and lane_idx == 0)
                    issue_sm_rdma_slice();
                // Release scale-up warps into Phase 1 (local tokens) now that the SM remote RDMA PUT is in flight.
                __syncthreads();
            }
        };

        // Replay the dispatch (reverse order for dense multi-node large combine so remote tokens launch RDMA first!)
        constexpr bool kReverseForOverlap = (kDenseScaleoutBatch and kAllowMultipleReduction and kNumMaxTokensPerRank > 512);
        int num_fwd_entries = 0;
        if constexpr (kReverseForOverlap) {
            if (channel_idx < kNumMaxTokensPerRank) {
                if (lane_idx == 0) {
                    while (__ldg(token_metadata_at_forward + num_fwd_entries * kNumForwardMetadataDims) >= 0)
                        ++num_fwd_entries;
                }
                num_fwd_entries = ptx::exchange(num_fwd_entries, 0);
            }
        }
        int stored_num_tokens_recv[kNumScaleupRanksPerLane] = {}, stored_cached_scaleup_tail[kNumScaleupRanksPerLane] = {};
        for (int step_i = 0; channel_idx < kNumMaxTokensPerRank; ++ step_i) {
            if constexpr (kReverseForOverlap) {
                if (step_i >= num_fwd_entries)
                    break;
            }
            const int i = kReverseForOverlap ? (num_fwd_entries - 1 - step_i) : step_i;
            const auto src_token_global_idx = __ldg(token_metadata_at_forward + i * kNumForwardMetadataDims);
            const auto is_token_last_in_chunk = __ldg(token_metadata_at_forward + i * kNumForwardMetadataDims + 1);
            const auto src_rank_idx = src_token_global_idx / kNumMaxTokensPerRank;
            const auto src_scaleout_rank_idx = src_rank_idx / kNumScaleupRanks;
            const auto src_token_idx = src_token_global_idx % kNumMaxTokensPerRank;
            auto stored_src_scaleup_rank_idx = lane_idx < kNumTopk ?
                __ldg(token_metadata_at_forward + i * kNumForwardMetadataDims + 2 + lane_idx) : -1;
            auto stored_src_slot_idx = lane_idx < kNumTopk ?
                __ldg(token_metadata_at_forward + i * kNumForwardMetadataDims + 2 + kNumTopk + lane_idx) : -1;
            if (src_token_global_idx < 0)
                break;
            if constexpr (kSMCoalescedSO) {
                // Transition from remote tokens to local tokens -> fire SM-level ~1 MiB RDMA PUT now!
                if (src_scaleout_rank_idx == scaleout_rank_idx)
                    issue_sm_rdma_put();
            }

            // Scaleup rank mask
            EP_STATIC_ASSERT(kNumScaleupRanks <= 64, "Too many scale-up peers");
            using mask_t = std::conditional_t<kNumScaleupRanks <= 32, unsigned, unsigned long long>;
            const auto scaleup_mask = ptx::reduce_or(
                stored_src_scaleup_rank_idx >= 0 ?
                (mask_t(1) << stored_src_scaleup_rank_idx) : mask_t(0));
            bool stored_is_scaleup_rank_needed[kNumScaleupRanksPerLane];
            #pragma unroll
            for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                stored_is_scaleup_rank_needed[j] = (scaleup_mask >> (j * 32 + lane_idx)) & 1;

            bool refreshed_scaleup_tails = false;
            // Wait all tails to arrive
            comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
                bool arrived = true;
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                    arrived &= not stored_is_scaleup_rank_needed[j] or stored_num_tokens_recv[j] < stored_cached_scaleup_tail[j];
                if (ptx::all(arrived))
                    return true;

                refreshed_scaleup_tails = true;
                // Reload cached
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                    const auto k = j * 32 + lane_idx;
                    stored_cached_scaleup_tail[j] = j < (kNumScaleupRanksPerLane - 1) or k < kNumScaleupRanks ?
                        ptx::ld_acquire_sys(workspace_layout.get_channel_scaleup_tail_ptr(channel_idx, k)) : -1;
                }

                {
                    bool arrived_now = true;
                    #pragma unroll
                    for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                        arrived_now &= not stored_is_scaleup_rank_needed[j] or stored_num_tokens_recv[j] < stored_cached_scaleup_tail[j];
                    if (ptx::all(arrived_now))
                        return true;
                }
                {
                    const auto _t = clock64();
                    while (clock64() - _t < 64) {}
                }

                // Timeout
                if (is_last_check) {
                    #pragma unroll
                    for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                        printf("DeepEP combine (scale-up wait) timeout, scale-out: %d/%d, scale-up: %d/%d, "
                               "channel: %d, lane: %d, recv: %d, tail: %d (wait=%d)\n",
                               scaleout_rank_idx, kNumScaleoutRanks, scaleup_rank_idx, kNumScaleupRanks,
                               channel_idx, j * 32 + lane_idx,
                               stored_num_tokens_recv[j],
                               stored_cached_scaleup_tail[j],
                               stored_is_scaleup_rank_needed[j]);
                    }
                }
                return false;
            });

#if USE_MUSA
            if (refreshed_scaleup_tails) {
                __musa_fence_acq();
                __syncwarp();
            }
#endif

            // Increase received count
            #pragma unroll
            for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                stored_num_tokens_recv[j] += static_cast<int>(stored_is_scaleup_rank_needed[j]);

            if constexpr (not kAllowMultipleReduction) {
                // Cases where multiple reduction is disabled. We need to forward all data from scaleup peers to scaleout peers
                // TODO: Let scale-up warps directly put data into `send_buffer`?
                const auto src_slot_idx = src_scaleout_rank_idx * kNumMaxTokensPerRank + src_token_idx;
                auto topk_valid_mask = kUseExpandedLayout ?
                    ptx::gather(stored_src_scaleup_rank_idx >= 0) :
                    ptx::gather(ptx::deduplicate(stored_src_scaleup_rank_idx, lane_idx) and stored_src_scaleup_rank_idx >= 0);  // Deduplicate w.r.t. scaleup rank index if expanded mode is disabled
                if (ptx::elect_one_sync()) {
                    #pragma unroll
                    for (int k = 0; k < kNumTopk; ++ k) {
                        if ((topk_valid_mask & (1u << k)) == 0u)
                            continue;

                        // Issue TMA load, and wait
                        ptx::hybrid_load_1d(
                            tma_buffer.get_base_ptr(), scaleup_buffer.get_rank_buffer(k).get_token_buffer(src_slot_idx).get_base_ptr(),
                            mbarrier_ptr, token_layout.get_num_bytes<false>());
                        ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, token_layout.get_num_bytes<false>());
                        ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);

                        // Issue TMA store, and wait
                        const auto recv_buffer_ptr = scaleout_recv_buffer.get_rank_buffer(k).get_token_buffer(src_token_idx).get_base_ptr();
                        const auto send_buffer_ptr = src_scaleout_rank_idx == scaleout_rank_idx ?
                            recv_buffer_ptr : scaleout_send_buffer.get_rank_buffer(k).get_token_buffer(i).get_base_ptr();
                        ptx::hybrid_store_1d(send_buffer_ptr, tma_buffer.get_base_ptr(), token_layout.get_num_bytes<false>(), true);
                        ptx::tma_store_commit();
                        ptx::tma_store_wait();

                        // Issue IBGDA
                        topk_valid_mask ^= 1u << k;
                        if (src_scaleout_rank_idx != scaleout_rank_idx) {
                            gin.put<ncclTeamTagRail>(
                                recv_buffer_ptr,
                                send_buffer_ptr,
                                token_layout.get_num_bytes<false>(),
                                src_scaleout_rank_idx,
                                topk_valid_mask == 0 and is_token_last_in_chunk ? 0 : ncclGinOptFlagsAggregateRequests
                            );
                        }
                    }
                }
                __syncwarp();
            } else {
                // NOTES: we must do deduplicate and only add once from one rank
                auto reduce_valid_mask = ptx::gather(
                    ptx::deduplicate(stored_src_scaleup_rank_idx, lane_idx) and stored_src_scaleup_rank_idx >= 0);

                // Calculate the source buffer index
                int stored_src_buffer_idx = 0;
                if constexpr (kUseScaleupRankLayout) {
                    stored_src_buffer_idx =
                        stored_src_scaleup_rank_idx * scaleup_buffer.num_max_tokens_per_rank + stored_src_slot_idx;
                } else {
                    const auto src_slot_idx = src_scaleout_rank_idx * kNumMaxTokensPerRank + src_token_idx;
                    stored_src_buffer_idx = stored_src_slot_idx == -1 ? -1 :
                        lane_idx * scaleup_buffer.num_max_tokens_per_rank + src_slot_idx;
                }

                // Preprocess top-k indices
                int topk_slot_idx[kNumTokensInScaleupLayout];
                compute_topk_slots(
                    topk_slot_idx, reduce_valid_mask,
                    [=](const int& idx) {
                        return ptx::exchange(stored_src_buffer_idx, idx);
                    }
                );

                int scaleout_recv_buffer_rank_idx;
                if constexpr (kUseScaleoutRankLayout) {
                    scaleout_recv_buffer_rank_idx = scaleout_rank_idx;
                } else {
                    const int src_topk_idx = ptx::get_master_lane_idx(ptx::gather(stored_src_scaleup_rank_idx >= 0));
                    scaleout_recv_buffer_rank_idx = src_topk_idx;
                }
                const auto recv_token_buffer = scaleout_recv_buffer.get_rank_buffer(scaleout_recv_buffer_rank_idx).get_token_buffer(src_token_idx);
                const auto send_token_buffer = src_scaleout_rank_idx == scaleout_rank_idx ?
                    recv_token_buffer :
                    scaleout_send_buffer.get_token_buffer(kFlatSendBuffer ? get_flat_send_idx(src_scaleout_rank_idx, src_token_idx) : i);

                // Direct 32-lane reduction straight into send_token_buffer with streaming stores (avoids L2 RFO)
                if (__popc(reduce_valid_mask) == 1) {
                    musa_hybrid_combine_detail::warp_copy_hidden<kNumHiddenBytes, true>(
                        send_token_buffer.get_base_ptr(), get_su_src_hidden(topk_slot_idx[0]), lane_idx, true);
                } else {
                    constexpr int kUnrollFactor = get_max_unroll_factor<kHiddenVec, 4>();
                    combine_reduce<kHiddenVec, kUnrollFactor, 0, true>(
                        lane_idx, topk_slot_idx, static_cast<combine_vec_t*>(send_token_buffer.get_base_ptr()),
                        get_su_src_hidden,
                        [=]() { __syncwarp(); },
                        static_cast<combine_vec_t*>(nullptr), static_cast<combine_vec_t*>(nullptr),
                        true
                    );
                }

                // Merge topk weights directly into send_token_buffer
                merge_su_topk_weights(send_token_buffer, stored_src_scaleup_rank_idx, stored_src_buffer_idx);
                __syncwarp();

                // Record or coalesce RDMA PUT (skipped in kSingleShotSmallSO and kSMCoalescedSO)
                has_pending_tma = true;
                if constexpr (not kFlatSendBuffer) {
                    if (src_scaleout_rank_idx != scaleout_rank_idx) {
                        constexpr int kStepDir = kReverseForOverlap ? -1 : 1;
                        const bool can_extend = (batch_count > 0) and
                            (batch_scaleout_rank_idx == src_scaleout_rank_idx) and
                            (batch_recv_rank_idx == scaleout_recv_buffer_rank_idx) and
                            (src_token_idx == batch_last_tok + kStepDir) and
                            (i == batch_last_i + kStepDir) and
                            (batch_count < 10);
                        if (can_extend) {
                            batch_last_tok = src_token_idx;
                            batch_last_i = i;
                            batch_count += 1;
                            if constexpr (kReverseForOverlap) {
                                batch_recv_ptr = recv_token_buffer.get_base_ptr();
                                batch_send_ptr = send_token_buffer.get_base_ptr();
                            }
                        } else {
                            flush_rdma_batch();
                            batch_scaleout_rank_idx = src_scaleout_rank_idx;
                            batch_recv_rank_idx = scaleout_recv_buffer_rank_idx;
                            batch_last_tok = src_token_idx;
                            batch_last_i = i;
                            batch_count = 1;
                            batch_recv_ptr = recv_token_buffer.get_base_ptr();
                            batch_send_ptr = send_token_buffer.get_base_ptr();
                        }
                        if (batch_count >= 10)
                            flush_rdma_batch();
                    } else if (batch_count > 0) {
                        flush_rdma_batch();
                    }
                }
            }
        }

        // Ensure SM-level RDMA PUT fired even if a channel had zero local tokens
        if constexpr (kSMCoalescedSO)
            issue_sm_rdma_put();

        // Issue any remaining coalesced RDMA batch
        if constexpr (kAllowMultipleReduction) {
            flush_rdma_batch();
            flush_last_tma_and_issue_rdma();
        }

        // Clean scaleup tails
        if (channel_idx < kNumMaxTokensPerRank) {
        #pragma unroll
        for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
            const auto k = j * 32 + lane_idx;
            if (j < (kNumScaleupRanksPerLane - 1) or k < kNumScaleupRanks)
                *workspace_layout.get_channel_scaleup_tail_ptr(channel_idx, k) = 0;
        }
        }
        __syncwarp();

    }

    if constexpr (kBulkSync2Phase or kSMCoalescedSO) {
        // Bulk-sync (dense & sparse) and dense warp-specialized paths all bound data QPs to [1..min(8, kNumQPs-1)].
        constexpr int kUsedQPs = (kNumQPs > 9) ? 9 : kNumQPs;
        comm::gpu_barrier<true, kNumScaleoutRanks, kNumScaleupRanks,
                          kNumSMs, kNumThreads, kUsedQPs, kNumTimeoutCycles, comm::kHybridCombineTag1, true, true, false>(
            gin, workspace_layout.get_barrier_signals(), scaleout_rank_idx, scaleup_rank_idx, sm_idx, thread_idx,
            /* do_scaleout */ true, /* do_scaleup */ false);
    } else if constexpr (kDenseScaleoutBatch and kAllowMultipleReduction and kUseScaleoutRankLayout and kNumMaxTokensPerRank <= 512) {
        // Single-shot Fused PUT+Signal over the rail per remote peer (dense small-T)
        comm::local_grid_barrier<kNumTimeoutCycles>(workspace_layout.get_barrier_signals());
        if (sm_idx == 0 and thread_idx == 0) {
            const comm::NCCLGin rail_gin(nccl_dev_comm, nccl_window, 0, NCCL_GIN_RESOURCE_SHARING_CTA);
            const size_t total_bytes = static_cast<size_t>(kNumMaxTokensPerRank) * token_layout.get_num_bytes<false>();
            #pragma unroll
            for (int off = 1; off < kNumScaleoutRanks; ++off) {
                const int r = (scaleout_rank_idx + off) % kNumScaleoutRanks;
                rail_gin.put<ncclTeamTagRail>(
                    scaleout_recv_buffer.get_rank_buffer(scaleout_rank_idx).get_token_buffer(0).get_base_ptr(),
                    scaleout_send_buffer.get_token_buffer(get_flat_send_idx(r, 0)).get_base_ptr(),
                    total_bytes, r, 0,
                    ncclGin_SignalInc{static_cast<ncclGinSignal_t>(scaleout_rank_idx)});
            }
            #pragma unroll
            for (int off = 1; off < kNumScaleoutRanks; ++off) {
                const int r = (scaleout_rank_idx + off) % kNumScaleoutRanks;
                rail_gin.wait_signal<ncclTeamTagRail, kNumTimeoutCycles>(r, scaleout_rank_idx);
            }
        }
        comm::local_grid_barrier<kNumTimeoutCycles>(workspace_layout.get_barrier_signals());
    } else {
        // Single grid-wide scale-out rail barrier replaces 224 per-channel RDMA flushes/atomics
        comm::gpu_barrier<true, kNumScaleoutRanks, kNumScaleupRanks,
                          kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kHybridCombineTag1, true, true, false>(
            gin, workspace_layout.get_barrier_signals(), scaleout_rank_idx, scaleup_rank_idx, sm_idx, thread_idx,
            /* do_scaleout */ true, /* do_scaleup */ false);
    }
#else

    // Utils
    const auto sm_idx = static_cast<int>(blockIdx.x);
    const auto thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = ptx::get_warp_idx();
    const auto lane_idx = ptx::get_lane_idx();
    constexpr bool kDoExpandedSend = not kAllowMultipleReduction and kUseExpandedLayout;

    // Combine vector type selection
    using combine_vec_t = typename CombineVecTraits<kNumHiddenBytes>::vec_t;
    constexpr int kHiddenVec = kNumHiddenBytes / sizeof(combine_vec_t);

    // Workspaces
    const auto workspace_layout = layout::EPWorkspaceLayout(workspace, kNumScaleoutRanks, kNumScaleupRanks, kNumExperts);

    // We should assign the real number of received tokens if without CPU sync
    if (num_reduced_tokens == kNumMaxTokensPerRank * kNumRanks)
        num_reduced_tokens = __ldg(psum_num_recv_tokens_per_scaleup_rank + kNumScaleupRanks - 1);

    // Token layouts
    const auto token_layout = layout::TokenLayout(kNumHiddenBytes, 0, kNumTopk, false);

    // TMA buffers
    extern __shared__ __align__(kNumTMAAlignmentBytes) int8_t smem[];
    const auto tma_buffer = layout::BufferLayout<true>(
        token_layout, kNumWarps, 1, smem).get_rank_buffer(warp_idx).get_token_buffer(0);

    // All the buffer layouts
    auto scaleup_buffer = layout::BufferLayout<false>(
        token_layout, kNumTokensInScaleupLayout, kNumScaleoutRanks * kNumMaxTokensPerRank,
        buffer);
    auto scaleout_recv_buffer = layout::BufferLayout<false>(
        token_layout, kNumTokensInScaleoutLayout, kNumMaxTokensPerRank,
        scaleup_buffer.get_buffer_end_ptr());
    auto scaleout_send_buffer = layout::BufferLayout<false>(
        token_layout, kAllowMultipleReduction ? 1 : kNumTopk, kNumChannels * (kNumScaleoutRanks * kNumMaxTokensPerChannel),
        scaleout_recv_buffer.get_buffer_end_ptr());

    // Init TMA for scale-up and forward warps
    ptx::arrival_phase phase = 0;
    const auto mbarrier_ptr = tma_buffer.get_mbarrier_ptr();
    if (ptx::elect_one_sync())
        ptx::mbarrier_init_with_fence(mbarrier_ptr, 1);
    __syncwarp();

    // NCCL Gin handle
    // Each warp is a channel
    const auto [qp_idx, sharing_mode] =
        comm::get_qp_mode<kNumSMs, kNumQPs, kNumChannelsPerSM>(sm_idx, warp_idx % kNumChannelsPerSM);
    const auto gin = comm::NCCLGin(nccl_dev_comm, nccl_window, qp_idx, sharing_mode);

    // Global parallel barriers for scale-out subteam and scale-up subteam
    // NOTES: this barrier needs a grid sync, as there are channel scale-up tail cleaning before
    comm::gpu_barrier<true, kNumScaleoutRanks, kNumScaleupRanks,
                      kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kHybridCombineTag0, false, true, true>(
        gin, workspace_layout.get_barrier_signals(), scaleout_rank_idx, scaleup_rank_idx, sm_idx, thread_idx);

    // Adjust register count at certain cases
    // TODO: support more cases, or try to make channel count more aligned
    const bool kAdjustRegisters = (kNumChannelsPerSM == 4 or kNumChannelsPerSM == 8) and not kUseExpandedLayout;
    constexpr int kNumRegistersForScaleupWarps = 40;
    constexpr int kNumRegistersForForwardWarps = 256 - kNumRegistersForScaleupWarps;

    // Different warp roles
    if (warp_idx < kNumScaleupWarps) {
        const auto channel_idx = sm_idx * kNumChannelsPerSM + warp_idx;

        // Adjust registers
        if constexpr (kAdjustRegisters)
            ptx::warpgroup_reg_realloc<kNumRegistersForScaleupWarps, kNumThreads>();

        // Shift into the right buffer if using rank layout
        if constexpr (kUseScaleupRankLayout)
            scaleup_buffer = scaleup_buffer.get_rank_buffer(scaleup_rank_idx);

        // Expanding send mode must not be backward
        if constexpr (kDoExpandedSend)
            EP_DEVICE_ASSERT(topk_weights == nullptr);

        // Tail issuer
        // `st.release.sys` is pretty slow, so do it by an interval
        int update_counter = 0;
        int stored_num_tokens_sent[kNumScaleupRanksPerLane] = {};
        int stored_old_num_tokens_sent[kNumScaleupRanksPerLane] = {};
        const auto tail_ptr = workspace_layout.get_channel_scaleup_tail_ptr(channel_idx, scaleup_rank_idx);
        const auto update_tails = [&](const bool& finish = false) {
            ++ update_counter;
            if (finish or update_counter == kNumScaleupUpdateInterval) {
                // Wait all TMA stores to finish
                ptx::tma_store_wait();
                __syncwarp();

                // Issue
                #pragma unroll
                for (int i = 0; i < kNumScaleupRanksPerLane; ++ i) {
                    if (const auto j = i * 32 + lane_idx; i < (kNumScaleupRanksPerLane - 1) or j < kNumScaleupRanks) {
                        // NOTES: save some traffic with `stored_old_num_tokens_sent`
                        // Also, we cannot rewrite a finished slot, if the peer is going to clean it
                        if (stored_num_tokens_sent[i] != stored_old_num_tokens_sent[i])
                            ptx::st_release_sys(gin.get_sym_ptr<ncclTeamTagLsa>(tail_ptr, j), stored_num_tokens_sent[i]);
                        stored_old_num_tokens_sent[i] = stored_num_tokens_sent[i];
                    }
                }
                update_counter = 0;
            }
            __syncwarp();
        };

        // Shape of `channel_linked_list`: `[kNumChannels, kNumMaxTokensPerChannel + 1, kNumScaleupRanks]`
        // Iterate until all scale-up peers finish
        int dst_scaleup_rank_idx = channel_idx;
        int stored_ll_idx[kNumScaleupRanksPerLane] = {}, stored_token_idx[kNumScaleupRanksPerLane] = {};
        #pragma unroll
        for (int i = 0; i < kNumScaleupRanksPerLane; ++ i)
            stored_token_idx[i] = -1;
        while (true) {
            // Load token indices in the list
            #pragma unroll
            for (int i = 0; i < kNumScaleupRanksPerLane; ++ i) {
                const auto j = i * 32 + lane_idx;
                stored_token_idx[i] = i < (kNumScaleupRanksPerLane - 1) or j < kNumScaleupRanks ?
                    __ldg(channel_linked_list +
                          channel_idx * (kNumScaleoutRanks * kNumMaxTokensPerChannel + 1) * kNumScaleupRanks +
                          stored_ll_idx[i] * kNumScaleupRanks + j) : -1;
            }
            __syncwarp();

            // Check whether all ranks are finished
            bool exited = true;
            #pragma unroll
            for (int i = 0; i < kNumScaleupRanksPerLane; ++ i)
                exited &= ptx::all(stored_token_idx[i] < 0);
            if (exited)
                break;

            // Process tokens for all ranks together using bitmask to skip inactive ranks
            EP_STATIC_ASSERT(kNumScaleupRanks <= 64, "Too many scale-up ranks for 64-bit mask");
            using mask_t = std::conditional_t<(kNumScaleupRanks <= 32), uint32_t, uint64_t>;
            mask_t wip_mask = 0;
            #pragma unroll
            for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                wip_mask |= static_cast<mask_t>(ptx::gather(stored_token_idx[j] >= 0)) << (j * 32);
            while (wip_mask) {
                // Find next active rank after `dst_scaleup_rank_idx` (round-robin)
                const auto start = (dst_scaleup_rank_idx + 1) % kNumScaleupRanks;
                const auto hi_mask = (wip_mask >> start) << start;
                dst_scaleup_rank_idx = hi_mask ? ptx::ffs(hi_mask) : ptx::ffs(wip_mask);
                wip_mask ^= static_cast<mask_t>(1) << dst_scaleup_rank_idx;

                // Exchange token index from the owning lane using static partition iteration
                int token_idx = -1;
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                    const auto src_lane_idx = dst_scaleup_rank_idx - j * 32;
                    token_idx = src_lane_idx == lane_idx ? stored_token_idx[j] : token_idx;
                }
                token_idx = ptx::exchange(token_idx, dst_scaleup_rank_idx % 32);

                // Get source metadata and decide the destination buffer
                constexpr int kMetadataStride = 2 + kNumTopk;
                const auto src_global_token_idx = __ldg(src_metadata + token_idx * kMetadataStride + 0);
                const auto src_token_idx = src_global_token_idx % kNumMaxTokensPerRank;
                const auto src_scaleout_rank_idx = src_global_token_idx / (kNumMaxTokensPerRank * kNumScaleupRanks);
                auto token_buffer = [&]() {
                    if constexpr (kUseScaleupRankLayout) {
                        const auto src_slot_idx = __ldg(src_metadata + token_idx * kMetadataStride + 1) / kNumTopk;
                        return scaleup_buffer.get_token_buffer(src_slot_idx);
                    } else {
                        const auto master_topk_idx = __ldg(src_metadata + token_idx * kMetadataStride + 1) % kNumTopk;
                        return scaleup_buffer
                            .get_rank_buffer(master_topk_idx)
                            .get_token_buffer(src_scaleout_rank_idx * kNumMaxTokensPerRank + src_token_idx);
                    }
                }();
                token_buffer.set_base_ptr(gin.get_sym_ptr<ncclTeamTagLsa>(token_buffer.get_base_ptr(), dst_scaleup_rank_idx));

                // Some checks
                EP_STATIC_ASSERT(kHidden % (32 * sizeof(int4) / sizeof(nv_bfloat16)) == 0, "Invalid hidden");

                // Read source indices for expand mode
                int stored_topk_slot_idx = -1;
                if constexpr (kUseExpandedLayout) {
                    if (lane_idx < kNumTopk)
                        stored_topk_slot_idx = __ldg(src_metadata + token_idx * kMetadataStride + (2 + lane_idx));
                    __syncwarp();
                }

                // 3 cases:
                //  - no-expand, expand + no-reduce
                //  - expand + reduce
                //  - expand + send all
                auto reduce_valid_mask = ptx::gather(stored_topk_slot_idx >= 0);
                auto no_local_reduce = not kUseExpandedLayout or (kAllowMultipleReduction and __popc(reduce_valid_mask) == 1);
                if (no_local_reduce) {
                    int token_idx_in_tensor = token_idx;
                    if constexpr (kUseExpandedLayout)
                        token_idx_in_tensor = ptx::exchange(stored_topk_slot_idx, ptx::get_master_lane_idx(reduce_valid_mask));

                    // Directly load
                    if (ptx::elect_one_sync()) {
                        const auto load_ptr =
                            math::advance_ptr(x, static_cast<int64_t>(token_idx_in_tensor) * kNumHiddenBytes);
                        ptx::tma_store_wait();
                        ptx::tma_load_1d(tma_buffer.get_base_ptr(), load_ptr, mbarrier_ptr, kNumHiddenBytes);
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
                } else {
                    // No local reduction, send all data (expanded send)
                    #pragma unroll
                    for (int k = 0; k < kNumTopk; ++ k) {
                        int topk_slot_idx = ptx::exchange(stored_topk_slot_idx, k);
                        if (topk_slot_idx < 0)
                            continue;

                        if (ptx::elect_one_sync()) {
                            // Load
                            const auto load_ptr = math::advance_ptr(x, static_cast<int64_t>(kDoExpandedSend ? topk_slot_idx : token_idx) * kNumHiddenBytes);
                            ptx::tma_store_wait();
                            ptx::tma_load_1d(tma_buffer.get_base_ptr(), load_ptr, mbarrier_ptr, kNumHiddenBytes);
                            ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, kNumHiddenBytes);
                            ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
                            // NOTES: We don't need to care about `topk_weights` since we are in expand mode

                            // Store
                            const auto dst_token_buffer = scaleup_buffer
                                .get_rank_buffer(k)
                                .get_token_buffer(src_scaleout_rank_idx * kNumMaxTokensPerRank + src_token_idx);
                            ptx::tma_store_1d(
                                gin.get_sym_ptr<ncclTeamTagLsa>(dst_token_buffer.get_base_ptr(), dst_scaleup_rank_idx),
                                tma_buffer.get_base_ptr(), token_layout.get_num_bytes<false>());
                            ptx::tma_store_commit();
                        }
                        __syncwarp();
                    }
                }

                // Write top-k weights (expanded send handled inside the loop above)
                if (not kDoExpandedSend and topk_weights != nullptr and lane_idx < kNumTopk) {
                    float value = 0;
                    if constexpr (kUseExpandedLayout) {
                        if (stored_topk_slot_idx >= 0)
                            value = __ldg(topk_weights + stored_topk_slot_idx);
                    } else {
                        value = __ldg(topk_weights + (token_idx * kNumTopk + lane_idx));
                    }
                    tma_buffer.get_topk_weights_ptr()[lane_idx] = value;
                    ptx::tma_store_fence();
                }
                __syncwarp();

                // Issue TMA stores into remote scale-up buffer
                // NOTES: `kDoExpandedSend` mode has already issued
                if (not kDoExpandedSend and ptx::elect_one_sync()) {
                    // Wait TMA arrival (only for non-reduced cases)
                    if (no_local_reduce) {
                        ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, kNumHiddenBytes);
                        ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
                    }

                    // Issue stores
                    ptx::tma_store_1d(
                        token_buffer.get_base_ptr(), tma_buffer.get_base_ptr(),
                        token_layout.get_num_bytes<false>());
                    ptx::tma_store_commit();
                }
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                    stored_num_tokens_sent[j] += (j * 32 + lane_idx) == dst_scaleup_rank_idx;
                __syncwarp();
            }

            // Update the tails together
            // NOTES: TMA wait is inside
            update_tails();

            // Move linked list
            #pragma unroll
            for (int i = 0; i < kNumScaleupRanksPerLane; ++ i)
                stored_ll_idx[i] += (stored_token_idx[i] >= 0);
        }

        // Update for the unissued ones
        update_tails(true);
    } else {
        const auto forward_warp_idx = warp_idx - kNumScaleupWarps;
        const auto channel_idx = sm_idx * kNumChannelsPerSM + forward_warp_idx;

        // Adjust registers
        if constexpr (kAdjustRegisters)
            ptx::warpgroup_reg_realloc<kNumRegistersForForwardWarps, kNumThreads>();

        // Shift into the right buffer
        scaleout_send_buffer = scaleout_send_buffer.get_channel_buffer<kNumScaleoutRanks * kNumMaxTokensPerChannel>(channel_idx);

        // Shape of `token_metadata_at_forward`: `[kNumChannels, kNumScaleoutRanks * kNumMaxTokensPerChannel + 1, kNumForwardMetadataDims]`
        constexpr int kNumForwardMetadataDims = 2 + kNumTopk * 2;
        token_metadata_at_forward += channel_idx * ((kNumScaleoutRanks * kNumMaxTokensPerChannel + 1) * kNumForwardMetadataDims);

        // Overlap TMA stores and reduction
        int last_src_scaleout_rank_idx = -1;
        int last_is_token_last_in_chunk = 0;
        void* last_recv_token_buffer_ptr = nullptr;
        void* last_send_token_buffer_ptr = nullptr;
        const auto flush_last_tma_and_issue_rdma = [&]() {
            if (last_src_scaleout_rank_idx >= 0 and ptx::elect_one_sync()) {
                ptx::tma_store_wait();

                // Issue only if not local rank
                if (last_src_scaleout_rank_idx != scaleout_rank_idx) {
                    gin.put<ncclTeamTagRail>(
                        last_recv_token_buffer_ptr,
                        last_send_token_buffer_ptr,
                        token_layout.get_num_bytes<false>(),
                        last_src_scaleout_rank_idx,
                        last_is_token_last_in_chunk ? 0 : ncclGinOptFlagsAggregateRequests
                    );
                }
            }
            __syncwarp();
        };

        // Replay the dispatch
        int stored_num_tokens_recv[kNumScaleupRanksPerLane] = {}, stored_cached_scaleup_tail[kNumScaleupRanksPerLane] = {};
        for (int i = 0; ; ++ i) {
            const auto src_token_global_idx = __ldg(token_metadata_at_forward + i * kNumForwardMetadataDims);
            const auto is_token_last_in_chunk = __ldg(token_metadata_at_forward + i * kNumForwardMetadataDims + 1);
            const auto src_rank_idx = src_token_global_idx / kNumMaxTokensPerRank;
            const auto src_scaleout_rank_idx = src_rank_idx / kNumScaleupRanks;
            const auto src_token_idx = src_token_global_idx % kNumMaxTokensPerRank;
            auto stored_src_scaleup_rank_idx = lane_idx < kNumTopk ?
                __ldg(token_metadata_at_forward + i * kNumForwardMetadataDims + 2 + lane_idx) : -1;
            auto stored_src_slot_idx = lane_idx < kNumTopk ?
                __ldg(token_metadata_at_forward + i * kNumForwardMetadataDims + 2 + kNumTopk + lane_idx) : -1;
            if (src_token_global_idx < 0)
                break;

            // Scaleup rank mask
            EP_STATIC_ASSERT(kNumScaleupRanks <= 64, "Too many scale-up peers");
            using mask_t = std::conditional_t<kNumScaleupRanks <= 32, unsigned, unsigned long long>;
            const auto scaleup_mask = ptx::reduce_or(
                stored_src_scaleup_rank_idx >= 0 ?
                (mask_t(1) << stored_src_scaleup_rank_idx) : mask_t(0));
            bool stored_is_scaleup_rank_needed[kNumScaleupRanksPerLane];
            #pragma unroll
            for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                stored_is_scaleup_rank_needed[j] = (scaleup_mask >> (j * 32 + lane_idx)) & 1;

            // Wait all tails to arrive
            comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
                bool arrived = true;
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                    arrived &= not stored_is_scaleup_rank_needed[j] or stored_num_tokens_recv[j] < stored_cached_scaleup_tail[j];
                if (ptx::all(arrived))
                    return true;

                // Reload cached
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                    const auto k = j * 32 + lane_idx;
                    stored_cached_scaleup_tail[j] = j < (kNumScaleupRanksPerLane - 1) or k < kNumScaleupRanks ?
                        ptx::ld_acquire_sys(workspace_layout.get_channel_scaleup_tail_ptr(channel_idx, k)) : -1;
                }

                // Timeout
                if (is_last_check) {
                    #pragma unroll
                    for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                        printf("DeepEP combine (scale-up wait) timeout, scale-out: %d/%d, scale-up: %d/%d, "
                               "channel: %d, lane: %d, recv: %d, tail: %d (wait=%d)\n",
                               scaleout_rank_idx, kNumScaleoutRanks, scaleup_rank_idx, kNumScaleupRanks,
                               channel_idx, j * 32 + lane_idx,
                               stored_num_tokens_recv[j],
                               stored_cached_scaleup_tail[j],
                               stored_is_scaleup_rank_needed[j]);
                    }
                }
                return false;
            });

            // Increase received count
            #pragma unroll
            for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                stored_num_tokens_recv[j] += static_cast<int>(stored_is_scaleup_rank_needed[j]);

            if constexpr (not kAllowMultipleReduction) {
                // Cases where multiple reduction is disabled. We need to forward all data from scaleup peers to scaleout peers
                // TODO: Let scale-up warps directly put data into `send_buffer`?
                const auto src_slot_idx = src_scaleout_rank_idx * kNumMaxTokensPerRank + src_token_idx;
                auto topk_valid_mask = kUseExpandedLayout ?
                    ptx::gather(stored_src_scaleup_rank_idx >= 0) :
                    ptx::gather(ptx::deduplicate(stored_src_scaleup_rank_idx, lane_idx) and stored_src_scaleup_rank_idx >= 0);  // Deduplicate w.r.t. scaleup rank index if expanded mode is disabled
                if (ptx::elect_one_sync()) {
                    #pragma unroll
                    for (int k = 0; k < kNumTopk; ++ k) {
                        if ((topk_valid_mask & (1u << k)) == 0u)
                            continue;

                        // Issue TMA load, and wait
                        ptx::tma_load_1d(
                            tma_buffer.get_base_ptr(), scaleup_buffer.get_rank_buffer(k).get_token_buffer(src_slot_idx).get_base_ptr(),
                            mbarrier_ptr, token_layout.get_num_bytes<false>());
                        ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, token_layout.get_num_bytes<false>());
                        ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);

                        // Issue TMA store, and wait
                        const auto recv_buffer_ptr = scaleout_recv_buffer.get_rank_buffer(k).get_token_buffer(src_token_idx).get_base_ptr();
                        const auto send_buffer_ptr = src_scaleout_rank_idx == scaleout_rank_idx ?
                            recv_buffer_ptr : scaleout_send_buffer.get_rank_buffer(k).get_token_buffer(i).get_base_ptr();
                        ptx::tma_store_1d(send_buffer_ptr, tma_buffer.get_base_ptr(), token_layout.get_num_bytes<false>());
                        ptx::tma_store_commit();
                        ptx::tma_store_wait();

                        // Issue IBGDA
                        topk_valid_mask ^= 1u << k;
                        if (src_scaleout_rank_idx != scaleout_rank_idx) {
                            gin.put<ncclTeamTagRail>(
                                recv_buffer_ptr,
                                send_buffer_ptr,
                                token_layout.get_num_bytes<false>(),
                                src_scaleout_rank_idx,
                                topk_valid_mask == 0 and is_token_last_in_chunk ? 0 : ncclGinOptFlagsAggregateRequests
                            );
                        }
                    }
                }
                __syncwarp();
            } else {
                // NOTES: we must do deduplicate and only add once from one rank
                auto reduce_valid_mask = ptx::gather(
                    ptx::deduplicate(stored_src_scaleup_rank_idx, lane_idx) and stored_src_scaleup_rank_idx >= 0);

                // Calculate the source buffer index
                int stored_src_buffer_idx = 0;
                if constexpr (kUseScaleupRankLayout) {
                    stored_src_buffer_idx =
                        stored_src_scaleup_rank_idx * scaleup_buffer.num_max_tokens_per_rank + stored_src_slot_idx;
                } else {
                    const auto src_slot_idx = src_scaleout_rank_idx * kNumMaxTokensPerRank + src_token_idx;
                    stored_src_buffer_idx = stored_src_slot_idx == -1 ? -1 :
                        lane_idx * scaleup_buffer.num_max_tokens_per_rank + src_slot_idx;
                }

                // Preprocess top-k indices
                int topk_slot_idx[kNumTokensInScaleupLayout];
                compute_topk_slots(
                    topk_slot_idx, reduce_valid_mask,
                    [=](const int& idx) {
                        return ptx::exchange(stored_src_buffer_idx, idx);
                    }
                );

                // Do reduce
                constexpr int kUnrollFactor = get_max_unroll_factor<kHiddenVec, kAdjustRegisters ? 8 : 4>();
                combine_reduce<kHiddenVec, kUnrollFactor, math::constexpr_ceil_div(kNumTopk, kNumScaleoutRanks)>(
                    lane_idx, topk_slot_idx, static_cast<combine_vec_t*>(tma_buffer.get_base_ptr()),
                    /* Get source base */ [=](const int& slot_idx) {
                        return static_cast<combine_vec_t*>(scaleup_buffer.get_token_buffer(slot_idx, true).get_base_ptr());
                    },
                    /* Wait buffer release */ [=]() {
                        flush_last_tma_and_issue_rdma();
                    }
                );

                // Merge topk weights
                // NOTES: the slot indices must follow the master lane
                stored_src_buffer_idx = ptx::exchange(
                    stored_src_buffer_idx, ptx::get_master_lane_idx(ptx::match(stored_src_scaleup_rank_idx)));
                if (stored_src_scaleup_rank_idx >= 0) {
                    tma_buffer.get_topk_weights_ptr()[lane_idx] =
                        scaleup_buffer.get_token_buffer(stored_src_buffer_idx, true)
                                    .get_topk_weights_ptr()[lane_idx];
                }
                ptx::tma_store_fence();
                __syncwarp(); // Necessary to let the leader lane see the writes

                // Assign send and receive buffers
                // NOTES: as we only have 1 destination, we will use "send" as "recv" for local transfer
                int scaleout_recv_buffer_rank_idx;
                if constexpr (kUseScaleoutRankLayout) {
                    scaleout_recv_buffer_rank_idx = scaleout_rank_idx;
                } else {
                    const int src_topk_idx = ptx::get_master_lane_idx(ptx::gather(stored_src_scaleup_rank_idx >= 0));
                    scaleout_recv_buffer_rank_idx = src_topk_idx;
                }
                const auto recv_token_buffer = scaleout_recv_buffer.get_rank_buffer(scaleout_recv_buffer_rank_idx).get_token_buffer(src_token_idx);
                const auto send_token_buffer = src_scaleout_rank_idx == scaleout_rank_idx ?
                    recv_token_buffer :
                    scaleout_send_buffer.get_token_buffer(i);

                // Write into scale-out send buffer or local rank recv buffer bypass
                if (ptx::elect_one_sync()) {
                    ptx::tma_store_1d(send_token_buffer.get_base_ptr(), tma_buffer.get_base_ptr(),
                                    token_layout.get_num_bytes<false>());
                    ptx::tma_store_commit();
                }
                __syncwarp();

                // Record RDMA info to issue later
                last_src_scaleout_rank_idx = src_scaleout_rank_idx;
                last_is_token_last_in_chunk = is_token_last_in_chunk;
                last_recv_token_buffer_ptr = recv_token_buffer.get_base_ptr();
                last_send_token_buffer_ptr = send_token_buffer.get_base_ptr();
            }
        }

        // Issue the last RDMA
        if constexpr (kAllowMultipleReduction)
            flush_last_tma_and_issue_rdma();

        // Clean scaleup tails
        #pragma unroll
        for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
            const auto k = j * 32 + lane_idx;
            if (j < (kNumScaleupRanksPerLane - 1) or k < kNumScaleupRanks)
                *workspace_layout.get_channel_scaleup_tail_ptr(channel_idx, k) = 0;
        }
        __syncwarp();

        // Update, wait and clean
        EP_STATIC_ASSERT(kNumScaleoutRanks <= 32, "Invalid ranks");
        const auto expected_signal = math::pack2<int, int64_t>(1, 0);
        gin.flush<ncclCoopWarp>();
        if (lane_idx < kNumScaleoutRanks) {
            // Update remote tails
            gin.red_add_rel<ncclTeamTagRail>(
                workspace_layout.get_scaleout_channel_signaled_tail_ptr(channel_idx, scaleout_rank_idx),
                expected_signal, lane_idx);
        }
        __syncwarp();

        // Wait tail arrival
        if (lane_idx < kNumScaleoutRanks) {
            const auto wait_ptr = workspace_layout.get_scaleout_channel_signaled_tail_ptr(channel_idx, lane_idx);
            comm::timeout_while<kNumTimeoutCycles>([=](const bool& is_last_check) {
                const auto signal = ptx::ld_acquire_sys<int64_t>(wait_ptr);
                if (signal == expected_signal) {
                    // Clean for next usages
                    *wait_ptr = 0;
                    return true;
                }

                if (is_last_check) {
                    printf("DeepEP combine (scale-out wait all) timeout, scale-out: %d/%d, scale-up: %d/%d, "
                           "channel: %d, lane: %d, signal: %lld, expected: %lld\n",
                           scaleout_rank_idx, kNumScaleoutRanks, scaleup_rank_idx, kNumScaleupRanks,
                           channel_idx, lane_idx,
                           signal, expected_signal);
                }
                return false;
            });
        }
        __syncwarp();
    }

    // No barrier at epilogue
#endif
}

}  // namespace deep_ep::ep
