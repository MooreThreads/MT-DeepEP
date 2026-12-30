#pragma once

#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/layout/ep/token.cuh>
#include <deep_ep/layout/ep/workspace.cuh>


#if USE_MUSA
namespace deep_ep::ep::musa_epilogue_detail {
template <typename T>
__device__ __forceinline__ void stream_store(T* dst, const T& val) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ == 310)
    __stcs(dst, val);
#else
    *dst = val;
#endif
}
}  // namespace deep_ep::ep::musa_epilogue_detail
#endif

namespace deep_ep::ep {

template <bool kDoExpand, bool kCachedMode, bool kDoZeroPadding,
          // NOTES: this channel concept only applies for scale-out ranks
          int kNumSMs, int kNumChannels, int kNumWarps,
          int kNumScaleoutRanks, int kNumScaleupRanks,
          int kNumHiddenBytes, int kNumSFPacks,
          int kNumMaxTokensPerRank,
          int kNumExperts, int kNumTopk, int kExpertAlignment,
          int kNumRanks = kNumScaleoutRanks * kNumScaleupRanks,
          int kNumThreads = kNumWarps * 32,
          int kNumMaxTokensPerChannel = math::constexpr_ceil_div(kNumMaxTokensPerRank, kNumChannels),
          bool kDoCreateLinkedList = (kNumScaleoutRanks > 1 and not kCachedMode)>
__global__ void __launch_bounds__(kNumThreads, 1)
dispatch_copy_epilogue_impl(void* buffer, void* workspace,
                            int* psum_num_recv_tokens_per_scaleup_rank,
                            int* psum_num_recv_tokens_per_expert,
                            void* recv_x, sf_pack_t* recv_sf,
                            topk_idx_t* recv_topk_idx, float* recv_topk_weights,
                            int* recv_src_metadata,
                            int* channel_linked_list,
                            int* num_unaligned_recv_tokens_per_expert,
                            int num_recv_tokens,
                            const int recv_sf_token_stride, const int recv_sf_hidden_stride,
                            const int scaleout_rank_idx, const int scaleup_rank_idx
#if USE_MUSA
                            , int* sf_src_map, int* sf_sync_ptr, const int num_allocated_tokens
#endif
                            ) {
#if USE_MUSA
 // Utils
    const auto sm_idx = static_cast<int>(blockIdx.x), thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = ptx::get_warp_idx(), lane_idx = ptx::get_lane_idx();
    const auto global_warp_idx = warp_idx * kNumSMs + sm_idx;

    // For top-k index transformations
    constexpr int kNumExpertsPerRank = kNumExperts / kNumRanks;
    const auto rank_idx = scaleout_rank_idx * kNumScaleupRanks + scaleup_rank_idx;
    const auto expert_start_idx = kNumExpertsPerRank * rank_idx, expert_end_idx = kNumExpertsPerRank * (rank_idx + 1);

    // Buffer layouts
    extern __shared__ __align__(kNumTMAAlignmentBytes) int8_t smem[];
    constexpr int kTMEBlockBytes = 4096;
    constexpr bool kTMEPayload = __MUSA_ARCH__ == 310 and
        kNumHiddenBytes >= 2048 and kNumHiddenBytes % 32 == 0 and
        kNumMaxTokensPerRank >= 512 and kNumWarps <= 30;
    constexpr int kTMEStages = (kTMEPayload and kNumHiddenBytes > kTMEBlockBytes and kNumWarps <= 20) ? 2 : 1;
    __shared__ __align__(256) uint8_t payload_stage[kTMEPayload ? kNumWarps * kTMEStages * kTMEBlockBytes : 1];
    __shared__ int warp_dst_indices[kTMEPayload and kDoExpand ? kNumWarps : 1][kTMEPayload and kDoExpand ? kNumTopk : 1];
    if constexpr (kTMEPayload) {
        if (ptx::elect_one_sync()) {
            #pragma unroll
            for (int s = 0; s < kTMEStages; ++s) {
                __musa::async_barrier barrier(2 + warp_idx * kTMEStages + s);
                barrier.init_arrival(1);
            }
        }
        __syncthreads();
    }

    constexpr bool kCanCoalesceColSF = kTMEPayload and kNumSFPacks > 0;
    const bool use_coalesced_col_sf = kCanCoalesceColSF and
        sf_src_map != nullptr and sf_sync_ptr != nullptr and
        recv_sf_token_stride == 1 and recv_sf_hidden_stride > 1 and
        num_allocated_tokens > 0;

    const auto token_layout = layout::TokenLayout(kNumHiddenBytes, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, true);
    const auto scaleup_buffer = layout::BufferLayout<false>(token_layout, kNumScaleupRanks, kNumScaleoutRanks * kNumMaxTokensPerRank, buffer);

    // Will block until the main dispatch kernel has finished and all data are visible
    // NOTES: PDL is used, please do not use `__ldg`
    cudaGridDependencySynchronize();

    // For no CPU sync case, the number of received tokens should be read from the GPU tensor
    if (num_recv_tokens == kNumMaxTokensPerRank * kNumRanks)
        num_recv_tokens = psum_num_recv_tokens_per_scaleup_rank[kNumScaleupRanks - 1];

    // Current rank indices should be maintained
    int current_rank_idx = -1, stored_psum_num_recv_tokens;
    int current_rank_start = 0, current_rank_end = 0;

    for (int i = global_warp_idx; i < num_recv_tokens; i += kNumWarps * kNumSMs) {
        // Calculate token index in the buffer
        while (i >= current_rank_end) {
            current_rank_idx += 1;
            EP_DEVICE_ASSERT(current_rank_idx < kNumScaleupRanks);
            const auto stored_lane_idx = current_rank_idx % 32;
            if (stored_lane_idx == 0 and current_rank_idx + lane_idx < kNumScaleupRanks)
                stored_psum_num_recv_tokens = psum_num_recv_tokens_per_scaleup_rank[current_rank_idx + lane_idx];
            current_rank_start = current_rank_end;
            current_rank_end = ptx::exchange(stored_psum_num_recv_tokens, stored_lane_idx);
        }
        const auto buffer_token = scaleup_buffer.get_rank_buffer(current_rank_idx).get_token_buffer(i - current_rank_start);

        // Load target expert indices separately to tolerate TMA load latency
        EP_STATIC_ASSERT(kNumTopk <= 32, "Too many top-k selections");
        int dst_expert_idx = -1;
        if (lane_idx < kNumTopk)
            dst_expert_idx = buffer_token.get_topk_idx_ptr()[lane_idx];
        __syncwarp();

        // Validate target expert indices and store for non-expand mode
        const auto in_range = expert_start_idx <= dst_expert_idx and dst_expert_idx < expert_end_idx;
        const auto master_src_topk_idx = ptx::get_master_lane_idx(ptx::gather(in_range));
        dst_expert_idx = in_range ? dst_expert_idx - expert_start_idx : -1;
        EP_DEVICE_ASSERT(ptx::deduplicate(dst_expert_idx, lane_idx) or dst_expert_idx == -1);
        if (not kDoExpand and lane_idx < kNumTopk)
            recv_topk_idx[i * kNumTopk + lane_idx] = static_cast<topk_idx_t>(dst_expert_idx);
        __syncwarp();

        // Calculate target indices in the tensor
        constexpr int kMetadataStride = 2 + kNumTopk;
        int dst_tensor_idx = -1;
        if (not kDoExpand and ptx::elect_one_sync()) {
            dst_tensor_idx = i;
        } else if (kDoExpand and kCachedMode and lane_idx < kNumTopk) {
            // Cached expand mode: read pre-computed dst_tensor_idx from metadata
            dst_tensor_idx = recv_src_metadata[i * kMetadataStride + 2 + lane_idx];
        } else if (kDoExpand and not kCachedMode and dst_expert_idx >= 0) {
            dst_tensor_idx = atomicAdd(psum_num_recv_tokens_per_expert + dst_expert_idx, 1);
        }
        __syncwarp();

        // Maintain linked list
        if constexpr (kDoCreateLinkedList) {
            if (ptx::elect_one_sync())
                channel_linked_list[buffer_token.get_linked_list_idx_ptr()[master_src_topk_idx]] = i;
            __syncwarp();
        }

        // Store data
        const uint32_t copy_mask = kDoExpand ? ptx::gather(dst_tensor_idx >= 0) : 1u;
        if (copy_mask) {
            EP_STATIC_ASSERT(kNumHiddenBytes % sizeof(int4) == 0, "Unaligned hidden bytes");
            const auto* src_hidden_base = reinterpret_cast<const uint8_t*>(buffer_token.get_hidden_ptr());
            if constexpr (kTMEPayload) {
                if constexpr (kDoExpand) {
                    if (lane_idx < kNumTopk)
                        warp_dst_indices[warp_idx][lane_idx] = dst_tensor_idx;
                    __syncwarp();
                }
                if (ptx::elect_one_sync()) {
                    constexpr int kNumChunks = (kNumHiddenBytes + kTMEBlockBytes - 1) / kTMEBlockBytes;
                    auto* stage_base = payload_stage + warp_idx * (kTMEStages * kTMEBlockBytes);
                    const auto issue_stores = [&](uint8_t* staged_ptr, int offset, int bytes) {
                        auto m = copy_mask;
                        while (m) {
                            const int l = __ffs(m) - 1;
                            const int dst_idx = kDoExpand ? warp_dst_indices[warp_idx][l] : dst_tensor_idx;
                            auto* dst_ptr = reinterpret_cast<uint8_t*>(
                                math::advance_ptr(recv_x, static_cast<int64_t>(dst_idx) * kNumHiddenBytes));
                            __musa::memcpy_blk(staged_ptr, dst_ptr + offset, bytes);
                            m ^= 1u << l;
                        }
                    };

                    if constexpr (kTMEStages == 2) {
                        __musa::async_barrier b0(2 + warp_idx * 2), b1(2 + warp_idx * 2 + 1);
                        uint32_t phases[2] = {0, 0};
                        const auto load_chunk = [&](int c) {
                            const int st = c & 1;
                            const int off = c * kTMEBlockBytes;
                            const int bytes = (kNumHiddenBytes - off) < kTMEBlockBytes ? (kNumHiddenBytes - off) : kTMEBlockBytes;
                            auto& bar = (st == 0) ? b0 : b1;
                            __musa::memcpy_async_blk(stage_base + st * kTMEBlockBytes, src_hidden_base + off, bytes, bar);
                            phases[st] = bar.arrive();
                        };
                        load_chunk(0);
                        #pragma unroll
                        for (int c = 0; c < kNumChunks; ++c) {
                            const int cur = c & 1;
                            const int off = c * kTMEBlockBytes;
                            const int bytes = (kNumHiddenBytes - off) < kTMEBlockBytes ? (kNumHiddenBytes - off) : kTMEBlockBytes;
                            if (cur == 0) b0.wait(phases[0]); else b1.wait(phases[1]);
                            if (c > 0)
                                __musa_tme_store_read_wait();
                            issue_stores(stage_base + cur * kTMEBlockBytes, off, bytes);
                            __musa_tme_store_commit();
                            if (c + 1 < kNumChunks)
                                load_chunk(c + 1);
                        }
                        __musa_tme_store_read_wait();
                    } else {
                        __musa::async_barrier barrier(2 + warp_idx);
                        #pragma unroll
                        for (int c = 0; c < kNumChunks; ++c) {
                            const int off = c * kTMEBlockBytes;
                            const int bytes = (kNumHiddenBytes - off) < kTMEBlockBytes ? (kNumHiddenBytes - off) : kTMEBlockBytes;
                            __musa::memcpy_async_blk(stage_base, src_hidden_base + off, bytes, barrier);
                            barrier.wait(barrier.arrive());
                            issue_stores(stage_base, off, bytes);
                            __musa_tme_store_commit();
                            __musa_tme_store_read_wait();
                        }
                    }
                }
                __syncwarp();
            } else {
                const auto* __restrict__ src_hidden_ptr = reinterpret_cast<const int4*>(src_hidden_base);
                constexpr int kNumVecs = kNumHiddenBytes / static_cast<int>(sizeof(int4));
                const auto broadcast_vec = [&](int k, const int4& val) {
                    auto m = copy_mask;
                    while (m) {
                        const int l = __ffs(m) - 1;
                        auto* dst = reinterpret_cast<int4*>(
                            math::advance_ptr(recv_x, static_cast<int64_t>(ptx::exchange(dst_tensor_idx, l)) * kNumHiddenBytes));
                        musa_epilogue_detail::stream_store(dst + k, val);
                        m ^= 1u << l;
                    }
                };
                int k = lane_idx;
                for (; k + 96 < kNumVecs; k += 128) {
                    const int4 r0 = ptx::ldg(src_hidden_ptr + k);
                    const int4 r1 = ptx::ldg(src_hidden_ptr + k + 32);
                    const int4 r2 = ptx::ldg(src_hidden_ptr + k + 64);
                    const int4 r3 = ptx::ldg(src_hidden_ptr + k + 96);
                    auto m = copy_mask;
                    while (m) {
                        const int l = __ffs(m) - 1;
                        auto* dst = reinterpret_cast<int4*>(
                            math::advance_ptr(recv_x, static_cast<int64_t>(ptx::exchange(dst_tensor_idx, l)) * kNumHiddenBytes));
                        musa_epilogue_detail::stream_store(dst + k, r0);
                        musa_epilogue_detail::stream_store(dst + k + 32, r1);
                        musa_epilogue_detail::stream_store(dst + k + 64, r2);
                        musa_epilogue_detail::stream_store(dst + k + 96, r3);
                        m ^= 1u << l;
                    }
                }
                for (; k < kNumVecs; k += 32)
                    broadcast_vec(k, ptx::ldg(src_hidden_ptr + k));
            }
        }
        __syncwarp();

        // Store SF
        if constexpr (kNumSFPacks > 0) {
            if (use_coalesced_col_sf) {
                const int linear_idx = current_rank_idx * (kNumScaleoutRanks * kNumMaxTokensPerRank) + (i - current_rank_start);
                if constexpr (kDoExpand) {
                    if (dst_tensor_idx >= 0)
                        ptx::st_relaxed_gpu(sf_src_map + dst_tensor_idx, linear_idx);
                } else if (ptx::elect_one_sync()) {
                    ptx::st_relaxed_gpu(sf_src_map + i, linear_idx);
                }
                __syncwarp();
            } else {
            constexpr auto kNumFullIters = kNumSFPacks / 32;
            const bool do_last_iter = (kNumSFPacks % 32 != 0) and (kNumFullIters * 32 + lane_idx < kNumSFPacks);
            EP_STATIC_ASSERT(sizeof(sf_pack_t) % 4 == 0, "Unaligned SF element type");

            // Load into registers
            const auto src_sf_ptr = buffer_token.get_sf_ptr();
            sf_pack_t reg_src[kNumFullIters + 1];
            #pragma unroll
            for (int k = 0; k < kNumFullIters; ++ k)
                reg_src[k] = src_sf_ptr[k * 32 + lane_idx];
            if (do_last_iter)
                reg_src[kNumFullIters] = src_sf_ptr[kNumFullIters * 32 + lane_idx];

            // Prepare strides
            const auto recv_sf_token_stride_i64 = static_cast<int64_t>(recv_sf_token_stride);
            const auto recv_sf_hidden_stride_i64 = static_cast<int64_t>(recv_sf_hidden_stride);

            // Iterate through all valid indices and store into output buffer
            auto mask = kDoExpand ? ptx::gather(dst_tensor_idx >= 0) : 1;
            while (mask) {
                const int valid_lane_idx = __ffs(mask) - 1;
                const auto gmem_dst = math::advance_ptr<sf_pack_t>(recv_sf,
                    ptx::exchange(dst_tensor_idx, valid_lane_idx) * (recv_sf_token_stride_i64 * sizeof(sf_pack_t)));
                if (recv_sf_hidden_stride == 1) {
                    #pragma unroll
                    for (int k = 0; k < kNumFullIters; ++ k)
                        musa_epilogue_detail::stream_store(reinterpret_cast<int*>(gmem_dst + k * 32 + lane_idx), reg_src[k].ue8m0x4);
                    if (do_last_iter)
                        musa_epilogue_detail::stream_store(reinterpret_cast<int*>(gmem_dst + kNumFullIters * 32 + lane_idx), reg_src[kNumFullIters].ue8m0x4);
                } else {
                    #pragma unroll
                    for (int k = 0; k < kNumFullIters; ++ k)
                        gmem_dst[(k * 32 + lane_idx) * recv_sf_hidden_stride_i64] = reg_src[k];
                    if (do_last_iter)
                        gmem_dst[(kNumFullIters * 32 + lane_idx) * recv_sf_hidden_stride_i64] = reg_src[kNumFullIters];
                }
                mask ^= 1 << valid_lane_idx;
            }
            }
        }

        // Store the top-k weights
        if (kDoExpand and recv_topk_weights != nullptr and dst_tensor_idx >= 0) {
            recv_topk_weights[dst_tensor_idx] = buffer_token.get_topk_weights_ptr()[lane_idx];
        } else if (not kDoExpand and recv_topk_weights != nullptr and lane_idx < kNumTopk) {
            // For backward, weights are optional
            recv_topk_weights[i * kNumTopk + lane_idx] = buffer_token.get_topk_weights_ptr()[lane_idx];
        }
        __syncwarp();

        // Write source token index (skip in cached mode as metadata is reused)
        // And:
        //   - Non-hybrid mode: the source scaleup peer rank index and master top-k lane index
        //   - Hybrid mode: the slot index and master top-k lane index
        if constexpr (not kCachedMode) {
            if (ptx::elect_one_sync()) {
                recv_src_metadata[i * kMetadataStride + 0] = *buffer_token.get_src_token_global_idx_ptr();
                if constexpr (kNumScaleoutRanks == 1) {
                    recv_src_metadata[i * kMetadataStride + 1] = current_rank_idx * kNumTopk + master_src_topk_idx;
                } else {
                    recv_src_metadata[i * kMetadataStride + 1] = (i - current_rank_start) * kNumTopk + master_src_topk_idx;
                }
            }
            __syncwarp();

            // Write reduction source indices
            if (kDoExpand and lane_idx < kNumTopk)
                recv_src_metadata[i * kMetadataStride + 2 + lane_idx] = dst_tensor_idx;
            __syncwarp();
        }
    }

    // Maintain linked list's ending
    // Or you can understand it as writing the tail at once
    if constexpr (kDoCreateLinkedList) {
        constexpr int kNumScaleupRanksPerLane = math::constexpr_ceil_div(kNumScaleupRanks, 32);
        const auto workspace_layout = layout::EPWorkspaceLayout(workspace, kNumScaleoutRanks, kNumScaleupRanks, kNumExperts);
        for (int i = global_warp_idx; i < kNumChannels; i += kNumSMs * kNumWarps) {
            #pragma unroll
            for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                if (const auto k = j * 32 + lane_idx; j < (kNumScaleupRanksPerLane - 1) or k < kNumScaleupRanks) {
                    channel_linked_list[
                        *workspace_layout.get_channel_scaleup_tail_ptr(i, k)
                    ] = -1;

                    // Clean for combine usages
                    *workspace_layout.get_channel_scaleup_tail_ptr(i, k) = 0;
                }
            }
            __syncwarp();
        }
    }

    // Zero padding: clear the alignment gaps between experts in the expanded output
    if constexpr (kDoZeroPadding and kDoExpand) {
        // Read all expert unaligned counts in parallel
        constexpr int kNumExpertsPerLane = math::constexpr_ceil_div(kNumExpertsPerRank, 32);
        int num_experts_per_lane[kNumExpertsPerLane];
        #pragma unroll
        for (int i = 0; i < kNumExpertsPerLane; ++ i) {
            const int expert_idx = i * 32 + lane_idx;
            num_experts_per_lane[i] = expert_idx < kNumExpertsPerRank ?
                num_unaligned_recv_tokens_per_expert[expert_idx] : 0;
        }

        // Single while loop over all padding tokens
        int wave_idx = 0, wave_pad_psum = 0, wave_tensor_psum = 0, pad_idx = global_warp_idx;
        while (true) {
            // Jump into the right position
            int dst_tensor_idx;
            while (wave_idx < kNumExpertsPerLane) {
                // Assign current wave expert token count
                int wave_num_experts_per_lane;
                #pragma unroll
                for (int i = 0; i < kNumExpertsPerLane; ++ i)
                    wave_num_experts_per_lane = i == wave_idx ? num_experts_per_lane[i] : wave_num_experts_per_lane;
                int wave_num_pads_per_lane = 0;
                if (wave_idx * 32 + lane_idx < kNumExpertsPerRank) {
                    wave_num_pads_per_lane = kExpertAlignment - (wave_num_experts_per_lane % kExpertAlignment);
                    wave_num_pads_per_lane = wave_num_pads_per_lane == kExpertAlignment ? 0 : wave_num_pads_per_lane;
                }
                int wave_num_pads = ptx::reduce_add(wave_num_pads_per_lane);

                // Check whether hit the current wave
                if (pad_idx < wave_pad_psum + wave_num_pads) {
                    const int local_pad_idx = pad_idx - wave_pad_psum;
                    const int pad_psum = ptx::warp_inclusive_sum(wave_num_pads_per_lane, lane_idx);
                    const int owner_lane_idx = __ffs(__ballot_sync(0xffffffff, pad_psum > local_pad_idx)) - 1;
                    dst_tensor_idx = wave_tensor_psum + ptx::exchange(
                        ptx::warp_exclusive_sum(wave_num_experts_per_lane + wave_num_pads_per_lane, lane_idx) +
                        wave_num_experts_per_lane + local_pad_idx - (pad_psum - wave_num_pads_per_lane),
                        owner_lane_idx);
                    break;
                }

                // Move to the next wave
                wave_idx ++;
                wave_pad_psum += wave_num_pads;
                wave_tensor_psum += ptx::reduce_add(wave_num_experts_per_lane + wave_num_pads_per_lane);
            }
            if (wave_idx >= kNumExpertsPerLane)
                break;

            // Zero data via streaming stores
            auto* __restrict__ dst_hidden_ptr = reinterpret_cast<int4*>(
                math::advance_ptr(recv_x, static_cast<int64_t>(dst_tensor_idx) * kNumHiddenBytes));
            constexpr int kZeroVecs = kNumHiddenBytes / static_cast<int>(sizeof(int4));
            constexpr int4 kZeroVec{0, 0, 0, 0};
            for (int zk = lane_idx; zk < kZeroVecs; zk += 32)
                musa_epilogue_detail::stream_store(dst_hidden_ptr + zk, kZeroVec);
            __syncwarp();

            // Zero weights
            if (recv_topk_weights != nullptr and ptx::elect_one_sync())
                recv_topk_weights[dst_tensor_idx] = 0.0f;
            __syncwarp();

            // Zero SF (skipped when coalesced col-major SF transpose zeroes padding slots)
            if constexpr (kNumSFPacks > 0) {
                if (not use_coalesced_col_sf) {
                const auto recv_sf_token_stride_i64 = static_cast<int64_t>(recv_sf_token_stride);
                const auto recv_sf_hidden_stride_i64 = static_cast<int64_t>(recv_sf_hidden_stride);
                constexpr sf_pack_t zero_sf_pack = {0};
                const auto gmem_dst = math::advance_ptr<sf_pack_t>(recv_sf,
                    dst_tensor_idx * (recv_sf_token_stride_i64 * sizeof(sf_pack_t)));
                constexpr auto kNumFullIters = kNumSFPacks / 32;
                #pragma unroll
                for (int k = 0; k < kNumFullIters; ++ k)
                    gmem_dst[(k * 32 + lane_idx) * recv_sf_hidden_stride_i64] = zero_sf_pack;
                if constexpr (kNumSFPacks % 32 != 0) {
                    if (kNumFullIters * 32 + lane_idx < kNumSFPacks)
                        gmem_dst[(kNumFullIters * 32 + lane_idx) * recv_sf_hidden_stride_i64] = zero_sf_pack;
                }
                }
            }
            __syncwarp();

            // Try to fill the next one
            pad_idx += kNumSMs * kNumWarps;
        }
    }

    // Phase 2: Coalesced col-major SF transpose via XOR-swizzled SMEM tile (32 output rows x SF packs)
    if constexpr (kCanCoalesceColSF) {
        if (use_coalesced_col_sf) {
            // Grid barrier so all SMs' sf_src_map writes are visible (with timeout & cross-arch L1 acquire).
            __syncthreads();
            if (thread_idx == 0) {
                constexpr int64_t kBarrierTimeoutCycles = 150000000000LL;
                const int phase = ptx::ld_volatile<int>(sf_sync_ptr + 1);
                __threadfence();
                if (atomicAdd(sf_sync_ptr, 1) == static_cast<int>(gridDim.x) - 1) {
                    atomicExch(sf_sync_ptr, 0);
                    __threadfence();
                    atomicAdd(sf_sync_ptr + 1, 1);
                } else {
                    const auto start_clock = clock64();
                    while (ptx::ld_volatile<int>(sf_sync_ptr + 1) == phase) {
                        EP_DEVICE_ASSERT(clock64() - start_clock < kBarrierTimeoutCycles);
                        const auto t0 = clock64();
                        while (clock64() - t0 < 128) {}
                    }
                }
                ptx::fence_acq_rel_sys();
            }
            __syncthreads();

            auto* sf_tile_u32 = reinterpret_cast<uint32_t*>(payload_stage + warp_idx * (kTMEStages * kTMEBlockBytes));
            const int64_t token_stride_bytes = static_cast<int64_t>(token_layout.get_num_bytes<false>());
            const int64_t sf_offset_bytes = static_cast<int64_t>(math::align(kNumHiddenBytes, kNumTMAAlignmentBytes));
            const int64_t recv_sf_hidden_stride_i64 = static_cast<int64_t>(recv_sf_hidden_stride);
            constexpr int kFastSFStride = (kNumSFPacks <= 32) ? 32 : 64;
            constexpr bool kFastVecSF = (kTMEStages * kTMEBlockBytes >= 32 * kFastSFStride * 4) and
                                        (kNumSFPacks <= 64) and (kNumSFPacks % 4 == 0) and
                                        (kNumTMAAlignmentBytes % sizeof(uint4) == 0) and
                                        (kNumRDMAAlignmentBytes % sizeof(uint4) == 0);

            for (int tile_base = global_warp_idx * 32; tile_base < num_allocated_tokens; tile_base += kNumWarps * kNumSMs * 32) {
                const int out_row = tile_base + lane_idx;
                int linear_idx = -1;
                if (out_row < num_allocated_tokens) {
                    linear_idx = ptx::ld_volatile<int>(sf_src_map + out_row);
                    if (linear_idx >= 0)
                        ptx::st_relaxed_gpu(sf_src_map + out_row, -1);
                }
                if constexpr (not kDoZeroPadding) {
                    if (ptx::all(linear_idx < 0))
                        continue;
                }

                if constexpr (kFastVecSF) {
                    // 16 lanes cover 1 row (up to 64 SFs = 16 uint4s), fetching 2 rows/step with 4-way unroll (8 rows in flight).
                    constexpr int kNumVec4 = kNumSFPacks / 4;
                    const int sub_row = lane_idx >> 4;
                    const int vec_col = lane_idx & 15;
                    const bool active_col = vec_col < kNumVec4;

                    #pragma unroll
                    for (int rb = 0; rb < 32; rb += 8) {
                        uint4 v[4];
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const int src_lin = ptx::exchange(linear_idx, rb + u * 2 + sub_row);
                            v[u] = make_uint4(0u, 0u, 0u, 0u);
                            if (active_col and src_lin >= 0) {
                                const auto* src_p = math::advance_ptr<const uint4>(
                                    buffer, static_cast<int64_t>(src_lin) * token_stride_bytes + sf_offset_bytes);
                                v[u] = src_p[vec_col];
                            }
                        }
                        if (active_col) {
                            const int f0 = vec_col * 4;
                            #pragma unroll
                            for (int u = 0; u < 4; ++u) {
                                const int r = rb + u * 2 + sub_row;
                                auto* row_ptr = sf_tile_u32 + r * kFastSFStride;
                                row_ptr[(f0 + 0) ^ r] = v[u].x;
                                row_ptr[(f0 + 1) ^ r] = v[u].y;
                                row_ptr[(f0 + 2) ^ r] = v[u].z;
                                row_ptr[(f0 + 3) ^ r] = v[u].w;
                            }
                        }
                    }
                    __syncwarp();

                    if (out_row < num_allocated_tokens) {
                        const auto* lane_row = sf_tile_u32 + lane_idx * kFastSFStride;
                        auto* dst_base = reinterpret_cast<int*>(recv_sf) + out_row;
                        #pragma unroll
                        for (int f = 0; f < kNumSFPacks; ++f) {
                            musa_epilogue_detail::stream_store(
                                dst_base + static_cast<int64_t>(f) * recv_sf_hidden_stride_i64,
                                static_cast<int>(lane_row[f ^ lane_idx]));
                        }
                    }
                    __syncwarp();
                } else {
                    auto* sf_tile = reinterpret_cast<sf_pack_t*>(sf_tile_u32);
                    #pragma unroll 1
                    for (int sf_base = 0; sf_base < kNumSFPacks; sf_base += 32) {
                        const int chunk_sfs = (kNumSFPacks - sf_base) < 32 ? (kNumSFPacks - sf_base) : 32;
                        #pragma unroll 1
                        for (int r = 0; r < 32; ++r) {
                            const int src_lin = ptx::exchange(linear_idx, r);
                            sf_pack_t val = {0};
                            if (src_lin >= 0 and lane_idx < chunk_sfs) {
                                const auto* src_sf = math::advance_ptr<const sf_pack_t>(
                                    buffer, static_cast<int64_t>(src_lin) * token_stride_bytes + sf_offset_bytes);
                                val = src_sf[sf_base + lane_idx];
                            }
                            sf_tile[r * 32 + (lane_idx ^ r)] = val;
                        }
                        __syncwarp();

                        if (out_row < num_allocated_tokens) {
                            for (int f = 0; f < chunk_sfs; ++f) {
                                const sf_pack_t val = sf_tile[lane_idx * 32 + (f ^ lane_idx)];
                                auto* dst_ptr = recv_sf + static_cast<int64_t>(sf_base + f) * recv_sf_hidden_stride_i64 + out_row;
                                musa_epilogue_detail::stream_store(reinterpret_cast<int*>(dst_ptr), val.ue8m0x4);
                            }
                        }
                        __syncwarp();
                    }
                }
            }
        }
    }
#else

    // Utils
    const auto sm_idx = static_cast<int>(blockIdx.x), thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = ptx::get_warp_idx(), lane_idx = ptx::get_lane_idx();
    const auto global_warp_idx = warp_idx * kNumSMs + sm_idx;

    // For top-k index transformations
    constexpr int kNumExpertsPerRank = kNumExperts / kNumRanks;
    const auto rank_idx = scaleout_rank_idx * kNumScaleupRanks + scaleup_rank_idx;
    const auto expert_start_idx = kNumExpertsPerRank * rank_idx, expert_end_idx = kNumExpertsPerRank * (rank_idx + 1);

    // Buffer layouts
    extern __shared__ __align__(kNumTMAAlignmentBytes) int8_t smem[];
    const auto token_layout = layout::TokenLayout(kNumHiddenBytes, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, true);
    const auto tma_buffer = layout::BufferLayout<true>(token_layout, kNumWarps, 1, smem)
        .get_rank_buffer(warp_idx).get_token_buffer(0);
    const auto scaleup_buffer = layout::BufferLayout<false>(token_layout, kNumScaleupRanks, kNumScaleoutRanks * kNumMaxTokensPerRank, buffer);

    // Init TMA
    ptx::arrival_phase phase = 0;
    const auto mbarrier_ptr = tma_buffer.get_mbarrier_ptr();
    if (ptx::elect_one_sync())
        ptx::mbarrier_init_with_fence(mbarrier_ptr, 1);
    __syncwarp();

    // Will block until the main dispatch kernel has finished and all data are visible
    // NOTES: PDL is used, please do not use `__ldg`
    cudaGridDependencySynchronize();

    // For no CPU sync case, the number of received tokens should be read from the GPU tensor
    if (num_recv_tokens == kNumMaxTokensPerRank * kNumRanks)
        num_recv_tokens = psum_num_recv_tokens_per_scaleup_rank[kNumScaleupRanks - 1];

    // Current rank indices should be maintained
    int current_rank_idx = -1, stored_psum_num_recv_tokens;
    int current_rank_start = 0, current_rank_end = 0;
    #pragma unroll
    for (int i = global_warp_idx; i < num_recv_tokens; i += kNumWarps * kNumSMs) {
        // Calculate token index in the buffer
        while (i >= current_rank_end) {
            current_rank_idx += 1;
            EP_DEVICE_ASSERT(current_rank_idx < kNumScaleupRanks);
            const auto stored_lane_idx = current_rank_idx % 32;
            if (stored_lane_idx == 0 and current_rank_idx + lane_idx < kNumScaleupRanks)
                stored_psum_num_recv_tokens = psum_num_recv_tokens_per_scaleup_rank[current_rank_idx + lane_idx];
            current_rank_start = current_rank_end;
            current_rank_end = ptx::exchange(stored_psum_num_recv_tokens, stored_lane_idx);
        }
        const auto buffer_token = scaleup_buffer.get_rank_buffer(current_rank_idx).get_token_buffer(i - current_rank_start);

        // Wait buffer releases
        ptx::tma_store_wait();
        __syncwarp();

        // Issue TMA loads
        // Including all stuffs: data, SF, top-k metadata
        if (ptx::elect_one_sync()) {
            ptx::tma_load_1d(tma_buffer.get_base_ptr(), buffer_token.get_base_ptr(),
                             mbarrier_ptr, tma_buffer.get_num_bytes<false>());
            ptx::mbarrier_arrive_and_set_tx(mbarrier_ptr, tma_buffer.get_num_bytes<false>());
        }
        __syncwarp();

        // Load target expert indices separately to tolerate TMA load latency
        EP_STATIC_ASSERT(kNumTopk <= 32, "Too many top-k selections");
        int dst_expert_idx = -1;
        if (lane_idx < kNumTopk)
            dst_expert_idx = buffer_token.get_topk_idx_ptr()[lane_idx];
        __syncwarp();

        // Validate target expert indices and store for non-expand mode
        const auto in_range = expert_start_idx <= dst_expert_idx and dst_expert_idx < expert_end_idx;
        const auto master_src_topk_idx = ptx::get_master_lane_idx(ptx::gather(in_range));
        dst_expert_idx = in_range ? dst_expert_idx - expert_start_idx : -1;
        EP_DEVICE_ASSERT(ptx::deduplicate(dst_expert_idx, lane_idx) or dst_expert_idx == -1);
        if (not kDoExpand and lane_idx < kNumTopk)
            recv_topk_idx[i * kNumTopk + lane_idx] = static_cast<topk_idx_t>(dst_expert_idx);
        __syncwarp();

        // Calculate target indices in the tensor
        constexpr int kMetadataStride = 2 + kNumTopk;
        int dst_tensor_idx = -1;
        if (not kDoExpand and ptx::elect_one_sync()) {
            dst_tensor_idx = i;
        } else if (kDoExpand and kCachedMode and lane_idx < kNumTopk) {
            // Cached expand mode: read pre-computed dst_tensor_idx from metadata
            dst_tensor_idx = recv_src_metadata[i * kMetadataStride + 2 + lane_idx];
        } else if (kDoExpand and not kCachedMode and dst_expert_idx >= 0) {
            dst_tensor_idx = atomicAdd(psum_num_recv_tokens_per_expert + dst_expert_idx, 1);
        }
        __syncwarp();

        // Wait for TMA arrival
        if (ptx::elect_one_sync())
            ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);
        __syncwarp();

        // Maintain linked list
        if constexpr (kDoCreateLinkedList) {
            if (ptx::elect_one_sync())
                channel_linked_list[tma_buffer.get_linked_list_idx_ptr()[master_src_topk_idx]] = i;
            __syncwarp();
        }

        // Issue TMA stores for data
        if (kDoExpand ? (dst_tensor_idx >= 0) : ptx::elect_one_sync()) {
            ptx::tma_store_1d(math::advance_ptr(recv_x, static_cast<int64_t>(dst_tensor_idx) * kNumHiddenBytes),
                              tma_buffer.get_hidden_ptr(), kNumHiddenBytes);
            ptx::tma_store_commit();
        }
        __syncwarp();

        // Store SF
        if constexpr (kNumSFPacks > 0) {
            constexpr auto kNumFullIters = kNumSFPacks / 32;
            const bool do_last_iter = (kNumSFPacks % 32 != 0) and (kNumFullIters * 32 + lane_idx < kNumSFPacks);
            EP_STATIC_ASSERT(sizeof(sf_pack_t) % 4 == 0, "Unaligned SF element type");

            // Load into registers
            const auto smem_src_ptr = tma_buffer.get_sf_ptr();
            sf_pack_t reg_src[kNumFullIters + 1];
            #pragma unroll
            for (int k = 0; k < kNumFullIters; ++ k)
                reg_src[k] = smem_src_ptr[k * 32 + lane_idx];
            if (do_last_iter)
                reg_src[kNumFullIters] = smem_src_ptr[kNumFullIters * 32 + lane_idx];

            // Prepare strides
            const auto recv_sf_token_stride_i64 = static_cast<int64_t>(recv_sf_token_stride);
            const auto recv_sf_hidden_stride_i64 = static_cast<int64_t>(recv_sf_hidden_stride);

            // Iterate through all valid indices and store into output buffer
            auto mask = kDoExpand ? ptx::gather(dst_tensor_idx >= 0) : 1;
            while (mask) {
                const int valid_lane_idx = __ffs(mask) - 1;
                const auto gmem_dst = math::advance_ptr<sf_pack_t>(recv_sf,
                    ptx::exchange(dst_tensor_idx, valid_lane_idx) * (recv_sf_token_stride_i64 * sizeof(sf_pack_t)));
                #pragma unroll
                for (int k = 0; k < kNumFullIters; ++ k)
                    gmem_dst[(k * 32 + lane_idx) * recv_sf_hidden_stride_i64] = reg_src[k];
                if (do_last_iter)
                    gmem_dst[(kNumFullIters * 32 + lane_idx) * recv_sf_hidden_stride_i64] = reg_src[kNumFullIters];
                mask ^= 1 << valid_lane_idx;
            }
        }

        // Store the top-k weights
        if (kDoExpand and recv_topk_weights != nullptr and dst_tensor_idx >= 0) {
            recv_topk_weights[dst_tensor_idx] = tma_buffer.get_topk_weights_ptr()[lane_idx];
        } else if (not kDoExpand and recv_topk_weights != nullptr and lane_idx < kNumTopk) {
            // For backward, weights are optional
            recv_topk_weights[i * kNumTopk + lane_idx] = tma_buffer.get_topk_weights_ptr()[lane_idx];
        }
        __syncwarp();

        // Write source token index (skip in cached mode as metadata is reused)
        // And:
        //   - Non-hybrid mode: the source scaleup peer rank index and master top-k lane index
        //   - Hybrid mode: the slot index and master top-k lane index
        if constexpr (not kCachedMode) {
            if (ptx::elect_one_sync()) {
                recv_src_metadata[i * kMetadataStride + 0] = *tma_buffer.get_src_token_global_idx_ptr();
                if constexpr (kNumScaleoutRanks == 1) {
                    recv_src_metadata[i * kMetadataStride + 1] = current_rank_idx * kNumTopk + master_src_topk_idx;
                } else {
                    recv_src_metadata[i * kMetadataStride + 1] = (i - current_rank_start) * kNumTopk + master_src_topk_idx;
                }
            }
            __syncwarp();

            // Write reduction source indices
            if (kDoExpand and lane_idx < kNumTopk)
                recv_src_metadata[i * kMetadataStride + 2 + lane_idx] = dst_tensor_idx;
            __syncwarp();
        }
    }

    // Maintain linked list's ending
    // Or you can understand it as writing the tail at once
    if constexpr (kDoCreateLinkedList) {
        constexpr int kNumScaleupRanksPerLane = math::constexpr_ceil_div(kNumScaleupRanks, 32);
        const auto workspace_layout = layout::EPWorkspaceLayout(workspace, kNumScaleoutRanks, kNumScaleupRanks, kNumExperts);
        for (int i = global_warp_idx; i < kNumChannels; i += kNumSMs * kNumWarps) {
            #pragma unroll
            for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                if (const auto k = j * 32 + lane_idx; j < (kNumScaleupRanksPerLane - 1) or k < kNumScaleupRanks) {
                    channel_linked_list[
                        *workspace_layout.get_channel_scaleup_tail_ptr(i, k)
                    ] = -1;

                    // Clean for combine usages
                    *workspace_layout.get_channel_scaleup_tail_ptr(i, k) = 0;
                }
            }
            __syncwarp();
        }
    }

    // Zero padding: clear the alignment gaps between experts in the expanded output
    if constexpr (kDoZeroPadding and kDoExpand) {
        // Wait for last TMA store from main loop to complete
        ptx::tma_store_wait();
        __syncwarp();

        // Zero out the TMA buffer's hidden region in smem
        ptx::st_bulk<kNumHiddenBytes>(tma_buffer.get_hidden_ptr());
        ptx::tma_store_fence();
        __syncwarp();

        // Read all expert unaligned counts in parallel
        constexpr int kNumExpertsPerLane = math::constexpr_ceil_div(kNumExpertsPerRank, 32);
        int num_experts_per_lane[kNumExpertsPerLane];
        #pragma unroll
        for (int i = 0; i < kNumExpertsPerLane; ++ i) {
            const int expert_idx = i * 32 + lane_idx;
            num_experts_per_lane[i] = expert_idx < kNumExpertsPerRank ?
                num_unaligned_recv_tokens_per_expert[expert_idx] : 0;
        }

        // Single while loop over all padding tokens
        int wave_idx = 0, wave_pad_psum = 0, wave_tensor_psum = 0, pad_idx = global_warp_idx;
        while (true) {
            // Jump into the right position
            int dst_tensor_idx;
            while (wave_idx < kNumExpertsPerLane) {
                // Assign current wave expert token count
                int wave_num_experts_per_lane;
                #pragma unroll
                for (int i = 0; i < kNumExpertsPerLane; ++ i)
                    wave_num_experts_per_lane = i == wave_idx ? num_experts_per_lane[i] : wave_num_experts_per_lane;
                int wave_num_pads_per_lane = 0;
                if (wave_idx * 32 + lane_idx < kNumExpertsPerRank) {
                    wave_num_pads_per_lane = kExpertAlignment - (wave_num_experts_per_lane % kExpertAlignment);
                    wave_num_pads_per_lane = wave_num_pads_per_lane == kExpertAlignment ? 0 : wave_num_pads_per_lane;
                }
                int wave_num_pads = ptx::reduce_add(wave_num_pads_per_lane);

                // Check whether hit the current wave
                if (pad_idx < wave_pad_psum + wave_num_pads) {
                    const int local_pad_idx = pad_idx - wave_pad_psum;
                    const int pad_psum = ptx::warp_inclusive_sum(wave_num_pads_per_lane, lane_idx);
                    const int owner_lane_idx = __ffs(__ballot_sync(0xffffffff, pad_psum > local_pad_idx)) - 1;
                    dst_tensor_idx = wave_tensor_psum + ptx::exchange(
                        ptx::warp_exclusive_sum(wave_num_experts_per_lane + wave_num_pads_per_lane, lane_idx) +
                        wave_num_experts_per_lane + local_pad_idx - (pad_psum - wave_num_pads_per_lane),
                        owner_lane_idx);
                    break;
                }

                // Move to the next wave
                wave_idx ++;
                wave_pad_psum += wave_num_pads;
                wave_tensor_psum += ptx::reduce_add(wave_num_experts_per_lane + wave_num_pads_per_lane);
            }
            if (wave_idx >= kNumExpertsPerLane)
                break;

            // Zero data via TMA store
            if (ptx::elect_one_sync()) {
                ptx::tma_store_1d(math::advance_ptr(recv_x, static_cast<int64_t>(dst_tensor_idx) * kNumHiddenBytes),
                                  tma_buffer.get_hidden_ptr(), kNumHiddenBytes);
                ptx::tma_store_commit();
            }
            __syncwarp();

            // Zero weights
            if (recv_topk_weights != nullptr and ptx::elect_one_sync())
                recv_topk_weights[dst_tensor_idx] = 0.0f;
            __syncwarp();

            // Zero SF
            if constexpr (kNumSFPacks > 0) {
                const auto recv_sf_token_stride_i64 = static_cast<int64_t>(recv_sf_token_stride);
                const auto recv_sf_hidden_stride_i64 = static_cast<int64_t>(recv_sf_hidden_stride);
                constexpr sf_pack_t zero_sf_pack = {0};
                const auto gmem_dst = math::advance_ptr<sf_pack_t>(recv_sf,
                    dst_tensor_idx * (recv_sf_token_stride_i64 * sizeof(sf_pack_t)));
                constexpr auto kNumFullIters = kNumSFPacks / 32;
                #pragma unroll
                for (int k = 0; k < kNumFullIters; ++ k)
                    gmem_dst[(k * 32 + lane_idx) * recv_sf_hidden_stride_i64] = zero_sf_pack;
                if constexpr (kNumSFPacks % 32 != 0) {
                    if (kNumFullIters * 32 + lane_idx < kNumSFPacks)
                        gmem_dst[(kNumFullIters * 32 + lane_idx) * recv_sf_hidden_stride_i64] = zero_sf_pack;
                }
            }
            __syncwarp();

            // Try to fill the next one
            pad_idx += kNumSMs * kNumWarps;
        }
    }
#endif
}

}  // namespace deep_ep::ep
