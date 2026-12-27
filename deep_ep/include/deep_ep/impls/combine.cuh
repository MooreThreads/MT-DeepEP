#pragma once

#include <cstdint>
#include <nccl_device.h>

#include <deep_ep/common/comm.cuh>
#include <deep_ep/common/layout.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>

#include <deep_ep/impls/combine_utils.cuh>


// Same warp-scoped vector copy used by the EP-mod payload path.  Native
// combine assigns one token to one warp, so this deliberately strides by 32
// rather than by blockDim.x.
namespace deep_ep::elastic::ep_mod_native_combine_detail {
__device__ __forceinline__ void copy_bytes_warp(
    uint8_t* dst, const uint8_t* src, int64_t num_bytes, int lane_idx) {
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15) == 0) {
        auto* dst_vec = reinterpret_cast<uint4*>(dst);
        const auto* src_vec = reinterpret_cast<const uint4*>(src);
        const int64_t num_vec = num_bytes / 16;
        const int64_t full_unroll = (num_vec / 128) * 128;
        for (int64_t base = 0; base < full_unroll; base += 128) {
            const uint4 v0 = src_vec[base + lane_idx];
            const uint4 v1 = src_vec[base + 32 + lane_idx];
            const uint4 v2 = src_vec[base + 64 + lane_idx];
            const uint4 v3 = src_vec[base + 96 + lane_idx];
            dst_vec[base + lane_idx] = v0;
            dst_vec[base + 32 + lane_idx] = v1;
            dst_vec[base + 64 + lane_idx] = v2;
            dst_vec[base + 96 + lane_idx] = v3;
        }
        for (int64_t base = full_unroll; base < num_vec; base += 32) {
            if (base + lane_idx < num_vec)
                dst_vec[base + lane_idx] = src_vec[base + lane_idx];
        }
        for (int64_t i = num_vec * 16 + lane_idx; i < num_bytes; i += 32)
            dst[i] = src[i];
    } else {
        for (int64_t i = lane_idx; i < num_bytes; i += 32)
            dst[i] = src[i];
    }
}
}  // namespace deep_ep::elastic::ep_mod_native_combine_detail


namespace deep_ep::elastic {

template <bool kIsScaleupNVLink,
          bool kUseExpandedLayout, bool kAllowMultipleReduction,
          int kNumSMs, int kNumWarps,
          int kNumRanks,
          int kHidden,
          int kNumMaxTokensPerRank,
          int kNumExperts, int kNumTopk,
          int kNumQPs, int64_t kNumTimeoutCycles,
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
#if !USE_MUSA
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
    extern __shared__ __align__(ptx::kNumTMAAlignBytes) int8_t smem[];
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
    const auto gin = handle::NCCLGin(nccl_dev_comm, nccl_window, qp_idx, sharing_mode);

    // Full barrier to ensure the remote buffer is available
    const auto workspace_layout = layout::WorkspaceLayout(workspace, 1, kNumRanks, kNumExperts);
    comm::gpu_barrier<kIsScaleupNVLink, 1, kNumRanks,
                      kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kCombineTag0, false, false, true>(
        gin, workspace_layout, 0, rank_idx, sm_idx, thread_idx);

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
        gin, workspace_layout, 0, rank_idx, sm_idx, thread_idx);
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
    extern __shared__ __align__(ptx::kNumTMAAlignBytes) int8_t smem[];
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
    const auto gin = handle::NCCLGin(nccl_dev_comm, nccl_window, qp_idx, sharing_mode);

    // Full barrier to ensure the remote buffer is available
    const auto workspace_layout = layout::WorkspaceLayout(workspace, 1, kNumRanks, kNumExperts);
    comm::gpu_barrier<kIsScaleupNVLink, 1, kNumRanks,
                      kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kCombineTag0, false, false, true>(
        gin, workspace_layout, 0, rank_idx, sm_idx, thread_idx);

    // Optional SMEM staging for local reduction burst write on MUSA NVLink
    constexpr bool kUseLocalReduceStage = kIsScaleupNVLink and kUseExpandedLayout and kAllowMultipleReduction and
        (kNumHiddenBytes % 512 == 0);
    constexpr int kStageChunkBytes = 2048;
    __shared__ __align__(256) uint8_t s_push_stage[kUseLocalReduceStage ? kNumWarps * kStageChunkBytes : 1];
    const int raw_warp_idx = ptx::get_warp_idx();

    // Balanced token partitioning across all warps
    constexpr int kTotalWarps = kNumSMs * kNumWarps;
    const int token_start_idx = static_cast<int>((static_cast<int64_t>(global_warp_idx) * num_reduced_tokens) / kTotalWarps);
    const int token_end_idx = static_cast<int>((static_cast<int64_t>(global_warp_idx + 1) * num_reduced_tokens) / kTotalWarps);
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
        if (no_local_reduce) {
            int token_idx_in_tensor = i;
            if constexpr (kUseExpandedLayout)
                token_idx_in_tensor = ptx::exchange(stored_topk_slot_idx, ptx::get_master_lane_idx(reduce_valid_mask));

            // No reduce
            const auto* src_token_ptr = reinterpret_cast<const uint8_t*>(
                math::advance_ptr<int4>(x, static_cast<int64_t>(token_idx_in_tensor) * kNumHiddenBytes));
            ep_mod_native_combine_detail::copy_bytes_warp(
                reinterpret_cast<uint8_t*>(master_token_buffer.get_hidden_ptr()),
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
            const int num_local_slots = __popc(reduce_valid_mask);

            if constexpr (kUseLocalReduceStage) {
                // Reduce in chunks into local SMEM (zero register spills), then burst-push to remote peer
                auto* staged = s_push_stage + raw_warp_idx * kStageChunkBytes;
                auto* remote_dst = reinterpret_cast<uint8_t*>(master_token_buffer.get_hidden_ptr());
                for (int off = 0; off < kNumHiddenBytes; off += kStageChunkBytes) {
                    const int bytes = (kNumHiddenBytes - off) < kStageChunkBytes ? (kNumHiddenBytes - off) : kStageChunkBytes;
                    const int chunk_vecs = bytes / static_cast<int>(sizeof(uint4));
                    auto* staged_vec = reinterpret_cast<uint4*>(staged);
                    for (int v_base = 0; v_base < chunk_vecs; v_base += 128) {
                        const int rem_groups = (chunk_vecs - v_base) / 32;
                        if (rem_groups >= 4) {
                            float2 acc[16] = {};
                            for (int s = 0; s < num_local_slots; ++s) {
                                const auto* src_vec = reinterpret_cast<const uint4*>(
                                    math::advance_ptr(x, static_cast<int64_t>(topk_slot_idx[s]) * kNumHiddenBytes + off));
                                uint4 vals[4];
                                #pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    vals[j] = src_vec[v_base + j * 32 + lane_idx];
                                const auto* bf2 = reinterpret_cast<const nv_bfloat162*>(vals);
                                #pragma unroll
                                for (int j = 0; j < 16; ++j)
                                    ptx::accumulate(acc[j], bf2[j]);
                            }
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                uint4 out_v;
                                auto* bf2 = reinterpret_cast<nv_bfloat162*>(&out_v);
                                #pragma unroll
                                for (int l = 0; l < 4; ++l)
                                    bf2[l] = __float22bfloat162_rn(acc[j * 4 + l]);
                                staged_vec[v_base + j * 32 + lane_idx] = out_v;
                            }
                        } else {
                            for (int g = 0; g < rem_groups; ++g) {
                                float2 acc[4] = {};
                                for (int s = 0; s < num_local_slots; ++s) {
                                    const auto* src_vec = reinterpret_cast<const uint4*>(
                                        math::advance_ptr(x, static_cast<int64_t>(topk_slot_idx[s]) * kNumHiddenBytes + off));
                                    const uint4 val = src_vec[v_base + g * 32 + lane_idx];
                                    const auto* bf2 = reinterpret_cast<const nv_bfloat162*>(&val);
                                    #pragma unroll
                                    for (int l = 0; l < 4; ++l)
                                        ptx::accumulate(acc[l], bf2[l]);
                                }
                                uint4 out_v;
                                auto* bf2 = reinterpret_cast<nv_bfloat162*>(&out_v);
                                #pragma unroll
                                for (int l = 0; l < 4; ++l)
                                    bf2[l] = __float22bfloat162_rn(acc[l]);
                                staged_vec[v_base + g * 32 + lane_idx] = out_v;
                            }
                        }
                    }
                    __syncwarp();
                    ep_mod_native_combine_detail::copy_bytes_warp(remote_dst + off, staged, bytes, lane_idx);
                    __syncwarp();
                }
            } else {
                constexpr int kUnrollFactor = get_max_unroll_factor<kHiddenVec, 4>();
                combine_reduce<kHiddenVec, kUnrollFactor, math::constexpr_ceil_div(kNumTopk, kNumRanks)>(
                    lane_idx, topk_slot_idx, static_cast<combine_vec_t*>(master_token_buffer.get_hidden_ptr()),
                    /* Get source base */ [=](const int& slot_idx) {
                        return math::advance_ptr<combine_vec_t>(
                            x, slot_idx * static_cast<int64_t>(kNumHiddenBytes));
                    },
                    /* Wait buffer release */ [=]() {
                        __syncwarp();
                    }
                );
                __syncwarp();
            }
        } else {
            // No local reduction, send all data (expanded send)

            for (int k = 0; k < kNumTopk; ++ k) {
                const auto slot_idx = ptx::exchange(stored_topk_slot_idx, k);
                if (slot_idx >= 0) {
                    const auto* src_token_ptr = reinterpret_cast<const uint8_t*>(
                        math::advance_ptr<int4>(x, slot_idx * static_cast<int64_t>(kNumHiddenBytes)));
                    const auto token_buffer = recv_buffer.get_rank_buffer(k).get_token_buffer(src_token_idx);
                    if (nvlink_bypass) {
                        ep_mod_native_combine_detail::copy_bytes_warp(
                            reinterpret_cast<uint8_t*>(gin.get_sym_ptr<team_t>(token_buffer.get_base_ptr(), src_rank_idx)),
                            src_token_ptr, kNumHiddenBytes, lane_idx);
                    } else {
                        const auto send_token_buffer =
                            send_buffer.get_rank_buffer(src_rank_idx).get_token_buffer(src_token_idx * kNumTopk + k);
                        ep_mod_native_combine_detail::copy_bytes_warp(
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
            master_token_buffer.get_topk_weights_ptr()[lane_idx] = value;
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
        gin, workspace_layout, 0, rank_idx, sm_idx, thread_idx);

#endif
}

}  // deep_ep::elastic
