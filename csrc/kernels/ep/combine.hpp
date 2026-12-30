#pragma once

#include <algorithm>
#include <cstdint>
#include <format>
#include <string>

#include <ATen/cuda/CUDAContext.h>
#include <nccl.h>

#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>
#include <deep_ep/layout/ep/token.cuh>

#include "../../runtime/jit.hpp"

namespace deep_ep::ep {

enum class CombineReceiveLayout { Interleaved, SeparatePayload };

struct CombineReceiveBuffer {
    void* data;
    CombineReceiveLayout layout;
};

static layout::TokenLayout get_combine_token_layout(
    const int& hidden, const int& elem_size, const int& num_topk) {
    return layout::TokenLayout(hidden * elem_size, 0, num_topk, false);
}

static CombineReceiveBuffer launch_combine(void* x,
                            void* topk_weights,
                            int* src_metadata,
                            int* psum_num_recv_tokens_per_scaleup_rank,
                            int* token_metadata_at_forward,
                            int* channel_linked_list,
                            const deep_jit::NoRefPtr& nccl_dev_comm, const ncclWindow_t& nccl_window,
                            void* buffer, void* workspace,
                            const int& num_reduced_tokens, const int& num_max_tokens_per_rank,
                            const int& hidden,
                            const int& num_experts, const int& num_topk,
                            const int& num_qps, const int64_t& num_timeout_cycles,
                            const int& num_scaleout_ranks, const int& num_scaleup_ranks,
                            const int& scaleout_rank_idx, const int& scaleup_rank_idx,
                            const bool& is_scaleup_nvlink,
                            const int& num_sms, const int& num_smem_bytes,
                            const int& num_channels,
                            const bool& use_expanded_layout, const bool& allow_multiple_reduction,
                            const at::cuda::CUDAStream& stream) {
    auto receive_layout = CombineReceiveLayout::Interleaved;
#if defined(MUSART_VERSION)
    const int hidden_bytes = hidden * sizeof(nv_bfloat16);
    if (is_scaleup_nvlink && allow_multiple_reduction &&
        num_scaleout_ranks == 1 && num_scaleup_ranks == 8 && hidden_bytes >= 4096 && hidden_bytes % 512 == 0 &&
        (num_max_tokens_per_rank >= 512 ||
         (use_expanded_layout && num_topk >= 2 && num_max_tokens_per_rank >= 64 && num_max_tokens_per_rank <= 256)))
        receive_layout = CombineReceiveLayout::SeparatePayload;
#endif

    // Maximize shared memory utilization
    const auto token_layout = get_combine_token_layout(hidden, sizeof(nv_bfloat16), num_topk);
    auto num_warps = std::min(num_smem_bytes / token_layout.get_num_bytes<true>(), 32);

#if defined(MUSART_VERSION)
    if (num_scaleout_ranks == 1 && is_scaleup_nvlink)
        num_warps = 32;
#endif
    // Decide warps
    int num_scaleup_warps = 0, num_forward_warps = 0;
    if (num_scaleout_ranks > 1) {
        EP_HOST_ASSERT(num_channels % num_sms == 0 and
                       "Invalid number of channels or SMs, you may use a different SM count than dispatch");
        EP_HOST_ASSERT(num_channels / num_sms <= 16);

        num_forward_warps = num_channels / num_sms;
#if defined(MUSART_VERSION)
        // MUSA hybrid_combine with allow_multiple_reduction uses zero SMEM (direct __stcs / combine_reduce);
        // balance scale-up vs forward warps: 24+8 for bulk-sync multi-node (T>1536, K>=8), 16+8 for other large T, 16+4 for small T.
        int su_mult = 1;
        if (allow_multiple_reduction && num_scaleup_ranks >= 8 && (num_scaleup_ranks % 2 == 0)) {
            if (num_scaleout_ranks >= 2 && num_max_tokens_per_rank > 1536 && num_topk >= 8 && num_forward_warps == 8)
                su_mult = 3;  // 24 + 8 = 32 warps/SM for bulk-sync overlapped multi-node hybrid combine
            else if (num_forward_warps <= 4 && num_scaleup_ranks % 4 == 0)
                su_mult = 4;
            else if (num_forward_warps * 3 <= 32)
                su_mult = 2;
        }
        num_scaleup_warps = num_forward_warps * su_mult;
        num_warps = num_scaleup_warps + num_forward_warps;
        if (not allow_multiple_reduction) {
            EP_HOST_ASSERT(num_warps * token_layout.get_num_bytes<true>() <= num_smem_bytes and
                           "Invalid combine SM count, please try to match your dispatch config");
        }
#else
        num_scaleup_warps = num_forward_warps;
        num_warps = num_scaleup_warps + num_forward_warps;
        EP_HOST_ASSERT(num_warps * token_layout.get_num_bytes<true>() <= num_smem_bytes and
                       "Invalid combine SM count, please try to match your dispatch config");
#endif
    }

    const auto num_threads = num_warps * 32;

    // Compile
    std::string header_name, func_name;
    if (num_scaleout_ranks == 1) {
        header_name = "combine";
        func_name = std::format("combine_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>",
                                is_scaleup_nvlink,
                                use_expanded_layout, allow_multiple_reduction,
                                num_sms,
                                num_threads / 32,
                                num_scaleup_ranks * num_scaleout_ranks,
                                hidden,
                                num_max_tokens_per_rank,
                                num_experts,
                                num_topk,
                                num_qps, num_timeout_cycles,
                                receive_layout == CombineReceiveLayout::SeparatePayload);
    } else {
        header_name = "hybrid_combine";
        func_name = std::format("hybrid_combine_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>",
                                use_expanded_layout, allow_multiple_reduction,
                                num_sms,
                                num_scaleup_warps, num_forward_warps,
                                num_scaleout_ranks, num_scaleup_ranks,
                                hidden,
                                num_max_tokens_per_rank,
                                num_experts,
                                num_topk,
                                num_qps,
                                num_timeout_cycles);
    }
    const auto kernel = jit->compile("combine", std::format(R"(
#include <deep_ep/impls/ep/{}.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_ep::ep::{});
}}
)", header_name, func_name));

    // Allocate the buffers described by the kernel layout. The opt-in device
    // capacity also includes compiler-generated static shared memory.
#if defined(MUSART_VERSION)
    const int launch_smem_bytes = (num_scaleout_ranks > 1 and not allow_multiple_reduction)
        ? num_warps * token_layout.get_num_bytes<true>()
        : 0;
    EP_HOST_ASSERT(launch_smem_bytes <= num_smem_bytes);
#endif

    // Launch
    const auto options = deep_jit::cuda::LaunchOptions {
        .stream = stream.stream(),
#if defined(MUSART_VERSION)
        .num_smem_bytes = launch_smem_bytes,
#else
            .num_smem_bytes = num_smem_bytes,
#endif
        .grid_dim = dim3(num_sms, 1, 1),
        .block_dim = dim3(num_threads, 1, 1),
#if defined(MUSART_VERSION)
        .cluster_dim = dim3(1, 1, 1),
        .cooperative = false,
#else
        .cluster_dim = dim3(2 - (num_sms % 2), 1, 1),
        .cooperative = true,
#endif
    };
    if (num_scaleout_ranks == 1) {
        jit->launch(
            kernel, options,
            static_cast<nv_bfloat16*>(x), static_cast<float*>(topk_weights),
            src_metadata, psum_num_recv_tokens_per_scaleup_rank,
            nccl_dev_comm, nccl_window,
            buffer, workspace,
            scaleup_rank_idx,
            num_reduced_tokens
        );
    } else {
        jit->launch(
            kernel, options,
            static_cast<nv_bfloat16*>(x), static_cast<float*>(topk_weights),
            src_metadata,
            psum_num_recv_tokens_per_scaleup_rank,
            token_metadata_at_forward,
            channel_linked_list,
            nccl_dev_comm, nccl_window,
            buffer, workspace,
            scaleout_rank_idx, scaleup_rank_idx,
            num_reduced_tokens
        );
    }

    // Return the buffer to be reduced
    if (num_scaleout_ranks == 1)
        return {buffer, receive_layout};

    // For hybrid mode, we have to skip the scale-up buffer
    const bool is_scaleup_buffer_rank_layout =
        allow_multiple_reduction ? (num_scaleup_ranks <= num_topk) : false;
    const auto scaleup_buffer = layout::BufferLayout<false>(
        token_layout, 
        is_scaleup_buffer_rank_layout ? num_scaleup_ranks : num_topk,
        num_scaleout_ranks * num_max_tokens_per_rank,
        buffer);
    return {scaleup_buffer.get_buffer_end_ptr(), receive_layout};
}

static void launch_combine_reduce_epilogue(void* combined_x,
                                           float* combined_topk_weights,
                                           topk_idx_t* combined_topk_idx,
                                           const int& num_combined_tokens, const int& num_max_tokens_per_rank,
                                           const int& hidden,
                                           const int& num_experts, const int& num_topk,
                                           const CombineReceiveBuffer& reduce_buffer,
                                           void* bias_0, void* bias_1,
                                           const int& num_scaleout_ranks, const int& num_scaleup_ranks,
                                           const int& scaleout_rank_idx, const int& scaleup_rank_idx,
                                           const int& num_sms, const int& num_smem_bytes,
                                           const bool& use_expanded_layout, const bool& allow_multiple_reduction,
                                           const at::cuda::CUDAStream& stream) {
    // Maximize shared memory utilization
    // Too many warps may cause performance degrade, so we limit into 1024
#if defined(MUSART_VERSION)
    // MUSA combine_reduce_epilogue uses 0 SMEM; lift warp count to hide HBM gather latency across peer buffers.
    const int num_warps = 32;
#else
    const auto token_layout = layout::TokenLayout(hidden * sizeof(nv_bfloat16), 0, 0, false);
    const auto num_warps = std::min<int>(num_smem_bytes / token_layout.get_num_bytes<false>(), 32);
#endif
    const auto num_threads = num_warps * 32;
    // Compile
    const auto kernel = jit->compile("combine_reduce_epilogue", std::format(R"(
#include <deep_ep/impls/ep/combine_reduce_epilogue.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_ep::ep::combine_reduce_epilogue_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}
)", use_expanded_layout, allow_multiple_reduction,
        num_sms, num_threads / 32,
        num_scaleout_ranks, num_scaleup_ranks,
        hidden,
        num_max_tokens_per_rank,
        num_experts, num_topk, reduce_buffer.layout == CombineReceiveLayout::SeparatePayload));

    // Launch
    jit->launch(
        kernel, {
            .stream = stream.stream(),
#if defined(MUSART_VERSION)
            .num_smem_bytes = 0,
#else
            .num_smem_bytes = num_smem_bytes,
#endif
            .grid_dim = dim3(num_sms, 1, 1),
            .block_dim = dim3(num_threads, 1, 1),
#if defined(MUSART_VERSION)
            .enable_pdl = false,
#else
            .enable_pdl = true,
#endif
        },
        static_cast<nv_bfloat16*>(combined_x),
        combined_topk_weights,
        combined_topk_idx,
        reduce_buffer.data,
        bias_0, bias_1,
        num_combined_tokens,
        scaleout_rank_idx, scaleup_rank_idx
    );
}

}  // namespace deep_ep::ep
