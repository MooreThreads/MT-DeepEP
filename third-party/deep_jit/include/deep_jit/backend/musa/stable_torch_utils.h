#pragma once

#include <cstdint>

#include <musa.h>
#include <musa_runtime_api.h>

// Expose the MUSA declarations in Torch's shims without adding USE_MUSA to
// the rest of the including translation unit.
#ifndef USE_MUSA
#define DEEP_JIT_UNDEFINE_USE_MUSA
#define USE_MUSA
#endif
#if __has_include(<torch_musa/share/generated_cuda_compatible/include/torch/csrc/inductor/aoti_torch/c/shim.h>)
#include <torch_musa/share/generated_cuda_compatible/include/torch/csrc/inductor/aoti_torch/c/shim.h>
#else
#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#endif
#include <torch/csrc/stable/accelerator.h>
#include <torch/headeronly/util/shim_utils.h>
#ifdef DEEP_JIT_UNDEFINE_USE_MUSA
#undef USE_MUSA
#undef DEEP_JIT_UNDEFINE_USE_MUSA
#endif

namespace deep_jit::cuda {

// Returns the current CUDA stream for use with the CUDA Driver API.
inline MUstream get_current_musa_stream(const int32_t device_index) {
    void* stream_ptr = nullptr;
    TORCH_ERROR_CODE_CHECK(
        aoti_torch_get_current_musa_stream(device_index, &stream_ptr));
    return static_cast<MUstream>(stream_ptr);
}

class TorchMUSAStreamGuard {
public:
    TorchMUSAStreamGuard() = delete;

    explicit TorchMUSAStreamGuard(musaStream_t stream, int32_t device_index) {
        TORCH_ERROR_CODE_CHECK(
            aoti_torch_create_musa_stream_guard(
                static_cast<void*>(stream), device_index, &guard_));
    }

    ~TorchMUSAStreamGuard() {
        if (guard_)
            (void)aoti_torch_delete_musa_stream_guard(guard_);
    }

    // Match c10::cuda::CUDAStreamGuard: copying is disallowed because the
    // guard has unique ownership, and moving is disallowed because an RAII
    // stream guard has no uninitialized state to leave behind.
    TorchMUSAStreamGuard(const TorchMUSAStreamGuard&) = delete;
    TorchMUSAStreamGuard& operator=(const TorchMUSAStreamGuard&) = delete;
    TorchMUSAStreamGuard(TorchMUSAStreamGuard&&) = delete;
    TorchMUSAStreamGuard& operator=(TorchMUSAStreamGuard&&) = delete;

private:
    MUSAStreamGuardHandle guard_ = nullptr;
};

}  // namespace deep_jit::cuda
