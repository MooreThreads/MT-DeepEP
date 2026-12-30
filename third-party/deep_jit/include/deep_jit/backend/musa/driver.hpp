#pragma once

#include <musa.h>

#include <deep_jit/utils/exception.hpp>
#include <deep_jit/utils/lazy.hpp>

DJ_STATIC_ASSERT(MUSA_VERSION >= 50100, "DeepJIT requires MUSA 5.1 or newer");

namespace deep_jit::cuda::driver {

DJ_DECL_LAZY_DL_HANDLE(get_musa_handle, "libmusa.so.1");

DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muGetErrorName);
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muGetErrorString);
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muDeviceGet);
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muDeviceGetAttribute);
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muFuncSetAttribute);
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muLaunchKernelEx);
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muStreamBatchMemOp);
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muLibraryLoadFromFile)
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muLibraryUnload)
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muLibraryGetKernelCount)
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muLibraryEnumerateKernels)
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muKernelGetFunction)
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muKernelGetName)

// VMM operations
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muMemAddressFree)
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muMemAddressReserve)
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muMemCreate)
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muMemExportToShareableHandle)
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muMemGetAccess)
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muMemGetAllocationGranularity)
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muMemGetAllocationPropertiesFromHandle)
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muMemImportFromShareableHandle)
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muMemMap)
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muMemRelease)
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muMemRetainAllocationHandle)
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muMemSetAccess)
DJ_DECL_LAZY_DL_FUNCTION(get_musa_handle, muMemUnmap)

inline void check_musa_driver(const MUresult error, const char* expression) {
    if (error == MUSA_SUCCESS)
        return;

    const char* error_name = nullptr;
    const char* error_description = nullptr;
    if (lazy_muGetErrorName(error, &error_name) != MUSA_SUCCESS or error_name == nullptr)
        error_name = "unknown";
    if (lazy_muGetErrorString(error, &error_description) != MUSA_SUCCESS or error_description == nullptr)
        error_description = "unknown";
    DJ_PANIC("{} failed with MUSA driver error {} ({}): {}",
             expression,
             static_cast<int>(error),
             error_name,
             error_description);
}

#ifndef DJ_MUSA_DRIVER_CHECK
#define DJ_MUSA_DRIVER_CHECK(expr) ::deep_jit::cuda::driver::check_musa_driver((expr), #expr)
#endif

}  // namespace deep_jit::cuda::driver
