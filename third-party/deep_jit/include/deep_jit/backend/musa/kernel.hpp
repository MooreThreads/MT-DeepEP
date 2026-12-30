#pragma once

#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string_view>
#include <type_traits>

#include <musa.h>

#include <deep_jit/backend/musa/driver.hpp>
#include <deep_jit/backend/musa/options.hpp>
#include <deep_jit/backend/musa/stable_torch_utils.h>
#include <deep_jit/utils/env.hpp>
#include <deep_jit/utils/exception.hpp>
#include <deep_jit/utils/gil.hpp>
#include <deep_jit/utils/no_ref_ptr.hpp>

namespace deep_jit::cuda {

template <typename T>
inline void* kernel_arg_pointer(const T& value) {
    if constexpr (std::is_base_of_v<NoRefPtr, std::decay_t<T>>) {
        return value.ptr;
    } else {
        return const_cast<void*>(static_cast<const void*>(&value));
    }
}

// Immutable CUDA kernel handles with shared ownership. Driver resources are
// unloaded when the last shared owner is destroyed.
class Kernel {
public:
    MUlibrary library_handle{};
    MUfunction kernel_handle{};

    Kernel(const MUlibrary library_handle, const MUfunction kernel_handle)
        : library_handle(library_handle), kernel_handle(kernel_handle) {}

    ~Kernel() { unload(); }
    Kernel(const Kernel&) = delete;
    Kernel& operator=(const Kernel&) = delete;
    Kernel(Kernel&&) = delete;
    Kernel& operator=(Kernel&&) = delete;

    static std::shared_ptr<Kernel> load(const std::filesystem::path& dir, const Env& env) {
        // Release GIL to let other Python threads run
        [[maybe_unused]] GilScopedRelease gil_release;

        // Check existence
        const auto cubin_path = dir / "kernel.cubin";
        if (not std::filesystem::is_regular_file(cubin_path))
            DJ_PANIC("missing MUSA kernel image: {}", cubin_path.string());

        const bool debug = env.get<bool>("JIT_DEBUG", false);
        const bool print_load_time = debug or env.get<bool>("JIT_PRINT_LOAD_TIME", false);
        if (debug) {
            std::fprintf(stdout, "Loading MUSA kernel image: %s\n", cubin_path.string().c_str());
            std::fflush(stdout);
        }
        const auto start_time = std::chrono::steady_clock::now();

        // Load kernel
        MUlibrary library_handle{};
        MUkernel library_kernel_handle{};
        MUfunction kernel_handle{};
        DJ_MUSA_DRIVER_CHECK(driver::lazy_muLibraryLoadFromFile(
            &library_handle, cubin_path.c_str(), nullptr, nullptr, 0, nullptr, nullptr, 0));
        try {
            unsigned int num_kernels = 0;
            DJ_MUSA_DRIVER_CHECK(driver::lazy_muLibraryGetKernelCount(&num_kernels, library_handle));

            std::vector<MUkernel> kernel_handles(num_kernels);
            if (num_kernels > 0) {
                DJ_MUSA_DRIVER_CHECK(driver::lazy_muLibraryEnumerateKernels(
                    kernel_handles.data(), num_kernels, library_handle));
            }

            constexpr std::string_view kConstCalcProgSuffix = "_ConstCalcProg";
            unsigned int num_user_kernels = 0;
            for (const auto candidate: kernel_handles) {
                const char* name = nullptr;
                DJ_MUSA_DRIVER_CHECK(driver::lazy_muKernelGetName(&name, candidate));
                DJ_HOST_ASSERT(name != nullptr, "MUSA kernel name must not be null");

                const std::string_view candidate_name(name);
                const bool is_const_calc_prog =
                    candidate_name.size() >= kConstCalcProgSuffix.size() and
                    candidate_name.compare(candidate_name.size() - kConstCalcProgSuffix.size(),
                                           kConstCalcProgSuffix.size(),
                                           kConstCalcProgSuffix) == 0;
                if (candidate_name == "_trap_handler" or is_const_calc_prog)
                    continue;

                library_kernel_handle = candidate;
                ++num_user_kernels;
            }

            if (num_user_kernels != 1) {
                DJ_PANIC("expected exactly one non-helper MUSA kernel in {} (found {} of {} entries)",
                         cubin_path.string(),
                         num_user_kernels,
                         num_kernels);
            }

            DJ_MUSA_DRIVER_CHECK(
                driver::lazy_muKernelGetFunction(&kernel_handle, library_kernel_handle));
            DJ_HOST_ASSERT(kernel_handle != nullptr, "MUSA kernel must not be null");
        } catch (...) {
            driver::lazy_muLibraryUnload(library_handle);
            throw;
        }

        if (print_load_time) {
            const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start_time;
            std::fprintf(stdout,
                         "MUSA load time (%s): %.2f ms\n",
                         dir.string().c_str(),
                         elapsed.count());
            std::fflush(stdout);
        }
        return std::make_shared<Kernel>(library_handle, kernel_handle);
    }

    template <typename... Args>
    void launch(const LaunchOptions& launch_options, const Args&... args) const {
        // Release GIL to let other Python threads run
        [[maybe_unused]] GilScopedRelease gil_release;

        // Checks
        DJ_HOST_ASSERT(kernel_handle != nullptr, "kernel must be loaded before launch");
        DJ_HOST_ASSERT(launch_options.num_smem_bytes.has_value(), "MUSA dynamic shared-memory size must be specified");
        DJ_HOST_ASSERT(launch_options.grid_dim.has_value(), "MUSA grid dimension must be specified");
        DJ_HOST_ASSERT(launch_options.block_dim.has_value(), "MUSA block dimension must be specified");
#if 0
        DJ_HOST_ASSERT(launch_options.cluster_dim.has_value(), "MUSA cluster dimension must be specified");
        DJ_HOST_ASSERT(launch_options.cooperative.has_value(), "MUSA cooperative option must be specified");
        DJ_HOST_ASSERT(launch_options.enable_pdl.has_value(), "MUSA PDL option must be specified");
#endif
        DJ_HOST_ASSERT(launch_options.nonportable_cluster_size_allowed.has_value(),
                       "MUSA non-portable cluster option must be specified");
        DJ_HOST_ASSERT(*launch_options.num_smem_bytes >= 0, "MUSA dynamic shared-memory size must not be negative");
        DJ_HOST_ASSERT(launch_options.grid_dim->x > 0 and launch_options.grid_dim->y > 0 and launch_options.grid_dim->z > 0,
                       "MUSA grid dimensions must be positive");
        DJ_HOST_ASSERT(launch_options.block_dim->x > 0 and launch_options.block_dim->y > 0 and launch_options.block_dim->z > 0,
                       "MUSA block dimensions must be positive");
        DJ_HOST_ASSERT(launch_options.cluster_dim->x > 0, "MUSA cluster dimension must be positive");
        DJ_HOST_ASSERT(launch_options.cluster_dim->y == 1 and launch_options.cluster_dim->z == 1,
                       "only one-dimensional MUSA clusters are supported");

        // Set **maximum** dynamic shared memory
        if (*launch_options.num_smem_bytes > 0) {
            DJ_MUSA_DRIVER_CHECK(driver::lazy_muFuncSetAttribute(
                kernel_handle, MU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                *launch_options.num_smem_bytes));
        }

        // Set non-portable cluster size
        // NOTES: you can not write `if (nonportable_cluster_size_allowed) ...`,
        // this may lead to a bug, e.g., launch with `= true` then `= false`,
        // in such case, the second launch will still use the first attribute
        // But, we still write this, because the launch overhead is important
        // And for `= true`'s side-effects for `= false` can be ignored
        if (*launch_options.nonportable_cluster_size_allowed) {
            DJ_MUSA_DRIVER_CHECK(driver::lazy_muFuncSetAttribute(
                kernel_handle, MU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1));
        }

        // NOTES: please enlarge the array size if you want more attributes
        std::array<MUlaunchAttribute, 3> attributes{};
        unsigned int num_attributes = 0;
#if 0
        if (*launch_options.cooperative) {
            auto& attribute = attributes[num_attributes ++];
            attribute.id = MU_LAUNCH_ATTRIBUTE_COOPERATIVE;
            attribute.value.cooperative = 1;
        }
        if (launch_options.cluster_dim->x > 1) {
            auto& attribute = attributes[num_attributes ++];
            attribute.id = MU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
            attribute.value.clusterDim.x = launch_options.cluster_dim->x;
            attribute.value.clusterDim.y = 1;
            attribute.value.clusterDim.z = 1;
        }
        if (*launch_options.enable_pdl) {
            auto& attribute = attributes[num_attributes ++];
            attribute.id = MU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
            attribute.value.programmaticStreamSerializationAllowed = 1;
        }
#endif

        // Set launch config
        void* kernel_arg_ptrs[sizeof...(Args) + 1] = {kernel_arg_pointer(args)..., nullptr};
        MUlaunchConfig config{};
        config.gridDimX = launch_options.grid_dim->x;
        config.gridDimY = launch_options.grid_dim->y;
        config.gridDimZ = launch_options.grid_dim->z;
        config.blockDimX = launch_options.block_dim->x;
        config.blockDimY = launch_options.block_dim->y;
        config.blockDimZ = launch_options.block_dim->z;
        config.sharedMemBytes = *launch_options.num_smem_bytes;
        config.hStream = launch_options.stream
            ? *launch_options.stream
            : get_current_musa_stream(torch::stable::accelerator::getCurrentDeviceIndex());
        config.attrs = num_attributes == 0 ? nullptr : attributes.data();
        config.numAttrs = num_attributes;
        DJ_MUSA_DRIVER_CHECK(driver::lazy_muLaunchKernelEx(
            &config, kernel_handle, sizeof...(Args) == 0 ? nullptr : kernel_arg_ptrs, nullptr));
    }

    void unload() noexcept {
        if (library_handle == nullptr)
            return;

        try {
            DJ_MUSA_DRIVER_CHECK(driver::lazy_muLibraryUnload(library_handle));
        } catch (...) {
        }
        library_handle = nullptr;
        kernel_handle = nullptr;
    }
};

}  // namespace deep_jit::cuda
