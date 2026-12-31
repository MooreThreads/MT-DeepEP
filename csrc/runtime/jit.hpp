#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include <deep_ep/common/compiled.cuh>
#include <deep_jit/backend/musa/backend.hpp>
#include <deep_jit/python_api.hpp>

#include "../utils/system.hpp"

namespace deep_ep {

inline deep_jit::LazyInit<deep_jit::Runtime<deep_jit::MUSA>> jit(nullptr);

inline void init_jit(const std::string& library_root_path, const std::string& nccl_root_path,
                     const std::string& mccl_identity = "") {
    const auto library_root = std::filesystem::absolute(library_root_path);
    const auto library_include_dir = library_root / "include";
    const auto nccl_include_dir = std::filesystem::absolute(
        std::filesystem::path(nccl_root_path) / "include");
    const auto config = deep_jit::Config(
        library_root,
        "EP",
        {},
        {library_include_dir},
        {"deep_ep/"});

    jit = deep_jit::LazyInit<deep_jit::Runtime<deep_jit::MUSA>>([config, nccl_include_dir, mccl_identity] {
        auto runtime = std::make_shared<deep_jit::Runtime<deep_jit::MUSA>>(config);

        // Keep the NCCL include path in compiler options so it participates in the cache key.
        // DeepEP's own include path stays path-independent because its contents are tracked by the parser.
        auto& nvcc_flags = *runtime->default_compiler_options.nvcc_flags;
        nvcc_flags.emplace_back("-I" + nccl_include_dir.string());
        if (not mccl_identity.empty())
            nvcc_flags.emplace_back("-DEP_MCCL_BUILD_" + mccl_identity);
        nvcc_flags.emplace_back("-DEP_NUM_TOPK_IDX_BITS=" + std::to_string(EP_NUM_TOPK_IDX_BITS));
        if (get_env<int>("EP_GIN_GDAKI_DEBUG", 0))
            nvcc_flags.emplace_back("-DMCCL_DEVICE_GIN_GDAKI_ENABLE_DEBUG=1");
        return runtime;
    });
}

inline void clear_jit() noexcept {
    if (auto runtime = jit.try_get())
        runtime->mem_cache.cache.clear();
    jit.reset();
}

inline void register_apis(pybind11::module_& module) {
    deep_jit::register_python_api(module, jit);
    module.def("init_jit", &init_jit,
               pybind11::arg("library_root_path"),
               pybind11::arg("nccl_root_path"),
               pybind11::arg("mccl_identity") = "");
    module.def("clear_jit", &clear_jit);
}

}  // namespace deep_ep
