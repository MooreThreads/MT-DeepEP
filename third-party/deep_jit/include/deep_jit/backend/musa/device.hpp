#pragma once

#include <cstdint>
#include <string>
#include <utility>

#include <musa_runtime_api.h>

#include <deep_jit/utils/exception.hpp>

namespace deep_jit::cuda {

inline void check_musa_runtime(const musaError_t error, const char* expression) {
    if (error != musaSuccess) {
        DJ_PANIC("{} failed with MUSA error {} ({}): {}",
                 expression,
                 static_cast<int>(error),
                 musaGetErrorName(error),
                 musaGetErrorString(error));
    }
}

#ifndef DJ_MUSA_RUNTIME_CHECK
#define DJ_MUSA_RUNTIME_CHECK(expr) ::deep_jit::cuda::check_musa_runtime((expr), #expr)
#endif

class Device {
    musaDeviceProp prop{};
    int64_t clock_rate = 0;
    bool initialized = false;

public:
    const musaDeviceProp& get_prop() {
        if (not initialized) {
            int device_index = 0;
            DJ_MUSA_RUNTIME_CHECK(musaGetDevice(&device_index));
            DJ_MUSA_RUNTIME_CHECK(musaFree(nullptr));
            DJ_MUSA_RUNTIME_CHECK(musaGetDeviceProperties(&prop, device_index));
            initialized = true;
        }
        return prop;
    }

    int get_num_sms() { return get_prop().multiProcessorCount; }

    int get_num_l2_cache_bytes() { return get_prop().l2CacheSize; }

    int get_num_smem_bytes() { return static_cast<int>(get_prop().sharedMemPerBlockOptin); }

    int64_t get_clock_rate() {
        if (clock_rate == 0) {
            int device_index = 0;
            int rate = 0;
            DJ_MUSA_RUNTIME_CHECK(musaGetDevice(&device_index));
            DJ_MUSA_RUNTIME_CHECK(musaDeviceGetAttribute(&rate, musaDevAttrClockRate, device_index));
            clock_rate = static_cast<int64_t>(rate) * 1000;
        }
        return clock_rate;
    }

    int get_arch_major() { return get_prop().major; }

    int get_arch_minor() { return get_prop().minor; }

    std::pair<int, int> get_arch_pair() { return {get_arch_major(), get_arch_minor()}; }

    std::string get_arch(const bool = true, const bool = false) {
        const auto [major, minor] = get_arch_pair();
        return std::to_string(major * 10 + minor);
    }
};

}  // namespace deep_jit::cuda
