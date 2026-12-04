#pragma once

#include <cstdint>


namespace deep_ep::elastic {

constexpr int kEngramCacheProbe = 32;

__device__ __forceinline__ int engram_hash(unsigned long long key, int mask) {
    key ^= key >> 30;
    key *= 0xbf58476d1ce4e5b9ull;
    key ^= key >> 27;
    return static_cast<int>(key) & mask;
}

__device__ __forceinline__ unsigned long long engram_cache_key(int layer, int index) {
    return (static_cast<unsigned long long>(static_cast<unsigned>(layer)) + 1ull) << 32 |
           (static_cast<unsigned long long>(static_cast<unsigned>(index)) + 1ull);
}

__device__ __forceinline__ void engram_copy_bytes(void* dst, const void* src, int num_bytes) {
    auto* dst_bytes = static_cast<uint8_t*>(dst);
    const auto* src_bytes = static_cast<const uint8_t*>(src);
    int offset = 0;
    if ((reinterpret_cast<uintptr_t>(dst_bytes) % 16) == 0 and
        (reinterpret_cast<uintptr_t>(src_bytes) % 16) == 0) {
        for (; offset + 16 <= num_bytes; offset += 16)
            *reinterpret_cast<int4*>(dst_bytes + offset) = *reinterpret_cast<const int4*>(src_bytes + offset);
    }
    for (; offset < num_bytes; ++offset)
        dst_bytes[offset] = src_bytes[offset];
}

// Stop at the first empty slot, matching engram_cache_insert. A full probe
// window is a miss: the row is fetched again and the insert is skipped.
__device__ __forceinline__ int engram_cache_find(const unsigned long long* keys, int mask,
                                                 unsigned long long key) {
    if (mask < 0)
        return -1;
    const int start = engram_hash(key, mask);
    for (int step = 0; step < kEngramCacheProbe; ++step) {
        const int slot = (start + step) & mask;
        const unsigned long long found = __ldg(keys + slot);
        if (found == key)
            return slot;
        if (found == 0ull)
            return -1;
    }
    return -1;
}

// Publish into an empty slot only. The thread that wins the slot copies the
// row; a later kernel on the same stream observes the pair together.
__device__ __forceinline__ void engram_cache_insert(unsigned long long* keys, void* rows, int mask,
                                                    unsigned long long key, const void* src, int num_bytes) {
    if (mask < 0)
        return;
    const int start = engram_hash(key, mask);
    for (int step = 0; step < kEngramCacheProbe; ++step) {
        const int slot = (start + step) & mask;
        const unsigned long long old = atomicCAS(keys + slot, 0ull, key);
        if (old == key)
            return;
        if (old == 0ull) {
            engram_copy_bytes(static_cast<char*>(rows) + static_cast<int64_t>(slot) * num_bytes, src, num_bytes);
            return;
        }
    }
}

} // namespace deep_ep::elastic
