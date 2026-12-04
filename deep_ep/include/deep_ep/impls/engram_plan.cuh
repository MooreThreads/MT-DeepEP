#pragma once

#include <deep_ep/impls/engram_row.cuh>


namespace deep_ep::elastic {

// kKind 0: one representative per index. kKind 1: copy that row onto the
// duplicates. kKind 2: keep a representative miss in the HBM cache.
template <int kKind>
__global__ void __launch_bounds__(256, 1)
engram_plan_impl(const int* indices, int* rep, unsigned long long* slots, char* hit,
                 void* cache_rows, void* fetched, int n, int hidden_bytes, int mask, int layer) {
    const int stride = static_cast<int>(blockDim.x) * static_cast<int>(gridDim.x);
    for (int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
         i < n; i += stride) {
        if constexpr (kKind == 0) {
            rep[i] = i;
            const unsigned idx = static_cast<unsigned>(__ldg(indices + i));
            const unsigned long long packed =
                (static_cast<unsigned long long>(idx) + 1ull) << 32 | static_cast<unsigned>(i);
            int slot = engram_hash(static_cast<unsigned long long>(idx) + 1ull, mask);
            for (int step = 0; step <= mask; ++step) {
                const unsigned long long old = atomicCAS(slots + slot, 0ull, packed);
                if (old == 0ull)
                    break;
                if ((old >> 32) == (static_cast<unsigned long long>(idx) + 1ull)) {
                    rep[i] = static_cast<int>(old & 0xffffffffu);
                    break;
                }
                slot = (slot + 1) & mask;
            }
        } else if constexpr (kKind == 1) {
            const int representative = __ldg(rep + i);
            if (representative != i) {
                engram_copy_bytes(static_cast<char*>(fetched) + static_cast<int64_t>(i) * hidden_bytes,
                                  static_cast<const char*>(fetched) + static_cast<int64_t>(representative) * hidden_bytes,
                                  hidden_bytes);
            }
        } else {
            if (__ldg(rep + i) == i and hit[i] == 0) {
                const unsigned long long key = engram_cache_key(layer, __ldg(indices + i));
                const void* src = static_cast<const char*>(fetched) + static_cast<int64_t>(i) * hidden_bytes;
                engram_cache_insert(slots, cache_rows, mask, key, src, hidden_bytes);
            }
        }
    }
}

} // namespace deep_ep::elastic
