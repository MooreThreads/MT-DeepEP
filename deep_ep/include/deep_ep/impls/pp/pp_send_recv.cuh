#pragma once

#include <algorithm>
#include <cooperative_groups.h>
#include <utility>

#include <deep_ep/comm/barrier.cuh>
#include <deep_ep/comm/handle.cuh>
#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/layout/pp/workspace.cuh>

namespace deep_ep::pp {

// Returns `(local_idx, peer_idx)`. `local_idx` is this rank's buffer half for the peer (0 for the
// next rank, 1 for the previous rank) and `peer_idx` is the symmetric index the peer uses to
// address the same half.
template <int kNumRanks>
__device__ __forceinline__ std::pair<int, int> get_pp_buffer_offset(
    const int& src_rank_idx, const int& dst_rank_idx) {
    const auto next_rank_idx = (src_rank_idx + 1) % kNumRanks;
    return dst_rank_idx == next_rank_idx ? std::make_pair(0, 1) : std::make_pair(1, 0);
}

#if !USE_MUSA
template <int kNumSMs,
          int kNumSmemBytes,
          int kNumStages = 2,
          int kNumTMABytesPerStage = math::constexpr_align<int, false>(
              (kNumSmemBytes - kNumStages * static_cast<int>(sizeof(ptx::mbarrier))) / kNumStages,
              kNumTMAAlignmentBytes),
          int kNumTMABlocksPerStage = kNumTMABytesPerStage / kNumTMAAlignmentBytes>
__device__ __forceinline__ void pp_tma_copy(
    void* src_ptr, void* dst_ptr,
    const int64_t& num_bytes, const int& sm_idx) {
    extern __shared__ __align__(kNumTMAAlignmentBytes) int8_t smem[];
    const auto tma_buffers = smem;
    const auto mbarriers = reinterpret_cast<ptx::mbarrier*>(smem + kNumStages * kNumTMABytesPerStage);
    EP_STATIC_ASSERT(kNumTMABytesPerStage > 0, "Invalid shared memory bytes");
    EP_STATIC_ASSERT(kNumStages >= 2, "Need at least 2 stages for pipelining");

    // Init mbarriers
    ptx::arrival_phase phases[kNumStages];
    #pragma unroll
    for (int s = 0; s < kNumStages; ++ s)
        phases[s] = 0, ptx::mbarrier_init_with_fence(mbarriers + s, 1);

    // Work partitioning across SMs
    EP_DEVICE_ASSERT(num_bytes % kNumTMAAlignmentBytes == 0);
    const auto num_tma_blocks = num_bytes / kNumTMAAlignmentBytes;
    const auto num_tma_blocks_per_sm = math::ceil_div<int64_t>(num_tma_blocks, kNumSMs);
    const auto start_block_idx = sm_idx * num_tma_blocks_per_sm;
    const auto end_block_idx = std::min(start_block_idx + num_tma_blocks_per_sm, num_tma_blocks);
    const auto num_iterations = math::ceil_div<int64_t>(end_block_idx - start_block_idx, kNumTMABlocksPerStage);

    auto get_iter_info = [&](const int64_t& iter_idx) {
        const auto i = start_block_idx + iter_idx * kNumTMABlocksPerStage;
        const auto offset = i * kNumTMAAlignmentBytes;
        const auto num_transaction_bytes =
            std::min<int>(kNumTMABlocksPerStage, end_block_idx - i) * kNumTMAAlignmentBytes;
        return std::make_pair(offset, num_transaction_bytes);
    };

    // Fill pipeline: issue loads for the first kNumStages iterations
    for (int64_t iter_idx = 0; iter_idx < kNumStages and iter_idx < num_iterations; ++ iter_idx) {
        const auto [load_offset, num_load_bytes] = get_iter_info(iter_idx);
        ptx::tma_load_1d(
            tma_buffers + iter_idx * kNumTMABytesPerStage,
            math::advance_ptr(src_ptr, load_offset),
            mbarriers + iter_idx, num_load_bytes);
        ptx::mbarrier_arrive_and_set_tx(mbarriers + iter_idx, num_load_bytes);
    }

    for (int64_t iter_idx = 0; iter_idx < num_iterations; ++ iter_idx) {
        const auto stage_idx = static_cast<int>(iter_idx % kNumStages);
        const auto [store_offset, num_store_bytes] = get_iter_info(iter_idx);

        // Wait this stage's load and issue store
        ptx::mbarrier_wait_and_flip_phase(mbarriers + stage_idx, phases[stage_idx]);
        ptx::tma_store_1d(
            math::advance_ptr(dst_ptr, store_offset),
            tma_buffers + stage_idx * kNumTMABytesPerStage,
            num_store_bytes);
        ptx::tma_store_commit();

        // Prefetch: wait until this stage's store is completed, then issue next load
        const auto next_iter_idx = iter_idx + kNumStages;
        if (next_iter_idx < num_iterations) {
            ptx::tma_store_wait();
            const auto [load_offset, num_load_bytes] = get_iter_info(next_iter_idx);
            ptx::tma_load_1d(
                tma_buffers + stage_idx * kNumTMABytesPerStage,
                math::advance_ptr(src_ptr, load_offset),
                mbarriers + stage_idx, num_load_bytes);
            ptx::mbarrier_arrive_and_set_tx(mbarriers + stage_idx, num_load_bytes);
        }
    }

    // Drain all outstanding stores
    ptx::tma_store_wait();
}
#else
constexpr int kPPNumThreads = 128;
constexpr int kPPNumWarps = kPPNumThreads / 32;
constexpr int kPPNumPipelineChunks = 4;
constexpr int kPPMaxChunksPerMsg = 16;

__device__ __forceinline__ bool wait_signal_gin(
    const ncclGin& gin, const ncclGinSignal_t signal_idx, const uint64_t target,
    const int64_t timeout_cycles,
    const int rank_idx, const int peer_rank_idx, const char* op) {
    if (target == 0)
        return true;
    const uint64_t start = clock64();
    while (true) {
        const auto current = gin.readSignal(signal_idx, 64, musa::memory_order_acquire);
        if (current >= target)
            return true;
        if (timeout_cycles > 0 && static_cast<int64_t>(clock64() - start) > timeout_cycles) {
            printf("DeepEP PP %s timeout, rank %d, peer %d, signal %llu, target %llu\n",
                   op, rank_idx, peer_rank_idx,
                   static_cast<unsigned long long>(current),
                   static_cast<unsigned long long>(target));
            return false;
        }
    }
}

__device__ __forceinline__ bool wait_va_signal(
    const int64_t* signal_ptr, const int64_t target, const int64_t timeout_cycles,
    const int rank_idx, const int peer_rank_idx, const char* op) {
    if (target <= 0)
        return true;
    const uint64_t start = clock64();
    while (true) {
        const auto current = ptx::ld_acquire_sys(signal_ptr);
        if (current >= target)
            return true;
        if (timeout_cycles > 0 && static_cast<int64_t>(clock64() - start) > timeout_cycles) {
            printf("DeepEP PP %s timeout, rank %d, peer %d, signal %lld, target %lld\n",
                   op, rank_idx, peer_rank_idx,
                   static_cast<long long>(current),
                   static_cast<long long>(target));
            return false;
        }
    }
}

__device__ __forceinline__ bool is_tme_copy_aligned(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 31u) == 0;
}

__device__ __forceinline__ void thread_copy_bytes(uint8_t* dst, const uint8_t* src, const int64_t bytes) {
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < bytes; i += static_cast<int64_t>(blockDim.x))
        dst[i] = src[i];
}

// 4-warp TME copy for local HBM (4 warps x 32 KiB = 128 KiB SMEM)
__device__ __forceinline__ void copy_bytes_local(void* dst, const void* src, const int64_t bytes) {
    auto* dst_bytes = static_cast<uint8_t*>(dst);
    const auto* src_bytes = static_cast<const uint8_t*>(src);
    if (bytes <= 0)
        return;
    if (bytes < 32 || !is_tme_copy_aligned(dst_bytes) || !is_tme_copy_aligned(src_bytes)) {
        thread_copy_bytes(dst_bytes, src_bytes, bytes);
        return;
    }
    const int64_t tme_total = bytes & ~int64_t(31);
    constexpr int kTileBytes = 32 * 1024;
    __shared__ __align__(256) uint8_t smem[kPPNumWarps][kTileBytes];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0 && tme_total > 0) {
        __musa::async_barrier bar(wid + 1);
        bar.init_arrival(1, 0);
        const int64_t n_tiles = (tme_total + kTileBytes - 1) / kTileBytes;
        for (int64_t t = wid; t < n_tiles; t += kPPNumWarps) {
            const int64_t off = t * kTileBytes;
            const uint32_t nb = static_cast<uint32_t>(std::min<int64_t>(tme_total - off, kTileBytes));
            __musa::memcpy_async_blk(smem[wid], src_bytes + off, nb, bar,
                __musa::SG_NONE, __musa::SS_256B, __musa::SL_256B, __musa::SZ_256B);
            const unsigned ph = bar.arrive();
            bar.wait(ph);
            __musa::memcpy_blk(smem[wid], dst_bytes + off, nb,
                __musa::SG_NONE, __musa::SS_256B, __musa::SL_256B);
            __musa_tme_store_commit();
            __musa_tme_store_read_wait();
        }
        __musa::memcpy_idf_l2();
    }
    if (tme_total < bytes)
        thread_copy_bytes(dst_bytes + tme_total, src_bytes + tme_total, bytes - tme_total);
}

// MTLink P2P Pull: remote SM Read -> local HBM write
__device__ __forceinline__ void copy_bytes_peer_read(void* dst, const void* src, const int64_t bytes) {
    auto* dst_bytes = static_cast<uint8_t*>(dst);
    const auto* src_bytes = static_cast<const uint8_t*>(src);
    if (bytes <= 0)
        return;
    if (((reinterpret_cast<uintptr_t>(dst_bytes) | reinterpret_cast<uintptr_t>(src_bytes)) & 15u) == 0) {
        auto* __restrict__ d = reinterpret_cast<uint4*>(dst_bytes);
        const auto* __restrict__ s = reinterpret_cast<const uint4*>(src_bytes);
        const int64_t nv = bytes / 16;
        #pragma unroll 8
        for (int64_t i = threadIdx.x; i < nv; i += blockDim.x)
            d[i] = s[i];
        const int64_t done = nv * 16;
        for (int64_t i = done + threadIdx.x; i < bytes; i += blockDim.x)
            dst_bytes[i] = src_bytes[i];
    } else {
        thread_copy_bytes(dst_bytes, src_bytes, bytes);
    }
}

__device__ __forceinline__ void get_block_range(
    const int64_t num_bytes, const int block_idx, const int num_blocks,
    int64_t* begin, int64_t* end) {
    constexpr int64_t kGranularity = 128;
    const int64_t num_granules = (num_bytes + kGranularity - 1) / kGranularity;
    const int64_t granules_per_block = (num_granules + num_blocks - 1) / num_blocks;
    const int64_t bytes_per_block = granules_per_block * kGranularity;
    const int64_t block_begin = static_cast<int64_t>(block_idx) * bytes_per_block;
    *begin = block_begin < num_bytes ? block_begin : num_bytes;
    const int64_t block_end = *begin + bytes_per_block;
    *end = block_end < num_bytes ? block_end : num_bytes;
}

__device__ __forceinline__ int get_num_pipeline_chunks(const int64_t num_x_bytes) {
    return num_x_bytes >= (4LL << 20) ? kPPNumPipelineChunks : 1;
}
#endif

// Send `x` to an adjacent rank. `x` is first staged into a local send slot (TMA), then pushed into
// the peer's recv slot through Gin. One slot is released back to us once the peer has consumed it.
template <int kNumSMs,
          int kNumRanks,
          int kNumSmemBytes,
          int kNumQPs,
          int64_t kNumTimeoutCycles>
#if USE_MUSA
__global__ void __launch_bounds__(kPPNumThreads, 1)
#else
__global__ void __launch_bounds__(32, 1)
#endif
pp_send_impl(const ncclDevComm_t nccl_dev_comm, const ncclWindow_t nccl_window,
             void* x, const int64_t num_x_bytes,
             void* buffer, void* workspace,
             const int rank_idx, const int dst_rank_idx,
             const int64_t num_max_tensor_bytes,
             const int num_max_inflight_tensors) {
#if !USE_MUSA
    const auto sm_idx = static_cast<int>(blockIdx.x);
    auto& pp = *static_cast<layout::PPSignals*>(workspace);
    const auto [local_idx_in_dst, dst_idx_in_local] = get_pp_buffer_offset<kNumRanks>(rank_idx, dst_rank_idx);

    EP_STATIC_ASSERT(kNumQPs > 0 and kNumQPs <= 2, "Invalid number of PP QPs");

    // Buffer offsets
    const auto send_count = pp.send_count[dst_idx_in_local];
    const auto slot_idx = send_count % num_max_inflight_tensors;
    auto send_buffer_ptr = math::advance_ptr(
        buffer, ((dst_idx_in_local + 2) * num_max_inflight_tensors + slot_idx) * num_max_tensor_bytes);
    auto recv_buffer_ptr = math::advance_ptr(
        buffer, ((local_idx_in_dst + 0) * num_max_inflight_tensors + slot_idx) * num_max_tensor_bytes);

    // Wait buffer slot release and do TMA
    if (ptx::elect_one_sync()) {
        const auto release_target = send_count - num_max_inflight_tensors + 1;
        comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
            if (ptx::ld_acquire_sys(&pp.release[dst_idx_in_local]) >= release_target)
                return true;
            if (is_last_check)
                printf("DeepEP PP send timeout, rank %d, peer %d, recv buffer is full\n", rank_idx, dst_rank_idx);
            return false;
        });
        pp_tma_copy<kNumSMs, kNumSmemBytes>(x, send_buffer_ptr, num_x_bytes, sm_idx);
    }
    cooperative_groups::this_grid().sync();

    // Issue RDMA put
    if (ptx::elect_one_sync()) {
        // Split buffer among QPs
        const auto num_bytes_per_qp = num_x_bytes / kNumQPs / kNumRDMAAlignmentBytes * kNumRDMAAlignmentBytes;
        for (int context_idx = sm_idx; context_idx < kNumQPs; context_idx += kNumSMs) {
            const auto gin = comm::NCCLGin(nccl_dev_comm, nccl_window, context_idx, NCCL_GIN_RESOURCE_SHARING_CTA);
            const auto offset = context_idx * num_bytes_per_qp;
            const auto num_bytes = context_idx == kNumQPs - 1 ? num_x_bytes - offset : num_bytes_per_qp;
            const ncclGin_StrongVASignalAdd remote_action {
                .signalWindow = nccl_window,
                .signalOffset = gin.get_sym_offset(&pp.arrival[local_idx_in_dst][context_idx]),
                .value = 1,
            };
            // Always signal, as the receiver waits on every QP even if it has no data
            if (num_bytes > 0) {
                gin.put<ncclTeamTagWorld>(
                    math::advance_ptr(recv_buffer_ptr, offset), math::advance_ptr(send_buffer_ptr, offset),
                    num_bytes, dst_rank_idx, 0, remote_action);
            } else {
                gin.signal<ncclTeamTagWorld>(dst_rank_idx, remote_action);
            }
        }
        if (sm_idx == 0)
            pp.send_count[dst_idx_in_local] += 1;
    }
#else
    const auto sm_idx = static_cast<int>(blockIdx.x);
    auto& pp = *static_cast<layout::PPSignals*>(workspace);
    const auto [local_idx_in_dst, dst_idx_in_local] = get_pp_buffer_offset<kNumRanks>(rank_idx, dst_rank_idx);
    const auto send_count = pp.send_count[dst_idx_in_local];
    const int slot_idx = static_cast<int>(send_count % num_max_inflight_tensors);
    auto* send_ptr = reinterpret_cast<uint8_t*>(buffer) +
        ((dst_idx_in_local + 2) * num_max_inflight_tensors + slot_idx) * num_max_tensor_bytes;
    auto* recv_ptr = reinterpret_cast<uint8_t*>(buffer) +
        (local_idx_in_dst * num_max_inflight_tensors + slot_idx) * num_max_tensor_bytes;

    const auto comm_gin = comm::NCCLGin(nccl_dev_comm, nccl_window, 0);
    const bool use_lsa = comm_gin.is_nvlink_accessible<ncclTeamTagWorld>(dst_rank_idx);
    const int64_t release_target = send_count < num_max_inflight_tensors ? 0 :
        (send_count - num_max_inflight_tensors + 1);

    __shared__ int ok;
    if (threadIdx.x == 0) {
        if (use_lsa) {
            ok = wait_va_signal(&pp.release[dst_idx_in_local], release_target,
                                kNumTimeoutCycles, rank_idx, dst_rank_idx, "send");
        } else {
            ok = wait_signal_gin(
                ncclGin(nccl_dev_comm, 0),
                static_cast<ncclGinSignal_t>(kNumRanks + dst_idx_in_local + 2),
                static_cast<uint64_t>(release_target),
                kNumTimeoutCycles, rank_idx, dst_rank_idx, "send");
        }
    }
    __syncthreads();
    if (!ok)
        return;

    if (use_lsa) {
        // Intra-node MTLink Pull: stage x -> local send_ptr via 4-warp TME, then signal peer to pull
        int64_t begin, end;
        get_block_range(num_x_bytes, sm_idx, kNumSMs, &begin, &end);
        if (end > begin)
            copy_bytes_local(send_ptr + begin, static_cast<uint8_t*>(x) + begin, end - begin);
        cooperative_groups::this_grid().sync();
        if (sm_idx == 0 && threadIdx.x == 0) {
            __threadfence_system();
            auto* peer_arrival = comm_gin.get_sym_ptr<ncclTeamTagWorld>(
                &pp.arrival[local_idx_in_dst][0], dst_rank_idx);
            ptx::st_release_sys(peer_arrival, send_count + 1);
            pp.send_count[dst_idx_in_local] = send_count + 1;
        }
        return;
    }

    const int num_chunks = get_num_pipeline_chunks(num_x_bytes);
    const int64_t chunk_bytes_base = math::align<int64_t>(
        math::ceil_div<int64_t>(num_x_bytes, num_chunks), kNumRDMAAlignmentBytes);

    if (num_chunks > 1 && kNumSMs >= 2) {
        // Zero-barrier pipelined RDMA send:
        // SMs 1..(kNumSMs-1) copy chunks continuously and signal per-chunk completion;
        // SM 0 issues gin.put() as soon as each chunk finishes staging.
        const int num_copiers = kNumSMs - 1;
        auto* chunk_done = pp.chunk_done[dst_idx_in_local];
        if (sm_idx > 0) {
            const int copier_idx = sm_idx - 1;
            for (int c = 0; c < num_chunks; ++c) {
                const int64_t c_off = static_cast<int64_t>(c) * chunk_bytes_base;
                const int64_t c_len = c_off < num_x_bytes
                    ? std::min<int64_t>(chunk_bytes_base, num_x_bytes - c_off) : 0;
                if (c_len > 0) {
                    int64_t begin, end;
                    get_block_range(c_len, copier_idx, num_copiers, &begin, &end);
                    if (end > begin)
                        copy_bytes_local(send_ptr + c_off + begin,
                                         static_cast<uint8_t*>(x) + c_off + begin,
                                         end - begin);
                }
                __syncthreads();
                if (threadIdx.x == 0) {
                    __threadfence();
                    atomicAdd(&chunk_done[c], 1);
                }
            }
        } else if (threadIdx.x == 0) {
            const auto gin0 = ncclGin(nccl_dev_comm, 0);
            for (int c = 0; c < num_chunks; ++c) {
                const uint64_t chunk_wait_start = clock64();
                while (ptx::ld_volatile<int>(&chunk_done[c]) < num_copiers) {
                    if (kNumTimeoutCycles > 0 && static_cast<int64_t>(clock64() - chunk_wait_start) > kNumTimeoutCycles) {
                        printf("DeepEP PP send chunk_done timeout, rank %d, peer %d, chunk %d, done %d/%d\n",
                               rank_idx, dst_rank_idx, c, ptx::ld_volatile<int>(&chunk_done[c]), num_copiers);
                        return;
                    }
                }
                chunk_done[c] = 0;
                const int64_t c_off = static_cast<int64_t>(c) * chunk_bytes_base;
                const int64_t c_len = c_off < num_x_bytes
                    ? std::min<int64_t>(chunk_bytes_base, num_x_bytes - c_off) : 0;
                if (c_len > 0) {
                    __threadfence_system();
                    const uint64_t sig_inc = static_cast<uint64_t>(
                        c == num_chunks - 1 ? (kPPMaxChunksPerMsg - (num_chunks - 1)) : 1);
                    const ncclGin_StrongVASignalAdd act {
                        .signalWindow = nccl_window,
                        .signalOffset = static_cast<size_t>(
                            reinterpret_cast<uint8_t*>(&pp.arrival[local_idx_in_dst][0]) -
                            static_cast<uint8_t*>(workspace)),
                        .value = sig_inc,
                    };
                    gin0.put(ncclTeamWorld(nccl_dev_comm), dst_rank_idx,
                             nccl_window, (recv_ptr + c_off) - static_cast<uint8_t*>(workspace),
                             nccl_window, (send_ptr + c_off) - static_cast<uint8_t*>(workspace),
                             c_len, act, mcclGin_None{}, mcclCoopThread{});
                }
            }
            pp.send_count[dst_idx_in_local] = send_count + 1;
        }
        return;
    }

    // Single-chunk RDMA path (small tensors or kNumSMs == 1)
    int64_t begin, end;
    get_block_range(num_x_bytes, sm_idx, kNumSMs, &begin, &end);
    if (end > begin)
        copy_bytes_local(send_ptr + begin, static_cast<uint8_t*>(x) + begin, end - begin);
    cooperative_groups::this_grid().sync();

    if (sm_idx == 0 && threadIdx.x == 0) {
        __threadfence_system();
        const auto gin0 = ncclGin(nccl_dev_comm, 0);
        const ncclGin_StrongVASignalAdd act {
            .signalWindow = nccl_window,
            .signalOffset = static_cast<size_t>(
                reinterpret_cast<uint8_t*>(&pp.arrival[local_idx_in_dst][0]) -
                static_cast<uint8_t*>(workspace)),
            .value = kPPMaxChunksPerMsg,
        };
        gin0.put(ncclTeamWorld(nccl_dev_comm), dst_rank_idx,
                 nccl_window, recv_ptr - static_cast<uint8_t*>(workspace),
                 nccl_window, send_ptr - static_cast<uint8_t*>(workspace),
                 num_x_bytes, act, mcclGin_None{}, mcclCoopThread{});
        pp.send_count[dst_idx_in_local] = send_count + 1;
    }
#endif
}

// Receive `x` from an adjacent rank. The data is staged in our recv slot by the peer, then copied
// out with TMA. Once copied, we release the slot back to the peer.
template <int kNumSMs,
          int kNumRanks,
          int kNumSmemBytes,
          int kNumQPs,
          int64_t kNumTimeoutCycles>
#if USE_MUSA
__global__ void __launch_bounds__(kPPNumThreads, 1)
#else
__global__ void __launch_bounds__(32, 1)
#endif
pp_recv_impl(const ncclDevComm_t nccl_dev_comm, const ncclWindow_t nccl_window,
             void* x, const int64_t num_x_bytes,
             void* buffer, void* workspace,
             const int rank_idx, const int src_rank_idx,
             const int64_t num_max_tensor_bytes,
             const int num_max_inflight_tensors) {
#if !USE_MUSA
    const auto sm_idx = static_cast<int>(blockIdx.x);
    const auto thread_idx = static_cast<int>(threadIdx.x);
    auto& pp = *static_cast<layout::PPSignals*>(workspace);
    const auto [src_idx_in_local, local_idx_in_src] = get_pp_buffer_offset<kNumRanks>(src_rank_idx, rank_idx);
    EP_STATIC_ASSERT(kNumQPs > 0 and kNumQPs <= 2, "Invalid number of PP QPs");

    // Gin handle
    const auto gin = comm::NCCLGin(nccl_dev_comm, nccl_window, 0, NCCL_GIN_RESOURCE_SHARING_CTA);

    // Buffer offsets
    const auto recv_count = pp.recv_count[src_idx_in_local];
    const auto slot_idx = recv_count % num_max_inflight_tensors;
    auto recv_buffer_ptr = math::advance_ptr(
        buffer, ((src_idx_in_local + 0) * num_max_inflight_tensors + slot_idx) * num_max_tensor_bytes);

    // Wait arrival and copy from the buffer into a new tensor
    if (thread_idx < kNumQPs) {
        const auto& context_idx = thread_idx;
        const auto arrival_target = recv_count + 1;
        comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
            const auto arrival = ptx::ld_acquire_sys(&pp.arrival[src_idx_in_local][context_idx]);
            if (arrival >= arrival_target)
                return true;
            if (is_last_check)
                printf("DeepEP PP recv timeout, rank %d, peer %d, context %d, arrival %lld, target %lld\n",
                       rank_idx, src_rank_idx, context_idx,
                       static_cast<long long>(arrival), static_cast<long long>(arrival_target));
            return false;
        });
    }
    __syncwarp();
    if (ptx::elect_one_sync()) {
        pp_tma_copy<kNumSMs, kNumSmemBytes>(recv_buffer_ptr, x, num_x_bytes, sm_idx);
    }
    cooperative_groups::this_grid().sync();

    // Release the slot back to the peer
    if (sm_idx == 0 and ptx::elect_one_sync()) {
        gin.signal<ncclTeamTagWorld>(
            src_rank_idx,
            ncclGin_StrongVASignalAdd {
                .signalWindow = nccl_window,
                .signalOffset = gin.get_sym_offset(&pp.release[local_idx_in_src]),
                .value = 1,
            });
        pp.recv_count[src_idx_in_local] += 1;
    }
#else
    const auto sm_idx = static_cast<int>(blockIdx.x);
    auto& pp = *static_cast<layout::PPSignals*>(workspace);
    const auto [src_idx_in_local, local_idx_in_src] = get_pp_buffer_offset<kNumRanks>(src_rank_idx, rank_idx);
    const auto recv_count = pp.recv_count[src_idx_in_local];
    const int slot_idx = static_cast<int>(recv_count % num_max_inflight_tensors);
    auto* recv_ptr = reinterpret_cast<uint8_t*>(buffer) +
        (src_idx_in_local * num_max_inflight_tensors + slot_idx) * num_max_tensor_bytes;

    const auto comm_gin = comm::NCCLGin(nccl_dev_comm, nccl_window, 0);
    const bool use_lsa = comm_gin.is_nvlink_accessible<ncclTeamTagWorld>(src_rank_idx);

    if (use_lsa) {
        // Intra-node MTLink Pull: wait arrival, P2P SM-read peer send_ptr directly into x, release slot
        __shared__ int ok;
        if (threadIdx.x == 0)
            ok = wait_va_signal(&pp.arrival[src_idx_in_local][0], recv_count + 1,
                                kNumTimeoutCycles, rank_idx, src_rank_idx, "recv");
        __syncthreads();
        if (!ok)
            return;
        int64_t begin, end;
        get_block_range(num_x_bytes, sm_idx, kNumSMs, &begin, &end);
        if (end > begin) {
            auto* src_send_local_off = reinterpret_cast<uint8_t*>(buffer) +
                ((local_idx_in_src + 2) * num_max_inflight_tensors + slot_idx) * num_max_tensor_bytes;
            const auto* peer_send_ptr = comm_gin.get_sym_ptr<ncclTeamTagWorld>(
                src_send_local_off, src_rank_idx);
            copy_bytes_peer_read(static_cast<uint8_t*>(x) + begin, peer_send_ptr + begin, end - begin);
        }
        cooperative_groups::this_grid().sync();
        if (sm_idx == 0 && threadIdx.x == 0) {
            __threadfence_system();
            auto* peer_release = comm_gin.get_sym_ptr<ncclTeamTagWorld>(
                &pp.release[local_idx_in_src], src_rank_idx);
            ptx::st_release_sys(peer_release, recv_count + 1);
            pp.recv_count[src_idx_in_local] = recv_count + 1;
        }
        return;
    }

    // Inter-node RDMA recv (pipelined chunk-by-chunk for >= 4 MiB, single chunk otherwise)
    const int num_chunks = get_num_pipeline_chunks(num_x_bytes);
    const int64_t chunk_bytes_base = math::align<int64_t>(
        math::ceil_div<int64_t>(num_x_bytes, num_chunks), kNumRDMAAlignmentBytes);
    const int64_t base_sig = recv_count * kPPMaxChunksPerMsg;

    for (int c = 0; c < num_chunks; ++c) {
        const int64_t c_off = static_cast<int64_t>(c) * chunk_bytes_base;
        const int64_t c_len = c_off < num_x_bytes
            ? std::min<int64_t>(chunk_bytes_base, num_x_bytes - c_off) : 0;
        if (c_len > 0) {
            const int64_t target = base_sig + (c == num_chunks - 1 ? kPPMaxChunksPerMsg : (c + 1));
            __shared__ int ok;
            if (threadIdx.x == 0)
                ok = wait_va_signal(&pp.arrival[src_idx_in_local][0], target,
                                    kNumTimeoutCycles, rank_idx, src_rank_idx, "recv");
            __syncthreads();
            if (!ok)
                return;
            int64_t begin, end;
            get_block_range(c_len, sm_idx, kNumSMs, &begin, &end);
            if (end > begin)
                copy_bytes_local(static_cast<uint8_t*>(x) + c_off + begin,
                                 recv_ptr + c_off + begin, end - begin);
        }
    }
    cooperative_groups::this_grid().sync();

    if (sm_idx == 0 && threadIdx.x == 0) {
        __threadfence_system();
        const auto gin0 = ncclGin(nccl_dev_comm, 0);
        gin0.signal(ncclTeamWorld(nccl_dev_comm), src_rank_idx,
                    ncclGin_SignalInc{static_cast<ncclGinSignal_t>(kNumRanks + local_idx_in_src + 2)},
                    mcclCoopThread{});
        pp.recv_count[src_idx_in_local] = recv_count + 1;
    }
#endif
}

}  // namespace deep_ep::pp
