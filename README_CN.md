# MT-DeepEP V2.5 中文使用指南

MT-DeepEP V2.5 是基于 [DeepSeek DeepEP V2.5](https://github.com/deepseek-ai/DeepEP) 面向摩尔线程（Moore Threads）MUSA 生态深度移植与优化的高性能通信库，支持 MoE 训练与推理的专家并行（EP）通信、动态冗余专家负载均衡（EPLB）、集合通信（Bucket Collectives）、流水线并行（PP）以及远程表查表（Engram）。

与 V1 / V2 版本不同，**V2.5 已彻底移除 Legacy/V1 接口及 NVSHMEM / MTSHMEM 依赖**，所有机内与机间通信均统一构建在 **MCCL GIN（GPU-Initiated Networking）** 与 **DeepJIT（MUSA 运行时即时编译）** 架构之上，部署更轻量、接口更统一。

> 英文原版上游文档请参考 [README.md](README.md)。

---

## 目录

- [1. 核心能力矩阵](#1-核心能力矩阵)
- [2. 软硬件环境要求与前置配置](#2-软硬件环境要求与前置配置)
- [3. 编译与安装](#3-编译与安装)
- [4. 环境变量使用与调优指南](#4-环境变量使用与调优指南)
- [5. Python API 使用示例](#5-python-api-使用示例)
- [6. 功能与性能测试示例](#6-功能与性能测试示例)
- [7. 常见问题排查（FAQ）](#7-常见问题排查faq)
- [8. 许可证与致谢](#8-许可证与致谢)

---

## 1. 核心能力矩阵

| 模块 / 接口 | 核心能力 | 通信域 / 传输模式 | 精度与特性支持 |
| --- | --- | --- | --- |
| **`EPBuffer`** | MoE `dispatch` / `combine` 统一接口（同时覆盖高吞吐训练/Prefill 与低延迟 Decode） | 单机 MTLink（LSA P2P）、多机 Full-GIN、多机 Hybrid（机内 MTLink + 机间 RDMA） | BF16 / FP8 Dispatch、BF16 Combine、Expanded Layout、零填充对齐、`defer_epilogue` 计算通信重叠、缓存路由复用 |
| **EPLB（`EPBuffer`）** | 动态冗余专家权重预取（`lb_prefetch_weights`）与梯度归约（`lb_reduce_grads`） | 机内 MTLink 域 | 支持权重与量化 Scale 联合预取、FP32 梯度原地累加、结合 `BufferAllocator` 独立管理冗余显存 |
| **`BucketBuffer`** | 面向 CP / DP 的批量 `all_gather`、`reduce_scatter`、`all_reduce` | 单机 MTLink、纯 RDMA、Hybrid | 搭配 `BufferAllocator` 零拷贝规划；`buffer.session()` 支持外部普通 PyTorch 张量；`reduce_scatter` 支持 `comm_precision="bf16"` |
| **`EngramBuffer`** | 多层远程 Embedding 表批量查表（`fetch`）与按层异步等待 Hook | 单机 MTLink P2P 直读加速、多机 RDMA | 支持 GPU 存储与 CPU 内存存储、BF16 / FP8（带量化 Scale）、多 Layer 并发拉取 |
| **`PPBuffer`** | 流水线并行相邻 Rank 点对点 `send` / `recv` | 跨机 RDMA-only 通信组 | 零拷贝对称缓冲区、多在途张量（inflight）流水 |
| **DeepJIT（MUSA 后端）** | 运行时按当前 GPU 架构与模板参数调用 `mcc` 即时编译设备内核并落盘缓存 | 本地 / 多机共享磁盘缓存 | 构建阶段无需 GPU；支持缓存复用与细粒度编译器诊断 |

---

## 2. 软硬件环境要求与前置配置

### 2.1 硬件要求

- **GPU**：摩尔线程 MTT S5000（MUSA 架构 `mp_31`）服务器，单机 8 卡支持 MTLink 高速互联
- **网络**：多机扩展需配备支持 RDMA 的 InfiniBand 或 RoCE 网卡

### 2.2 软件栈要求

- **操作系统**：Linux（推荐 Ubuntu 22.04 及以上）
- **Python**：3.10 及以上（运行测试脚本需安装 `numpy`）
- **MUSA 软件栈（要求 MUSA SDK 5.3.0 及以上）**：
  - MUSA 驱动（DDK）：`musa_5.3.0` 及以上
  - PeerMem 内核模块：`mt-peermem`（用于 GPU 显存 RDMA 注册）
  - MUSA Toolkits：`5.3.0` 及以上（提供 `mcc` 编译器与运行时，**运行期 DeepJIT 必须保留**）
  - MCCL：`2.32.3` 及以上（支持 V2.5 GIN Device API，含 `include/mccl_device/` 头文件与 `libmccl.so`）
  - muDNN & MTML：与 MUSA SDK 5.3.0+ 配套版本
- **深度学习框架**：PyTorch ≥ 2.10（推荐 2.11+）及对应版本 `torch_musa`
- **主机构建工具**：CMake ≥ 3.18、`g++`（支持 C++17 / C++20）、`pybind11`

> **注意**：V2.5 不再依赖 `mtshmem` 或 `mtgdrcpy`，无需安装旧版 SHMEM 软件栈。

### 2.3 宿主机驱动与 RDMA 配置

多机 RDMA 通信前，需在宿主机正确配置 `mtgpu` PCIe Outbound 参数并加载 `mt_peermem` 模块：

```bash
# 1. 安装 MUSA 宿主机驱动（请替换为实际安装包文件名）
sudo dpkg -i musa_5.3.0-server_amd64.deb

# 2. 配置驱动加载参数，启用 PCIe Outbound 并设置 RDMA 网卡 Vendor ID（Mellanox/NVIDIA 为 0x15B3）
echo "options mtgpu tp_pci_ob_enable=1 tp_pci_vender_id=0x15B3" | sudo tee -a /etc/modprobe.d/mtgpu.conf

# 3. 更新 initramfs 并重启服务器使参数生效
# Ubuntu / Debian:
sudo update-initramfs -u -k "$(uname -r)"
# Alibaba Cloud Linux / RHEL / CentOS:
# sudo dracut --kver "$(uname -r)" -f
sudo reboot

# 4. 重启后确认参数已生效（输出 5555 即对应 0x15B3）
cat /sys/module/mtgpu/parameters/tp_pci_vender_id

# 5. 安装并加载 mt-peermem 模块
sudo dpkg -i mt-peermem_*.deb
sudo modprobe -v mt_peermem
lsmod | grep mt_peermem
```

### 2.4 容器内软件栈安装参考

若使用基础容器镜像手动部署 MUSA 5.3.0+ 软件栈，可按如下顺序安装（请将通配符替换为实际获取的发布包名）：

```bash
# 解压软件包
tar zxf musa_toolkits*.tar.gz
tar zxf mccl*.tar.gz
tar zxf mudnn*.tar.gz
tar zxf torch_musa*.tar.gz

# 依次安装 MTML、MUSA Toolkits、MCCL、muDNN
dpkg -i *mtml_*.deb
(cd musa_toolkits_install && ./install.sh)
(cd mccl && ./install.sh)
(cd mudnn && ./install_mudnn.sh)

# 安装 PyTorch 与 torch_musa
pip install --force-reinstall --no-deps torch-*.whl
pip install --force-reinstall --no-deps torch_musa-*.whl
```

---

## 3. 编译与安装

MT-DeepEP V2.5 的扩展库采用 `CMake` + `setup_musa.py` 构建，主机侧 C++ 扩展在安装时编译，GPU 通信内核则在首次运行时由 DeepJIT 调用 `mcc` 自动编译并缓存。

### 3.1 标准编译与安装

```bash
# 方式一：一键编译 wheel 并安装到当前 Python 环境（推荐）
bash install.sh

# 方式二：仅构建 wheel 包（输出至 dist/*.whl），适合离线分发到多机节点
bash build.sh
pip install --force-reinstall dist/*.whl
```

> **提示**：仓库已内置适配 MUSA 后端的 `third-party/deep_jit` 与 `third-party/fmt`，无需额外执行 `git submodule update`。

### 3.2 自定义编译选项

当环境中有多套 MUSA Toolkit 或自定义 MCCL 路径时，可通过环境变量指定：

```bash
# 指定自定义 MUSA 与 MCCL 路径、控制并行编译线程数、设置 topk_idx 位宽（32 或 64）
export MUSA_HOME=/usr/local/musa
export EP_NCCL_ROOT_DIR=/path/to/custom/mccl   # 目录下需包含 include/ 与 lib/libmccl.so
export MAX_JOBS=16
export EP_NUM_TOPK_IDX_BITS=64                 # 修改此项必须重新编译

bash install.sh
```

构建时若设置了以下 7 个环境变量，其值会被固化写入 `deep_ep/envs.py` 作为导入期默认配置；**运行期显式设置的环境变量优先级始终高于构建期默认值**：
`EP_JIT_CACHE_DIR`、`EP_JIT_PRINT_COMPILER_COMMAND`、`EP_JIT_CPP_STANDARD`、`EP_NUM_TOPK_IDX_BITS`、`EP_NCCL_ROOT_DIR`、`EP_DEFAULT_RDMA_SL`、`EP_OVERRIDE_RDMA_SL`。

### 3.3 安装验证

```bash
python -c "import torch, torch_musa, deep_ep; print('MT-DeepEP version:', deep_ep.__version__, '| topk_idx_t:', deep_ep.topk_idx_t)"
```

---

## 4. 环境变量使用与调优指南

所有运行期环境变量均应在 **导入 `deep_ep` 和创建 Buffer 之前** 设置。布尔型开关除特殊说明外，均使用 `0`（关闭）/ `1`（开启）。

### 4.1 MCCL 与 RDMA / GIN 后端环境变量

| 环境变量 | 默认值 | 说明与使用建议 |
| --- | --- | --- |
| `MCCL_GIN_TYPE` | MCCL 默认 | 选择 MCCL GIN 后端类型：<br>• `2`：**Proxy 模式（当前 MUSA 5.3.0 推荐稳定配置）**，EP Full-GIN / Hybrid、Bucket、PP、Engram 均已完整验证；<br>• `3`：GDAKI（GPU 直驱 RDMA）实验模式；<br>• `0`：关闭 GIN（仅纯机内 MTLink 场景）。 |
| `MCCL_CROSS_NIC` | MCCL 默认 | 控制跨网卡/多轨建链策略（如多机多网卡集群按拓扑设为 `0`、`1` 或 `2`）。 |
| `MCCL_IB_HCA` | 自动发现 | 显式指定用于 RDMA 通信的 HCA 网卡列表，例如 `mlx5_0,mlx5_1,...` 或排除不需要的网卡 `^mlx5_bond_0`。 |
| `MCCL_SOCKET_IFNAME` | 自动发现 | 指定节点间控制面建链使用的管理网口名称，例如 `eth0` 或 `bond0`。 |
| `NCCL_IB_SL` | 未设置（测试脚本默认 `1`） | 控制普通 MCCL/NCCL RDMA 流量的 InfiniBand Service Level；测试脚本 `init_dist` 默认设为 `1` 以避免干扰业务流量。 |
| `EP_NCCL_ROOT_DIR` / `MCCL_HOME` / `MCCL_DIR` | 自动发现 | 指定 MCCL 安装根目录（包含 `include/` 与 `lib/`）。查找优先级：`EP_NCCL_ROOT_DIR` > `MCCL_HOME` > `MCCL_DIR` > `MUSA_HOME` > `MUSA_PATH` > `/usr/local/mccl` > `/usr/local/musa`。运行时加载的 `libmccl.so` 应与头文件版本一致。 |
| `EP_SUPPRESS_NCCL_CHECK` | `0` | 设为 `1` 时跳过 `import deep_ep` 阶段对进程中重复/不一致 `libmccl.so` 的一致性检查（不会跳过 C++ 侧设备通信器兼容性检查）。 |

### 4.2 DeepEP 运行时通信与调优环境变量

| 环境变量 | 默认值 | 说明与使用建议 |
| --- | --- | --- |
| `EP_REUSE_NCCL_COMM` | **`0`（MUSA 默认）** | **注意与上游 CUDA 默认值（`1`）的区别**：在 MUSA 平台上默认设为 `0`，由 DeepEP 为通信组创建独立托管的 MCCL 通信器，避免与框架主 ProcessGroup 的 GIN 窗口与 QP 资源冲突；若确需复用 PyTorch ProcessGroup 暴露的 `_comm_ptr`，可显式设为 `1`。当使用托管通信器（默认值 `0`）时，进程退出前建议调用 `deep_ep.destroy_all_managed_nccl_comm()`。 |
| `EP_DISABLE_GIN` | `0` | 设为 `1` 可跳过 GIN 设备通信器初始化，适用于纯单机 MTLink 场景以加快初始化；多机 RDMA 通信必须保持 `0`。 |
| `EP_DEFAULT_RDMA_SL` | 未设置 | 当创建 Buffer 时未传 `sl_idx` 参数时使用的默认 RDMA Service Level（Traffic Class）。 |
| `EP_OVERRIDE_RDMA_SL` | 未设置（测试脚本默认 `1`） | 强制覆盖所有 Buffer 的 RDMA Service Level。完整优先级：`EP_OVERRIDE_RDMA_SL` > Buffer 参数 `sl_idx` > `EP_DEFAULT_RDMA_SL` > MCCL 默认值。 |
| `EP_FULLGIN_BATCH_FP8` | `1` | **MUSA 调优开关**：在 Full-GIN 模式 FP8 Dispatch 中启用批量 PUT 合并优化；设为 `0` 可关闭该优化用于性能对比或排障。 |
| `EP_FULLGIN_BATCH_BF16` | `1` | **MUSA 调优开关**：在 Full-GIN 模式 BF16 Dispatch 中启用批量 PUT 合并优化；设为 `0` 可关闭该优化。 |
| `EP_AVOID_RECORD_STREAM` | `0` | 对 EP 和 Bucket 操作，设为 `1` 时由 `EventOverlap` 持有输入/输出张量引用替代 `record_stream`（调用方需保证在通信完成前不提前释放返回的 Event 对象）。 |
| `EP_NUM_MAX_LOCAL_RANKS` | `16` | 仅用于 `EngramBuffer` Hybrid 模式，估算跨卡注册存储总量以自动配置 `NCCL_WIN_STRIDE` 步长（仅影响估算，并非卡数硬限制）。 |
| `EP_BUFFER_DEBUG` | 未设置 | 设为 `1` 打印 Buffer 初始化、拓扑域大小、对称显存分配、SM/QP 估算等详细日志。**关闭时请使用 `unset EP_BUFFER_DEBUG`**（Python 侧非空字符串如 `"0"` 也会触发打印）。 |

### 4.3 DeepJIT 编译与缓存环境变量

DeepJIT 按 **`EP_JIT_*` 优先、`DJ_JIT_*` 全局回退** 的顺序读取配置（以下均以 `EP_JIT_*` 为例），需在首次内核触发编译前设置：

| 环境变量 | 默认值 | 说明与使用建议 |
| --- | --- | --- |
| `MUSA_HOME` / `MUSA_PATH` | 自动发现 | MUSA Toolkit 根目录。自动探测顺序：`MUSA_HOME` → `MUSA_PATH` → `which mcc` 上级目录 → `/usr/local/musa`。 |
| `EP_JIT_CACHE_DIR` | `$HOME/.dj` | 内核编译缓存目录，支持冒号 `:` 分隔多个路径（例如 `/tmp/local_dj_cache:/shared_nfs/dj_cache`）：按顺序查找缓存，未命中时编译并写入**第一个目录**。多机训练强烈建议配置共享目录或预热缓存。 |
| `EP_JIT_MCC_COMPILER` | `<MUSA_HOME>/bin/mcc` | 显式覆盖 MUSA 编译器路径（同时兼容别名 `EP_JIT_NVCC_COMPILER`）。 |
| `EP_JIT_CPP_STANDARD` | `17`（MUSA 后端） | 传递给 `mcc` 的 `-std=c++<N>` 标准版本。 |
| `EP_JIT_DEBUG` | `0` | 一键开启全套 JIT 调试：打印编译命令、内核加载耗时、资源占用报告、附带行号信息并导出汇编产物。 |
| `EP_JIT_PRINT_COMPILER_COMMAND` | `0` | 设为 `1` 打印每次 JIT 调用的完整 `mcc` 命令行。 |
| `EP_JIT_PRINT_LOAD_TIME` | `0` | 设为 `1` 打印编译产物加载到设备的耗时。 |
| `EP_JIT_PTXAS_VERBOSE` | `0` | 设为 `1` 打印编译器输出的寄存器与局部内存资源统计信息。 |
| `EP_JIT_WITH_LINEINFO` | `0` | 设为 `1` 在设备代码中嵌入源码行号信息，便于性能剖析定位。 |
| `EP_JIT_CHECK_NO_SPILLS` | `0` | 设为 `1` 时若编译器报告寄存器溢出（spilled to local memory）则直接报错拦截。 |
| `EP_JIT_CHECK_NO_LOCAL_MEMORY` | `0` | 设为 `1` 时若内核使用局部内存（local memory）则直接报错拦截。 |
| `EP_JIT_DUMP_ASM` / `EP_JIT_DUMP_PTX` / `EP_JIT_DUMP_SASS` | `0` | 缓存未命中时额外导出内核汇编文本到缓存目录，便于底层性能分析。 |
| `EP_GIN_GDAKI_DEBUG` | `0` | 设为 `1` 时在 JIT 编译选项中注入 `-DMCCL_DEVICE_GIN_GDAKI_ENABLE_DEBUG=1`。 |

### 4.4 构建期与测试剖析环境变量

| 环境变量 | 默认值 | 阶段 | 说明 |
| --- | --- | --- | --- |
| `EP_NUM_TOPK_IDX_BITS` | `64` | 构建期 | `topk_idx` 索引位宽，可选 `32` 或 `64`；导出为 `deep_ep.topk_idx_t`。修改后必须重新编译安装。 |
| `MAX_JOBS` | `min(CPU核数, 8)` | 构建期 | CMake 并行编译任务数。 |
| `ENABLE_TIMEOUT_CHECK` | `OFF` | 构建期 | 设为 `ON` 时向 `mcc` 注入 `-DENABLE_TIMEOUT_CHECK` 宏。 |
| `MCC_EXTRA_ARGS` | 空 | 构建期 | 透传给 `mcc` 的额外编译参数。 |
| `PYTHON_PACKAGE_PATH` | 自动探测 | 构建期 | 覆盖 CMake 定位 `torch` / `torch_musa` / `pybind11` 的 `site-packages` 路径。 |
| `EP_USE_NVIDIA_TOOLS` | `0` | 测试剖析 | 设为 `1` 时在 `bench_kineto` 中跳过内置 Profiler（配合外部性能剖析工具使用）。 |
| `EP_DISABLE_BARRIER_PROFILING` | `0` | 测试剖析 | 设为 `1` 时关闭 `bench_kineto` 每次迭代前插入的同步 Barrier 与延时。 |

### 4.5 典型场景推荐环境变量模板

**场景 A：单机 8 卡（纯 MTLink 训练 / 推理）**

```bash
export MUSA_HOME=/usr/local/musa
export EP_DISABLE_GIN=1                    # 纯机内无需初始化 RDMA GIN，加快启动
export EP_JIT_CACHE_DIR=/tmp/deepep_cache  # 指定本地高速盘缓存目录
```

**场景 B：多机 16 卡及以上（Full-GIN / Hybrid，生产推荐 Proxy 配置）**

```bash
export MUSA_HOME=/usr/local/musa
export MCCL_GIN_TYPE=2                     # 推荐使用 Proxy 稳定模式
export EP_REUSE_NCCL_COMM=0                # 独立托管通信器，隔离 GIN 资源（MUSA 默认值）
export EP_DEFAULT_RDMA_SL=3                # 按集群规划与测试流量（SL 1）隔离
export EP_JIT_CACHE_DIR=/tmp/local_dj:/mnt/shared/dj_cache  # 本地可写 + 共享预热缓存
# 若集群存在多张业务/管理网卡，按需绑定：
# export MCCL_SOCKET_IFNAME=eth0
# export MCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7
```

**场景 C：开发排查与 JIT 诊断**

```bash
export EP_BUFFER_DEBUG=1
export EP_JIT_PRINT_COMPILER_COMMAND=1
export EP_JIT_PRINT_LOAD_TIME=1
export EP_JIT_PTXAS_VERBOSE=1
```

---

## 5. Python API 使用示例

所有接口均与上游 DeepEP V2.5 对齐，在 MUSA 环境下只需引入 `torch_musa`、使用 `backend="mccl"` 初始化分布式进程组，并将张量放置在 `musa` 设备上即可。

### 5.1 分布式初始化与 `EPBuffer` 管理

`EPBuffer` 统一了高吞吐与低延迟 MoE 通信接口，并自动按拓扑与通信量估算所需 SM 与 QP 数量。建议为每个 EP 通信组复用同一个 `EPBuffer` 实例：

```python
import os
from typing import Optional
import torch
import torch_musa  # noqa: F401 - 注册 MUSA 设备与 mccl 后端
import torch.distributed as dist

import deep_ep
from deep_ep import EPBuffer

_ep_buffer: Optional[EPBuffer] = None
_num_comm_sms: int = 0


def init_musa_dist(local_rank: int, rank: int, world_size: int) -> dist.ProcessGroup:
    torch.musa.set_device(local_rank)
    dist.init_process_group(
        backend="mccl",
        init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
        world_size=world_size,
        rank=rank,
        device_id=torch.device(f"musa:{local_rank}"),
    )
    return dist.new_group(list(range(world_size)), backend="mccl")


def get_ep_buffer(
    group: dist.ProcessGroup,
    num_max_tokens_per_rank: int,
    hidden: int,
    num_topk: int,
    num_experts: int,
    use_fp8_dispatch: bool = False,
    allow_hybrid_mode: bool = True,
) -> EPBuffer:
    global _ep_buffer, _num_comm_sms

    required_bytes = EPBuffer.get_buffer_size_hint(
        group,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        hidden=hidden,
        num_topk=num_topk,
        use_fp8_dispatch=use_fp8_dispatch,
        allow_hybrid_mode=allow_hybrid_mode,
    )
    if (
        _ep_buffer is not None
        and _ep_buffer.group == group
        and _ep_buffer.num_bytes >= required_bytes
    ):
        _num_comm_sms = _ep_buffer.get_theoretical_num_sms(num_experts, num_topk)
        return _ep_buffer

    # 替换旧 Buffer 前确保在途通信已完成
    if _ep_buffer is not None:
        torch.musa.synchronize()
        _ep_buffer.destroy()

    _ep_buffer = EPBuffer(
        group,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        hidden=hidden,
        num_topk=num_topk,
        use_fp8_dispatch=use_fp8_dispatch,
        allow_hybrid_mode=allow_hybrid_mode,
        explicitly_destroy=True,
    )
    _num_comm_sms = _ep_buffer.get_theoretical_num_sms(num_experts, num_topk)
    return _ep_buffer


def cleanup(group: dist.ProcessGroup) -> None:
    """推荐的进程退出清理顺序，防止托管 MCCL 通信器析构竞争。"""
    global _ep_buffer
    torch.musa.synchronize()
    if _ep_buffer is not None:
        _ep_buffer.destroy()
        _ep_buffer = None
    deep_ep.destroy_all_managed_nccl_comm()
    dist.destroy_process_group()
```

### 5.2 MoE 前向与反向通信（支持 `defer_epilogue` 计算通信重叠）

- **训练 / 推理 Prefill**：使用 `do_cpu_sync=True`，返回精确对齐后的接收张量与 CPU 侧每专家 Token 数。
- **推理 Decode**：使用 `do_cpu_sync=False`，零 CPU 同步开销，直接按最大容量分配输出，下游 Grouped GEMM 通过 `handle.psum_num_recv_tokens_per_expert` 获取各专家有效区间。
- **BF16 与 FP8**：`dispatch` 的输入 `x` 既可以是 BF16 张量，也可以是 `(fp8_data, scale_factors)` 元组；`combine` 输入须为 BF16。

```python
from typing import Optional, Tuple, Union
import torch
from deep_ep import EPBuffer, EPHandle, EventHandle, EventOverlap


def dispatch_forward(
    buf: EPBuffer,
    num_comm_sms: int,
    x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    topk_idx: torch.Tensor,       # dtype 应为 deep_ep.topk_idx_t
    topk_weights: torch.Tensor,   # float32
    num_experts: int,
    num_max_tokens_per_rank: int,
    expert_alignment: int = 128,
    do_cpu_sync: bool = True,
    previous_event: Optional[EventHandle] = None,
) -> EventOverlap:
    return buf.dispatch(
        x,
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        num_experts=num_experts,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        expert_alignment=expert_alignment,
        num_sms=num_comm_sms,
        previous_event=previous_event,
        async_with_compute_stream=True,
        allocate_on_comm_stream=previous_event is not None,
        do_cpu_sync=do_cpu_sync,
        do_expand=True,
        do_zero_padding=True,
        use_tma_aligned_col_major_sf=True,
        defer_epilogue=True,
    )


def combine_forward(
    buf: EPBuffer,
    num_comm_sms: int,
    expert_out: torch.Tensor,
    handle: EPHandle,
    bias: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
    previous_event: Optional[EventHandle] = None,
) -> EventOverlap:
    return buf.combine(
        expert_out,
        handle=handle,
        bias=bias,
        num_sms=num_comm_sms,
        previous_event=previous_event,
        async_with_compute_stream=True,
        allocate_on_comm_stream=previous_event is not None,
        defer_epilogue=True,
    )


# 典型计算-通信重叠调用流：
# 1) 发起异步 Dispatch
dispatch_event = dispatch_forward(
    buf, num_comm_sms, x, topk_idx, topk_weights,
    num_experts=256, num_max_tokens_per_rank=4096, expert_alignment=128,
)
# ... 在此处并发执行共享专家或 Attention 等独立计算 ...

# 2) 等待并在当前计算流上执行延迟 Epilogue，取出结果与路由 Handle
recv_x, _, recv_topk_weights, handle = dispatch_event.current_stream_wait()

# ... 执行本地 Grouped Expert GEMM，并将 recv_topk_weights 乘至专家输出得到 expert_out ...

# 3) 发起异步 Combine（可选传入共享专家输出作为 bias 融合累加）
combine_event = combine_forward(buf, num_comm_sms, expert_out, handle, bias=shared_expert_out)
# ... 并发执行其他独立计算 ...
combined_x, _ = combine_event.current_stream_wait()

# 反向传播直接复用前向保存的 handle（Combine 的反向是缓存路由 Dispatch，Dispatch 的反向是 Combine）：
# grad_x, _, _, _, bwd_disp_ev = buf.dispatch(grad_combined_x, handle=handle, num_sms=num_comm_sms,
#                                             async_with_compute_stream=True, do_expand=True, do_zero_padding=True)
# bwd_disp_ev.current_stream_wait()
# grad_in, grad_weights, bwd_comb_ev = buf.combine(grad_recv_x, handle=handle, topk_weights=grad_recv_topk_weights,
#                                                  num_sms=num_comm_sms, async_with_compute_stream=True)
# bwd_comb_ev.current_stream_wait()
```

### 5.3 动态冗余专家负载均衡（EPLB）

通过 `BufferAllocator` 在 `EPBuffer` 中预留独立的 LB 对称显存区，利用机内 MTLink 在前向预取热专家权重/Scale，在反向将冗余专家梯度归约回原始专家：

```python
import torch
from deep_ep import BufferAllocator, EPBuffer

# 域内所有 Rank 必须使用完全一致的分配计划与顺序
lb_plan = BufferAllocator()
redundant_weights = lb_plan.allocate((num_redundant_experts, expert_elems), torch.bfloat16)
redundant_grads = lb_plan.allocate((num_redundant_experts, expert_elems), torch.float32)

ep_buf = EPBuffer(
    group,
    num_max_tokens_per_rank=4096,
    hidden=7168,
    num_topk=8,
    lb_allocation_plan_or_num_bytes=lb_plan,
    explicitly_destroy=True,
)

# redundancy_mapping: contiguous musa int32 [num_nvlink_ranks, num_redundant_experts]
# 元素值为 owner_rank * num_local_experts + local_expert_idx，空槽位填 -1（不能映射到本卡自有专家）
weights_ready = ep_buf.lb_prefetch_weights(
    redundant_weights, expert_weights, redundancy_mapping
)
# ... 可在此重叠其他前向计算 ...
weights_ready.wait()

# 反向得到本地 expert_grads 与冗余专家 redundant_grads（均为二维 contiguous FP32，每行字节数 32B 对齐）后：
grads_ready = ep_buf.lb_reduce_grads(
    redundant_grads, expert_grads, redundancy_mapping
)
# ... 可在此重叠其他反向计算 ...
grads_ready.wait()
# expert_grads 已原地累加所有冗余副本的梯度
```

### 5.4 `BucketBuffer` 批量集合通信（CP / DP）

`BucketBuffer` 适用于上下文并行与数据并行中的批量 `all_gather`、`reduce_scatter` 与 `all_reduce`：

```python
import torch
from deep_ep import BufferAllocator, BucketBuffer

# 1) 规划桶内零拷贝张量（构造 BucketBuffer 后自动物化为 MUSA 对称存储视图）
plan = BufferAllocator()
x = plan.allocate((group.size(), 1024), torch.float32)
bucket_buf = BucketBuffer(group, plan, explicitly_destroy=True)

# 2) All-Gather（由拷贝引擎驱动，默认 num_sms=0）
x[group.rank()].fill_(float(group.rank()))
gathered = bucket_buf.all_gather(x[group.rank()]).wait()

# 3) Reduce-Scatter（支持 comm_precision="fp32" 或 "bf16"）与 All-Reduce
x.fill_(1.0)
shard = bucket_buf.reduce_scatter(x, comm_precision="bf16").wait()

x.fill_(1.0)
reduced = bucket_buf.all_reduce(x).wait()

# 4) 针对桶外普通 PyTorch 张量，使用 session() 自动管理暂存拷贝
external_x = torch.ones((group.size(), 1024), dtype=torch.float32, device="musa")
with bucket_buf.session():
    out = bucket_buf.all_reduce(external_x).wait()
    result = out.clone()  # 复用 session 前消费或拷贝视图

bucket_buf.destroy()
```

### 5.5 `EngramBuffer` 远程多 Layer 查表

```python
import torch
import torch.distributed as dist
from deep_ep import EngramBuffer

num_entries_per_layer = [524288, 524309]
hidden, num_tokens, num_entries_per_token = 256, 512, 24
dtype = torch.bfloat16
use_cpu_storage = True       # True: CPU 内存分片存储（支持 Hybrid 与非 Hybrid）；False: GPU 显存存储（MUSA 推荐 allow_hybrid_mode=False）
allow_hybrid_mode = use_cpu_storage

num_gpu_bytes, num_rdma_bytes = EngramBuffer.get_storage_size_hint(
    group, num_entries_per_layer, hidden, num_tokens, num_entries_per_token, dtype, num_sf_packs=0
)
num_qps, qp_depth, restrict_rd_atomic = EngramBuffer.get_theoretical_config(
    group, len(num_entries_per_layer), num_tokens, num_entries_per_token
)

engram_buf = EngramBuffer(
    group,
    num_gpu_bytes=num_gpu_bytes,
    num_rdma_storage_bytes=num_rdma_bytes,
    use_cpu_rdma_storage=use_cpu_storage,
    num_allocated_qps=num_qps,
    qp_depth=qp_depth,
    restrict_rd_atomic=restrict_rd_atomic,
    allow_hybrid_mode=allow_hybrid_mode,
    explicitly_destroy=True,
)
engram_buf.set_config(
    num_entries_per_layer, hidden, num_tokens, num_entries_per_token, dtype, num_sf_packs=0
)

# 各 Rank 写入本地分片
local_storages = [
    torch.randn((n, hidden), dtype=dtype, device="musa") for n in num_entries_per_layer
]
engram_buf.write(local_storages)

# 发起所有 Layer 的异步拉取，按层等待消费
# indices: int32 [num_layers, num_tokens, num_entries_per_token]
hooks = engram_buf.fetch(indices)
for layer_idx, wait_hook in enumerate(hooks):
    fetched_tensor = wait_hook()
    # ... 使用当前 Layer 拉取的数据 ...

engram_buf.destroy()
```

### 5.6 `PPBuffer` 流水线并行点对点传输

`PPBuffer` 面向跨机 RDMA-only 流水线通信组，张量需为连续的 MUSA 张量且地址和字节数满足 32 字节对齐：

```python
import math
import torch
from deep_ep import PPBuffer

shape = (4096, 7168)
pp_buf = PPBuffer(
    pp_group,
    num_max_tensor_bytes=math.prod(shape) * 2,  # BF16
    num_max_inflight_tensors=4,
    explicitly_destroy=True,
)

rank, world_size = pp_group.rank(), pp_group.size()
send_x = torch.randn(shape, dtype=torch.bfloat16, device="musa")
recv_x = torch.empty_like(send_x)

pp_buf.send(send_x, dst_rank_idx=(rank + 1) % world_size)
pp_buf.recv(recv_x, src_rank_idx=(rank - 1) % world_size)
pp_buf.destroy()
```

---

## 6. 功能与性能测试示例

### 6.1 测试脚本通用启动约定（重要）

仓库中 `tests/` 下的所有脚本均通过 `deep_ep.utils.envs.init_dist` 启动本地多进程，**请特别注意其环境变量语义与 `torchrun` 的区别**：

- `MASTER_ADDR`：主节点（Node 0）的 IP 地址（单机默认 `127.0.0.1`）
- `MASTER_PORT`：通信建链端口（默认 `8361`）
- `WORLD_SIZE`：**节点总数**（单机为 `1`，双机为 `2`，不是总 GPU 卡数！）
- `RANK`：**当前节点编号**（`0` 到 `WORLD_SIZE - 1`）
- `--num-processes`：**每个节点拉起的本地 GPU 进程数**（例如 8 卡机器设 `--num-processes 8`）
- 脚本会在内部自动以 `WORLD_SIZE * --num-processes` 计算总 Rank 数，并在未设置时默认设置 `NCCL_IB_SL=1`、`EP_OVERRIDE_RDMA_SL=1`。

### 6.2 单机测试示例（以 8 卡 MTT S5000 为例）

```bash
# 1. EP 单机 8 卡 MTLink 完整正确性与性能测试（含 BF16 / FP8、Expanded Layout 等组合）
python tests/ep/test_ep.py \
  --num-processes 8 --num-tokens 4096 --hidden 7168 --num-topk 8 --num-experts 256

# 2. EP 单机快速冒烟（仅测试首个子模式并跳过性能测速，适合验证安装）
python tests/ep/test_ep.py \
  --num-processes 8 --num-tokens 1024 --hidden 7168 --num-topk 6 --num-experts 64 \
  --test-first-only --skip-perf-test

# 3. EP 单机压力测试（随机路由种子循环压测）
python tests/ep/test_ep.py \
  --num-processes 8 --num-tokens 4096 --hidden 7168 --num-topk 8 --num-experts 256 \
  --do-pressure-test --seed 42

# 4. EPLB 动态冗余专家权重预取与梯度归约测试（仅机内 MTLink 域）
python tests/ep/test_prefetch_weights.py --num-processes 8 --num-experts 64 --num-redundant-experts 8
python tests/ep/test_reduce_grads.py     --num-processes 8 --num-experts 64 --num-redundant-experts 8

# 5. Bucket 集合通信与 BufferAllocator 测试
python tests/buffer/test_allocation.py     --num-processes 4
python tests/bucket/test_all_gather.py     --num-processes 8
python tests/bucket/test_reduce_scatter.py --num-processes 8 --comm-precision fp32
python tests/bucket/test_reduce_scatter.py --num-processes 8 --comm-precision bf16
python tests/bucket/test_all_reduce.py     --num-processes 8
python tests/bucket/test_session.py        --num-processes 8
python tests/bucket/test_mixed.py          --num-processes 8 --num-rounds 4 --num-tests 16
python tests/bucket/test_perf.py           --num-processes 8

# 6. Engram 单机测试（GPU 存储 BF16 / FP8 与 CPU 存储）
MCCL_GIN_TYPE=2 python tests/engram/test_engram.py --num-processes 4
MCCL_GIN_TYPE=2 python tests/engram/test_engram.py --num-processes 8 --use-fp8
MCCL_GIN_TYPE=2 python tests/engram/test_engram.py --num-processes 4 --use-cpu-rdma-storage --allow-hybrid-mode

# 7. 通信 Barrier 延迟测试
python tests/comm/test_barrier.py --num-processes 8
```

### 6.3 多机测试示例（以双机 16 卡为例）

假设 Node 0 的 IP 为 `192.168.1.10`，分别在两台节点的相同容器环境中同时执行以下命令（两机仅 `RANK` 分别为 `0` 和 `1`，其余参数保持一致）：

**1）双机 16 卡 EP Hybrid 模式（机内 MTLink + 机间 RDMA，推荐多机默认模式）**

```bash
# 在 Node 0 执行（Node 1 将 RANK=0 改为 RANK=1）
export MASTER_ADDR=192.168.1.10
export MASTER_PORT=8361
export WORLD_SIZE=2
export RANK=0
export MCCL_GIN_TYPE=2

python tests/ep/test_ep.py \
  --num-processes 8 --num-tokens 4096 --hidden 7168 --num-topk 8 --num-experts 256 \
  --allow-hybrid-mode 1
```

**2）双机 16 卡 EP Full-GIN 模式（全部经 GIN 直连通信）**

```bash
# 在 Node 0 执行（Node 1 将 RANK=0 改为 RANK=1）
MASTER_ADDR=192.168.1.10 MASTER_PORT=8361 WORLD_SIZE=2 RANK=0 \
MCCL_GIN_TYPE=2 \
python tests/ep/test_ep.py \
  --num-processes 8 --num-tokens 4096 --hidden 7168 --num-topk 8 --num-experts 256 \
  --allow-hybrid-mode 0
```

**3）双机 16 卡 Bucket 集合通信测试**

```bash
# 在 Node 0 执行（Node 1 将 RANK=0 改为 RANK=1）
MASTER_ADDR=192.168.1.10 MASTER_PORT=8361 WORLD_SIZE=2 RANK=0 \
MCCL_GIN_TYPE=2 \
python tests/bucket/test_all_gather.py --num-processes 8

MASTER_ADDR=192.168.1.10 MASTER_PORT=8361 WORLD_SIZE=2 RANK=0 \
MCCL_GIN_TYPE=2 \
python tests/bucket/test_reduce_scatter.py --num-processes 8 --comm-precision fp32

MASTER_ADDR=192.168.1.10 MASTER_PORT=8361 WORLD_SIZE=2 RANK=0 \
MCCL_GIN_TYPE=2 \
python tests/bucket/test_all_reduce.py --num-processes 8
```

**4）双机 Engram 测试（GPU 存储与 CPU 存储 + Hybrid）**

```bash
# 双机 8 卡 GPU 存储（FP8，非 Hybrid）— Node 1 将 RANK=0 改为 RANK=1
MASTER_ADDR=192.168.1.10 MASTER_PORT=8361 WORLD_SIZE=2 RANK=0 \
MCCL_GIN_TYPE=2 \
python tests/engram/test_engram.py --num-processes 4 --use-fp8

# 双机 8 卡 CPU 内存存储（FP8，Hybrid 模式）— Node 1 将 RANK=0 改为 RANK=1
MASTER_ADDR=192.168.1.10 MASTER_PORT=8361 WORLD_SIZE=2 RANK=0 \
MCCL_GIN_TYPE=2 \
python tests/engram/test_engram.py --num-processes 4 --use-fp8 --use-cpu-rdma-storage --allow-hybrid-mode
```

**5）双机 PP 测试（需 RDMA-only 通信组，即每节点 1 卡）**

```bash
# 在 Node 0 执行（Node 1 将 RANK=0 改为 RANK=1）
MASTER_ADDR=192.168.1.10 MASTER_PORT=8361 WORLD_SIZE=2 RANK=0 \
MCCL_GIN_TYPE=2 \
python tests/pp/test_pp.py --num-processes 1 --num-tokens 4096 --hidden 7168
```

### 6.4 `tests/ep/test_ep.py` 常用参数速查

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--num-processes` | `8` | 每节点拉起的本地 GPU 进程数 |
| `--num-tokens` / `--hidden` / `--num-topk` / `--num-experts` | `4096` / `7168` / `6` / `256` | MoE 形状配置（每卡 Token 数、隐藏维度、Top-K、全局专家数） |
| `--allow-hybrid-mode` | `1` | `1` 启用 Hybrid 模式（机内 MTLink + 机间 RDMA）；`0` 强制使用 Full-GIN 模式 |
| `--num-sms` / `--num-qps` / `--num-allocated-qps` | `0`（自动） | 手动覆写通信 SM 数量或 QP 数量，`0` 表示使用解析模型自动估算 |
| `--do-cpu-sync` | `1` | `1` 模拟训练/Prefill；`0` 模拟 Decode 无 CPU 同步路径 |
| `--defer-epilogue` | `1` | 是否在正确性测试中启用延迟 Epilogue 路径 |
| `--unbalanced-ratio` | `1.0` | 模拟 MoE 路由负载不均衡比例（`>1.0` 模拟热点专家） |
| `--skip-check` / `--skip-perf-test` | 关闭 | 跳过正确性校验或跳过性能基准测速 |
| `--test-first-only` / `--do-pressure-test` | 关闭 | 仅测首项快速冒烟 / 开启循环压测 |

---

## 7. 常见问题排查（FAQ）

1. **导入 `deep_ep` 时提示 `Duplicate MCCL runtimes loaded` 或 `Loaded MCCL library differs from JIT header root`**
   - **原因**：`torch_musa` 运行时加载的 `libmccl.so` 路径与编译/JIT 探测到的 MCCL 目录不一致，或进程中同时加载了两份不同版本的 `libmccl.so`。
   - **解决**：统一环境变量 `LD_LIBRARY_PATH` 与 `EP_NCCL_ROOT_DIR`（或 `MCCL_HOME`）指向同一套 MCCL 安装目录；并确保重新运行 `bash install.sh` 使 C++ 扩展链接到同一份 `libmccl.so`。

2. **首次执行通信算子时等待时间较长（数十秒）**
   - **原因**：DeepJIT 在首次遇到新模板组合（形状、精度、通信域规模等）时会实时调用 `mcc` 编译设备内核并写入缓存目录，后续运行将直接命中缓存毫秒级加载。
   - **解决**：通过 `EP_JIT_CACHE_DIR` 指定持久化本地目录或只读共享缓存（如 `export EP_JIT_CACHE_DIR=/tmp/dj_local:/nfs/dj_shared`），或开启 `EP_JIT_PRINT_COMPILER_COMMAND=1` / `EP_JIT_PRINT_LOAD_TIME=1` 观察编译与缓存命中情况。

3. **多机场景应该选择 `MCCL_GIN_TYPE=2`（Proxy）还是 `MCCL_GIN_TYPE=3`（GDAKI）？**
   - 在当前 MUSA 5.3.0 软件栈上，**推荐统一设置 `MCCL_GIN_TYPE=2`（Proxy 模式）**，EP（Full-GIN / Hybrid）、Bucket、PP 与 Engram 均已在多机环境完整验证。GDAKI 模式（`MCCL_GIN_TYPE=3`）处于实验演进阶段，具体支持度以对应版本 MCCL 发布说明为准。

4. **`EngramBuffer` 在 MUSA 上启用 Hybrid 与 GPU/CPU 存储有何注意事项？**
   - **CPU 存储**（`use_cpu_rdma_storage=True`）：同时支持 `allow_hybrid_mode=False` 与 `allow_hybrid_mode=True`（多机双窗口 mixed-window 架构）。
   - **GPU 存储**（`use_cpu_rdma_storage=False`）：请使用 `allow_hybrid_mode=False`，机内同节点访存自动走 MTLink P2P 直读快速路径，跨节点走 RDMA Proxy。

5. **多机 RDMA 内存注册或建链失败**
   - 检查宿主机 `cat /sys/module/mtgpu/parameters/tp_pci_vender_id` 是否输出 `5555`（确认 `mtgpu.conf` 参数已在重启后生效）。
   - 检查 `lsmod | grep mt_peermem` 确认 PeerMem 模块已加载。
   - 检查 `ibstat` 确认网卡端口状态为 `Active`，并在多网卡节点上通过 `MCCL_IB_HCA` 与 `MCCL_SOCKET_IFNAME` 显式绑定。
   - 开启 `EP_BUFFER_DEBUG=1` 查看实际识别到的物理/逻辑通信域规模与分配日志。

6. **进程结束时出现异常退出或析构卡死**
   - 由于 MUSA 默认 `EP_REUSE_NCCL_COMM=0`（使用 DeepEP 托管 MCCL 通信器），建议在程序退出阶段显式按如下顺序释放资源：
     ```python
     torch.musa.synchronize()
     buffer.destroy()                         # 需构造时传入 explicitly_destroy=True
     deep_ep.destroy_all_managed_nccl_comm()  # 释放所有 DeepEP 托管通信器
     dist.destroy_process_group()             # 最后销毁 PyTorch 进程组
     ```

7. **旧版 MUSA SDK（< 5.3.0）或旧版 MCCL（< 2.32.3）编译或运行失败**
   - MUSA 5.3.0 之前的工具链在 RDC 编译方式及部分设备内建原语上支持不完整，且 V2.5 通信算子依赖 **MCCL 2.32.3 及以上** 提供的 GIN Device API，请升级至 **MUSA SDK 5.3.0 及以上** 并配套安装 **MCCL 2.32.3 及以上**。

---

## 8. 许可证与致谢

- 本项目主体采用 **MIT License** 开源，随源码分发及依赖组件的完整版权与许可声明请查阅根目录 [LICENSE](LICENSE) 文件。
- 本项目基于 [DeepSeek DeepEP](https://github.com/deepseek-ai/DeepEP) 与 [DeepSeek DeepJIT](https://github.com/deepseek-ai/DeepJIT) 移植，底层设备通信依托摩尔线程 **MCCL GIN** 能力，向所有上游社区贡献者致谢。
