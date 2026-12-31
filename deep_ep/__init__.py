import atexit
import os
from pathlib import Path
import warnings
import torch

from .utils.find_pkgs import find_nccl_root, get_mccl_header_digest, get_nccl_lib_name

# Set some default environment provided at setup
try:
    # noinspection PyUnresolvedReferences
    from .envs import persistent_envs
    for key, value in persistent_envs.items():
        if key not in os.environ:
            os.environ[key] = value
except ImportError:
    pass


def _find_loaded_mccl_libs() -> list[Path]:
    loaded = set()
    with open('/proc/self/maps') as maps:
        for line in maps:
            fields = line.rstrip().split(maxsplit=5)
            if len(fields) != 6 or not fields[5].startswith('/'):
                continue
            path = Path(fields[5])
            if path.name == 'libmccl.so' or path.name.startswith('libmccl.so.'):
                loaded.add(path.resolve())
    return sorted(loaded)


def check_mccl_so(mccl_root: str) -> str:
    """
    Guard against multiple conflicting MCCL libraries in the same process and align
    the JIT header root with the runtime-loaded libmccl.so when no explicit override is set.
    """
    if int(os.environ.get('EP_SUPPRESS_NCCL_CHECK', 0)):
        return mccl_root

    loaded = _find_loaded_mccl_libs()
    if len(loaded) > 1:
        raise RuntimeError(f'Duplicate MCCL runtimes loaded in current process: {loaded}')
    if not loaded:
        return mccl_root

    loaded_lib = loaded[0]
    expected_lib = (Path(mccl_root) / 'lib' / get_nccl_lib_name(mccl_root)).resolve()
    if os.path.samefile(loaded_lib, expected_lib):
        return mccl_root

    explicit_root = any(os.environ.get(name) for name in ('EP_NCCL_ROOT_DIR', 'MCCL_HOME', 'MCCL_DIR'))
    inferred_root = loaded_lib.parent.parent
    if not explicit_root and (inferred_root / 'include' / 'mccl_device').is_dir():
        return str(inferred_root)

    warnings.warn(
        f'Loaded MCCL library ({loaded_lib}) differs from JIT header root ({mccl_root}); '
        'set EP_NCCL_ROOT_DIR or MCCL_HOME if device headers do not match.',
        RuntimeWarning,
        stacklevel=2,
    )
    return mccl_root


def init_jit():
    """
    Initialize the JIT compilation runtime.
    """
    # noinspection PyUnresolvedReferences
    import deep_ep._C as _C
    mccl_root = check_mccl_so(find_nccl_root())
    header_digest = get_mccl_header_digest(mccl_root)
    library_root_path = os.path.dirname(os.path.abspath(__file__))
    _C.init_jit(library_root_path, mccl_root, header_digest)


def _clear_jit_on_exit(clear_jit):
    try:
        if hasattr(torch, 'musa') and torch.musa.is_initialized():
            torch.musa.synchronize()
    except Exception:
        pass
    try:
        clear_jit()
    except Exception:
        pass


# Run initialization
init_jit()
# Register before importing `.comm` so LIFO atexit destroys managed MCCL comms first,
# then unloads cached MUlibrary handles while the MUSA driver/context are still valid.
# noinspection PyUnresolvedReferences
import deep_ep._C as _C
atexit.register(_clear_jit_on_exit, _C.clear_jit)


# Import APIs after initialization
from . import comm
from .comm import destroy_all_managed_nccl_comm, get_physical_domain_size, get_logical_domain_size
from .buffers.allocator import BufferAllocator
from .buffers.base import BufferBase
from .buffers.ep import EPBuffer, EPHandle
from .buffers.engram import EngramBuffer
from .buffers.bucket import BucketBuffer, BucketSession
from .buffers.pp import PPBuffer
# noinspection PyUnresolvedReferences
from .utils.event import EventOverlap, EventHandle

# noinspection PyUnresolvedReferences
from deep_ep._C import (
    get_num_allocation_alignment,
    get_num_rdma_alignment,
    get_num_tma_alignment,
    topk_idx_t,
)

__version__ = '2.5.0'
