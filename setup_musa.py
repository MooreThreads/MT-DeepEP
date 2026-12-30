import ast
import re
import os
import shutil
import subprocess
import setuptools
import importlib
import importlib.metadata
import datetime
import json
import pathlib
import sys
import sysconfig

from pathlib import Path
from setuptools.command.build_py import build_py
from setuptools.command.build_ext import build_ext

current_dir = os.path.dirname(os.path.realpath(__file__))
persistent_env_names = ('EP_JIT_CACHE_DIR', 'EP_JIT_PRINT_COMPILER_COMMAND', 'EP_JIT_CPP_STANDARD',
                        'EP_NUM_TOPK_IDX_BITS', 'EP_NCCL_ROOT_DIR', 'EP_DEFAULT_RDMA_SL', 'EP_OVERRIDE_RDMA_SL')

class CMakeBuild(build_ext):
    def run(self):
        for ext in self.extensions:
            self.build_cmake(ext)
        super().run()

    def build_cmake(self, ext):
        build_temp = (pathlib.Path(self.build_temp) / ext.name).resolve()
        extension_path = pathlib.Path(self.get_ext_fullpath(ext.name)).resolve()
        build_temp.mkdir(parents=True, exist_ok=True)
        extension_path.parent.mkdir(parents=True, exist_ok=True)

        cmake_args = ['-S' + current_dir, '-B' + str(build_temp),
                      '-DPYTHON_EXECUTABLE=' + sys.executable,
                      '-DPYTHON_PACKAGE_PATH=' + sysconfig.get_paths()['purelib'],
                      '-DNCCL_ROOT_DIR=' + find_pkgs.find_nccl_root()]

        self.announce('Configuring cmake project', level=3)
        self.spawn(['cmake'] + cmake_args)

        self.announce('Building binaries', level=3)
        jobs = os.environ.get('MAX_JOBS', str(min(os.cpu_count() or 2, 8)))
        self.spawn(['cmake', '--build', str(build_temp), '--parallel', jobs])

        built_extensions = [
            os.path.join(build_temp, file)
            for file in os.listdir(build_temp)
            if os.path.isfile(os.path.join(build_temp, file))
            and os.path.splitext(file)[0].startswith(extension_path.stem)
            and os.path.splitext(file)[1] in ['.pyd', '.so']
        ]
        if not built_extensions:
            raise FileNotFoundError(f'No built extension found for {ext.name} in {build_temp}')
        shutil.copy2(built_extensions[0], extension_path)


# Load discover module without triggering `deep_ep.__init__`
find_pkgs_spec = importlib.util.spec_from_file_location('find_pkgs', os.path.join(current_dir, 'deep_ep', 'utils', 'find_pkgs.py'))
find_pkgs = importlib.util.module_from_spec(find_pkgs_spec)
find_pkgs_spec.loader.exec_module(find_pkgs)


def _find_versioned_so(base_dir, prefix):
    """Return the real filename of the first ``{prefix}.so*`` under ``base_dir/lib``.

    Prefers an unversioned ``{prefix}.so`` symlink when present so we keep
    behaving identically to the Tarball install. Falls back to the SONAME
    file (``{prefix}.so.X``) shipped by pip wheels.
    """
    lib_dir = Path(base_dir).joinpath('lib')
    unversioned = lib_dir / f'{prefix}.so'
    if unversioned.exists():
        return unversioned.name
    for file in sorted(lib_dir.rglob(f'{prefix}.so.*')):
        return file.name
    raise ModuleNotFoundError(f'{prefix}.so not found under {lib_dir}')


def get_nccl_lib_name(base_dir):
    return _find_versioned_so(base_dir, 'libmccl')


def _git_value(*args, fallback='unknown'):
    try:
        return subprocess.check_output(
            ['git', *args], cwd=current_dir, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return fallback


def get_musa_sdk_version():
    try:
        output = subprocess.check_output(
            ['musa_version_query'], text=True, stderr=subprocess.STDOUT
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError('Unable to query the MUSA SDK version with musa_version_query') from exc

    match = re.search(r'musa_runtime:\s*(\{.*?\})', output, re.DOTALL)
    if match is None:
        raise RuntimeError('musa_version_query output does not contain musa_runtime metadata')
    try:
        version = json.loads(match.group(1))['version']
    except (KeyError, json.JSONDecodeError) as exc:
        raise RuntimeError('musa_version_query output has invalid musa_runtime metadata') from exc
    return version


def get_torch_musa_version():
    try:
        version = importlib.metadata.version('torch_musa')
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError('torch_musa must be installed when building the MUSA wheel') from exc
    return version.split('+', 1)[0]


def get_package_summary():
    return (
        'DeepEP (DeepEveryParallel) is a high-performance communication library for modern '
        f'machine learning training and inference. | Build Date: {datetime.date.today().isoformat()} '
        f'| Branch: {_git_value("rev-parse", "--abbrev-ref", "HEAD")} '
        f'| Commit ID: {_git_value("rev-parse", "HEAD")} '
        f'| Commit Date: {_git_value("log", "-1", "--format=%cs")}'
    )


def get_package_version():
    with open(Path(current_dir) / 'deep_ep' / '__init__.py', 'r') as f:
        version_match = re.search(r'^__version__\s*=\s*(.*)$', f.read(), re.MULTILINE)
    public_version = ast.literal_eval(version_match.group(1))
    return f'{public_version}+musa{get_musa_sdk_version()}torch{get_torch_musa_version()}'


class CustomBuildPy(build_py):
    def run(self):
        # Make clusters' cache setting default into `envs.py`
        self.generate_default_envs()

        # Then, copy csrc into the wheel for agent-side error lookup
        self.prepare_agent_files()

        # Finally, run the regular build
        build_py.run(self)

    def prepare_agent_files(self):
        # Copy csrc into the wheel for agent-side error lookup
        package_dir = os.path.join(self.build_lib, 'deep_ep')
        for name in ('csrc', ):
            dst = os.path.join(package_dir, name)
            shutil.rmtree(dst, ignore_errors=True)
            ignore = shutil.ignore_patterns('cmake-build-*') if name == 'csrc' else None
            shutil.copytree(os.path.join(current_dir, name), dst, ignore=ignore)

    def generate_default_envs(self):
        code = '# Pre-installed environment variables\n'
        code += 'persistent_envs = dict()\n'
        # noinspection PyShadowingNames
        for name in persistent_env_names:
            code += f"persistent_envs['{name}'] = '{os.environ[name]}'\n" if name in os.environ else ''

        # Create temporary build directory
        build_include_dir = os.path.join(self.build_lib, 'deep_ep')
        os.makedirs(build_include_dir, exist_ok=True)
        with open(os.path.join(self.build_lib, 'deep_ep', 'envs.py'), 'w') as f:
            f.write(code)


if __name__ == '__main__':
    nccl_root_dir = find_pkgs.find_nccl_root()

    cxx_flags = ['-std=c++20', '-O3', '-Wno-deprecated-declarations', '-Wno-unused-variable', '-Wno-sign-compare', '-Wno-reorder', '-Wno-attributes']
    sources = ['csrc/python_api.cpp',
               'csrc/kernels/comm/context.cpp',
               'csrc/kernels/driver/driver.cpp']
    include_dirs = [f'{current_dir}/deep_ep/include',
                    f'{current_dir}/third-party/deep_jit/include',
                    '/usr/local/cuda/include/cccl']
    library_dirs = []
    extra_link_args = []

    # NCCL flags
    include_dirs.extend([f'{nccl_root_dir}/include'])
    library_dirs.extend([f'{nccl_root_dir}/lib'])
    extra_link_args.extend([f'-l:{find_pkgs.get_nccl_lib_name(nccl_root_dir)}', f'-Wl,-rpath,{nccl_root_dir}/lib'])

    # Bits of `topk_idx.dtype`, choices are 32 and 64
    if 'EP_NUM_TOPK_IDX_BITS' in os.environ:
        num_topk_idx_bits = int(os.environ['EP_NUM_TOPK_IDX_BITS'])
        cxx_flags.append(f'-DEP_NUM_TOPK_IDX_BITS={num_topk_idx_bits}')

    # Put them together
    extra_compile_args = {
        'cxx': cxx_flags,
    }

    # Summary
    print('Build summary:')
    print(f' > Sources: {sources}')
    print(f' > Includes: {include_dirs}')
    print(f' > Libraries: {library_dirs}')
    print(f' > Compilation flags: {extra_compile_args}')
    print(f' > Link flags: {extra_link_args}')
    print(f' > NCCL path: {nccl_root_dir}')

    # Print persistent env variables
    persistent_envs = []
    for name in persistent_env_names:
        if name in os.environ:
            persistent_envs.append((name, os.environ[name]))
    if len(persistent_envs) > 0:
        print(f' > Persistent envs:')
        for k, v in persistent_envs:
            print(f'   > {k}: {v}')
    package_version = get_package_version()
    package_summary = get_package_summary()
    print(f' > Version: {package_version}')
    print(f' > Summary: {package_summary}')
    print()

    # noinspection bad-argument-type
    setuptools.setup(
        name='deep_ep',
        version=package_version,
        description=package_summary,
        packages=setuptools.find_packages(include=['deep_ep', 'deep_ep.*']),
        package_data={
            'deep_ep': [
                'include/deep_ep/**/*',
                'include/musa/**/*',
            ]
        },
        ext_modules=[
            setuptools.Extension('deep_ep._C', sources=[])
        ],
        cmdclass={
            'build_ext': CMakeBuild,
            'build_py': CustomBuildPy,
        },
        zip_safe=False,
    )
