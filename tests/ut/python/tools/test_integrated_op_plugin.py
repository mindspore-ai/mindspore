"""Tests for built-in plugin discovery and wheel staging without importing MindSpore."""
import hashlib
import importlib.util
import json
import platform
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[4]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Function:
    restype = None

    def __call__(self):
        return 3


def make_loader(tmp_path):
    path = tmp_path / 'mindspore' / '_op_plugin.py'
    path.parent.mkdir()
    path.write_bytes((ROOT / 'mindspore/python/mindspore/_op_plugin.py').read_bytes())
    return load_module('op_plugin_loader_test', path), path.parent


def test_bundled_plugin_loads_before_setting_path(tmp_path, monkeypatch):
    """
    Feature: Built-in CPU operator plugin loading.
    Description: Initialize a bundled plugin twice without an explicit plugin path.
    Expectation: The library loads once and its path is exported after successful initialization.
    """
    loader, package = make_loader(tmp_path)
    bundle = package / '_bundled' / 'ms_op_plugin'
    bundle.mkdir(parents=True)
    library = bundle / 'libms_op_plugin.so'
    library.touch()
    (bundle / 'component.json').write_text(json.dumps({'libraries': {}}))
    monkeypatch.delenv('MS_OP_PLUGIN_PATH', raising=False)
    handle = mock.Mock(GetRegisteredOpCount=Function(), GetAllRegisteredOps=Function())
    with mock.patch.object(loader, '_check_installed_torch'), \
            mock.patch.object(loader.ctypes, 'CDLL', return_value=handle) as load:
        assert loader.initialize()
        assert loader.is_enabled()
        assert loader.initialize()
    load.assert_called_once_with(str(library), mode=loader.ctypes.RTLD_LOCAL)
    assert loader.os.environ['MS_OP_PLUGIN_PATH'] == str(library)


def test_explicit_plugin_path_takes_precedence_and_fails_clearly(tmp_path, monkeypatch):
    """
    Feature: Explicit CPU operator plugin selection.
    Description: Configure a missing explicit plugin path while a bundled plugin directory exists.
    Expectation: Initialization raises a clear error for the explicit path instead of using the bundle.
    """
    loader, package = make_loader(tmp_path)
    (package / '_bundled' / 'ms_op_plugin').mkdir(parents=True)
    monkeypatch.setenv('MS_OP_PLUGIN_PATH', str(tmp_path / 'missing.so'))
    with pytest.raises(RuntimeError, match='does not exist'):
        loader.initialize()


def test_runtime_closure_includes_indirect_torch_dependencies(tmp_path, monkeypatch):
    """
    Feature: Torch CPU runtime dependency collection.
    Description: Collect libraries whose ELF dependencies include an indirect Torch runtime library.
    Expectation: The dependency closure includes all Torch runtime libraries and excludes system libraries.
    """
    builder = load_module('op_plugin_builder_test', ROOT / 'op_plugin/setup.py')
    torch_root = tmp_path / 'torch'
    runtime = torch_root / 'lib'
    runtime.mkdir(parents=True)
    for name in ('libtorch_cpu.so', 'libc10.so', 'libhelper.so'):
        (runtime / name).write_bytes(name.encode())
    dependencies = {'libtorch_cpu.so': ['libc10.so', 'libhelper.so', 'libc.so.6'],
                    'libc10.so': [], 'libhelper.so': []}
    def fake_readelf(command, text):
        assert command[:2] == ['readelf', '-d'] and text
        return ''.join(f' (NEEDED) Shared library: [{name}]\n' for name in dependencies[Path(command[2]).name])
    monkeypatch.setattr(builder.subprocess, 'check_output', fake_readelf)
    assert builder.installed_runtime_files(runtime) == ['libc10.so', 'libhelper.so', 'libtorch_cpu.so']


def test_staged_plugin_checks_torch_requirement_and_hashes(tmp_path):
    """
    Feature: CPU operator plugin staging validation.
    Description: Stage a valid plugin, then change the Torch requirement and a runtime library's contents.
    Expectation: Valid staging succeeds; mismatched Torch versions and library hashes raise errors.
    """
    merger = load_module('plugin_merger_test', ROOT / 'scripts/packaging/merge_whl.py')
    from email.message import Message
    metadata = Message()
    metadata['Requires-Dist'] = 'torch==2.13.0.*'
    provider = {'metadata': metadata}
    source = tmp_path / 'source'
    source.mkdir()
    libraries = {}
    for name in ('libc10.so', 'libtorch_cpu.so'):
        payload = name.encode()
        (source / name).write_bytes(payload)
        libraries[name] = hashlib.sha256(payload).hexdigest()
    (source / 'libms_op_plugin.so').touch()
    (source / 'LICENSE').touch()
    (source / 'torch_licenses').mkdir()
    (source / 'torch_licenses/LICENSE').touch()
    (source / 'component.json').write_text(json.dumps({'torch_version': '2.13.0+cpu',
                                                        'architecture': platform.machine(), 'libraries': libraries}))
    from packaging.tags import Tag
    base = {'path': tmp_path / 'wheel', 'tags': {Tag('cp312', 'cp312', 'linux_' + platform.machine())}}
    merger.prepare_op_plugin(base, provider, source)
    assert (base['path'] / merger.OP_PLUGIN_BUNDLE / 'libtorch_cpu.so').is_file()
    metadata.replace_header('Requires-Dist', 'torch==2.12.0.*')
    with pytest.raises(ValueError, match='do not match'):
        merger.prepare_op_plugin(base, provider, source)
    metadata.replace_header('Requires-Dist', 'torch==2.13.0.*')
    (source / 'libc10.so').write_bytes(b'changed')
    with pytest.raises(ValueError, match='Invalid staged'):
        merger.prepare_op_plugin(base, provider, source)


def test_plugin_interface_across_libstdcxx_string_abis(tmp_path):
    """
    Feature: CPU operator plugin interface compatibility across libstdc++ string ABIs.
    Description: Build a host and plugin with different string ABIs and exchange input and output metadata.
    Expectation: Strings, output shapes and layouts cross the interface correctly with valid ownership.
    """
    import shutil
    import subprocess
    compiler = shutil.which('g++')
    if compiler is None:
        pytest.skip('g++ is unavailable')
    header_root = ROOT / 'mindspore/ops'
    include = '#include "kernel/cpu/op_plugin/custom_kernel_input_info.h"\n'
    common = 'using namespace mindspore::kernel::op_plugin;\n'
    plugin = tmp_path / 'plugin.cc'
    plugin.write_text(include + common + r'''
extern "C" int run_plugin(void *ptr) {
  auto *info = static_cast<KernelInputInfo *>(ptr);
  size_t size = 0;
  const char *data = info->GetStrInputData(0, &size);
  if (std::string(data, size) != std::string("a\0b", 3)) return 1;
  auto output = std::make_unique<OpPluginOutputShapeInfo>();
  output->output_shapes = {{2, 3}};
  output->shape_calculated = {true};
  output->output_layouts = {{{3, 1}, 2, 0}};
  info->SetOutputShapeInfo(std::move(output));
  return 0;
}
''')
    host = tmp_path / 'host.cc'
    host.write_text(include + '#include <dlfcn.h>\n' + common + r'''
class Input : public KernelInputInfo {
 public:
  bool IsScalarInput(size_t) override { return true; }
  size_t GetInputSize() override { return 1; }
  bool GetBoolInput(size_t) override { return false; }
  int64_t GetIntInput(size_t) override { return 0; }
  double GetFloatInput(size_t) override { return 0; }
  std::string GetStrInput(size_t) override { return std::string("a\0b", 3); }
  std::vector<int64_t> GetIntVecInput(size_t) override { return {}; }
  std::vector<double> GetFloatVecInput(size_t) override { return {}; }
  std::vector<std::vector<int64_t>> GetInt2DVecInput(size_t) override { return {}; }
  std::vector<std::vector<double>> GetFloat2DVecInput(size_t) override { return {}; }
  int GetInputTypeId(size_t) override { return 0; }
  std::optional<OpPluginTensorStorageInfo> GetInputTensorLayout(size_t) override { return {}; }
  OpPluginOutputShapeInfo *GetOutputShapeInfo() override { return output.get(); }
  void SetOutputShapeInfo(std::unique_ptr<OpPluginOutputShapeInfo> value) override { output = std::move(value); }
  const char *GetStrInputData(size_t idx, size_t *length) override {
    input = GetStrInput(idx); *length = input.size(); return input.data();
  }
  void *GetGeneratorInput(size_t) override { return nullptr; }
  std::string input;
  std::unique_ptr<OpPluginOutputShapeInfo> output;
};
int main(int argc, char **argv) {
  void *library = dlopen(argv[1], RTLD_NOW);
  if (!library) return 2;
  auto run = reinterpret_cast<int (*)(void *)>(dlsym(library, "run_plugin"));
  if (!run) return 3;
  Input input;
  if (run(&input) || !input.output || input.output->output_shapes[0][1] != 3 ||
      !input.output->shape_calculated[0] || input.output->output_layouts[0].storage_offset != 2) return 4;
  return 0;
}
''')
    for abi in (0, 1):
        flags = [compiler, '-std=c++17', f'-D_GLIBCXX_USE_CXX11_ABI={abi}', '-I', str(header_root)]
        subprocess.run(flags + ['-fPIC', '-shared', str(plugin), '-o', str(tmp_path / f'plugin{abi}.so')], check=True)
        subprocess.run(flags + [str(host), '-ldl', '-o', str(tmp_path / f'host{abi}')], check=True)
    for host_abi in (0, 1):
        for plugin_abi in (0, 1):
            subprocess.run([str(tmp_path / f'host{host_abi}'), str(tmp_path / f'plugin{plugin_abi}.so')], check=True)


def test_rejects_already_loaded_incompatible_torch_library(tmp_path):
    """
    Feature: CPU operator plugin runtime conflict detection.
    Description: Load an incompatible libc10.so before initializing a bundled plugin in a child process.
    Expectation: Initialization raises an incompatible Torch library error before loading the plugin.
    """
    import shutil
    import subprocess
    import sys
    compiler = shutil.which('cc')
    if not sys.platform.startswith('linux') or compiler is None:
        pytest.skip('Linux and a C compiler are required')
    loader, package = make_loader(tmp_path)
    del loader
    bundle = package / '_bundled' / 'ms_op_plugin'
    bundle.mkdir(parents=True)
    (bundle / 'libms_op_plugin.so').touch()
    (bundle / 'component.json').write_text(json.dumps({'libraries': {'libc10.so': '0' * 64}}))
    source = tmp_path / 'fake.c'
    source.write_text('int conflict_example(void) { return 0; }\n')
    library = tmp_path / 'libc10.so'
    subprocess.run([compiler, '-shared', '-fPIC', str(source), '-o', str(library)], check=True)
    program = '''
import ctypes, importlib.util, os, sys
ctypes.CDLL(sys.argv[1])
spec = importlib.util.spec_from_file_location('loader', sys.argv[2])
loader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loader)
os.environ.pop('MS_OP_PLUGIN_PATH', None)
try:
    loader.initialize()
except RuntimeError as error:
    assert 'Incompatible Torch library already loaded' in str(error), str(error)
else:
    raise AssertionError('Expected an incompatible native runtime to be rejected')
'''
    subprocess.run([sys.executable, '-c', program, str(library), str(package / '_op_plugin.py')], check=True)


def test_installed_torch_must_match_bundled_build(tmp_path, monkeypatch):
    """
    Feature: Installed Torch compatibility with the bundled CPU plugin.
    Description: Check mismatched Torch versions, matching libraries and a modified runtime library.
    Expectation: Matching Torch builds pass; version and library hash mismatches raise errors.
    """
    loader, package = make_loader(tmp_path)
    monkeypatch.delenv('MS_OP_PLUGIN_PATH', raising=False)
    bundle = package / '_bundled' / 'ms_op_plugin'
    bundle.mkdir(parents=True)
    (bundle / 'libms_op_plugin.so').touch()
    manifest = {'torch_version': '2.13.0+cpu', 'libraries': {}}
    distribution = mock.Mock(version='2.12.0')
    distribution.locate_file.side_effect = lambda name: tmp_path / name
    (tmp_path / 'torch/lib').mkdir(parents=True)
    for name in ('libtorch_cpu.so', 'libc10.so'):
        (tmp_path / 'torch/lib' / name).write_bytes(name.encode())
        manifest['libraries'][name] = hashlib.sha256(name.encode()).hexdigest()
    (bundle / 'component.json').write_text(json.dumps(manifest))
    handle = mock.Mock(GetRegisteredOpCount=Function(), GetAllRegisteredOps=Function())
    with mock.patch.object(loader.importlib.metadata, 'distribution', return_value=distribution), \
            mock.patch.object(loader, '_check_loaded_torch'), \
            mock.patch.object(loader.ctypes, 'CDLL', return_value=handle) as load:
        with pytest.raises(RuntimeError, match='conflicts with the bundled'):
            loader.initialize()
        distribution.version = manifest['torch_version']
        library = tmp_path / 'torch/lib/libc10.so'
        library.write_bytes(b'different')
        with pytest.raises(RuntimeError, match='does not match'):
            loader.initialize()
        load.assert_not_called()
        library.write_bytes(b'libc10.so')
        assert loader.initialize()


def test_component_staging_reuses_upstream_runtime_collector(tmp_path, monkeypatch):
    """
    Feature: CPU operator plugin component staging.
    Description: Stage a component using the standalone runtime collector, then change the installed Torch version.
    Expectation: Runtime hashes, ABI metadata and licenses are staged; a changed Torch build is rejected.
    """
    from types import SimpleNamespace
    setup = load_module('op_plugin_setup_stage_test', ROOT / 'op_plugin/setup.py')
    root = tmp_path / 'torch'
    runtime = root / 'lib'
    runtime.mkdir(parents=True)
    for name in ('libc10.so', 'libtorch_cpu.so', 'libhelper.so'):
        (runtime / name).write_bytes(name.encode())
    build = tmp_path / 'native'
    build.mkdir()
    (build / 'libms_op_plugin.so').write_bytes(b'plugin')
    (build / 'CMakeCache.txt').write_text(
        f'OP_PLUGIN_TORCH_ROOT:PATH={root}\nOP_PLUGIN_TORCH_VERSION:STRING=2.13.0\n'
        'OP_PLUGIN_CXX11_ABI:STRING=1\n')
    license_file = tmp_path / 'TORCH_LICENSE'
    license_file.write_text('torch license')
    distribution = mock.Mock(version='2.13.0+cpu',
                             files=['torch-2.13.0.dist-info/licenses/LICENSE'])
    distribution.locate_file.return_value = license_file
    monkeypatch.setattr(setup.importlib.metadata, 'distribution', lambda name: distribution)
    collector = mock.Mock(return_value=['libc10.so', 'libhelper.so', 'libtorch_cpu.so'])
    monkeypatch.setattr(setup, 'installed_runtime_files', collector)
    monkeypatch.setattr(setup.subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(stdout=''))
    output = tmp_path / 'component'
    setup.stage_component(build, output)
    collector.assert_called_once_with(runtime)
    manifest = json.loads((output / 'component.json').read_text())
    assert manifest['torch_version'] == '2.13.0+cpu' and manifest['cxx11_abi'] == 1
    assert manifest['libraries']['libhelper.so'] == hashlib.sha256(b'libhelper.so').hexdigest()
    assert (output / 'torch_licenses/LICENSE').read_text() == 'torch license'
    distribution.version = '2.12.0+cpu'
    with pytest.raises(RuntimeError, match='Torch changed'):
        setup.stage_component(build, tmp_path / 'mismatch')


def test_component_torch_selection_rejects_missing_or_accelerator_torch(tmp_path, monkeypatch):
    """
    Feature: CPU Torch selection for the built-in operator plugin.
    Description: Probe missing, accelerator and CPU Torch builds while requiring a CPU component.
    Expectation: Missing or accelerator builds fail; a CPU build emits its path, version and ABI arguments.
    """
    target = load_module('op_plugin_target_test', ROOT / 'op_plugin/tools/build_torch_variant.py')
    output = tmp_path / 'torch-build-args.txt'
    monkeypatch.setattr(target.sys, 'argv', ['build_torch_variant.py', '--output', str(output), '--require-cpu'])
    for info in (None, {'build_type': 'accelerator'}):
        monkeypatch.setattr(target, 'probe_torch', mock.Mock(return_value=info))
        with pytest.raises(RuntimeError, match='requires an installed CPU Torch'):
            target.main()
        assert not output.exists()
    monkeypatch.setattr(target, 'probe_torch', lambda: {
        'build_type': 'cpu', 'root': '/torch root', 'version': '2.13.0', 'cxx11_abi': 1})
    target.main()
    assert output.read_text().splitlines() == ['-DOP_PLUGIN_TORCH_ROOT=/torch root',
                                                '-DOP_PLUGIN_TORCH_VERSION=2.13.0',
                                                '-DOP_PLUGIN_CXX11_ABI=1']
