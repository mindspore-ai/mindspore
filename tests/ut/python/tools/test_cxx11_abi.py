# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Host ABI checks and optional regression tests for installed Ascend plugins."""
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[4]
pytestmark = pytest.mark.skipif(not sys.platform.startswith('linux') or not shutil.which('g++'),
                                reason='Linux and g++ are required')


@pytest.mark.skipif(not shutil.which('cmake'), reason='cmake is required')
def test_atb_follows_host_abi(tmp_path):
    """Reconfigure in place and reject an ATB library with the right name but the wrong ABI."""
    (tmp_path / 'cann').mkdir()
    root = tmp_path / 'nnal/atb/latest/atb'
    for abi in (0, 1):
        path = root / f'cxx_abi_{abi}'
        (path / 'include/atb').mkdir(parents=True)
        (path / 'lib').mkdir()
        (path / 'include/atb/utils.h').write_text(
            '#include <string>\nnamespace atb::Utils { std::string GetAtbVersion(); }\n')
        src = path / 'test.cc'
        src.write_text('#include "include/atb/utils.h"\nstd::string atb::Utils::GetAtbVersion() { return "ok"; }\n')
        subprocess.run(['g++', '-std=c++17', f'-D_GLIBCXX_USE_CXX11_ABI={abi}', '-shared', '-fPIC',
                        str(src), '-o', str(path / 'lib/libatb.so')], check=True)

    (tmp_path / 'CMakeLists.txt').write_text('''
cmake_minimum_required(VERSION 3.14)
project(check_abi LANGUAGES CXX)
include("${ROOT}/cmake/options.cmake")
include("${ROOT}/cmake/cxx_abi.cmake")
include("${ROOT}/cmake/ascend_variables.cmake")
if(MS_CXX11_ABI AND DEFINED ENV{MS_INTERNAL_KERNEL_HOME})
    message(FATAL_ERROR "ABI 1 picked up legacy internal kernels")
endif()
if(TARGET mindspore::atb)
    get_target_property(lib mindspore::atb IMPORTED_LOCATION)
    message(STATUS "Selected=${lib}")
endif()
''')

    def configure(abi, mode='ON', flags=''):
        return subprocess.run(['cmake', '-S', str(tmp_path), '-B', str(tmp_path / 'build'), f'-DROOT={ROOT}',
                               f'-DENABLE_GLIBCXX={abi}', f'-DMS_ATB={mode}', f'-DCMAKE_CXX_FLAGS={flags}'],
                              env=dict(os.environ, ASCEND_CUSTOM_PATH=str(tmp_path), MS_INTERNAL_KERNEL_HOME='stub'),
                              check=False,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    for abi in (0, 1, 0):
        result = configure(abi)
        assert result.returncode == 0, result.stdout
        assert f'Selected={root}/cxx_abi_{abi}/lib/libatb.so' in result.stdout
    shutil.copyfile(root / 'cxx_abi_0/lib/libatb.so', root / 'cxx_abi_1/lib/libatb.so')
    result = configure(1)
    assert result.returncode and 'ATB required for ABI 1' in result.stdout
    for mode in ('AUTO', 'OFF'):
        result = configure(1, mode)
        assert result.returncode == 0 and 'Selected=' not in result.stdout
    (root / 'cxx_abi_1/lib/libatb.so').unlink()
    result = configure(1)
    assert result.returncode and 'missing ATB' in result.stdout
    for flag in ('-D_GLIBCXX_USE_CXX11_ABI=0', '-U_GLIBCXX_USE_CXX11_ABI'):
        result = configure(1, 'OFF', flag)
        assert result.returncode and 'CMAKE_CXX_FLAGS contains' in result.stdout
    assert configure('invalid', 'OFF').returncode != 0


def _run_ge_test(source, abi, flags=(), args=()):
    """Compile and run a small GE client in a fresh process."""
    cann = Path(os.environ.get('ASCEND_CUSTOM_PATH', '/usr/local/Ascend')) / 'cann'
    if not (cann / 'include/graph/operator.h').exists():
        pytest.skip('CANN development files are required')
    lib = cann / 'lib64'
    libraries = [str(lib / name) for name in ('libgraph.so', 'libgraph_base.so') if (lib / name).exists()]
    env = dict(os.environ, LD_LIBRARY_PATH=str(lib) + ':' + os.environ.get('LD_LIBRARY_PATH', ''))
    binary = source.with_suffix('')
    subprocess.run(['g++', '-std=c++17', f'-D_GLIBCXX_USE_CXX11_ABI={abi}', *flags,
                    '-I', str(ROOT / 'mindspore/ccsrc'), '-I', str(cann / 'include'),
                    '-I', str(cann / 'include/exe_graph'), '-I', str(cann / 'pkg_inc'),
                    str(source), *libraries, '-ldl', '-Wl,-z,now', '-o', str(binary)], check=True, env=env)
    return subprocess.check_output([str(binary), *args], env=env)


def test_ge_string_interfaces(tmp_path):
    """Compare GE tensor bytes with the ABI 0 string API and test attribute/option round trips."""
    source = tmp_path / 'ge.cc'
    source.write_text(r'''
#include <cassert>
#include <iostream>
#include "plugin/ascend/res_manager/op_adapter/ge_string_utils.h"

int main() {
  using namespace mindspore::ge_compat;
  assert(ToString(ge::AscendString()).empty());
  ge::Operator op("test", "Data");
  assert(GetName(op) == "test" && GetOpType(op) == "Data");
  std::vector<std::string> strings{"", "alpha", std::string(4096, 'x')};
  op.SetAttr("names", Attr(strings));
  std::vector<std::string> names;
  assert(GetAttr(op, "names", names) == ge::GRAPH_SUCCESS && names == strings);
  op.SetAttr("label", Attr(strings[2]));
  std::string label;
  assert(GetAttr(op, "label", label) == ge::GRAPH_SUCCESS && label == strings[2]);
  ge::TensorDesc desc(ge::Shape(std::vector<int64_t>{}), ge::FORMAT_ND, ge::DT_STRING);
  ge::Tensor array(desc);
#ifdef REFERENCE
  assert(array.SetData(strings) == ge::GRAPH_SUCCESS);
#else
  assert(array.SetData(Attr(strings)) == ge::GRAPH_SUCCESS);
#endif
  std::cout.write(reinterpret_cast<const char *>(array.GetData()), array.GetSize());
  strings.emplace_back("he\0ll", 5);
  for (const auto &s : strings) {
    auto options = Options({{"key", s}});
    assert(ToString(options.at("key")) == s);
    ge::Tensor tensor(desc);
#ifdef REFERENCE
    auto status = tensor.SetData(s);
#else
    auto status = SetStringData(&tensor, s);
#endif
    std::cout << status << ',' << tensor.GetSize() << ':';
    if (tensor.GetSize()) std::cout.write(reinterpret_cast<const char *>(tensor.GetData()), tensor.GetSize());
  }
}
''')
    expected = _run_ge_test(source, 0, ['-DREFERENCE'])
    assert b'he\0ll' in expected
    for abi in (0, 1):
        assert _run_ge_test(source, abi) == expected


@pytest.mark.skipif(not shutil.which('nm'), reason='nm is required')
def test_aicpu_registration_after_ge(tmp_path):
    """Check GE imports and exercise dynamic shape inference in the installed AICPU registration library."""
    spec = importlib.util.find_spec('mindspore')
    if not spec or not spec.origin:
        pytest.skip('Requires an installed MindSpore wheel')
    plugin = Path(spec.origin).parent / 'lib/plugin/ascend/custom_aicpu_ops/op_proto/libcust_op_proto.so'
    if not plugin.is_file():
        pytest.skip('Requires the MindSpore AICPU registration library')

    # The old ABI omits the std::string return type from the symbols for GetName and GetOpType.
    symbols = subprocess.check_output(['nm', '-DC', '--undefined-only', str(plugin)], text=True)
    legacy = ('std::string', 'std::basic_string<', 'std::__cxx11::', '[abi:cxx11]', '::GetName()', '::GetOpType()')
    assert not [s for s in symbols.splitlines() if ' U ge::Operator::' in s and any(x in s for x in legacy)]

    source = tmp_path / 'aicpu.cc'
    source.write_text(r'''
#include <cassert>
#include <cstdio>
#include <dlfcn.h>
#include <vector>
#include "graph/operator_factory.h"

int main(int, char **argv) {
  if (!dlopen(argv[1], RTLD_NOW | RTLD_LOCAL)) {
    std::fprintf(stderr, "%s\n", dlerror());
    return 1;
  }
  assert(ge::OperatorFactory::IsExistOp("CustArgMax"));
  auto op = ge::OperatorFactory::CreateOperator("argmax", "CustArgMax");
  ge::TensorDesc input(ge::Shape({2, 3}), ge::FORMAT_ND, ge::DT_FLOAT);
  input.SetOriginShape(input.GetShape());
  assert(op.UpdateInputDesc("x", input) == ge::GRAPH_SUCCESS);
  assert(op.InferShapeAndType() == ge::GRAPH_SUCCESS);
  std::vector<ge::AscendString> names;
  assert(op.GetAttr("_op_infer_depends", names) == ge::GRAPH_SUCCESS);
  assert(names.size() == 1 && names.front() == ge::AscendString("dimension"));
  assert(op.GetOutputDescByName("y").GetShape().GetDims() == std::vector<int64_t>{-1});
}
''')
    _run_ge_test(source, 1, args=[str(plugin)])


def test_custom_op_paths_after_ge(tmp_path):
    """Load GE first, then resolve a custom API in path order without requiring an NPU."""
    graph = Path(os.environ.get('ASCEND_CUSTOM_PATH', '/usr/local/Ascend')) / 'cann/lib64/libgraph_base.so'
    spec = importlib.util.find_spec('mindspore')
    if not graph.is_file() or not spec or not spec.origin:
        pytest.skip('Requires CANN and an installed MindSpore wheel')
    plugin = next((Path(spec.origin).parent / 'lib/plugin').glob('libmindspore_ascend.so*'), None)
    if plugin is None:
        pytest.skip('Requires the MindSpore Ascend plugin')

    def build_library(path, code):
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['g++', '-std=c++17', '-shared', '-fPIC', '-x', 'c++', '-', '-o', str(path)],
                       input=code, text=True, check=True)

    first, second = tmp_path / 'z vendor', tmp_path / 'a vendor'
    for value, vendor in enumerate((first, second), 1):
        build_library(vendor / 'op_api/lib/libcust_opapi.so', f'extern "C" int msPathProbe() {{ return {value}; }}')
    probe = tmp_path / 'probe.so'
    build_library(probe, '''
namespace mindspore::device::ascend { void *GetOpApiFunc(const char *); }
extern "C" int lookup() {
  auto func = mindspore::device::ascend::GetOpApiFunc("msPathProbe");
  return func ? reinterpret_cast<int (*)()>(func)() : -1;
}
''')
    # The loader caches handles and symbols. Each order needs a fresh process.
    program = '''
import ctypes, sys
ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL)
ctypes.CDLL(sys.argv[2], mode=ctypes.RTLD_GLOBAL)
assert ctypes.CDLL(sys.argv[3]).lookup() == int(sys.argv[4])
'''
    for paths, expected in ((f':{first}::{second}:', '1'), (f'{second}:{first}', '2')):
        subprocess.run([sys.executable, '-c', program, str(graph), str(plugin), str(probe), expected],
                       env=dict(os.environ, ASCEND_CUSTOM_OPP_PATH=paths), check=True, timeout=60)
