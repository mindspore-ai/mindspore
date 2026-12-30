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
"""Regression checks for installed MSAdapter data and linalg exports."""
import os
import subprocess
import sys

from tests.mark_utils import arg_mark


_PREFIX = """
import importlib
import mindspore as ms
from mindspore import msadapter as msa
import torch
"""


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_warning_once_contract(tmp_path):
    """
    Feature: Distributed logging helper.
    Description: Repeat warnings with distinct loggers, arguments and stack levels.
    Expectation: Identical calls emit once and all arguments reach the logger unchanged.
    """
    _run_python(tmp_path, """
from unittest.mock import Mock, call
from msadapter._logging import warning_once
assert importlib.import_module('torch._logging').warning_once is warning_once
logger = Mock()
other = Mock()
for _ in range(2):
    warning_once(logger, 'value %s', 3, stacklevel=2)
warning_once(logger, 'value %s', 4, stacklevel=2)
warning_once(logger, 'value %s', 3, stacklevel=3)
warning_once(other, 'value %s', 3, stacklevel=2)
assert logger.warning.call_args_list == [
    call('value %s', 3, stacklevel=2), call('value %s', 4, stacklevel=2),
    call('value %s', 3, stacklevel=3)]
other.warning.assert_called_once_with('value %s', 3, stacklevel=2)
""")


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_stream_context_contract(tmp_path):
    """
    Feature: StreamContext compatibility entry.
    Description: Use None and nested mock streams, including an exceptional exit.
    Expectation: Exports agree, None avoids device access, and the prior stream is restored.
    """
    _run_python(tmp_path, """
from unittest.mock import patch
import pytest
cuda = importlib.import_module('msadapter.cuda')
native = importlib.import_module('mindspore.runtime.stream')
assert torch.cuda.StreamContext is cuda.StreamContext
assert cuda.stream is native.StreamCtx
with patch.object(native, 'current_stream', side_effect=AssertionError('device query')), \
     patch.object(native, '_is_supported', side_effect=AssertionError('device query')), \
     patch.object(native.StreamCtx, '__init__', side_effect=AssertionError('native init')), \
     patch.object(native.StreamCtx, '__enter__', side_effect=AssertionError('native enter')), \
     patch.object(native.StreamCtx, '__exit__', side_effect=AssertionError('native exit')):
    with cuda.StreamContext(stream=None) as entered:
        assert entered is None
    with pytest.raises(RuntimeError, match='^sentinel$'):
        with cuda.StreamContext(None):
            raise RuntimeError('sentinel')

class FakeStream:
    pass

original, first, second = FakeStream(), FakeStream(), FakeStream()
state = [original]
def select(value):
    state[0] = value
with patch.object(native, 'Stream', FakeStream), \
     patch.object(native, '_is_supported', return_value=True), \
     patch.object(native, 'current_stream', side_effect=lambda: state[0]), \
     patch.object(native, 'set_cur_stream', side_effect=select):
    with cuda.StreamContext(stream=first):
        assert state[0] is first
        with pytest.raises(RuntimeError, match='^sentinel$'):
            with cuda.StreamContext(second):
                assert state[0] is second
                raise RuntimeError('sentinel')
        assert state[0] is first
    assert state[0] is original
    with pytest.raises(TypeError, match="argument 'ctx_stream' should be Stream"):
        cuda.StreamContext(object())
""")


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard")
def test_stream_context_ascend(tmp_path):
    """
    Feature: Native stream context on Ascend.
    Description: Record a top-level event on a nested stream and wait after an exceptional exit.
    Expectation: Every exit restores the previous stream without suppressing exceptions.
    """
    _run_python(tmp_path, """
import os
import pytest
ms.set_device('Ascend', int(os.environ.get('DEVICE_ID', '0')))
cuda = importlib.import_module('msadapter.cuda')
original = ms.runtime.current_stream()
first, second = ms.runtime.Stream(), ms.runtime.Stream()
with cuda.StreamContext(stream=first):
    assert ms.runtime.current_stream() == first
    with cuda.StreamContext(None):
        assert ms.runtime.current_stream() == first
    with pytest.raises(RuntimeError, match='^sentinel$'):
        with cuda.StreamContext(second):
            assert ms.runtime.current_stream() == second
            event = torch.Event()
            event.record()
            raise RuntimeError('sentinel')
    assert ms.runtime.current_stream() == first
    first.wait_event(event)
assert ms.runtime.current_stream() == original
""")


def _run_python(tmp_path, code):
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", _PREFIX + code], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=180, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_mps_capability_exports(tmp_path):
    """
    Feature: MPS backend capability queries.
    Description: Query both MPS capabilities independently through each frontend namespace.
    Expectation: Both return False, share canonical functions and preserve the CUDA export.
    """
    _run_python(tmp_path, """
# Check attribute exports before explicitly importing any MPS submodule.
for frontend in (msa, importlib.import_module("msadapter"), torch):
    assert hasattr(frontend.backends, "mps")
    assert frontend.backends.mps.is_built() is False
    assert frontend.backends.mps.is_available() is False

canonical = msa.backends.mps
cuda = msa.backends.cuda
for namespace in ("mindspore.msadapter", "msadapter", "torch"):
    backends = importlib.import_module(namespace + ".backends")
    mps = importlib.import_module(namespace + ".backends.mps")
    assert backends.mps.is_built is canonical.is_built
    assert backends.mps.is_available is canonical.is_available
    assert mps.is_built is canonical.is_built
    assert mps.is_available is canonical.is_available
    assert backends.cuda.matmul is cuda.matmul
""")


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_datapipe_public_exports(tmp_path):
    """
    Feature: Public DataPipe exports.
    Description: Import existing DataPipe classes through each frontend namespace.
    Expectation: Exports preserve class identity, star imports, and iteration.
    """
    _run_python(tmp_path, """
implementation = importlib.import_module("msadapter.utils.data.datapipes.datapipe")
for namespace in ("mindspore.msadapter", "msadapter", "torch"):
    data = importlib.import_module(namespace + ".utils.data")
    assert data.IterDataPipe is implementation.IterDataPipe
    assert data.MapDataPipe is implementation.MapDataPipe
    assert "IterDataPipe" in data.__all__ and "MapDataPipe" in data.__all__
    exports = {}
    exec("from " + namespace + ".utils.data import *", exports)
    assert exports["IterDataPipe"] is implementation.IterDataPipe
    assert exports["MapDataPipe"] is implementation.MapDataPipe

class Rows(data.IterDataPipe):
    def __iter__(self):
        yield from [2, 3, 5]

class IndexedRows(data.MapDataPipe):
    def __len__(self):
        return 3
    def __getitem__(self, index):
        return [2, 3, 5][index]

assert list(Rows()) == [2, 3, 5]
assert list(IndexedRows()) == [2, 3, 5]
assert list(data.DataLoader(Rows(), batch_size=None, num_workers=0)) == [2, 3, 5]
assert list(data.DataLoader(IndexedRows(), batch_size=None, num_workers=0)) == [2, 3, 5]
""")


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_linalg_public_exports(tmp_path):
    """
    Feature: Initialized linalg package.
    Description: Access linalg functions through each frontend namespace.
    Expectation: All public aliases share the exported linalg functions.
    """
    _run_python(tmp_path, """
canonical = importlib.import_module("msadapter.linalg")
assert callable(canonical.norm) and callable(canonical.vector_norm)
for namespace in ("mindspore.msadapter", "torch"):
    linalg = importlib.import_module(namespace + ".linalg")
    assert linalg.norm is canonical.norm
    assert linalg.vector_norm is canonical.vector_norm
for namespace in ("mindspore.msadapter", "msadapter", "torch"):
    exports = {}
    exec("from " + namespace + ".linalg import *", exports)
    assert exports["norm"] is canonical.norm
    assert exports["vector_norm"] is canonical.vector_norm

""")


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard")
def test_linalg_values_and_gradients(tmp_path):
    """
    Feature: Exported linalg functions on Ascend.
    Description: Exercise norm, vector_norm, dtype, dimensions, out, and backward.
    Expectation: Values and gradients agree with independent NumPy expectations.
    """
    _run_python(tmp_path, """
import os
import numpy as np
ms.set_device("Ascend", int(os.environ.get("DEVICE_ID", "0")))
ms.set_context(mode=ms.PYNATIVE_MODE)
values = np.array([[3., 4.], [5., 12.]], dtype=np.float32)
x = torch.tensor(values, dtype=torch.float32, requires_grad=True)
y = torch.linalg.vector_norm(x, dim=1, keepdim=True)
np.testing.assert_allclose(y.numpy(), [[5.], [13.]], rtol=1e-6, atol=1e-6)
y.sum().backward()
np.testing.assert_allclose(x.grad.numpy(), values / np.array([[5.], [13.]]), rtol=1e-6, atol=1e-6)
plain = torch.tensor(values, dtype=torch.float32)
for dim, keepdim in [(None, False), (0, False), ((0, 1), True)]:
    result = torch.linalg.vector_norm(plain, dim=dim, keepdim=keepdim)
    expected = np.sqrt(np.sum(values ** 2, axis=dim, keepdims=keepdim))
    np.testing.assert_allclose(result.numpy(), expected, rtol=1e-6, atol=1e-6)
result = torch.linalg.vector_norm(plain, ord=1, dim=1)
np.testing.assert_allclose(result.numpy(), [7., 17.], rtol=1e-6, atol=1e-6)
result = torch.linalg.vector_norm(plain.to(torch.float16), dim=1, dtype=torch.float32)
assert result.dtype == torch.float32
np.testing.assert_allclose(result.numpy(), [5., 13.], rtol=1e-6, atol=1e-6)
np.testing.assert_allclose(torch.linalg.norm(plain, dim=1).numpy(), [5., 13.], rtol=1e-6, atol=1e-6)
# Top-level norm keeps its public p keyword without requiring an internal alias.
np.testing.assert_allclose(torch.norm(plain, p=1, dim=1).numpy(), [7., 17.], rtol=1e-6, atol=1e-6)
out = torch.empty(2, dtype=torch.float32)
for function in (torch.linalg.vector_norm, torch.linalg.norm):
    assert function(plain, dim=1, out=out) is out
    np.testing.assert_allclose(out.numpy(), [5., 13.], rtol=1e-6, atol=1e-6)
""")


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_datapipe_unsupported_sharding(tmp_path):
    """
    Feature: Explicit DataPipe loading limits.
    Description: Request worker or rank sharding before starting any workers.
    Expectation: DataPipes fail clearly; ordinary Dataset construction is unchanged.
    """
    _run_python(tmp_path, """
from unittest.mock import patch
import pytest
from torch.utils.data import DataLoader, IterDataPipe, MapDataPipe
from msadapter.utils.data import dataloader

class Rows(IterDataPipe):
    def __iter__(self):
        yield from [2, 3, 5]

class IndexedRows(MapDataPipe):
    def __len__(self):
        return 3
    def __getitem__(self, index):
        return [2, 3, 5][index]

for dataset in (Rows(), IndexedRows()):
    with pytest.raises(NotImplementedError, match="num_workers=0"):
        DataLoader(dataset, num_workers=2)
    loader = DataLoader(dataset, batch_size=None, num_workers=0)
    with patch.object(dataloader, "_get_distributed_settings", return_value=(2, 0)):
        with pytest.raises(NotImplementedError, match="world_size=1"):
            iter(loader)
assert DataLoader([2, 3, 5], num_workers=2).num_workers == 2
""")


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard")
def test_linalg_fallback_contract(tmp_path):
    """
    Feature: Linalg fallback semantics.
    Description: Disable PyBoost and exercise defaults, matrix orders, and gradients.
    Expectation: No mint entry is used and public linalg semantics remain correct.
    """
    _run_python(tmp_path, """
import os
from unittest.mock import patch
import numpy as np
from msadapter import configs
ms.set_device("Ascend", int(os.environ.get("DEVICE_ID", "0")))
ms.set_context(mode=ms.PYNATIVE_MODE)
values = np.array([[3., 4.], [5., 12.]], dtype=np.float32)
original_mode = configs.USE_PYBOOST
def check_infinity_norm():
    values_3d = np.arange(1, 25, dtype=np.float32).reshape(2, 3, 4)
    tensor = torch.tensor(values_3d)
    for order, reduction in ((float('inf'), np.max), (float('-inf'), np.min)):
        for dims in ((0, 2), (2, 0), (-3, -1), (1,), (0, 1, 2)):
            for keepdim in (False, True):
                expected_value = reduction(np.abs(values_3d), axis=dims, keepdims=keepdim)
                actual = torch.linalg.vector_norm(tensor, ord=order, dim=dims, keepdim=keepdim)
                assert tuple(actual.shape) == expected_value.shape
                np.testing.assert_allclose(actual.numpy(), expected_value)
try:
    configs.set_pyboost(False)
    with patch.object(ms.mint.linalg, "norm", side_effect=AssertionError("mint norm selected")), \
         patch.object(ms.mint.linalg, "vector_norm", side_effect=AssertionError("mint vector_norm selected")):
        check_infinity_norm()
        x = torch.tensor(values, device="npu", dtype=torch.float32, requires_grad=True)
        y = torch.linalg.norm(x)
        expected = np.sqrt(np.sum(values ** 2))
        np.testing.assert_allclose(y.numpy(), expected, rtol=1e-6)
        y.backward()
        np.testing.assert_allclose(x.grad.numpy(), values / expected, rtol=1e-6)
        plain = torch.tensor(values, dtype=torch.float32)
        for dim in (None, 1, (0, 1)):
            np.testing.assert_allclose(torch.linalg.norm(plain, dim=dim).numpy(),
                                       np.linalg.norm(values, axis=dim), rtol=1e-6)
        # A matrix 1-norm differs from a flattened vector 1-norm.
        np.testing.assert_allclose(torch.linalg.norm(plain, ord=1, dim=(0, 1)).numpy(), 16., rtol=1e-6)
        np.testing.assert_allclose(torch.linalg.vector_norm(plain, ord=1, dim=(0, 1)).numpy(), 24., rtol=1e-6)
        v = torch.tensor(values, device="npu", dtype=torch.float32, requires_grad=True)
        result = torch.linalg.vector_norm(v, dim=1, keepdim=True)
        result.sum().backward()
        np.testing.assert_allclose(result.numpy(), [[5.], [13.]], rtol=1e-6)
        np.testing.assert_allclose(v.grad.numpy(), values / [[5.], [13.]], rtol=1e-6)
        for function in (torch.linalg.norm, torch.linalg.vector_norm):
            out = torch.empty(2, dtype=torch.float32, device=plain.device)
            assert function(plain, dim=1, out=out) is out
            np.testing.assert_allclose(out.numpy(), [5., 13.], rtol=1e-6)
        converted = torch.linalg.vector_norm(plain.to(torch.float16), dim=1, dtype=torch.float32)
        assert converted.dtype == torch.float32
        np.testing.assert_allclose(converted.numpy(), [5., 13.], rtol=1e-6)
    configs.set_pyboost(True)
    with patch.object(ms.mint, "linalg", None):
        check_infinity_norm()
        np.testing.assert_allclose(torch.linalg.norm(plain).numpy(), expected, rtol=1e-6)
        np.testing.assert_allclose(torch.linalg.vector_norm(plain, dim=1).numpy(), [5., 13.], rtol=1e-6)
finally:
    configs.set_pyboost(original_mode)
""")


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_dataloader_iterator_lifecycle(tmp_path):
    """
    Feature: DataLoader iteration after code-quality cleanup.
    Description: Exercise repeated epochs, lengths, reset, and pickling rejection.
    Expectation: Ordinary and DataPipe inputs retain their single-process behavior.
    """
    _run_python(tmp_path, """
import pickle
from unittest.mock import patch
import pytest
from torch.utils.data import DataLoader, IterDataPipe
from msadapter.utils.data import dataloader

class Rows(IterDataPipe):
    def __iter__(self):
        yield from [2, 3, 5]
    def __len__(self):
        return 3

for dataset in ([2, 3, 5], Rows()):
    loader = DataLoader(dataset, batch_size=None, num_workers=0)
    assert len(loader) == 3
    assert list(loader) == [2, 3, 5]
    assert list(loader) == [2, 3, 5]
    iterator = iter(loader)
    assert next(iterator) == 2
    with pytest.raises(NotImplementedError, match="cannot be pickled"):
        pickle.dumps(iterator)
    iterator._reset(loader)
    assert iterator._num_yielded == 0
    if isinstance(dataset, list):
        assert list(iterator) == [2, 3, 5]
assert len(DataLoader(Rows(), batch_size=2)) == 2
assert len(DataLoader(Rows(), batch_size=2, drop_last=True)) == 1
with patch.object(dataloader.os, "sched_getaffinity", side_effect=OSError("unavailable")), \
     patch.object(dataloader.os, "cpu_count", return_value=1):
    with pytest.warns(UserWarning, match="2 worker processes"):
        DataLoader([2, 3, 5], num_workers=2)
""")


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_dataloader_persistent_workers(tmp_path):
    """
    Feature: Ordinary Dataset multiprocessing.
    Description: Read two epochs using two persistent workers in a subprocess.
    Expectation: Both epochs return every sample in order and workers exit cleanly.
    """
    _run_python(tmp_path, """
from torch.utils.data import DataLoader

loader = DataLoader(list(range(8)), batch_size=None, num_workers=2,
                    persistent_workers=True, timeout=30)
iterator = iter(loader)
try:
    assert list(iterator) == list(range(8))
    assert list(loader) == list(range(8))
finally:
    iterator._shutdown_workers()
assert all(not worker.is_alive() for worker in iterator._workers)
""")


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_dataloader_worker_error_handling(tmp_path):
    """
    Feature: DataLoader worker error handling.
    Description: Simulate queue errors, descriptor exhaustion, and worker timeouts.
    Expectation: Temporary files are closed and existing errors remain actionable.
    """
    _run_python(tmp_path, """
import errno
import queue
from types import SimpleNamespace
from unittest.mock import Mock, patch
import pytest
from msadapter.utils.data import dataloader

iterator_type = dataloader._MultiProcessingDataLoaderIter
state = SimpleNamespace(_data_queue=Mock(), _workers=[], _workers_status=[])
state._data_queue.get.side_effect = queue.Empty
assert iterator_type._try_get_data(state) == (False, None)
state._data_queue.get.side_effect = ValueError("queue failure")
files = []
real_temporary_file = dataloader.tempfile.NamedTemporaryFile
def open_temporary_file():
    assert all(not item.closed for item in files)
    item = real_temporary_file()
    files.append(item)
    return item
with patch.object(dataloader.tempfile, "NamedTemporaryFile", side_effect=open_temporary_file):
    with pytest.raises(ValueError, match="queue failure"):
        iterator_type._try_get_data(state)
assert len(files) == 10 and all(item.closed for item in files)
files.clear()
def exhaust_descriptors():
    if len(files) == 3:
        raise OSError(errno.EMFILE, "descriptor limit")
    return open_temporary_file()
with patch.object(dataloader.tempfile, "NamedTemporaryFile", side_effect=exhaust_descriptors):
    with pytest.raises(RuntimeError, match="Too many open files"):
        iterator_type._try_get_data(state)
assert len(files) == 3 and all(item.closed for item in files)
state = SimpleNamespace(_timeout=1, _try_get_data=Mock(return_value=(False, None)))
with pytest.raises(RuntimeError, match="timed out after 1 seconds"):
    iterator_type._get_data(state)
state._timeout = 0
state._pin_memory = True
state._pin_memory_thread = Mock()
state._pin_memory_thread.is_alive.return_value = False
with pytest.raises(RuntimeError, match="Pin memory thread exited unexpectedly"):
    iterator_type._get_data(state)
state._pin_memory = False
state._try_get_data.side_effect = [(False, None), (True, [2, 3, 5])]
assert iterator_type._get_data(state) == [2, 3, 5]
""")


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_set_vital_disabled(tmp_path, monkeypatch):
    """
    Feature: Torch Vitals compatibility for torchdata.
    Description: Call the StatefulDataLoader hook without enabling statistics.
    Expectation: The call returns False, validates arguments and leaves no records.
    """
    monkeypatch.delenv("TORCH_VITAL", raising=False)
    output = _run_python(tmp_path, """
import os
import pytest
assert torch.set_vital is msa.set_vital is torch._C.set_vital
assert torch.set_vital("Dataloader", "enabled", "True") is False
os.environ["TORCH_VITAL"] = ""
assert torch.vitals_enabled() is False
assert torch.read_vitals() == ""
with pytest.raises(TypeError):
    torch.set_vital("Dataloader", "enabled", True)
with pytest.raises(TypeError):
    torch.set_vital("Dataloader", "enabled", value="True")
""")
    assert "[TORCH_VITAL]" not in output


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_set_vital_enabled(tmp_path, monkeypatch):
    """
    Feature: Torch Vitals collection and readback.
    Description: Enable collection with a nonempty value and update one attribute twice.
    Expectation: Both namespaces see the last value and report it once on process exit.
    """
    monkeypatch.delenv("TORCH_VITAL", raising=False)
    output = _run_python(tmp_path, r"""
import os
from torch.utils.data import DataLoader
assert torch.set_vital("Before", "enabled", "False") is False
os.environ["TORCH_VITAL"] = "0"
assert torch.vitals_enabled() is True
assert torch._C.set_vital(b"Dataloader", "enabled", bytearray(b"False")) is True
del os.environ["TORCH_VITAL"]
assert torch._C.vitals_enabled() is True
loader = DataLoader([1, 2], batch_size=None, num_workers=0)
assert list(loader) == [1, 2]
assert torch.set_vital("Dataloader", "count", "2") is True
lines = torch.read_vitals().splitlines()
assert torch._C.read_vitals() == torch.read_vitals()
assert "[TORCH_VITAL] Dataloader.enabled\t\t True" in lines
assert "[TORCH_VITAL] Dataloader.count\t\t 2" in lines
assert not any("Before.enabled" in line or "Dataloader.enabled\t\t False" in line for line in lines)
""")
    assert output.count("[TORCH_VITAL] Dataloader.enabled\t\t True") == 1
