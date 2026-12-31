# Copyright 2023 Huawei Technologies Co., Ltd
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
"""
Serialization utils
"""
import os
import io
import sys
import pickle
import shutil
import zipfile
import tarfile
import warnings
import tempfile
import threading
import operator
import struct
import mmap as mmap_module
import json
import math
import logging

from collections import OrderedDict as HookDict
from contextlib import ExitStack, contextmanager
from enum import Enum
from typing import Dict, Union, Optional, Any, OrderedDict
from functools import reduce
from dataclasses import dataclass

import numpy as np
import safetensors
import safetensors.numpy
from safetensors import deserialize

import msadapter
import mindspore
from mindspore import Tensor
from mindspore.common import np_dtype
from mindspore.train.serialization import _exec_save, _parse_ckpt_proto, tensor_to_np_type

try:
    from mindspore._c_expression import TensorPy as Tensor_
except ImportError:
    from mindspore._c_expression import Tensor as Tensor_

from . import _tensor, _weights_only
from ._utils import _rebuild_tensor_v2
from .configs import support_bf16
from .nn import Module, Parameter

MAGIC_NUMBER = 0x1950a86a20f9469cfc6c
PROTOCOL_VERSION = 1001

add_safe_globals = _weights_only.add_safe_globals
clear_safe_globals = _weights_only.clear_safe_globals
get_safe_globals = _weights_only.get_safe_globals
safe_globals = _weights_only.scoped_globals

def _bf16():
    if not hasattr(_bf16, 'bf16'):
        if support_bf16():
            _bf16.bf16 = np_dtype.bfloat16
        else:
            import ml_dtypes
            _bf16.bf16 = ml_dtypes.bfloat16
    return _bf16.bf16

@contextmanager
def mkdtemp():
    """
    Context manager that creates a temporary directory and provides its path.

    Usage:
        with mkdtemp() as path:
            # Use the temporary directory at 'path'

    Args:
        This function does not take any parameters.

    Returns:
        None.

    Raises:
        This function does not raise any exceptions.
    """
    path = tempfile.mkdtemp()
    try:
        yield path
    finally:
        shutil.rmtree(path)

class PyTorchFileReader:
    """
    Class to allow PackageImporter to operate on unzipped packages. Methods
    copy the behavior of the internal PyTorchFileReader class (which is used for
    accessing packages in all other cases).

    N.B.: ScriptObjects are not depickleable or accessible via this DirectoryReader
    class due to ScriptObjects requiring an actual PyTorchFileReader instance.
    """
    def __init__(self, file):
        """
        Initializes a new instance of PyTorchFileReader.

        Args:
            self (PyTorchFileReader): The instance of the PyTorchFileReader class.
            file (str): The path to the zip file to be read.

        Returns:
            None. This method initializes the PyTorchFileReader instance with the provided file.

        Raises:
            IOError: If the file specified by the 'file' parameter does not exist or cannot be opened.
            zipfile.BadZipFile: If the file specified by the 'file' parameter is not a valid zip file.
            IndexError: If the zip file does not contain any files.
        """

        if hasattr(file, 'offset'):
            file.seek(0)
            file = io.BytesIO(file.read(file.len))
        with ExitStack() as stack:
            self.file = stack.enter_context(zipfile.ZipFile(file))
            self.directory = self.file.namelist()[0].split('/')[0]
            self.resources = stack.pop_all()

    def close(self):
        """Release the archive while leaving caller-owned buffers open."""
        self.resources.close()

    def get_data_offset(self, name):
        """Opening a record positions the archive at the first byte of its data."""
        with self.open_record(name):
            return self.file.fp.tell()

    def open_record(self, name):
        """Open a record for reading, or return None if it is absent."""
        filename = f"{self.directory}/{name}"
        if filename in self.file.namelist():
            return self.file.open(filename)
        return None

    def read_record(self, name):
        """
        Reads a record from a PyTorch file.

        Args:
            self (PyTorchFileReader): An instance of the PyTorchFileReader class.
            name (str): The name of the record to read from the PyTorch file.

        Returns:
            None: If the record with the specified name does not exist in the PyTorch file.

        Raises:
            FileNotFoundError: If the PyTorch file does not exist in the specified directory.
            IOError: If there is an error in reading the PyTorch file.

        """
        filename = f"{self.directory}/{name}"
        if filename in self.file.namelist():
            return self.file.read(filename)
        return None

    def has_record(self, name):
        """
        This method checks if a record with the specified name exists in the PyTorchFileReader's directory.

        Args:
            self (PyTorchFileReader): An instance of the PyTorchFileReader class.
            name (str): The name of the record to be checked in the directory.

        Returns:
            None: This method returns None.

        Raises:
            None
        """
        filename = f"{self.directory}/{name}"
        return filename in self.file.namelist()

    def get_all_records(
        self,
    ):
        """List the records relative to the archive directory."""
        files = [name.replace(self.directory + '/' , '')for name in self.file.namelist()]
        return files

    def get_record_offset(self, name):
        """Return the local header offset of a record, or None if it is absent."""
        filename = f"{self.directory}/{name}"
        if filename in self.file.namelist():
            return self.file.getinfo(filename).header_offset
        return None

class PyTorchFileWriter:
    """Write records into an msadapter zip archive."""

    def __init__(self, file):
        # The archive is closed explicitly by write_end_of_file().
        self.zipfile = zipfile.ZipFile(file, mode='w')  # pylint: disable=consider-using-with
        self.written_records = set()

    def write_record(self, name, data, offset=0):
        if name in self.written_records:
            raise RuntimeError(f"Record {name} already written")
        self.written_records.add(name)
        self.zipfile.writestr(name, data)

    def write_end_of_file(self):
        self.zipfile.close()

    def get_all_written_records(self):
        return self.written_records

class LoadEndianness(Enum):

    """Byte order for loading tensor data without a byte order record."""
    NATIVE = 1
    LITTLE = 2
    BIG = 3

_default_load_endian: Optional[LoadEndianness] = None

def get_default_load_endianness() -> Optional[LoadEndianness]:
    '''
    Get fallback byte order for loading files

    If byteorder mark is not present in saved checkpoint,
    this byte order is used as fallback.
    By default, it's "native" byte order.

    Returns:
        default_load_endian: Optional[LoadEndianness]
    '''
    return _default_load_endian

def set_default_load_endianness(endianness):
    '''
    Set fallback byte order for loading files

    If byteorder mark is not present in saved checkpoint,
    this byte order is used as fallback.
    By default, it's "native" byte order.

    Args:
        endianness: the new fallback byte order
    '''
    global _default_load_endian
    if not isinstance(endianness, LoadEndianness) and endianness is not None:
        raise TypeError("Invalid argument type in function set_default_load_endianness")
    _default_load_endian = endianness

def _is_zipfile(f) -> bool:
    """
    Args:
        f (file object): The file object to be checked for being a valid zip file.
            It should be opened in binary mode and point to the beginning of the file.

    Returns:
        bool: Returns True if the input file is a valid zip file, otherwise False.

    Raises:
        No specific exceptions are raised by this function.
    """
    # This is a stricter implementation than zipfile.is_zipfile().
    # zipfile.is_zipfile() is True if the magic number appears anywhere in the
    # binary. Since we expect the files here to be generated by msadapter.save or
    # msadapter.jit.save, it's safe to only check the start bytes and avoid
    # collisions and assume the zip has only 1 file.
    # See bugs.python.org/issue28494.

    # Read the first 4 bytes of the file
    read_bytes = []
    start = f.tell()

    byte = f.read(1)
    while byte != b"":
        read_bytes.append(byte)
        if len(read_bytes) == 4:
            break
        byte = f.read(1)
    f.seek(start)

    local_header_magic_number = [b'P', b'K', b'\x03', b'\x04']
    return read_bytes == local_header_magic_number

def _check_seekable(f) -> bool:
    """
    Checks if the given file object is seekable.

    Args:
        f (file object): The file object to be checked for seekability.

    Returns:
        bool: True if the file object is seekable, False otherwise.

    Raises:
        UnsupportedOperation: If the file object does not support seek or tell operations.
        AttributeError: If the file object does not have the seek or tell attribute.
    """
    def raise_err_msg(patterns, e):
        for p in patterns:
            if p in str(e):
                msg = (str(e) + ". You can only msadapter.load from a file that is seekable."
                                + " Please pre-load the data into a buffer like io.BytesIO and"
                                + " try to load from it instead.")
                raise type(e)(msg)
        raise e

    try:
        f.seek(f.tell())
        return True
    except (io.UnsupportedOperation, AttributeError) as e:
        raise_err_msg(["seek", "tell"], e)
    return False

def _is_compressed_file(f) -> bool:
    """
    Checks whether the given file is a compressed file.

    Args:
        f (object): The file object to be checked.

    Returns:
        bool: Returns True if the file is compressed, False otherwise.

    Raises:
        None.

    """
    compress_modules = ['gzip']
    try:
        return f.__module__ in compress_modules
    except AttributeError:
        return False

def _should_read_directly(f):
    """
    Checks if f is a file that should be read directly. It should be read
    directly if it is backed by a real file (has a fileno) and is not a
    a compressed file (e.g. gzip)
    """
    if _is_compressed_file(f):
        return False
    try:
        return f.fileno() >= 0
    except io.UnsupportedOperation:
        return False
    except AttributeError:
        return False


def _is_path(name_or_buffer):
    """
    Check if the input is a valid path.

    Args:
        name_or_buffer (str or os.PathLike): A string or path-like object representing a file path.

    Returns:
        None: This function does not return any value.

    Raises:
        None
    """
    return isinstance(name_or_buffer, (str, os.PathLike))

def _is_torchscript_zip(zip_file):
    """
    Checks if the given zip file contains a specific record.

    Args:
        zip_file (object): The zip file to be checked for the presence of a specific record.

    Returns:
        None: This function does not return any value.

    Raises:
        None
    """
    return 'constants.pkl' in zip_file.get_all_records()

class _opener:

    """Expose a file-like object through the context manager protocol."""
    def __init__(self, file_like):
        """
        Initializes an instance of the '_opener' class.

        Args:
            self (object): The instance of the '_opener' class.
            file_like (object): A file-like object representing the file to be opened.
                It can be a file object, a file path, or any object with a file-like interface.
                The object must support the 'read' method.

        Returns:
            None. This method does not return any value.

        Raises:
            None. This method does not raise any exceptions.
        """
        self.file_like = file_like

    def __enter__(self):
        """Return the underlying file-like object."""
        return self.file_like

    def __exit__(self, *args):
        """
        Method '__exit__' in the class '_opener'.

        Args:
            self: The instance of the class.
                Type: object
                Purpose: Represents the instance of the class.
                Restrictions: None

        Returns:
            None: Indicates that the method does not return any value.
                Type: None
                Purpose: Signifies the absence of a return value.

        Raises:
            No specific exceptions are raised by this method.
        """


@contextmanager
def _open_file(name, mode):
    """Close files opened by path when the operation finishes."""
    with open(name, mode, encoding=None if 'b' in mode else 'utf-8') as stream:
        yield stream


class _open_buffer_reader(_opener):

    """
    A class representing an open buffer reader for reading files.

    This class is a subclass of _opener and provides functionality for reading files from a buffer.
    The class's forwardor takes a buffer as input and initializes the buffer for reading.
    It also performs a check to ensure that the buffer is seekable before proceeding with reading operations.
    """
    def __init__(self, buffer):
        """
        Initializes an instance of the '_open_buffer_reader' class.

        Args:
            self: The instance of the '_open_buffer_reader' class.
            buffer: The buffer object to be read. It should be a seekable object.

        Returns:
            None

        Raises:
            TypeError: If the 'buffer' parameter is not a seekable object.
        """
        super().__init__(buffer)
        _check_seekable(buffer)


class _open_buffer_writer(_opener):

    """Flush a caller-owned buffer without closing it."""
    def __exit__(self, *args):
        """
        __exit__

        Args:
            self: _open_buffer_writer
                The instance of the _open_buffer_writer class.

        Returns:
            None:
                This method does not return any value.

        Raises:
            N/A
        """
        self.file_like.flush()


def _open_file_like(name_or_buffer, mode):
    """Open a path or wrap a readable or writable buffer."""
    if _is_path(name_or_buffer):
        return _open_file(name_or_buffer, mode)
    if 'w' in mode:
        return _open_buffer_writer(name_or_buffer)
    if 'r' in mode:
        return _open_buffer_reader(name_or_buffer)
    raise RuntimeError(f"Expected 'r' or 'w' in mode but got {mode}")

class _open_zipfile_reader(_opener):

    """Manage a checkpoint archive opened for reading."""
    def __init__(self, name_or_buffer) -> None:
        """
        Initializes the _open_zipfile_reader class.

        Args:
            self (object): The instance of the _open_zipfile_reader class.
            name_or_buffer (str or file-like object): The name of the file or a buffer object for reading the zipfile.
                It can be a string representing the name of the file or a file-like object for reading the zipfile data.

        Returns:
            None: This method does not return any value.

        Raises:
            - TypeError: If the name_or_buffer parameter is not a string or file-like object.
            - ValueError: If the name_or_buffer parameter is empty or invalid.
            - IOError: If there is an error reading the zipfile from the provided name_or_buffer.
        """
        super().__init__(PyTorchFileReader(name_or_buffer))

    def __exit__(self, *args):
        self.file_like.close()


class _open_zipfile_writer_file(_opener):
    """Open a zip archive writer backed by a file path."""

    def __init__(self, name):
        self.file_stream = None
        self.name = str(name)
        try:
            self.name.encode('ascii')
        except UnicodeEncodeError:
            self.file_stream = io.FileIO(self.name, mode='w')
            super().__init__(PyTorchFileWriter(self.file_stream))
        else:
            super().__init__(PyTorchFileWriter(self.name))

    def __exit__(self, *args):
        try:
            self.file_like.write_end_of_file()
        finally:
            if self.file_stream is not None:
                self.file_stream.close()

class _open_zipfile_writer_buffer(_opener):
    """Write a checkpoint to a caller-owned buffer."""
    def __init__(self, buffer):
        if not callable(getattr(buffer, "write", None)):
            msg = f"Buffer of {str(type(buffer)).strip('<>')} has no callable attribute 'write'"
            if not hasattr(buffer, "write"):
                raise AttributeError(msg)
            raise TypeError(msg)
        self.buffer = buffer
        super().__init__(PyTorchFileWriter(buffer))

    def __exit__(self, *args):
        self.file_like.write_end_of_file()
        self.buffer.flush()

def _open_zipfile_writer(name_or_buffer):
    if _is_path(name_or_buffer):
        container = _open_zipfile_writer_file
    else:
        container = _open_zipfile_writer_buffer
    return container(name_or_buffer)

def _rebuild_parameter(data, requires_grad, backward_hooks):
    param = Parameter(data, requires_grad=requires_grad)
    # NB: This line exists only for backwards compatibility; the
    # general expectation is that backward_hooks is an empty
    # OrderedDict.  See Note [Don't serialize hooks]
    return param

def _rebuild_from_type_v2(func, new_type, args, state):
    ret = func(*args)
    return ret

@dataclass
class FakeParameter:

    """
    This class represents a fake parameter in Python.

    The 'FakeParameter' class inherits from [insert inherited class here].

    Class Attributes:
        [List any class attributes here, if applicable]

    Instance Attributes:
        [List any instance attributes here, if applicable]

    Methods:
        [List all the methods of the class here, along with their descriptions]

        - [method name]: [method description]
        - [method name]: [method description]
        - ...

    Usage:
        [Explain how to use the 'FakeParameter' class, including any important details or considerations]

    Example:
        [Provide an example usage of the 'FakeParameter' class]

        >>> [code example]

    """
    storage: np.ndarray = None
    storage_offset: int = None
    size: tuple = None
    stride: tuple = None
    requires_grad: bool = None

@dataclass
class FakeStorage:

    """Hold the array backing a legacy tensor storage."""
    storage: np.ndarray = None

def _rebuild_tensor_legacy(storage, storage_offset, size, stride, requires_grad, backward_hooks, metadata=None):
    """
    This function rebuilds a tensor using legacy parameters.

    Args:
        storage (Tensor): The storage for the tensor.
        storage_offset (int): The offset within the storage.
        size (tuple): The size of the tensor.
        stride (tuple): The stride of the tensor.
        requires_grad (bool): Indicates if gradients need to be computed for the tensor.
        backward_hooks (dict): Dictionary containing backward hooks for the tensor.
        metadata (optional): Additional metadata for the tensor.

    Returns:
        None. This function does not return any value.

    Raises:
        None. This function does not raise any exceptions.
    """
    return FakeParameter(storage, storage_offset, size, stride, requires_grad)

def _maybe_decode_ascii(bytes_str: Union[bytes, str]) -> str:
    """Decode internal keys from Python 2 checkpoints when loaded as bytes."""
    # When using encoding='bytes' in Py3, some **internal** keys stored as
    # strings in Py2 are loaded as bytes. This function decodes them with
    # ascii encoding, one that Py3 uses by default.
    #
    # NOTE: This should only be used on internal keys (e.g., `typename` and
    #       `location` in `persistent_load` below!
    if isinstance(bytes_str, bytes):
        return bytes_str.decode('ascii')
    return bytes_str


def storage_to_dtype(storage):
    """Return the NumPy dtype for a serialized storage type."""
    dtype_map = {
        "HalfStorage": np.float16,
        "FloatStorage": np.float32,
        'BFloat16Storage': _bf16(),
        'LongStorage': np.int64,
        'IntStorage': np.int32,
        'ByteStorage': np.uint8,
        'BoolStorage': np.bool_
    }
    return dtype_map[storage]

storage_map = {
    mindspore.float16: "HalfStorage",
    mindspore.float32: "FloatStorage",
    mindspore.bfloat16: 'BFloat16Storage',
    mindspore.int64: 'LongStorage',
    mindspore.int32: 'IntStorage',
    mindspore.uint8: 'ByteStorage',
    mindspore.bool_: 'BoolStorage'
}

element_size_map = {
    "HalfStorage": 2,
    "FloatStorage": 3,
    'BFloat16Storage': 2,
    'LongStorage': 4,
    'ByteStorage': 1,
    'BoolStorage': 1
}

# These are serialization symbols only. Native torch resolves them as StorageType.
_native_storage_symbols = {
    _storage_name: type(_storage_name, (), {"__module__": "torch"})
    for _storage_name in storage_map.values()
}
_native_storage_symbols_lock = threading.RLock()


@contextmanager
def _registered_native_storage_symbols():
    """Expose the native storage symbols only while a checkpoint is pickled."""
    torch_module = sys.modules.get("torch")
    if torch_module is None:
        raise RuntimeError("The torch compatibility proxy is not initialized")
    with _native_storage_symbols_lock:
        namespace = vars(torch_module)
        for storage_name in _native_storage_symbols:
            if hasattr(torch_module, storage_name):
                raise RuntimeError(f"Refusing to overwrite {storage_name}")
        namespace.update(_native_storage_symbols)
        try:
            yield
        finally:
            for storage_name, symbol in _native_storage_symbols.items():
                if namespace.get(storage_name) is symbol:
                    namespace.pop(storage_name)


class _InteropPickler(pickle.Pickler):
    """Encode plain, dense checkpoint tensors using native v2 rebuild semantics."""
    def reducer_override(self, obj):
        if type(obj) in (Tensor, _tensor.StubTensor):
            # __reduce_ex__ copies a non-contiguous tensor through contiguous() first.
            _, (_, _, args, _) = obj.__reduce_ex__(2)
            data, offset, shape, stride = args[:4]
            return (_rebuild_tensor_v2,
                    (data, offset, tuple(shape), tuple(stride),
                     bool(obj.requires_grad), HookDict()))
        return NotImplemented


def load(f, map_location=None, pickle_module=None, *, weights_only=False, mmap=None, **pickle_load_args):
    """Load a checkpoint from a path or a readable, seekable buffer.

    Args:
        f: Checkpoint filename or file-like object.
        map_location: Accepted for compatibility.
        pickle_module: Custom pickle reader for unrestricted loads only.
        weights_only: Restrict globals to tensor rebuilders and explicitly trusted objects.
        mmap: Map storage from a ZIP checkpoint specified by filename.
        pickle_load_args: Additional arguments passed to the unpickler.

    Returns:
        The object stored in the checkpoint.
    """
    if weights_only:
        if pickle_module is not None:
            raise RuntimeError("Cannot use weights_only=True with an explicit pickle_module")
        pickle_module = _weights_only
    elif pickle_module is None:
        pickle_module = pickle

    # make flipping default BC-compatible
    if mmap is None:
        mmap = False

    if 'encoding' not in pickle_load_args:
        pickle_load_args['encoding'] = 'utf-8'

    with _open_file_like(f, 'rb') as opened_file:
        if _is_zipfile(opened_file):
            # The zipfile reader is going to advance the current file position.
            # If we want to actually tail call to msadapter.jit.load, we need to
            # reset back to the original position.
            overall_storage = None
            with _open_zipfile_reader(opened_file, ) as opened_zipfile:
                if _is_torchscript_zip(opened_zipfile):
                    raise ValueError('do not support torchscript now')
                if mmap:
                    if not _is_path(f):
                        raise ValueError("f must be a string filename in order to use mmap argument")
                    overall_storage = os.fspath(f)

                return _load(opened_zipfile,
                             pickle_module,
                             overall_storage=overall_storage,
                             **pickle_load_args)
        if mmap:
            raise RuntimeError("mmap can only be used with files saved with ",
                               "`msadapter.save(_use_new_zipfile_serialization=True), "
                               "please msadapter.save your checkpoint with this option in order to use mmap.")

        return _legacy_load(opened_file, pickle_module, **pickle_load_args)


func_name_dict = {
    '_rebuild_from_type_v2': _rebuild_from_type_v2,
    '_rebuild_tensor_v2': _rebuild_tensor_v2,
    '_rebuild_parameter': _rebuild_parameter,
    '_rebuild_tensor_legacy': _rebuild_tensor_legacy
}

def get_func_by_name(name: str):
    func = func_name_dict.get(name)
    if func is None:
        raise RuntimeError(f"load checkpoints failed, function name '{name}' is invalid.")
    return func


def _weight_globals(legacy=False):
    """Map the exact storage and rebuild names used by the two checkpoint formats."""
    rebuild = _rebuild_tensor_legacy if legacy else func_name_dict['_rebuild_tensor_v2']

    def rebuild_from_type(func, new_type, args, state):
        # Tensor.__reduce_ex__ wraps the storage rebuilder. Only forward tensor rebuilds.
        if func is not rebuild:
            raise pickle.UnpicklingError("Unexpected tensor rebuild function")
        return _rebuild_from_type_v2(func, new_type, args, state)

    allowed = {f"torch.{name}": name for name in storage_map.values()}
    # Megatron also stores dtype objects (e.g. args.params_dtype) outside tensors.
    for dtype in storage_map:
        dtype_class = type(dtype)
        allowed[f"{dtype_class.__module__}.{dtype_class.__qualname__}"] = dtype_class
    allowed["mindspore.common.tensor.Tensor"] = Tensor
    allowed["msadapter.nn.parameter.Parameter"] = Parameter
    allowed["torch.Size"] = msadapter.Size
    for module in ("torch", "msadapter"):
        allowed[f"{module}._tensor._rebuild_from_type_v2"] = rebuild_from_type
        allowed[f"{module}._utils._rebuild_tensor_v2"] = rebuild
        allowed[f"{module}._utils._rebuild_parameter"] = _rebuild_parameter
        allowed[f"{module}.Tensor"] = Tensor
    return allowed


def _legacy_load(f, pickle_module, **pickle_load_args):
    """
    Args:
        f (file-like object): The file-like object containing the serialized data to be loaded.
        pickle_module (module): The module used for unpickling the serialized data.

    Returns:
        None. This function does not return any value.

    Raises:
        ValueError: Raised if legacy load for MindSpore is not supported.
        RuntimeError: Raised if an unknown saved id type is encountered during deserialization.
        RuntimeError: Raised if the magic number in the file does not match the expected value.
        RuntimeError: Raised if the protocol version in the file does not match the expected value.
        RuntimeError: Raised if there is an issue with the file-like object compatibility with msadapter.load.
    """
    deserialized_objects: Dict[int, Any] = {}

    class UnpicklerWrapper(pickle_module.Unpickler):  # type: ignore[name-defined]
        """Resolve legacy tensor rebuilders to their MSAdapter implementations."""

        def find_class(self, mod_name, name):
            if name == '_rebuild_tensor_v2':
                name = '_rebuild_tensor_legacy'
            if mod_name == 'msadapter._utils':
                return get_func_by_name(name)
            if mod_name == 'torch._utils':
                return get_func_by_name(name)
            if mod_name == 'torch':
                return str(name)
            return super().find_class(mod_name, name)

    def legacy_load(f):
        with tarfile.open(fileobj=f, mode='r:', format=tarfile.PAX_FORMAT):
            raise ValueError('do not support legacy load for MindSpore.')

    def persistent_load(saved_id):
        assert isinstance(saved_id, tuple)
        typename = _maybe_decode_ascii(saved_id[0])
        data = saved_id[1:]

        if typename == 'module':
            # Ignore containers that don't have any sources saved
            return data[0]
        if typename == 'storage':
            storage_type, root_key, location, numel, view_metadata = data
            location = _maybe_decode_ascii(location)

            if root_key not in deserialized_objects:
                typed_storage = FakeStorage(np.empty(numel, storage_to_dtype(storage_type)))
                deserialized_objects[root_key] = typed_storage
            else:
                typed_storage = deserialized_objects[root_key]

            if view_metadata is not None:
                view_key, offset, view_size = view_metadata
                if view_key not in deserialized_objects:
                    # TODO: Once we decide to break serialization FC, we can
                    # stop wrapping with TypedStorage
                    deserialized_objects[view_key] = typed_storage[offset: offset + view_size]
                res = deserialized_objects[view_key]
            else:
                res = typed_storage
            return res
        raise RuntimeError(f"Unknown saved id type: {saved_id[0]}")

    _check_seekable(f)
    f_should_read_directly = _should_read_directly(f)

    if f_should_read_directly and f.tell() == 0:
        # legacy_load requires that f has fileno()
        # only if offset is zero we can attempt the legacy tar file loader
        try:
            return legacy_load(f)
        except tarfile.TarError:
            if _is_zipfile(f):
                # .zip is used for msadapter.jit.save and will throw an un-pickling error here
                raise RuntimeError(
                    f"{f.name} is a zip archive (did you mean to use msadapter.jit.load()?)") from None
            # if not a tarfile, reset file offset and proceed
            f.seek(0)

    if not hasattr(f, 'readinto') and (3, 8, 0) <= sys.version_info < (3, 8, 2):
        raise RuntimeError(
            "msadapter.load does not work with file-like objects that do not implement readinto "
            "on Python 3.8.0 and 3.8.1. "
            f"Received object of type \"{type(f)}\". Please update to Python 3.8.2 or newer to restore this "
            "functionality.")

    magic_number = pickle_module.load(f, **pickle_load_args)
    if magic_number != MAGIC_NUMBER:
        raise RuntimeError("Invalid magic number; corrupt file?")
    protocol_version = pickle_module.load(f, **pickle_load_args)
    if protocol_version != PROTOCOL_VERSION:
        raise RuntimeError(f"Invalid protocol version: {protocol_version}")

    pickle_module.load(f, **pickle_load_args)  # Consume the legacy system information record.
    if pickle_module is _weights_only:
        unpickler = _weights_only.Unpickler(f, tensor_globals=_weight_globals(legacy=True), **pickle_load_args)
    else:
        unpickler = UnpicklerWrapper(f, **pickle_load_args)
    unpickler.persistent_load = persistent_load
    result = unpickler.load()
    deserialized_storage_keys = pickle_module.load(f, **pickle_load_args)

    offset = f.tell() if f_should_read_directly else None
    for key in deserialized_storage_keys:
        assert key in deserialized_objects
        typed_storage = deserialized_objects[key].storage
        f.read(8) # trick for read
        array = np.frombuffer(f.read(typed_storage.nbytes), typed_storage.dtype)
        deserialized_objects[key].storage = array
        if offset is not None:
            offset = f.tell()

    new_result = {}
    for k, v in result.items():
        if len(v.size) == 0:
            num_elemets = v.storage.storage.shape[0]
        else:
            num_elemets = reduce(operator.mul, v.size)
        array = v.storage.storage[v.storage_offset: v.storage_offset + num_elemets]
        stride = v.stride
        size = v.size
        if stride is not None and len(stride) > 1 and stride[0] == 1 and stride[1] > 1:
            stride = tuple((s * 4 for s in stride))
            array = np.lib.stride_tricks.as_strided(array, size, stride)
        else:
            order = "C"
            array = array.reshape(size, order=order)
        if array.dtype == _bf16() and not support_bf16():
            array = array.astype(np.float16)
        new_result[k] = Tensor.from_numpy(array)

    return new_result

def _load(zip_file, pickle_module, overall_storage=None, pickle_file='data.pkl', **pickle_load_args):
    """
    Loads data from a zip file using pickle serialization.

    Args:
        zip_file (zipfile.ZipFile): The zip file containing the data.
        pickle_module (module): The pickle module to use for deserialization.
        overall_storage (numpy.memmap, optional): The overall storage for loading the data.
        pickle_file (str, optional): The name of the pickle file within the zip file. Default is 'data.pkl'.
        **pickle_load_args: Additional keyword arguments to pass to the pickle module's load function.

    Returns:
        None

    Raises:
        ValueError: If an unknown endianness type is encountered.
        ValueError: If an invalid load endianness type is encountered.
        UserWarning: If the default load endianness is changed on big endian machines.

    """
    loaded_storages = {}
    # check if byteswapping is needed
    byteordername = 'byteorder'
    byteorderdata = None
    if zip_file.has_record(byteordername):
        byteorderdata = zip_file.read_record(byteordername)
        if byteorderdata not in [b'little', b'big']:
            raise ValueError('Unknown endianness type: ' + byteorderdata.decode())
    elif get_default_load_endianness() == LoadEndianness.LITTLE or \
            get_default_load_endianness() is None:
        byteorderdata = b'little'
    elif get_default_load_endianness() == LoadEndianness.BIG:
        byteorderdata = b'big'
    elif get_default_load_endianness() == LoadEndianness.NATIVE:
        pass
    else:
        raise ValueError('Invalid load endianness type')

    if not zip_file.has_record(byteordername) and \
            get_default_load_endianness() is None and \
            sys.byteorder == 'big':
        # Default behaviour was changed
        # See <https://github.com/pytorch/pytorch/issues/101688>
        warnings.warn("The default load endianness for checkpoints without a byteorder mark "
                      "on big endian machines was changed from 'native' to 'little' endian, "
                      "to avoid this behavior please use "
                      "msadapter.serialization.set_default_load_endianness to set "
                      "the desired default load endianness",
                      UserWarning)

    def persistent_load(saved_id):
        assert isinstance(saved_id, tuple)
        typename = _maybe_decode_ascii(saved_id[0])
        data = saved_id[1:]

        assert typename == 'storage', \
            f"Unknown typename for persistent_load, expected 'storage' but got '{typename}'"
        storage_type, key, _, numel = data

        name = f'data/{key}'
        if name in loaded_storages:
            return loaded_storages[name]

        if overall_storage is not None:
            array = np.memmap(overall_storage, dtype=storage_to_dtype(storage_type),
                              offset=zip_file.get_data_offset(name), shape=(numel,))
        else:
            array = np.frombuffer(zip_file.read_record(name), storage_to_dtype(storage_type))
        loaded_storages[name] = array
        return array

    load_module_mapping: Dict[str, str] = {
        # See https://github.com/pytorch/pytorch/pull/51633
        'msadapter.tensor': 'msadapter._tensor'
    }

    # Need to subclass Unpickler instead of directly monkey-patching the find_class method
    # because it's marked readonly in pickle.
    # The type: ignore is because mypy can't statically determine the type of this class.
    class UnpicklerWrapper(pickle_module.Unpickler):  # type: ignore[name-defined]
        """Resolve renamed modules and tensor rebuilders in ZIP checkpoints."""
        # from https://stackoverflow.com/questions/13398462/unpickling-python-objects-with-a-changed-module-path/13405732
        # Lets us override the imports that pickle uses when unpickling an object.
        # This is useful for maintaining BC if we change a module path that tensor instantiation relies on.
        def find_class(self, mod_name, name):
            """Map saved tensor classes to MSAdapter before falling back to pickle."""
            if mod_name == 'msadapter._utils':
                return get_func_by_name(name)
            if mod_name == "torch._utils":
                return get_func_by_name(name)
            if mod_name == "torch" and name == "Size":
                return msadapter.Size
            if mod_name == 'torch':
                return str(name)
            if mod_name == 'msadapter._tensor':
                return get_func_by_name(name)
            if mod_name == 'torch_npu.utils.storage':
                return get_func_by_name('_rebuild_tensor_v2')
            mod_name = load_module_mapping.get(mod_name, mod_name)
            return super().find_class(mod_name, name)

    # Load the data (which may in turn use `persistent_load` to load tensors)
    data_file = zip_file.open_record(pickle_file)

    if pickle_module is _weights_only:
        unpickler = _weights_only.Unpickler(data_file, tensor_globals=_weight_globals(), **pickle_load_args)
    else:
        unpickler = UnpicklerWrapper(data_file, **pickle_load_args)
    unpickler.persistent_load = persistent_load
    result = unpickler.load()
    result = transform_str_dtype_to_ms_dtype(result)

    return result


DTYPE_MAP = {
    'float32': mindspore.float32,
    'bfloat16': mindspore.bfloat16
}

def transform_str_dtype_to_ms_dtype(state):
    """Convert dtype names in nested checkpoint dictionary keys to MindSpore dtypes."""
    if isinstance(state, dict):
        new_state_dict = {}
        for k, v in state.items():
            new_key = k
            v = transform_str_dtype_to_ms_dtype(v)
            if isinstance(k, tuple) and isinstance(k[0], str):
                new_key = []
                for str_dtype in k:
                    ms_dtype = DTYPE_MAP.get(str_dtype)
                    if ms_dtype is None:
                        raise ValueError(f"convert error, unsupported dtype {str_dtype}")
                    new_key.append(ms_dtype)
                new_key = tuple(new_key)
            new_state_dict[new_key] = v
        return new_state_dict
    if isinstance(state, list):
        return [transform_str_dtype_to_ms_dtype(member) for member in state]
    return state


def convert_torch_to_mindspore(pth_file):
    """convert torch checkpoint to mindspore"""
    if pth_file.endswith(".safetensors"):
        from safetensors.torch import load_file
        state_dict = load_file(pth_file)
        ms_ckpt_path = pth_file.replace('model-', 'mindspore-')
        ms_ckpt_path = ms_ckpt_path.replace('.safetensors', '.ckpt')

    else:
        ms_ckpt_path = pth_file.replace('pytorch_model', 'mindspore')
        ms_ckpt_path = ms_ckpt_path.replace('.bin', '.ckpt')

        state_dict = msadapter.load(pth_file, map_location='cpu')

    if os.path.exists(ms_ckpt_path):
        return ms_ckpt_path

    ms_ckpt = []
    logging.info('Starting checkpoint conversion.')

    has_bf16 = False
    for key, value in state_dict.items():
        if value.dtype == msadapter.bfloat16:
            data = Tensor.from_numpy(value.to(msadapter.float).numpy().astype(np.float16))
            if not has_bf16:
                has_bf16 = True
        else:
            data = Tensor.from_numpy(value.numpy())
        ms_ckpt.append({'name': key, 'data': data})

    if has_bf16:
        logging.warning("MindSpore do not support bfloat16 dtype, we will automatically convert to float16")

    try:
        mindspore.save_checkpoint(ms_ckpt, ms_ckpt_path)
    except Exception as exc:
        raise RuntimeError(f'Save checkpoint to {ms_ckpt_path} failed, '
                            f'please checkout the path.') from exc

    return ms_ckpt_path

def _check_save_filelike(f):
    if not isinstance(f, (str, os.PathLike)) and not hasattr(f, 'write'):
        raise AttributeError(
            "expected 'f' to be string, path, or a file-like object with "
            "a 'write' attribute")

def save(obj, f, pickle_module=pickle, pickle_protocol=2, _use_new_zipfile_serialization: bool = True,
         _disable_byteorder_record: bool = False):
    """Save an object and its tensor storage to a ZIP checkpoint."""
    _check_save_filelike(f)
    if isinstance(f, (str, os.PathLike)):
        f = os.fspath(f)
    if not _use_new_zipfile_serialization:
        raise NotImplementedError(
            "_use_new_zipfile_serialization=False is not supported yet. Please use the default value True.")
    with _open_zipfile_writer(f) as opened_zipfile:
        _save(obj, opened_zipfile, pickle_module, pickle_protocol, _disable_byteorder_record)


def _save(
    obj,
    zip_file,
    pickle_module,
    pickle_protocol,
    _disable_byteorder_record,
):
    """Serialize the object graph and write each shared storage once."""
    serialized_storages = {}
    id_map: Dict[int, str] = {}

    def persistent_id(obj):
        # FIXME: the docs say that persistent_id should only return a string
        # but torch store returns tuples. This works only in the binary protocol
        # see
        # https://docs.python.org/2/library/pickle.html#pickling-and-unpickling-external-objects
        # https://github.com/python/cpython/blob/master/Lib/pickle.py#L527-L537

        if isinstance(obj, Tensor_) and not isinstance(obj, mindspore.Tensor):
            storage_type = storage_map[obj.dtype]
            if pickle_module is pickle and pickle_protocol == 2:
                storage_type = _native_storage_symbols[storage_type]
            storage_numel = math.prod(obj.shape)
            storage_key = id_map.setdefault(id(obj), str(len(id_map)))
            serialized_storages[storage_key] = obj
            location = 'cpu'

            return ("storage", storage_type, storage_key, location, storage_numel)

        return None

    # Write the pickle data for `obj`
    data_buf = io.BytesIO()
    pickler_cls = _InteropPickler if pickle_module is pickle and pickle_protocol == 2 else pickle_module.Pickler
    pickler = pickler_cls(data_buf, protocol=pickle_protocol)
    pickler.persistent_id = persistent_id
    if pickler_cls is _InteropPickler:
        with _registered_native_storage_symbols():
            pickler.dump(obj)
    else:
        pickler.dump(obj)
    data_value = data_buf.getvalue()
    zip_file.write_record("archive/data.pkl", data_value, len(data_value))
    zip_file.write_record("archive/version", bytes(str(3), encoding='utf-8'))

    # Write byte order marker
    if not _disable_byteorder_record:
        if sys.byteorder not in ["little", "big"]:
            raise ValueError("Unknown endianness type: " + sys.byteorder)

        zip_file.write_record("archive/byteorder", sys.byteorder, len(sys.byteorder))

    # Write each tensor to a file named tensor/the_tensor_key in the zip archive
    for key in sorted(serialized_storages.keys()):
        name = f"archive/data/{key}"
        storage = serialized_storages[key].get_bytes()
        num_bytes = len(storage)
        zip_file.write_record(name, storage, num_bytes)


_MS_TYPES = {
    "F64": mindspore.float64,
    "F32": mindspore.float32,
    "F16": mindspore.float16,
    "BF16": mindspore.bfloat16,
    "I64": mindspore.int64,
    "U64": mindspore.uint64,
    "I32": mindspore.int32,
    "U32": mindspore.uint32,
    "I16": mindspore.int16,
    "U16": mindspore.uint16,
    "I8": mindspore.int8,
    "U8": mindspore.uint8,
    "BOOL": mindspore.bool_,
}

def str_to_np_types(dtype_str):
    """Return the NumPy dtype for a SafeTensors dtype code."""
    np_types = {
        "F64": np.float64,
        "F32": np.float32,
        "F16": np.float16,
        "BF16": _bf16(),
        "I64": np.int64,
        "U64": np.uint64,
        "I32": np.int32,
        "U32": np.uint32,
        "I16": np.int16,
        "U16": np.uint16,
        "I8": np.int8,
        "U8": np.uint8,
        "BOOL": bool,
    }
    return np_types[dtype_str]

def legacy_safe_load_file(filename):
    """
    Load a SafeTensors file into a dictionary of MindSpore tensors.

    Args:
        filename (str): The path to the file containing the state dictionary data to be loaded.

    Returns:
        dict: A dictionary where keys are parameter names and values are MindSpore Parameters.

    Raises:
        FileNotFoundError: If the specified file 'filename' does not exist.
        ValueError: If the data in the file is not in the correct format to create MindSpore Parameters.
    """
    with open(filename, "rb") as f:
        data = f.read()

    safeview = deserialize(data)

    result = {}
    try:
        for k, v in safeview:
            dtype = _MS_TYPES[v["dtype"]]
            if (not support_bf16() and dtype != mindspore.bfloat16) or support_bf16():
                arr = Tensor.convert_bytes_to_tensor(bytes(v["data"]), tuple(v["shape"]), dtype)
                result[k] = Tensor(arr)
            else:
                raise TypeError('Do not support bfloat16 on current device, use numpy as convert buffer to boost load.')
        return result

    except (AttributeError, RuntimeError, TypeError, ValueError):
        for k, v in safeview:
            dtype = str_to_np_types(v["dtype"])
            arr = np.frombuffer(v["data"], dtype=dtype).reshape(v["shape"])

            if (not support_bf16() and dtype != _bf16()) or support_bf16():
                result[k] = Tensor.from_numpy(arr)
            else:
                result[k] = Tensor.from_numpy(arr.astype(np.float16))
        return result


def safe_load_file(filename, device=None):
    """
    Load a SafeTensors file into a dictionary of MindSpore tensors.

    Args:
        filename (str): The path to the file containing the state dictionary data to be loaded.

    Returns:
        dict: A dictionary where keys are parameter names and values are MindSpore Parameters.

    Raises:
        FileNotFoundError: If the specified file 'filename' does not exist.
        ValueError: If the data in the file is not in the correct format to create MindSpore Parameters.
    """
    def convert(info: dict[str, Any]):
        numpy_dtype = str_to_np_types(info['dtype'])
        shape: list[int] = info['shape']
        begin, end = info['data_offsets']
        assert 0 <= begin <= end <= len(byte_buf)
        assert end - begin == math.prod(shape) * np.dtype(numpy_dtype).itemsize
        buf = byte_buf[begin:end]
        array = np.frombuffer(buf, dtype=numpy_dtype).reshape(shape)
        if array.dtype == _bf16() and not support_bf16():
            array = array.astype(np.float16)
        out = Tensor.from_numpy(array)
        return out

    with open(filename, "rb") as fp:
        header_size, = struct.unpack('<Q', fp.read(8))
        header: dict[str, dict[str, Any]] = json.loads(fp.read(header_size))
        # Use mmap for the actual data to avoid race conditions with the file offset.
        mapped = memoryview(mmap_module.mmap(fp.fileno(), 0, access=mmap_module.ACCESS_READ))
        byte_buf = mapped[8 + header_size:]

        result = {name: convert(info) for (name, info) in header.items() if name != '__metadata__'}

    return result

def safe_save_file(tensor_dict, filename, metadata=None):
    """
    Function to safely save a dictionary of tensors to a file.

    Args:
        tensor_dict (dict): A dictionary where keys are strings and values are numpy arrays representing tensors.
        filename (str): The name of the file where the tensor data will be saved.
        metadata (optional): Additional metadata to be saved along with the tensor data. Default is None.

    Returns:
        None. The function does not return any value explicitly.

    Raises:
        ValueError: If the input tensor_dict is not in the expected format.
        IOError: If there are issues with writing the data to the specified file.
        Exception: Any other unexpected error that may occur during the process.
    """
    tensor_dict = {k: v.asnumpy() for k, v in tensor_dict.items()}
    return safetensors.numpy.save_file(tensor_dict, filename, metadata)

def get_data_list(param_dict):
    """Get state dict of the Peft model for saving."""
    data_list = OrderedDict()  # {key: [dims, tensor_type, data]}

    for key, value in param_dict.items():
        data_list[key] = []
        dims = []
        if value.shape == ():
            dims.append(0)
        else:
            for dim in value.shape:
                dims.append(dim)
        data_list[key].append(dims)
        tensor_type = str(value.dtype)
        data_list[key].append(tensor_type)
        data = value.asnumpy().reshape(-1)
        data_list[key].append(data)

    return data_list

def save_checkpoint(save_obj, ckpt_file_name):
    r"""
    Save checkpoint to a specified file.
    """
    if isinstance(save_obj, Module):
        data_list = get_data_list(save_obj.state_dict())
    elif isinstance(save_obj, dict):
        data_list = get_data_list(save_obj)
    else:
        raise ValueError(f'not support save object {type(save_obj)}')
    _exec_save(ckpt_file_name, data_list)

def load_checkpoint(ckpt_file_name):
    """
    Load checkpoint info from a specified file.
    """
    try:
        checkpoint_list = _parse_ckpt_proto(ckpt_file_name, None, None) # pylint: disable=no-value-for-parameter
    except TypeError:
        checkpoint_list = _parse_ckpt_proto(ckpt_file_name, None, None, None)

    parameter_dict = {}
    try:
        param_data_list = []

        for element_id, element in enumerate(checkpoint_list.value):
            if element.tag == "random_op":
                parameter_dict["random_op"] = element.tensor.tensor_content
                continue

            data = element.tensor.tensor_content
            data_type = element.tensor.tensor_type
            np_type = tensor_to_np_type.get(data_type)
            if data_type == 'str':
                str_length = int(len(data) / 4)
                np_type = np_type + str(str_length)
            if data_type == "BFloat16":
                dims = element.tensor.dims
                param_data = np.frombuffer(data, np_type)
                param_data = param_data.reshape(list(dims))
                parameter = Tensor.from_numpy(param_data)
                parameter_dict[element.tag] = parameter
                continue
            element_data = np.frombuffer(data, np_type)
            param_data_list.append(element_data)
            if (element_id == len(checkpoint_list.value) - 1) or \
                    (element.tag != checkpoint_list.value[element_id + 1].tag):
                new_data = b"".join(param_data_list)
                param_data = np.frombuffer(new_data, np_type)
                param_data_list.clear()
                dims = element.tensor.dims
                if dims == [0] and data_type == 'str':
                    parameter_dict[element.tag] = str(element_data[0])
                else:
                    if dims == [0] and 'Float' in data_type:
                        param_data = float(param_data[0])
                    if dims == [0] and 'Int' in data_type:
                        param_data = int(param_data[0])
                    if dims not in ([0], [1]):
                        param_data = param_data.reshape(list(dims))
                    parameter = Tensor.from_numpy(param_data)
                    parameter_dict[element.tag] = parameter

    except BaseException as e:
        raise ValueError(f"{e}\nFor 'load_checkpoint', failed to load the checkpoint file {ckpt_file_name}.") from e

    if not parameter_dict:
        raise ValueError("The loaded parameter dict is empty after filter or specify, please check whether "
                         "'filter_prefix' or 'specify_prefix' are set correctly.")

    return parameter_dict
