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
"""Private CPU file mappings for checkpoint readers."""
import mmap
import os
import stat


class UntypedStorage:
    """A byte-addressable file mapping, independent of MindSpore Tensor storage.

    Only the private CPU mapping and slice operations used by safetensors are
    supported. This wrapper does not replace the native Tensor storage type.
    """

    def __init__(self, *, _buffer):
        self._buffer = memoryview(_buffer)

    @classmethod
    def from_file(cls, filename, shared=False, nbytes=0):
        """Map the first nbytes privately. A zero length requests an empty storage."""
        if not isinstance(shared, bool):
            raise TypeError("shared must be a bool")
        if shared:
            raise NotImplementedError("UntypedStorage.from_file only supports shared=False")
        if isinstance(nbytes, bool) or not isinstance(nbytes, int):
            raise TypeError("nbytes must be an integer")
        if nbytes < 0:
            raise ValueError("nbytes must be non-negative")

        with open(os.fspath(filename), "rb") as file:
            info = os.fstat(file.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("UntypedStorage.from_file requires a regular file")
            if nbytes > info.st_size:
                raise ValueError(f"Requested {nbytes} bytes from a file of size {info.st_size}")
            # mmap length 0 maps the entire file, not an empty range.
            if not nbytes:
                return cls(_buffer=bytearray())
            return cls(_buffer=mmap.mmap(file.fileno(), nbytes, access=mmap.ACCESS_COPY))

    def untyped(self):
        """Return this byte storage without a dtype conversion."""
        return self

    def __getitem__(self, key):
        """Return a byte or a view that keeps the private mapping alive."""
        return self._buffer[key]
