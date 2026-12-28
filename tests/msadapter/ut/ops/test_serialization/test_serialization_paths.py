"""Path-like and zip-finalization regression tests for msadapter serialization."""

import tempfile
import zipfile
from pathlib import Path

import numpy as np
from mindspore import msadapter as msa


class _PathLike:
    """Minimal os.PathLike wrapper used to check path normalization."""

    def __init__(self, path):
        self._path = str(path)

    def __fspath__(self):
        return self._path


def test_load_path_with_mmap():
    """
    Feature: serialization path support.
    Description: Load a checkpoint saved with the zip format using a pathlib.Path and mmap=True.
    Expectation: The load succeeds and returns the saved tensors.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt = Path(tmp_dir) / "ckpt.pt"
        expected = np.ones(4, dtype=np.float32)
        msa.save({"w": msa.Tensor(expected)}, str(ckpt))

        loaded = msa.load(ckpt, mmap=True)

        assert np.array_equal(loaded["w"].asnumpy(), expected)


def test_save_and_load_custom_path_like():
    """
    Feature: serialization path support.
    Description: Save and load a checkpoint through a custom os.PathLike object.
    Expectation: The path-like object is normalized with os.fspath and both calls succeed.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt = _PathLike(Path(tmp_dir) / "ckpt.pt")
        expected = np.ones(2, dtype=np.float32)
        msa.save({"w": msa.Tensor(expected)}, ckpt)

        loaded = msa.load(ckpt)

        assert np.array_equal(loaded["w"].asnumpy(), expected)


def test_save_non_ascii_path_writes_valid_zip():
    """
    Feature: serialization path support.
    Description: Save a checkpoint under a directory whose name contains non-ASCII characters.
    Expectation: The written file is a valid zip archive and can be loaded back.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_dir = Path(tmp_dir) / "中文目录"
        ckpt_dir.mkdir()
        ckpt = ckpt_dir / "存档.pt"
        expected = np.ones(3, dtype=np.float32)
        msa.save({"w": msa.Tensor(expected)}, str(ckpt))

        with zipfile.ZipFile(str(ckpt)) as archive:
            assert "archive/data.pkl" in archive.namelist()
        loaded = msa.load(str(ckpt))

        assert np.array_equal(loaded["w"].asnumpy(), expected)
