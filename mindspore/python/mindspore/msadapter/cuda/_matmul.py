"""Torch-compatible ``npu.matmul`` precision switches.

``torch.npu.matmul.allow_hf32`` is mapped to the MindSpore Ascend FP32->HF32
configuration read by the PyNative aclnn path.  ``allow_tf32`` is a CUDA-only
name that torch_npu does not expose, so it is not provided.  Assignment is
authoritative and repeatable like the torch attribute.  Assigning the value
already in effect leaves the backend untouched, so it does not mark the
one-shot public configuration as used.  Overriding a different explicit value
logs a warning and then applies the assignment; afterwards
``op_precision.matmul_allow_hf32`` rejects a different value.  The kernel path
caches the setting on first use, so callers should set it before the first
Matmul.

``allow_bf16_reduced_precision_reduction`` is exposed as a writable
torch-compatible bool with the torch default (``True``).  MindSpore has no
separate backend control for it, so it changes no kernel precision.
"""

import logging

logger = logging.getLogger(__name__)

try:
    # CPU-only builds do not register the Ascend precision binding.
    from mindspore._c_expression import AscendOpPrecisionConf as _AscendOpPrecisionConf
except ImportError:  # pragma: no cover - depends on the build target
    _AscendOpPrecisionConf = None

_DEFAULT_BF16_REDUCED_PRECISION_REDUCTION = True


def _as_switch(value, name):
    """Return a bool for a torch-style switch; accept ``bool`` and ``0``/``1``."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise TypeError(f"For 'torch.npu.matmul.{name}', the value must be a bool or 0/1, "
                    f"but got {type(value).__name__}.")


class _allowHF32Matmul:
    """Object exposed as ``torch.npu.matmul``.

    ``allow_hf32`` reads and writes the Ascend HF32 configuration directly, so
    the attribute is mutable like the torch_npu switch.  The public Python
    helper ``op_precision.matmul_allow_hf32`` rejects a second effective write,
    which the torch frontend must not inherit.  Writes that do not change the
    effective value are skipped, and an override of a different explicit value
    is logged before it is applied.
    """

    def __init__(self):
        self._allow_hf32_without_binding = False
        self._last_written_hf32 = None
        self._allow_bf16_reduced_precision_reduction = _DEFAULT_BF16_REDUCED_PRECISION_REDUCTION

    @property
    def allow_hf32(self):
        """Whether FP32 Matmul may be downcast to HF32. Default ``False``."""
        precision_conf = self._precision_conf()
        if precision_conf is None:
            return self._allow_hf32_without_binding
        return precision_conf.matmul_allow_hf32() == "1"

    @allow_hf32.setter
    def allow_hf32(self, value):
        enabled = _as_switch(value, "allow_hf32")
        precision_conf = self._precision_conf()
        if precision_conf is None:
            self._allow_hf32_without_binding = enabled
            return
        encoded = "1" if enabled else "0"
        current = precision_conf.matmul_allow_hf32()
        if (current == "1") == enabled:
            # Keep the public one-shot configuration unused for a no-op write.
            return
        if current and current != self._last_written_hf32:
            logger.warning(
                "torch.npu.matmul.allow_hf32=%s overrides the explicit Ascend Matmul HF32 "
                "setting %r; op_precision.matmul_allow_hf32() will reject a different value "
                "afterwards.", enabled, current)
        precision_conf.set_matmul_allow_hf32(encoded)
        self._last_written_hf32 = encoded

    @property
    def allow_bf16_reduced_precision_reduction(self):
        """Torch-compatible BF16 reduction switch; no MindSpore backend effect."""
        return self._allow_bf16_reduced_precision_reduction

    @allow_bf16_reduced_precision_reduction.setter
    def allow_bf16_reduced_precision_reduction(self, value):
        self._allow_bf16_reduced_precision_reduction = _as_switch(
            value, "allow_bf16_reduced_precision_reduction")

    @staticmethod
    def _precision_conf():
        if _AscendOpPrecisionConf is None:
            return None
        return _AscendOpPrecisionConf.get_instance()


matmul = _allowHF32Matmul()
