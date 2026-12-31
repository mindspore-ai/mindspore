"""Minimal customer-owned fixture for backend-specific source selection."""

import os


class OpBuilder:
    def select_sources(self, pytorch_sources, mindspore_sources):
        backend = os.environ.get("CUSTOM_OP_BACKEND", "pytorch")
        if backend not in ("pytorch", "mindspore"):
            raise ValueError(f"Unsupported CUSTOM_OP_BACKEND: {backend!r}")
        if backend == "mindspore":
            return list(mindspore_sources)
        return list(pytorch_sources)
