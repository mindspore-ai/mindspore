"""Fixture Builder for the independent Add extension."""

from builder import OpBuilder


class AddCustomOpBuilder(OpBuilder):
    def sources(self):
        return self.select_sources(
            ["csrc/add_custom.cpp"],
            ["csrc/mindspore/add_custom.cpp"],
        )
