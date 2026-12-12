"""Optional C++17 extension build for GLiNER.

Compiles ``gliner._core`` when a C++17 compiler is available and falls back
gracefully to pure Python otherwise (or when ``GLINER_NO_CPP=1`` is set).
"""

import os
import sys
import warnings

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class OptionalBuildExt(build_ext):
    """Build C++ extensions when possible, falling back to pure Python on error."""

    def build_extension(self, ext):
        try:
            super().build_extension(ext)
        except Exception as exc:
            warnings.warn(
                f"Optional C++ extension {ext.name!r} could not be compiled ({exc}); "
                "falling back to pure-Python implementations.",
                stacklevel=2,
            )


def _get_extensions():
    if os.environ.get("GLINER_NO_CPP", "0").strip().lower() in {"1", "true", "yes"}:
        return []

    if sys.platform == "win32":
        compile_args = ["/O2", "/std:c++17"]
    else:
        compile_args = ["-O3", "-std=c++17", "-fvisibility=hidden"]

    return [
        Extension(
            "gliner._core",
            sources=["gliner/csrc/_core.cpp"],
            language="c++",
            extra_compile_args=compile_args,
            optional=True,
        )
    ]


setup(
    ext_modules=_get_extensions(),
    cmdclass={"build_ext": OptionalBuildExt},
)
