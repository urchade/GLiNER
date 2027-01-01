"""Optional C++17 extension build for GLiNER.

Compiles ``gliner._core`` when a C++17 compiler is available and falls back
gracefully to pure Python otherwise (or when ``GLINER_NO_CPP=1`` is set).
Set ``GLINER_REQUIRE_CPP=1`` (e.g. in release wheel builds) to treat a
compilation failure as an error. Automatically uses ``ccache``/``sccache`` when
available unless disabled with ``GLINER_NO_CCACHE=1`` or ``GLINER_CCACHE=0``
(or overridden via ``GLINER_COMPILER_LAUNCHER``).
"""

import os
import sys
import shutil
import warnings

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

_KNOWN_COMPILER_LAUNCHERS = frozenset({"ccache", "sccache", "distcc", "buildcache"})


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in {"1", "true", "yes"}


def _normalize_exe_name(executable: str) -> str:
    name = os.path.basename(executable).lower()
    if name.endswith(".exe"):
        name = name[:-4]
    return name


def _find_compiler_launcher() -> str | None:
    if _env_flag("GLINER_NO_CCACHE"):
        return None
    if os.environ.get("GLINER_CCACHE", "").strip().lower() in {"0", "false", "no"}:
        return None

    explicit = os.environ.get("GLINER_COMPILER_LAUNCHER", "").strip()
    if explicit:
        return shutil.which(explicit)

    candidates = ("sccache",) if sys.platform == "win32" else ("ccache", "sccache")
    for candidate in candidates:
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    return None


def _apply_compiler_launcher(compiler, launcher: str) -> None:
    launcher_name = _normalize_exe_name(launcher)
    for attr in ("compiler", "compiler_so", "compiler_cxx", "compiler_so_cxx"):
        cmd = getattr(compiler, attr, None)
        if not isinstance(cmd, list) or not cmd:
            continue
        first = _normalize_exe_name(cmd[0])
        if first in _KNOWN_COMPILER_LAUNCHERS or first == launcher_name:
            continue
        setattr(compiler, attr, [launcher, *cmd])


class OptionalBuildExt(build_ext):
    """Build C++ extensions when possible, falling back to pure Python on error."""

    def _mark_pure_if_no_extensions(self):
        if not self.distribution.has_ext_modules():
            wheel_cmd = self.distribution.command_obj.get("bdist_wheel")
            if wheel_cmd is not None:
                wheel_cmd.root_is_pure = True

    def run(self):
        self._failed_extensions = []
        require_cpp = _env_flag("GLINER_REQUIRE_CPP")
        try:
            super().run()
        except Exception as exc:
            if require_cpp:
                raise
            warnings.warn(
                f"Optional C++ extensions could not be built ({exc}); falling back to pure-Python implementations.",
                stacklevel=2,
            )
            self.extensions = []
            self.distribution.ext_modules = []
        else:
            if self._failed_extensions:
                failed = set(self._failed_extensions)
                self.extensions = [ext for ext in self.extensions if ext not in failed]
                if self.distribution.ext_modules:
                    self.distribution.ext_modules = [ext for ext in self.distribution.ext_modules if ext not in failed]
        self._mark_pure_if_no_extensions()

    def build_extensions(self):
        launcher = _find_compiler_launcher()
        if launcher:
            _apply_compiler_launcher(self.compiler, launcher)
        super().build_extensions()

    def build_extension(self, ext):
        try:
            super().build_extension(ext)
        except Exception as exc:
            if _env_flag("GLINER_REQUIRE_CPP"):
                raise
            warnings.warn(
                f"Optional C++ extension {ext.name!r} could not be compiled ({exc}); "
                "falling back to pure-Python implementations.",
                stacklevel=2,
            )
            self._failed_extensions.append(ext)


def _get_extensions():
    if _env_flag("GLINER_NO_CPP"):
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
            optional=not _env_flag("GLINER_REQUIRE_CPP"),
        )
    ]


if __name__ == "__main__":
    setup(
        ext_modules=_get_extensions(),
        cmdclass={"build_ext": OptionalBuildExt},
    )
