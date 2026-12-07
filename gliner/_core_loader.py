"""Loader for the optional C++17 acceleration extension (``gliner._core``).

All kernels automatically fall back to pure Python when ``gliner._core`` is not
built or when ``GLINER_DISABLE_CPP=1`` is set in the environment.
"""

from __future__ import annotations

import os

_core = None
if os.environ.get("GLINER_DISABLE_CPP", "0").strip().lower() not in {"1", "true", "yes"}:
    try:
        from . import _core as _loaded_core

        _core = _loaded_core
    except ImportError:
        _core = None

HAS_CPP_CORE: bool = _core is not None

whitespace_split_ascii = getattr(_core, "whitespace_split_ascii", None)
whitespace_split_batch = getattr(_core, "whitespace_split_batch", None)
prepare_word_mask_buffer = getattr(_core, "prepare_word_mask_buffer", None)
prepare_word_mask_lists = getattr(_core, "prepare_word_mask_lists", None)
greedy_search_spans = getattr(_core, "greedy_search_spans", None)
pack_first_fit = getattr(_core, "pack_first_fit", None)
