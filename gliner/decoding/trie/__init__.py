from ...utils import is_module_available

__all__ = ["LabelsTrie"]


def _load_labels_trie():
    if is_module_available("pyximport"):
        import pyximport  # type: ignore  # noqa: PLC0415

        pyximport.install()  # type: ignore
        try:
            from gliner.decoding.trie.labels_trie import LabelsTrie  # noqa: PLC0415

            return LabelsTrie
        except ImportError:
            from .python_labels_trie import LabelsTrie  # noqa: PLC0415

            return LabelsTrie

    from .python_labels_trie import LabelsTrie  # noqa: PLC0415

    return LabelsTrie


def __getattr__(name: str):
    if name == "LabelsTrie":
        cls = _load_labels_trie()
        globals()["LabelsTrie"] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
