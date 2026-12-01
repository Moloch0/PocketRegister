"""Typed boundary to the PocketRegister C++ extension."""

from __future__ import annotations

try:
    from . import _core
except ImportError:  # pragma: no cover - depends on whether the extension is built.
    _core = None


def available() -> bool:
    return _core is not None


def require() -> None:
    if _core is None:
        raise RuntimeError(
            "the PocketRegister C++ core is unavailable; build the package "
            "with the configured C++ toolchain"
        )


__all__ = ["available", "require"]
