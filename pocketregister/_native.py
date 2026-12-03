"""Typed boundary to the PocketRegister C++ extension."""

from __future__ import annotations

try:
    from . import _core
except ImportError as exc:  # pragma: no cover - build/install boundary.
    raise ImportError(
        "PocketRegister requires its C++ core; rebuild the package"
    ) from exc

if getattr(_core, "NATIVE_API_VERSION", None) != 5:
    raise ImportError(
        "PocketRegister C++ core is incompatible; rebuild the package"
    )
