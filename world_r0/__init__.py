"""World-R0: standalone causal V-JEPA 2.1 video encoder inference."""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["WorldR0Encoder", "VARIANTS"]

if TYPE_CHECKING:
    from .encoder import WorldR0Encoder, VARIANTS


def __getattr__(name: str):
    if name in ("WorldR0Encoder", "VARIANTS"):
        from .encoder import WorldR0Encoder, VARIANTS

        return WorldR0Encoder if name == "WorldR0Encoder" else VARIANTS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
