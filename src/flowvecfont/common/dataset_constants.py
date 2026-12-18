"""Dataset codepoint set constants ported from ``hrothgar.dataset_constants``.

Uses ``torchfont.glyphsets.get_glyphset_codepoints`` so no external
``glyphsets`` package is required.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from torchfont.glyphsets import get_glyphset_codepoints

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

_SPACE = 0x0020
_COMBINING_START = 0x0300
_COMBINING_END = 0x036F
_RUPEE = 0x20B9


def _without_combining(codepoints: Iterable[int]) -> list[int]:
    return [
        x for x in codepoints if not (_COMBINING_START <= x <= _COMBINING_END)
    ]


def _glyphset_codepoints(glyphset_name: str) -> list[int]:
    """Codepoints in a named Google Fonts glyphset, minus space."""
    codepoints = get_glyphset_codepoints(glyphset_name)
    return [x for x in codepoints if x != _SPACE]


LATIN_CORE: list[int] = sorted(
    {*_without_combining(_glyphset_codepoints("GF_Latin_Core")), _RUPEE}
)

LATIN_KERNEL: list[int] = sorted(
    set(_without_combining(_glyphset_codepoints("GF_Latin_Kernel")))
)

LGC_ALL: list[int] = sorted(
    set(
        _without_combining(
            _glyphset_codepoints("GF_Latin_Core")
            + _glyphset_codepoints("GF_Latin_Plus")
            + _glyphset_codepoints("GF_Latin_African")
            + _glyphset_codepoints("GF_Cyrillic_Core")
            + _glyphset_codepoints("GF_Greek_Core")
        )
    )
)

CAPS_ONLY: list[int] = [ord(x) for x in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789$₹"]
UCLC_ONLY: list[int] = [
    ord(x)
    for x in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789$₹"
]
LATIN_BASIC: list[int] = [
    ord(x)
    for x in (
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "0123456789£$%&@₹¢¥?þß€ÆŒæœØø~#/*¤;"
    )
]

CODEPOINT_SETS: dict[str, list[int]] = {
    "LATIN_BASIC": LATIN_BASIC,
    "LATIN_CORE": LATIN_CORE,
    "LATIN_KERNEL": LATIN_KERNEL,
    "LGC_ALL": LGC_ALL,
    "CAPS_ONLY": CAPS_ONLY,
    "UCLC_ONLY": UCLC_ONLY,
}


def resolve_codepoints(
    spec: str | Sequence[int] | None,
) -> list[int] | None:
    """Resolve a codepoint set name or explicit sequence of codepoints."""
    if spec is None:
        return None
    if isinstance(spec, str):
        key = spec.strip().upper()
        if key not in CODEPOINT_SETS:
            valid = ", ".join(sorted(CODEPOINT_SETS))
            msg = f"Unknown codepoint set {spec!r}; choose from: {valid}"
            raise ValueError(msg)
        return list(CODEPOINT_SETS[key])
    return [int(cp) for cp in spec]


__all__ = [
    "CAPS_ONLY",
    "CODEPOINT_SETS",
    "LATIN_BASIC",
    "LATIN_CORE",
    "LATIN_KERNEL",
    "LGC_ALL",
    "UCLC_ONLY",
    "resolve_codepoints",
]
