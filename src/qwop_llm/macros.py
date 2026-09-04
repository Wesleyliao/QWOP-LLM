"""Macro-action vocabulary: the model plans, the local layer expands.

The actor proposes a sequence of macro names; each macro deterministically
expands into `macro_slots` control slots (letters A..K mapped through
LETTER_TO_INDEX). This keeps the 100 ms execution loop exact while giving
the model a tractable, latency-tolerant planning problem: one plan of
`plan_steps` macros covers plan_steps * macro_slots of wall time.

The vocabulary is deliberately small and symmetric. DRIVE_A/DRIVE_B are the
classic alternating thigh+calf bursts; CALF_A/CALF_B are low-amplitude
trim pushes; COAST releases everything and lets momentum carry.
"""

from __future__ import annotations

from .config import LETTER_TO_INDEX

MACRO_SLOTS = 5  # keep in sync with Config.macro_slots default

MACROS: dict[str, tuple[str, ...]] = {
    "DRIVE_A": ("C", "C", "C", "K", "K"),  # qp: right thigh fwd + calf push
    "DRIVE_B": ("E", "E", "E", "K", "K"),  # wo: left thigh fwd + calf push
    "CALF_A": ("K", "I", "I", "K", "K"),   # o: right calf trim
    "CALF_B": ("K", "J", "J", "K", "K"),   # p: left calf trim
    "COAST": ("K", "K", "K", "K", "K"),    # hands off; momentum carries
}

MACRO_NAMES: tuple[str, ...] = tuple(MACROS)


def expand_macros(names: list[str] | tuple[str, ...]) -> tuple[int, ...]:
    """Expand macro names into per-slot action indices.

    Raises ValueError on unknown names; length is the caller's contract
    (the scheduler validates the expanded plan length).
    """
    indices: list[int] = []
    for name in names:
        letters = MACROS.get(name)
        if letters is None:
            raise ValueError(f"unknown macro: {name!r}")
        if len(letters) != MACRO_SLOTS:
            raise ValueError(f"macro {name!r} must cover {MACRO_SLOTS} slots")
        indices.extend(LETTER_TO_INDEX[letter] for letter in letters)
    return tuple(indices)
