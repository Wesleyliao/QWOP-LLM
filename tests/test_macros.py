"""Macro vocabulary: every macro expands to valid per-slot indices."""

import pytest

from qwop_llm.config import ACTION_KEYS, LETTER_TO_INDEX
from qwop_llm.macros import MACRO_NAMES, MACRO_SLOTS, expand_macros


def test_all_macros_cover_macro_slots():
    from qwop_llm.macros import MACROS
    for name, letters in MACROS.items():
        assert len(letters) == MACRO_SLOTS, name


def test_all_letters_are_valid():
    from qwop_llm.macros import MACROS
    for name, letters in MACROS.items():
        for letter in letters:
            assert letter in LETTER_TO_INDEX, (name, letter)


def test_expand_maps_to_indices():
    assert expand_macros(["COAST"]) == tuple(LETTER_TO_INDEX["K"] for _ in range(5))
    assert expand_macros(["DRIVE_A", "DRIVE_B"])[0] == LETTER_TO_INDEX["C"]
    assert expand_macros(["DRIVE_B"])[0] == LETTER_TO_INDEX["E"]


def test_expand_length_matches():
    assert len(expand_macros(["DRIVE_A"] * 10)) == 50


def test_unknown_macro_raises():
    with pytest.raises(ValueError):
        expand_macros(["MOONWALK"])


def test_expanded_indices_are_in_action_space():
    indices = expand_macros(list(MACRO_NAMES))
    assert all(0 <= i < len(ACTION_KEYS) for i in indices)
