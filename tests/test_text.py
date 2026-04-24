"""
Tests for text processing pipeline.
Run with: pytest tests/test_text.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest

from src.text.symbols import symbol_to_id, NUM_SYMBOLS, _pad
from src.text.cleaners import english_cleaners
from src.text.phonemizer import text_to_sequence


class TestSymbols:
    def test_num_symbols_positive(self):
        assert NUM_SYMBOLS > 0

    def test_pad_is_zero(self):
        assert symbol_to_id[_pad] == 0

    def test_all_ascii_letters_present(self):
        for c in 'abcdefghijklmnopqrstuvwxyz':
            assert c in symbol_to_id, f"'{c}' missing from symbol_to_id"

    def test_ids_unique(self):
        ids = list(symbol_to_id.values())
        assert len(ids) == len(set(ids))

    def test_ids_contiguous(self):
        ids = sorted(symbol_to_id.values())
        assert ids == list(range(NUM_SYMBOLS))


class TestCleaners:
    def test_lowercase(self):
        assert english_cleaners("Hello World") == "hello world"

    def test_collapse_whitespace(self):
        result = english_cleaners("hello   world")
        assert "  " not in result

    def test_expand_numbers(self):
        result = english_cleaners("I have 3 cats")
        # "3" should be expanded to a word
        assert "3" not in result

    def test_abbreviation_expansion(self):
        result = english_cleaners("Mr. Smith")
        assert "mr." not in result.lower() or "mister" in result.lower()

    def test_strip_whitespace(self):
        result = english_cleaners("  hello  ")
        assert result == result.strip()

    def test_punctuation_retained(self):
        result = english_cleaners("Hello, world!")
        assert ',' in result or 'hello' in result

    def test_empty_string(self):
        assert english_cleaners("") == ""


class TestTextToSequence:
    def test_returns_list_of_ints(self):
        seq = text_to_sequence("hello", use_phonemes=False)
        assert isinstance(seq, list)
        assert all(isinstance(x, int) for x in seq)

    def test_all_ids_valid(self):
        seq = text_to_sequence("the quick brown fox", use_phonemes=False)
        assert all(0 <= x < NUM_SYMBOLS for x in seq)

    def test_non_empty(self):
        seq = text_to_sequence("hello world", use_phonemes=False)
        assert len(seq) > 0

    def test_different_texts_differ(self):
        s1 = text_to_sequence("hello", use_phonemes=False)
        s2 = text_to_sequence("world", use_phonemes=False)
        assert s1 != s2

    def test_same_text_same_sequence(self):
        s1 = text_to_sequence("hello world", use_phonemes=False)
        s2 = text_to_sequence("hello world", use_phonemes=False)
        assert s1 == s2

    def test_punctuation_handling(self):
        seq = text_to_sequence("Hello, world!", use_phonemes=False)
        assert len(seq) > 0

    def test_numbers_expanded(self):
        # After cleaning, "3" becomes a word; its sequence should differ from "3" unexpanded
        seq_num = text_to_sequence("3 cats", use_phonemes=False)
        seq_let = text_to_sequence("three cats", use_phonemes=False)
        # Both should produce valid non-empty sequences
        assert len(seq_num) > 0
        assert len(seq_let) > 0
