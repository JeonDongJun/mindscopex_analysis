"""Token-level answer format for the Qwen TSP pilot. No answer value is an input."""

from __future__ import annotations

import string
from functools import cache

HEADER = "FINAL: "
LETTERS = frozenset(string.ascii_letters)
DIGITS = frozenset(string.digits)
LABEL_CHARS = LETTERS | DIGITS | frozenset("_-")
ACCEPT = {
    "number": frozenset(("integer", "decimal", "denominator")),
    "entity": frozenset(("label",)),
    "set": frozenset(("label",)),
}


def advance(kind, state, char):
    if isinstance(state, int):
        if char != HEADER[state]:
            return None
        return "start" if state + 1 == len(HEADER) else state + 1
    if kind in ("entity", "set"):
        if state in ("start", "after_comma"):
            if char in LETTERS:
                return "label"
            return "after_space" if state == "after_comma" and char == " " else None
        if state == "after_space":
            return "label" if char in LETTERS else None
        if char in LABEL_CHARS:
            return "label"
        return "after_comma" if kind == "set" and char == "," else None
    if char in DIGITS:
        if state in ("start", "sign", "integer"):
            return "integer"
        if state in ("point", "decimal"):
            return "decimal"
        if state in ("slash", "denominator_sign", "denominator"):
            return "denominator"
    if char in "+-" and state in ("start", "slash"):
        return "sign" if state == "start" else "denominator_sign"
    if char == "." and state in ("start", "sign", "integer"):
        return "point"
    if char == "/" and state == "integer":
        return "slash"
    return None


def consume(kind, state, text):
    for char in text:
        state = advance(kind, state, char)
        if state is None:
            break
    return state


def accepts(kind, text):
    return consume(kind, 0, text) in ACCEPT[kind]


class AnswerGrammar:
    def __init__(self, tokenizer, eos, vocab_size):
        special = set(tokenizer.all_special_ids) | set(eos)
        self.eos = tuple(sorted(eos))
        self.tokens = {}
        ids = sorted(set(tokenizer.get_vocab().values()) - special)
        for start in range(0, len(ids), 8192):
            batch = [i for i in ids[start : start + 8192] if i < vocab_size]
            text = tokenizer.backend_tokenizer.decode_batch(
                [[i] for i in batch], skip_special_tokens=False
            )
            for token, value in zip(batch, text, strict=True):
                if value and value.isascii() and all(" " <= c <= "~" for c in value):
                    self.tokens[token] = value

    @cache
    def transitions(self, kind, state):
        rows = {}
        for token, text in self.tokens.items():
            next_state = consume(kind, state, text)
            if next_state is not None:
                rows[token] = next_state
        if state in ACCEPT[kind]:
            for token in self.eos:
                rows[token] = "eos"
        if not rows:
            raise ValueError(f"No legal continuation for {kind}/{state}")
        return rows

    def state(self, kind, ids):
        state = 0
        for token in ids:
            state = self.transitions(kind, state)[token]
        return state

    def verify(self, kind, ids, tokenizer):
        if self.state(kind, ids) != "eos":
            raise ValueError("Canonical answer cannot terminate under the grammar")
        text = tokenizer.decode(
            ids[:-1], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        if text != "".join(self.tokens[i] for i in ids[:-1]) or not accepts(kind, text):
            raise ValueError("The tokenizer is not compositional at canonical answer tokens")
