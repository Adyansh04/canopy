"""What a detector is asked to look for: its own list, and the words a task adds to a frame."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable


def split_entry(entry: str) -> tuple[str, str]:
    """The name an entry is published under and the phrase it is asked for with.

    An entry may be "name=phrase": the wording that best separates an object from its neighbours
    is asked for, and the short name is what gets published.
    """
    name, _, phrase = entry.strip().partition("=")
    name = name.strip()
    return name, phrase.strip() or name


def narrows(phrase: str, listed: str) -> bool:
    """Whether ``phrase`` is ``listed`` or only says more about it, as "red mug" does of "mug"."""
    words, kind = phrase.lower().split(), listed.lower().split()
    return bool(kind) and words[-len(kind) :] == kind


def phrase_pairs(entries: Iterable[str], also: Iterable[str] = ()) -> list[tuple[str, str]]:
    """(name, phrase) pairs to ask for, one per distinct phrase, in the order given.

    Args:
        entries: The detector's own list.
        also: Words to look for besides it. One that only narrows an entry of the list is left
            out: the entry finds the object, under the name the rest of the map uses.
    """
    pairs = []
    asked = set()
    for raw in entries:
        name, phrase = split_entry(str(raw))
        # The server runs a pass per phrase, so a repeated one only costs time.
        if phrase and phrase not in asked:
            asked.add(phrase)
            pairs.append((name, phrase))
    listed = [text for pair in pairs for text in pair]
    for raw in also:
        name, phrase = split_entry(str(raw))
        if phrase and phrase not in asked and not any(narrows(phrase, kind) for kind in listed):
            asked.add(phrase)
            pairs.append((name, phrase))
    return pairs
