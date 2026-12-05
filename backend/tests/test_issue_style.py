"""Banned phrases."""

from __future__ import annotations

from aidigest.issue import style


def test_banned_phrases_are_lowercase_and_listed() -> None:
    assert all(p == p.lower() for p in style.BANNED)
    for phrase in ("landscape", "game-changer", "delve", "why it matters", "revolutioniz"):
        assert phrase in style.BANNED


def test_violations_are_found_case_insensitively() -> None:
    text = (
        "This GROUNDBREAKING release will Delve into the Landscape, and it revolutionizes search."
    )
    assert style.violations(text) == ["landscape", "revolutioniz", "groundbreaking", "delve"]


def test_clean_text_has_no_violations() -> None:
    assert style.violations("Acme released Model One under Apache-2.0.") == []
    assert style.violations("") == []


def test_hyphen_style_and_line_breaks_do_not_hide_a_phrase() -> None:
    assert style.violations("a cutting edge model") == ["cutting-edge"]
    assert "game-changer" in style.violations("a game\u2011changer for users")
    assert style.violations("this highlights\nthe gap") == ["highlights the"]
    assert "game changer" in style.violations("a game  changer")
