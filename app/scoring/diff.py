"""Deterministic line-by-line visual diff builder for Path B (Bonus B4)."""

from __future__ import annotations

import difflib

from app.schemas import DiffLine


def compute_visual_diff(original_text: str, optimized_text: str, max_lines: int = 300) -> list[DiffLine]:
    """Compute a clean inline diff comparing original CV text vs optimized CV text."""
    orig_lines = [line.strip() for line in (original_text or "").splitlines() if line.strip()]
    opt_lines = [line.strip() for line in (optimized_text or "").splitlines() if line.strip()]

    matcher = difflib.SequenceMatcher(a=orig_lines, b=opt_lines)
    diff: list[DiffLine] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for line in orig_lines[i1:i2]:
                diff.append(DiffLine(kind="equal", text=line))
        elif tag == "delete":
            for line in orig_lines[i1:i2]:
                diff.append(DiffLine(kind="remove", text=line))
        elif tag == "insert":
            for line in opt_lines[j1:j2]:
                diff.append(DiffLine(kind="add", text=line))
        elif tag == "replace":
            for line in orig_lines[i1:i2]:
                diff.append(DiffLine(kind="remove", text=line))
            for line in opt_lines[j1:j2]:
                diff.append(DiffLine(kind="add", text=line))
        if len(diff) >= max_lines:
            diff = diff[:max_lines]
            break

    return diff
