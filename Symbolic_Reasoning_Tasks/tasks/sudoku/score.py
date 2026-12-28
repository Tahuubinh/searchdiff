from __future__ import annotations
from typing import Iterable
from .parse import SudokuState

def sudoku_violation_score(state: SudokuState) -> float:
    """
    Takes in a sudokuState and outputs the violation score (lower is better here)
    Violations are duplicates at the row, column, and 3x3 box regions. This does not penalize blanks
    """
    # sanity check
    g = state.grid
    if len(g) != 81:
        raise ValueError(f"Expected grid length 81, got {len(g)}")

    vals = [ord(ch) - 48 for ch in g]  # char to int
    if any(v < 0 or v > 9 for v in vals):
        raise ValueError("Grid contains non-digit characters (expected '0'..'9').")

    # Count violations per 'unit' where a unit is eiter a row, column, or 3x3 box
    def unit_violation_count(unit: Iterable[int]) -> int:
        counts = [0] * 10
        for v in unit:
            # blanks dont count as conflict
            if v != 0:
                counts[v] += 1
        return sum(c - 1 for c in counts[1:] if c > 1)

    violations = 0

    # Sum over rows
    for r in range(9):
        start = r * 9
        violations += unit_violation_count(vals[start:start + 9])

    # sum over columns
    for c in range(9):
        violations += unit_violation_count(vals[c::9])

    # sum over 3x3 units
    for br in range(3):
        for bc in range(3):
            box = []
            r0 = br * 3
            c0 = bc * 3
            for dr in range(3):
                for dc in range(3):
                    idx = (r0 + dr) * 9 + (c0 + dc)
                    box.append(vals[idx])
            violations += unit_violation_count(box)

    return float(violations)


def sudoku_violation_count(state: SudokuState) -> int:
    return int(sudoku_violation_score(state))
