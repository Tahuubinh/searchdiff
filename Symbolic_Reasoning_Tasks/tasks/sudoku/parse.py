from __future__ import annotations
from dataclasses import dataclass
import re
from typing import Optional

MASK_TOKENS = {"[MASK]", "<mask>"}

def _strip_special(text: str) -> str:
    # remove eos and bos if present in predicted sequence. I notice EOS is present, need to remove for scoring
    text = text.replace("[EOS]", "").replace("<eos>", "")
    text = text.replace("[BOS]", "").replace("<bos>", "")
    return text.strip()

def _extract_after_sep(text: str) -> str:
    # Format is puzzle_input[SEP]Predicted_Sol. Here we seperate based on the [SEP]
    if "[SEP]" in text:
        return text.split("[SEP]", 1)[1]
    return text

def _mask_to_zero(s: str) -> str:
    # if [MASK] is predicted, replace with "0" 
    for tok in MASK_TOKENS:
        s = s.replace(tok, "0")
    return s

def _keep_digits(s: str) -> str:
    # keep only digits 0-9, for cleaneness
    return "".join(ch for ch in s if ch.isdigit())

@dataclass
class SudokuState:
    givens: Optional[str]   # 81-char string of digits; "0" = blank; can be None
    grid: str              # 81-char string of digits; "0" = blank... The models discrete prediction

def parse_sudoku(text: str) -> SudokuState:
    """
    Accepts either:
      - "PUZZLE[SEP]CANDIDATE" where each side contains digits
      - just "CANDIDATE"
    Returns strings of length 81 for grid (and givens if present).
    """
    text = _strip_special(text)

    givens = None
    if "[SEP]" in text:
        left, right = text.split("[SEP]", 1)
        left = _keep_digits(_mask_to_zero(_strip_special(left)))
        right = _keep_digits(_mask_to_zero(_strip_special(right)))
        givens = left[:81].ljust(81, "0")
        grid = right[:81].ljust(81, "0")
    else:
        right = _keep_digits(_mask_to_zero(_extract_after_sep(text)))
        grid = right[:81].ljust(81, "0")

    return SudokuState(givens=givens, grid=grid)
