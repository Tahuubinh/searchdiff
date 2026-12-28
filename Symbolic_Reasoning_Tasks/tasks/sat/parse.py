from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

MASK_TOKENS = {"[MASK]", "<mask>"}

@dataclass(frozen=True)
class Literal:
    var: int          # 1..n_vars
    neg: bool         # True means (not)x_var

@dataclass(frozen=True)
class SatState:
    clauses: List[List[Literal]]
    assignment: Dict[int, Optional[int]]    # var -> 0/1/None (unknown)
    raw_left: str
    raw_right: str


def _strip_special(text: str) -> str:
    for tok in ("[EOS]", "<eos>", "[BOS]", "<bos>", "[PAD]", "<pad>"):
        text = text.replace(tok, "")
    return text.strip()


def _split_sep(text: str) -> Tuple[str, str]:
    if "[SEP]" in text:
        left, right = text.split("[SEP]", 1)
        return left.strip(), right.strip()
    return "", text.strip()


#lookup table for var index to letter
def _letter_vars(n_vars: int) -> Dict[str, int]:
    """
    Letters encode NEGATIVE literals by position:
      b -> ¬x1, c -> ¬x2, ..., (b + (n_vars-1)) -> ¬x_n_vars
    Supports n_vars up to 25 (b..z), but 3sat 7 as done here uses b - h.
    """
    letters = "bcdefghijklmnopqrstuvwxyz"  # start at b as decided by 3sat7 application
    if n_vars > len(letters):
        raise ValueError(f"n_vars={n_vars} too large for letter encoding (max {len(letters)}).")
    return {ch: i for i, ch in enumerate(letters[:n_vars], start=1)}

# Gets unified representation for int input and char input, like 3 and b (-1)
def _parse_lit_token(tok: str, n_vars: int) -> Optional[Literal]:
    tok = tok.strip()
    if not tok or tok in MASK_TOKENS or tok == "0":
        return None

    # numeric (optionally signed) -> literal
    if tok.lstrip("-").isdigit():
        v = int(tok)
        if v == 0:
            return None
        av = abs(v)
        if 1 <= av <= n_vars:
            return Literal(var=av, neg=(v < 0))
        return None

    # letter token -> NEGATIVE by default ("g" means (not)x6 for n_vars>=6)
    # if it ever appears as "-g", treat as flipped polarity (i.e., x6)
    letter_vars = _letter_vars(n_vars)

    flip = tok.startswith("-")
    core = tok[1:] if flip else tok
    if core in letter_vars:
        v = letter_vars[core]
        # core in map already implies 1..n_vars
        neg = not flip  # default True; flipped means False
        return Literal(var=v, neg=neg)

    return None


def _parse_formula(left: str, n_vars: int) -> List[List[Literal]]:
    clauses: List[List[Literal]] = []
    for c in (x.strip() for x in left.split("/") if x.strip()):
        lits: List[Literal] = []
        for t in (z.strip() for z in c.split(",") if z.strip()):
            lit = _parse_lit_token(t, n_vars=n_vars)
            if lit is not None:
                lits.append(lit)
        if lits:
            clauses.append(lits)
    return clauses


def _parse_assignment(right: str, n_vars: int) -> Dict[int, Optional[int]]:
    """
    Handles both formats:
      (A) position-based length-n_vars vector as represented in datasete.g. "b,2,d,4,5,g,h"
          where position i is variable x_i, token == str(i)  -> x_i = 1, token == letter mapping to i (b..)-> x_i = 0

      (B) literal-list fallback e.g. "1,2,3,4,5,6,-7"
    """
    asn: Dict[int, Optional[int]] = {i: None for i in range(1, n_vars + 1)}
    toks = [x.strip() for x in right.split(",") if x.strip()]

    letter_vars = _letter_vars(n_vars)

    # (A) position-based as represented in dataset
    if len(toks) >= n_vars:
        toks = toks[:n_vars]
        for i, tok in enumerate(toks, start=1):
            if tok in MASK_TOKENS or tok == "0":
                continue

            # positive value for this position
            if tok == str(i):
                asn[i] = 1
                continue

            # negative token for this position (letters)
            if tok in letter_vars and letter_vars[tok] == i:
                asn[i] = 0
                continue

            # optional explicit flips, not present in dataset but to be more robust
            if tok == f"-{i}":
                asn[i] = 0
                continue
            if tok.startswith("-"):
                core = tok[1:]
                if core in letter_vars and letter_vars[core] == i:
                    asn[i] = 1
                    continue

        return asn

    # (B) fallback for literal-list assignments (should not occur)
    for tok in toks:
        lit = _parse_lit_token(tok, n_vars=n_vars)
        if lit is None:
            continue
        asn[lit.var] = 0 if lit.neg else 1
    return asn


#Entry point
def parse_sat(text: str, n_vars: int = 7) -> SatState:
    text = _strip_special(text)
    left, right = _split_sep(text)
    clauses = _parse_formula(left, n_vars=n_vars)
    assignment = _parse_assignment(right, n_vars=n_vars)
    return SatState(clauses=clauses, assignment=assignment, raw_left=left, raw_right=right)
