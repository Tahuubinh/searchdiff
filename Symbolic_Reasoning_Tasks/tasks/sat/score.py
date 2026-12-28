from __future__ import annotations
from typing import Optional, Tuple

from tasks.sat.parse import SatState, Literal


#Retuns the value of the literal (True, False, None)
def _eval_literal(lit: Literal, assignment: dict[int, Optional[int]]) -> Optional[bool]:
    v = assignment.get(lit.var, None)
    if v is None:
        return None
    return (v == 0) if lit.neg else (v == 1)


#evaluates clause, in clause just 1 literal needs to be true, returns sat if thats the case, violated if not or undecided if not known or determined yet. this shouldnt happen
def clause_status(clause: list[Literal], assignment: dict[int, Optional[int]]) -> str:
    any_unknown = False
    for lit in clause:
        val = _eval_literal(lit, assignment)
        if val is True:
            return "satisfied"
        if val is None:
            any_unknown = True

    return "undecided" if any_unknown else "violated"

# Counts violating clauses
def sat_violation_count(st: SatState) -> int:
    v = 0
    for c in st.clauses:
        if clause_status(c, st.assignment) == "violated":
            v += 1
    return v


# Counts satisfied clauses
def sat_satisfied_count(st: SatState) -> int:
    s = 0
    for c in st.clauses:
        if clause_status(c, st.assignment) == "satisfied":
            s += 1
    return s


# Counts undecided clauses
def sat_undecided_count(st: SatState) -> int:
    u = 0
    for c in st.clauses:
        if clause_status(c, st.assignment) == "undecided":
            u += 1
    return u


# Pure score without penalizing undecided-unassigned.
# def sat_violation_score(st: SatState) -> int:
#     """
#     Raw penalty score (LOWER is better): just the number of violated clauses.
#     """
#     return sat_violation_count(st)

# Penalty score, lower is better. Primary goal: minimize violated clauses, Secondary: reduce undecided clauses (und) 
def sat_violation_score(st: SatState) -> int:
    vio = sat_violation_count(st)
    und = sat_undecided_count(st)
    unassigned = sum(v is None for v in st.assignment.values())
    UNASSIGNED_W = 1000
    UNDECIDED_W = 1

    return vio + UNDECIDED_W * und + UNASSIGNED_W * unassigned


# Returns tuple (satisfied, violated, undecided) for debugging
def sat_clause_stats(st: SatState) -> Tuple[int, int, int]:
    sat = sat_satisfied_count(st)
    vio = sat_violation_count(st)
    und = sat_undecided_count(st)
    return sat, vio, und
