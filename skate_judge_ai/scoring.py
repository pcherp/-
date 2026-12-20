"""Educational jump scoring helper. Verify values against the season's ISU SOV before use."""
from dataclasses import dataclass

# Simplified 2026/27 singles jump base values used for a student prototype.
BASE_VALUES = {
    "1A": 1.10, "2A": 3.30, "3A": 8.00, "4A": 12.50,
    "1T": 0.40, "2T": 1.30, "3T": 4.20, "4T": 9.50,
    "1S": 0.40, "2S": 1.30, "3S": 4.30, "4S": 9.70,
    "1Lo": 0.50, "2Lo": 1.70, "3Lo": 4.90, "4Lo": 10.50,
    "1F": 0.50, "2F": 1.80, "3F": 5.30, "4F": 11.00,
    "1Lz": 0.60, "2Lz": 2.10, "3Lz": 5.90, "4Lz": 11.50,
}
MODIFIERS = ["clean", "q", "<", "<<", "!", "e"]

@dataclass
class JumpScore:
    jump_code: str
    modifier: str
    goe: int
    base_value: float
    goe_adjustment: float
    total: float

def score_jump(code: str, modifier: str = "clean", goe: int = 0) -> JumpScore:
    code = code.strip()
    if code not in BASE_VALUES:
        raise ValueError(f"Неизвестный код прыжка: {code}")
    if modifier not in MODIFIERS:
        raise ValueError(f"Неизвестный технический знак: {modifier}")
    if not -5 <= int(goe) <= 5:
        raise ValueError("GOE должен быть от -5 до +5")
    base = BASE_VALUES[code]
    # Educational approximation. Full SOV/GOE tables and combination rules must be added
    # before any official or competition use.
    if modifier == "<":
        base *= 0.8
    elif modifier == "<<":
        base = BASE_VALUES.get(_one_rev_less(code), base * 0.5)
    elif modifier == "e":
        base *= 0.8
    # q and ! do not alter base value in this simplified calculator.
    goe_step = base * 0.10
    adjustment = goe * goe_step
    return JumpScore(code, modifier, int(goe), round(base, 2), round(adjustment, 2), round(base + adjustment, 2))

def _one_rev_less(code: str) -> str:
    rev, jump = int(code[0]), code[1:]
    return f"{max(1, rev-1)}{jump}"
