"""Control test plan: new runs, measured after the model of section 6 was fixed, to check its predictions.

Settings (factors not in the model at the centre-point levels: foreperiod 3.25 s, blink 2 Hz, black target,
white background, no sound, blue START; fixed factors as in the main session):
  S1  optimum       size 60 px, distance 100 px, circle, warning beep, dominant hand    (required)
  S2  interpolation size 45 px, distance 175 px, star,   warning beep, dominant hand    (never measured)
  S3  slowest       size 30 px, distance 250 px, star,   no warning,   nondominant hand (far end of the range)
  C   centre point  size 45 px, distance 175 px, circle, no warning,   dominant hand    (as in the main session)

Per operator (block OP1..OP4): S1, S2, S3 x 12 runs + C x 4 runs = 40 runs (about 4-5 minutes).
12 runs per setting so that 10 hits remain even after two misses (requirement: >= 10 runs per setting and
operator). C repeats the centre points of the main session, a setting measured before; with 4 runs it is a
check, not the reference for the level of the session (section 7 estimates the level of each cell from the
operator's other settings).

Numeric factors in coded units (the app maps them by the level table of the main study), categorical by
app codes. Order within each block randomized with fixed seeds: keep 'shuffle' OFF.

Output: 01NAEX_Project2_Blazek_Guliev_Linazisoro_Morovicsova_control_plan.csv, next to this script - custom plan
for the app, 4 x 40 = 160 runs.
"""
from pathlib import Path
import pandas as pd

OUT = Path(__file__).resolve().parent / "01NAEX_Project2_Blazek_Guliev_Linazisoro_Morovicsova_control_plan.csv"

LETTERS = list("ABCDEFGHJKL")
APP_COLUMNS = ["size", "distance", "foreperiod", "contrast", "blink_hz", "bg_blink_hz", "distractors", "volume",
               "noise", "start_size", "shape", "fill", "color", "background", "sound", "warning", "cursor",
               "outline", "start_color", "title", "feedback", "hand", "device", "posture"]
# fixed factors as recorded in the main session (volume 0 = 70 %, as in the data of the main session)
FIXED = {"contrast": 1, "bg_blink_hz": -1, "distractors": -1, "volume": 0, "noise": -1, "start_size": 0,
         "fill": "solid", "cursor": "cross", "outline": "shown", "title": "none", "feedback": "rt",
         "device": "touchpad", "posture": "sitting"}
# setting: (center, coded A, B, E, J, L, runs); C, D, F, G, H, K stay at the centre-point levels
SETTINGS = {
    "S1": (0, 1, -1, -1, 1, -1, 12),
    "S2": (0, 0, 0, 1, 1, -1, 12),
    "S3": (0, -1, 1, 1, -1, 1, 12),
    "C": (1, 0, 0, -1, -1, -1, 4),
}
CATEGORICAL = {"E": ("shape", "circle", "star"), "F": ("color", "black", "red"),
               "G": ("background", "white", "blue"), "H": ("sound", "none", "shouts"),
               "J": ("warning", "none", "beep"), "K": ("start_color", "blue", "gray"),
               "L": ("hand", "dominant", "nondominant")}
SEEDS = {"OP1": 20261231, "OP2": 20261232, "OP3": 20261233, "OP4": 20261234}

HEADER = """# 01NAEX Project 2 - CONTROL TEST, custom plan for the reaction time app; numeric factors in coded units
# use the SAME app settings (level table) as in the main study: size -1/0/+1 = 30/45/60 px,
#   distance 100/175/250 px, foreperiod 2.5/3.25/4 s, blink_hz 0/2/4 Hz, volume 0 = 70 %
# S1 optimum: 60 px, 100 px, circle, beep, dominant | S2: 45 px, 175 px, star, beep, dominant
# S3: 30 px, 250 px, star, no warning, nondominant | C (center = 1): 45 px, 175 px, circle, no warning, dominant
# other factors: foreperiod 3.25 s, blink 2 Hz, black, white, no sound, blue START, touchpad, sitting
# per operator (block OP1..OP4): S1, S2, S3 x 12 runs + C x 4 runs = 40 runs; std_order 1-4 = S1, S2, S3, C
# order within each block already randomized (seeds 20261231..20261234): keep 'shuffle' OFF
# participant code exactly OP1 / OP2 / OP3 / OP4; store the downloaded data with stage = control
"""


def one_block():
    rows = []
    for std, (setting, (center, a, b, e, j, l, n)) in enumerate(SETTINGS.items(), start=1):
        for rep in range(1, n + 1):
            x = {L: (0 if L in "ABCD" else -1) for L in LETTERS} | {"A": a, "B": b, "E": e, "J": j, "L": l}
            rows.append(dict(std_order=std, replicate=rep, center=center, setting=setting, **x))
    blk = pd.DataFrame(rows)
    blk["size"], blk["distance"], blk["foreperiod"], blk["blink_hz"] = blk["A"], blk["B"], blk["C"], blk["D"]
    for L, (col, low, high) in CATEGORICAL.items():
        blk[col] = blk[L].map({-1: low, 1: high})
    for col, val in FIXED.items():
        blk[col] = val
    return blk


if __name__ == "__main__":
    base = one_block()
    blocks = []
    for op, seed in SEEDS.items():
        b = base.sample(frac=1, random_state=seed).reset_index(drop=True)
        b.insert(3, "block", op)
        blocks.append(b)
    plan = pd.concat(blocks, ignore_index=True)
    plan.insert(0, "run", range(1, len(plan) + 1))
    with open(OUT, "w") as f:
        f.write(HEADER)
        plan[["run", "std_order", "replicate", "center", "block", "setting"] + LETTERS + APP_COLUMNS].to_csv(
            f, index=False)
    print(pd.crosstab(plan.block, plan.setting, margins=True))
