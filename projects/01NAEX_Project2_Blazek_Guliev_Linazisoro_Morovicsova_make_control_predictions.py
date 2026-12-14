"""Predictions for the control test, fixed BEFORE the control runs are measured.

Model of section 6 (fitted to all hits of the main session, centre points included):
    log(rt) = operator + (A + E + L) per operator + B + J
Output: 01NAEX_Project2_Blazek_Guliev_Linazisoro_Morovicsova_control_predictions.csv, next to this script - for every
operator and control setting the predicted log time, its standard error, the residual SD of the operator in the main
session (the operators scatter differently, section 6) with its df, the predicted geometric mean in ms and the 95 %
prediction interval for the mean of 10 hits (the analysis in section 7 uses the actual number of hits).
Usage: python 01NAEX_Project2_Blazek_Guliev_Linazisoro_Morovicsova_make_control_predictions.py [main data csv]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

BASE = "01NAEX_Project2_Blazek_Guliev_Linazisoro_Morovicsova"
HERE = Path(__file__).resolve().parent
SETTINGS = {  # coded A, B, E, J, L (as in the control plan)
    "S1": (1, -1, -1, 1, -1), "S2": (0, 0, 1, 1, -1), "S3": (-1, 1, 1, -1, 1), "C": (0, 0, -1, -1, -1)}
LEVELS = {"xE": ("shape", "circle", "star"), "xJ": ("warning", "none", "beep"),
          "xL": ("hand", "dominant", "nondominant")}
OPERATORS = ["OP1", "OP2", "OP3", "OP4"]

d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else HERE / f"{BASE}.csv")
d = d[(d["stage"] == "design") & (d["outcome"] == "hit")].drop(columns=list("ABCDEFGHJKL"))
d["operator"] = (d["participant"].astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
                 .str.replace(r"^(OPERATOR|OP)?([1-4])$", r"OP\2", regex=True))
assert set(d["operator"]) == set(OPERATORS), set(d["operator"])
d["log_rt"] = np.log(d["rt_ms"])
d["xA"], d["xB"] = (d["size"] - 45) / 15, (d["distance"] - 175) / 75
for x, (col, low, high) in LEVELS.items():
    d[x] = d[col].map({low: -1, high: 1})
final = smf.ols("log_rt ~ C(operator) * (xA + xE + xL) + xB + xJ", data=d).fit()
# residual SD of each operator; each operator gets its share of the residual df (as in section 6)
df_op = d.groupby("operator").size() * final.df_resid / final.nobs
sigma_op = np.sqrt((final.resid ** 2).groupby(d["operator"]).sum() / df_op)

rows = [dict(operator=op, setting=s, xA=a, xB=b, xE=e, xJ=j, xL=l)
        for op in OPERATORS for s, (a, b, e, j, l) in SETTINGS.items()]
new = pd.DataFrame(rows)
pred = final.get_prediction(new).summary_frame()
new["pred_log"], new["se_fit"] = pred["mean"].to_numpy(), pred["mean_se"].to_numpy()
new["sigma"], new["df"] = new["operator"].map(sigma_op), new["operator"].map(df_op)
new["pred_ms"] = np.exp(new["pred_log"])
half = stats.t.ppf(0.975, new["df"]) * np.sqrt(new["se_fit"] ** 2 + new["sigma"] ** 2 / 10)
new["pi10_low_ms"], new["pi10_high_ms"] = np.exp(new["pred_log"] - half), np.exp(new["pred_log"] + half)
with open(HERE / f"{BASE}_control_predictions.csv", "w") as f:
    f.write("# 01NAEX Project 2 - control test predictions, fixed before the control runs were measured\n"
            "# model of section 6: log(rt) = operator + (A + E + L) per operator + B + J, main session, "
            f"{int(final.nobs)} hits\n# sigma, df = residual SD of the operator in the main session and its df\n"
            "# pi10 = 95 % prediction interval for the geometric mean of 10 hits (section 7 uses the actual number)\n")
    new.round(6).to_csv(f, index=False)
print(new[["operator", "setting", "pred_ms", "sigma", "pi10_low_ms", "pi10_high_ms"]].round(3).to_string(index=False))
