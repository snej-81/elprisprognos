"""Väljer delmodellernas vikter och golv på bakåttestets fel före 2026 och kontrollerar dem på 2026."""
import numpy as np, pandas as pd
import modell as m
pd.set_option("display.width", 220)
o = pd.read_parquet(m.DATA / "oos.parquet"); o = o[o.y.notna()].copy()
q = o[o["T"] >= "2026-12-05"]
for L in (2, 4, 7):
    print("== dygnssnitt öre, L =", L); print((q[q.L == L].groupby("T")[["y", "M", "A", "B", "C", "h7", "lvl14"]].mean() * 1.11).round(0).astype(int).T.to_string())
a, b, c = o["T"] < "2026-01-01", o["T"] >= "2026-01-01", o["T"] >= "2026-11-01"
def f(p, i, L): return float((o.y - p)[i & (o.L == L)].abs().mean() * 1.11)
print("golv för C (andel av 14-dygnsnivån) och tak för avvikelse från A")
for g in (0, .1, .2, .3, .4, .5):
    r = o.copy(); r["C"] = np.maximum(r.C, g * r.s); p = pd.Series(m.vag(r), r.index)
    print("golv", g, "| 2025", [round(f(p, a, L), 1) for L in m.LAG], "| 2026", [round(f(p, b, L), 1) for L in m.LAG], "| nov-dec", [round(f(p, c, L), 1) for L in m.LAG])
for g in (.3, .5, .8):
    r = o.copy(); r["C"] = r.C.clip(r.A - g * r.s, r.A + g * r.s); r["B"] = r.B.clip(r.A - g * r.s, r.A + g * r.s); p = pd.Series(m.vag(r), r.index)
    print("nära A", g, "| 2025", [round(f(p, a, L), 1) for L in m.LAG], "| 2026", [round(f(p, b, L), 1) for L in m.LAG], "| nov-dec", [round(f(p, c, L), 1) for L in m.LAG])
# krympning mot veckosnittet
for k in (.0, .1, .2, .3):
    p = pd.Series(m.vag(o), o.index) * (1 - k) + o.h7 * k
    print("mot veckosnitt", k, "| 2025", [round(f(p, a, L), 1) for L in m.LAG], "| 2026", [round(f(p, b, L), 1) for L in m.LAG], "| nov-dec", [round(f(p, c, L), 1) for L in m.LAG])
print("skevhet per månad (prognos - utfall, öre):"); o["e"] = (m.vag(o) - o.y) * 1.11
print(o.pivot_table(index=o["T"].dt.strftime("%Y-%m"), columns="L", values="e").round(0).tail(8).to_string())
