"""Väljer delmodellernas vikter på bakåttestets fel före 2026 och kontrollerar dem på 2026."""
import numpy as np, pandas as pd
import modell as m
o = pd.read_parquet(m.DATA / "oos.parquet"); o = o[o.y.notna()]
a, b = o[o["T"] < "2026-01-01"], o[o["T"] >= "2026-01-01"]
ng = [(i / 10, j / 10, (10 - i - j) / 10) for i in range(11) for j in range(11 - i)]
P = lambda d: d[["A", "B", "C"]].to_numpy("float64")
fel = lambda d, w: float(np.abs(d.y.to_numpy() - P(d) @ np.array(w)).mean() * 1.11)
print("L | bäst på 2025 | bäst på 2026 | 2026: lika vikter, 2025-valet, 2026-valet | nov-dec 26: lika, 2025-valet, 2026-valet")
for L in m.LAG:
    x, y = a[a.L == L], b[b.L == L]; z = y[y["T"] >= "2026-11-01"]
    wa, wb = min(ng, key=lambda w: fel(x, w)), min(ng, key=lambda w: fel(y, w)); e = (1 / 3,) * 3
    print(L, wa, wb, [round(fel(y, w), 1) for w in (e, wa, wb)], [round(fel(z, w), 1) for w in (e, wa, wb)])
for nm, V in (("lika", None), ("förslag", {2: (.4, .2, .4), 3: (.5, .2, .3), 4: (.6, .2, .2), 5: (.7, .2, .1), 6: (.8, .1, .1), 7: (.8, .1, .1)})):
    o["M"] = m.vag(o, V)
    print("==", nm); print(m.betyg(o).T.to_string()); print(m.betyg(o[o["T"] >= "2026-11-01"]).loc[:, "M"].to_dict(), m.dygnsval(o))
