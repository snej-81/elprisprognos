"""Provar vikter som anpassas efter hur delmodellerna (och veckosnittet H) har träffat den senaste tiden."""
import numpy as np, pandas as pd
import modell as m
o = pd.read_parquet(m.DATA / "oos.parquet"); o = o[o.y.notna()].sort_values(["L", "D", "h"]).reset_index(drop=True)
G = np.array([(i, j, k, 10 - i - j - k) for i in range(11) for j in range(11 - i) for k in range(11 - i - j)]) / 10
G = G[G[:, 3] <= .5]
per = {}
for L in m.LAG:
    x = o[o.L == L]; P = x[["A", "B", "C", "h7"]].to_numpy("float64") @ G.T
    e = pd.DataFrame(np.abs(P - x.y.to_numpy()[:, None])).groupby(x.D.to_numpy()).mean()      # [dag, kombination]
    per[L] = (e, x, P)
def kor(f, bland):
    ut = {}
    for L in m.LAG:
        e, x, P = per[L]; dag = e.index; kum = np.vstack([np.zeros(len(G)), e.to_numpy().cumsum(0)])
        w0 = np.append(np.array(m.VIKT[L], "float64") / sum(m.VIKT[L]), 0)
        r = []
        for i, d in enumerate(dag):
            j = dag.searchsorted(d + pd.Timedelta(days=1 - L), "right")        # utfall kända t.o.m. D+1
            a = max(0, dag.searchsorted(d + pd.Timedelta(days=1 - L - f), "right"))
            if j - a < 20: w = w0
            else:
                s = kum[j] - kum[a]; b = G[np.argsort(s)[:10]].mean(0); w = bland * b + (1 - bland) * w0
            r.append(np.abs(x[x.D == d][["A", "B", "C", "h7"]].to_numpy("float64") @ w - x[x.D == d].y.to_numpy()).mean())
        ut[L] = pd.Series(r, dag) * 1.11
    return pd.DataFrame(ut)
bas = kor(9999, 0)
def rad(n, d):
    print(f"{n:22s}", "| 2025", d[d.index < "2025-12-25"].mean().round(1).tolist(), "| 2026", d[d.index >= "2025-12-25"].mean().round(1).tolist(), "| nov-dec", d[d.index >= "2026-10-26"].mean().round(1).tolist(), "| 14 d", d.tail(20).head(14).mean().round(0).tolist(), flush=True)
rad("fasta", bas)
for f in (21, 30, 45, 60, 90, 150):
    for b in (.5, 1): rad(f"anpassade {f} d, {b}", kor(f, b))
