"""Bakåttest: hur bra hade prognosen varit? Resultatet sparas och används till osäkerhetsbandet."""
import os, sys, time
import numpy as np, pandas as pd
import modell as m
t = time.time()
NAMN = os.environ.get("NAMN", "")
print("grupper:", m.GRUPPER or "inga")
d = m.Data(); X = d.rader(); print("tabell", X.shape, X.D.min().date(), "–", X.D.max().date(), "priser t.o.m.", d.sista.date(), f"{time.time()-t:.0f} s", flush=True)
start = sys.argv[1] if len(sys.argv) > 1 else "2025-06-01"
if start == "betyg":
    o = pd.read_parquet(m.DATA / "oos.parquet")
else:
    o = m.bakattest(X, start)
    o.to_parquet(m.DATA / "oos.parquet") if not NAMN else o.to_parquet(f"oos_{NAMN}.parquet")
o = o.reset_index(drop=True); o["F"] = m.vag(o); o["M"] = m.anpassa(o)
pd.set_option("display.width", 200)
for namn, q in (("allt", o), ("fr.o.m. 15 okt 2025 (som testmodellen)", o[o.D > "2025-10-15"]), ("nov–dec 2026", o[o["T"] >= "2026-11-01"]), ("senaste 14 dygnen", o[o["T"] >= o["T"][o.y.notna()].max() - pd.Timedelta(days=13)])):
    print("==", namn); print(m.betyg(q, ["A", "B", "C", "F", "M"]).to_string()); print("billigaste dygnet: exakt, bland de två:", *m.dygnsval(q))
# dagar då kärnkraften väntas ändras minst 0,7 GW mot senaste veckan (enligt det som var känt vid utfärdandet)
import umm
D = sorted(o.D.unique()); kk = umm.tabeller([pd.Timestamp(x) for x in D], [pd.Timestamp(x).tz_localize(m.TZ) + pd.Timedelta(hours=13) for x in D])
v = kk["kk_SE"] + kk["kk_FI"]; diff = v[:, 10:16] - v[:, 3:10].mean(axis=1, keepdims=True)
rad = {x: i for i, x in enumerate(D)}; o["kkd"] = diff[o.D.map(rad).to_numpy(), o.L.astype(int).to_numpy() - 2]
for n, q in (("kärnkraft minst 0,7 GW upp", o[o.kkd >= .7]), ("kärnkraft minst 0,7 GW ned", o[o.kkd <= -.7])):
    q = q[q.y.notna()]; print("##", n, q["T"].nunique(), "dygn | fel", round(float((q.y - q.M).abs().mean() * 1.11), 1), "| skevhet", round(float((q.M - q.y).mean() * 1.11), 1), "| snittpris", round(float(q.y.mean() * 1.11), 1))
# bandets träffsäkerhet, månad för månad med bara tidigare fel
r = []
for a in pd.date_range("2026-01-01", o["T"].max(), freq="MS"):
    f, s = o[o["T"] < a], o[(o.D >= a) & (o.D < a + pd.offsets.MonthBegin(1)) & o.y.notna()].copy()
    if len(s):
        s["lo"], s["hi"] = m.band(f, s); r.append(s)
r = pd.concat(r); r["i"] = (r.y >= r.lo) & (r.y <= r.hi); r["b"] = (r.hi - r.lo) * 1.11
print("== band 80 %: andel inom, bredd öre"); print(r.groupby("L")[["i", "b"]].mean().round(2).T.to_string()); print(r.groupby(r["T"].dt.strftime("%Y-%m")).i.mean().round(2).to_dict())
print(f"klart på {time.time()-t:.0f} s")
