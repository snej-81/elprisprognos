"""Skarp körning: gör dagens prognos, sparar den i loggen och räknar facit. Skriver ut/prognos.json (öre/kWh, spot exkl. moms)."""
import json
import pathlib

import numpy as np
import pandas as pd

import modell as m

UT = pathlib.Path("ut")
UT.mkdir(exist_ok=True)


def oos_uppdaterad(X):
    """Modellens tidigare fel, på dagar den inte tränats på. Byggs på var fjortonde dag."""
    fil = m.DATA / "oos.parquet"
    if not fil.exists():
        o = m.bakattest(X)
    else:
        o = pd.read_parquet(fil)
        sen = o.D.max()
        if (X.D.max() - sen).days >= 14:
            o = pd.concat([o, m.bakattest(X, sen)], ignore_index=True)
        o = o.drop(columns="y").merge(X[["D", "T", "h", "y"]], on=["D", "T", "h"], how="left")   # nya utfall
    o["M"] = m.vag(o)
    o.to_parquet(fil)
    return o


def main():
    d = m.Data()
    X = d.rader()
    oos = oos_uppdaterad(X)
    utf = d.sista - pd.Timedelta(days=1)
    te = d.rader([utf], nu=True)
    if te["T"].nunique() < 6:
        raise SystemExit(f"för få dygn i prognosen: {te['T'].nunique()}")
    o = m.trana_och_gissa(X[X.y.notna()], te, d.sista)
    o["lo"], o["hi"] = m.band(oos, o)
    kf = m.DATA / "kurs.json"
    k = (json.loads(kf.read_text()) if kf.exists() else 11.1) / 10       # EUR/MWh -> öre/kWh
    o["lo"], o["hi"] = np.maximum(np.minimum(o.lo, o.M), -5), np.maximum(o.hi, o.M)
    for c in ("M", "lo", "hi", "h7"):
        o[c + "o"] = o[c] * k
    if not np.isfinite(o[["Mo", "loo", "hio"]]).all().all():
        raise SystemExit("prognosen innehåller tomma värden")

    # logg: första prognosen efter att nya priser blivit kända sparas och ändras aldrig
    lf = UT / "logg.csv"
    logg = pd.read_csv(lf, parse_dates=["sista", "T"]) if lf.exists() else pd.DataFrame()
    if logg.empty or d.sista not in set(logg.sista):
        ny = o[["T", "L", "h", "Mo", "loo", "hio", "h7o"]].set_axis(["T", "L", "h", "p", "lo", "hi", "vecka"], axis=1).round(1)
        ny.insert(0, "sista", d.sista)
        logg = pd.concat([logg, ny.astype({"L": int, "h": int})], ignore_index=True)
        logg.to_csv(lf, index=False, date_format="%Y-%m-%d")

    # facit för de senaste 14 dygnen med kända priser: skarpa prognoser när de räcker till, annars bakåttestet
    S = d.P["SE3"] * k
    logg["y"] = [S[d.pos[t], h] if t in d.pos else np.nan for t, h in zip(logg["T"], logg.h)]
    fr = d.sista - pd.Timedelta(days=13)
    q = logg[(logg["T"] >= fr) & logg.y.notna()]
    kalla = "skarp"
    if q[q.L == 4]["T"].nunique() < 10:
        q = oos[(oos["T"] >= fr) & oos.y.notna()]
        q = pd.DataFrame({"T": q["T"], "L": q.L.astype(int), "y": q.y * k, "p": q.M * k, "vecka": q.h7 * k})
        kalla = "test"
    g = q.groupby("L")
    fel, vecka = g.apply(lambda v: (v.y - v.p).abs().mean()), g.apply(lambda v: (v.y - v.vecka).abs().mean())
    ut = {
        "v": 1, "skapad": pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%MZ"), "kand": f"{d.sista:%Y-%m-%d}", "kurs": round(k * 10, 3),
        "dagar": [{"d": f"{t:%Y-%m-%d}", **{a: x.sort_values("h")[b].round().astype(int).tolist() for a, b in (("p", "Mo"), ("lo", "loo"), ("hi", "hio"))}} for t, x in o.groupby("T")],
        "facit": {"kalla": kalla, "dygn": int(q["T"].nunique()), "fel": {int(a): round(b) for a, b in fel.items()}, "vecka": {int(a): round(b) for a, b in vecka.items()}},
    }
    (UT / "prognos.json").write_text(json.dumps(ut, separators=(",", ":")))
    print(pd.DataFrame({"T": o["T"], "p": o.Mo, "lo": o.loo, "hi": o.hio, "A": o.A * k, "B": o.B * k, "C": o.C * k}).groupby("T").mean().round(0).to_string())
    print(json.dumps(ut["facit"]))


if __name__ == "__main__":
    main()
