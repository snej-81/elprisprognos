"""Skarp körning: gör dagens prognos, sparar den i loggen och räknar facit. Skriver ut/prognos.json (öre/kWh, spot exkl. moms)."""
import json
import pathlib

import numpy as np
import pandas as pd

import modell as m
import veckan

UT = pathlib.Path("ut")
UT.mkdir(exist_ok=True)


NYCKEL = ["D", "T", "L", "h"]


def oos_uppdaterad(X):
    """Prognoser gjorda utan facit, dag för dag. Skarpa prognoser läggs till efter hand, luckor fylls med bakåttest."""
    fil = m.DATA / "oos.parquet"
    hela = lambda q: set(q.groupby("D")["T"].nunique().loc[lambda v: v == 6].index)
    o = pd.read_parquet(fil) if fil.exists() else m.bakattest(X)
    saknas = sorted(d for d in hela(X) - hela(o) if d > o.D.min())
    if saknas:
        o = o[~o.D.isin(saknas)]
        te = X[X.D.isin(saknas)]
        o = pd.concat([o, m.trana_och_gissa(X[(X["T"] <= saknas[0]) & X.y.notna()], te, saknas[0])], ignore_index=True)
        print("fyllde", len(saknas), "dagar i felhistoriken")
    return o


def med_utfall(o, d):
    """Uppdaterar kolumnen y med de priser som nu är kända."""
    S = d.P["SE3"]
    o = o.reset_index(drop=True)
    o["y"] = [S[d.pos[t], int(h)] if t in d.pos else np.nan for t, h in zip(o["T"], o.h)]
    return o


def orsaker(d):
    """Det som driver priset, dag för dag från i dag: svensk kärnkraft (GW) och vind i Norden och på kontinenten (andel av full effekt)."""
    idag = pd.Timestamp.now(m.TZ).tz_localize(None).normalize()
    dagar = [idag + pd.Timedelta(days=i) for i in range(8)]
    ut = {"d0": f"{idag:%Y-%m-%d}"}
    vind = lambda k, g: [round(100 * float(np.nanmean(d.N[k][d.pos[x]])) / sum(g.values())) if x in d.pos else None for x in dagar]
    ut["vind"], ut["vindK"] = vind("vN", m.GW_N), vind("vK", m.GW_K)
    if (m.DATA / "umm.parquet").exists():
        import umm
        ut["karn"] = [round(float(x), 2) for x in umm.tabeller([idag], [pd.Timestamp.now("UTC")])["kk_SE"][0, 8:16]]
    return ut


def main():
    d = m.Data()
    X = d.rader()
    oos = oos_uppdaterad(X)
    utf = d.sista - pd.Timedelta(days=1)
    te = d.rader([utf], nu=True)
    if te["T"].nunique() < 6:
        raise SystemExit(f"för få dygn i prognosen: {te['T'].nunique()}")
    # samma dagar en gång till med senaste veckans vind, temperatur osv.: skillnaden visar vad som driver priset (veckan.py)
    saker = list(d.UTAN)
    o = m.trana_och_gissa(X[X.y.notna()], pd.concat([te] + [d.utan(s, utf).rader([utf], nu=True) for s in saker], ignore_index=True), d.sista)
    o, bytt = o.iloc[:len(te)], o.iloc[len(te):]
    # vikterna och bandet räknas på allt som är känt nu, med dagens prognos som sista dag
    alla = med_utfall(pd.concat([oos[oos.D != utf], o.assign(y=np.nan)], ignore_index=True), d)
    alla["M"] = m.anpassa(alla)
    if alla[alla.D == utf].shape[0] and (oos.D == utf).sum() < 144:     # första prognosen för dagen sparas i felhistoriken
        alla.to_parquet(m.DATA / "oos.parquet")
    else:
        med_utfall(oos, d).to_parquet(m.DATA / "oos.parquet")
    oos = alla[alla.D != utf]
    o = alla[alla.D == utf].reset_index(drop=True)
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

    # facit för de senaste 30 dygnen med kända priser: skarpa prognoser när de räcker till, annars bakåttestet
    S = d.P["SE3"] * k
    logg["y"] = [S[d.pos[t], h] if t in d.pos else np.nan for t, h in zip(logg["T"], logg.h)]
    fr = d.sista - pd.Timedelta(days=29)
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
        "orsak": orsaker(d),
        "facit": {"kalla": kalla, "dygn": int(q["T"].nunique()), "fel": {int(a): round(b) for a, b in fel.items()}, "vecka": {int(a): round(b) for a, b in vecka.items()}},
    }
    try:                                     # texten är en bonus: går något fel där ska prognosen ändå ut
        b = pd.concat([alla.drop(columns="M"), bytt.assign(y=np.nan)], ignore_index=True)
        b = b.assign(M=m.anpassa(b)).iloc[len(alla):]
        dygn = lambda x: x.groupby("T").M.mean().to_numpy() * k
        ut["vecka"] = veckan.text(d, o, {s: dygn(o) - dygn(b.iloc[i * len(te):(i + 1) * len(te)]) for i, s in enumerate(saker)}, k, oos, logg)
        print(json.dumps(ut["vecka"], ensure_ascii=False, indent=1))
    except Exception as e:
        print("::warning::veckotexten kunde inte skrivas:", type(e).__name__, str(e)[:200])
    (UT / "prognos.json").write_text(json.dumps(ut, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(pd.DataFrame({"T": o["T"], "p": o.Mo, "lo": o.loo, "hi": o.hio, "A": o.A * k, "B": o.B * k, "C": o.C * k}).groupby("T").mean().round(0).to_string())
    print(json.dumps(ut["facit"]))


if __name__ == "__main__":
    main()
