"""Prognosmodell för SE3: tre modeller vägs ihop och får ett osäkerhetsband från hur fel de har haft.

Allt räknas i EUR/MWh. Ett utfärdande görs dag D när priserna är kända t.o.m. K = D+1 och gäller målen T = D+2 … D+7.
Inga uppgifter används som inte fanns vid utfärdandet: vädret är de prognoser som gällde då, inte det väder som blev.
"""
import copy
import os
import pathlib
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")
DATA = pathlib.Path("data")
TZ = "Europe/Stockholm"
LAG = range(2, 8)
TIM = np.arange(24)
# kr och ka används skarpt: de var ensamma om att förbättra alla horisonter i jämförelserna julen 2026.
# extra uppgifter om kraftsystemet, i grupper som kan slås av och på: kk = kärnkraft, tr = överföring, va = vatten, la = last,
# ga = gaspriset på kontinenten, ka = förbrukningen följer kalendern (GW räknas in i rN och rK), ra = reaktorer går upp i effekt under två dygn efter ett helt stopp, kr = kärnkraften räknas in i Nordens behov efter vind (1 GW kärnkraft = 1 GW vind), mo = priset får bara stiga med behovet och sjunka med vind och sol
GRUPPER = tuple(x for x in os.environ.get("GRUPPER", "kr,ka").split(",") if x)

VIND = {
    "wSE12": ["se1_markbygden", "se2_blakliden", "se2_jamtland", "se2_sundsvall"],
    "wSE34": ["se3_goteborg", "se3_dalarna", "se3_vastergotland", "se3_ostergotland", "se4_malmo", "se4_smaland"],
    "wNO": ["no2_lista", "no3_fosen"], "wFI": ["fi_osterbotten", "fi_satakunta"],
    "wDK": ["dk1_land", "dk1_hornsrev", "dk2_kriegers", "dk2_sjalland"],
    "wDEn": ["de_nordsjon", "de_schleswig", "de_niedersachsen"], "wDEo": ["de_brandenburg"],
    "wPL": ["pl_pommern"], "wBA": ["lt_litauen", "ee_estland"], "wNL": ["nl_nordholland"],
}
TEMP = {
    "tSE": ["se3_stockholm", "se3_goteborg", "se4_malmo"], "tN": ["se1_lulea", "se2_jamtland"],
    "tNO": ["no1_oslo", "no2_lista", "no5_bergen"], "tFI": ["fi_helsingfors"],
    "tKO": ["de_niedersachsen", "de_nrw", "de_bayern", "pl_warszawa"],
}
SOL = {"rSE": ["se3_stockholm", "se3_vastergotland", "se4_malmo"], "rDK": ["dk1_land"], "rDE": ["de_brandenburg", "de_nrw", "de_bayern"], "rPL": ["pl_warszawa"]}
# ungefärlig installerad effekt i GW, för samlade index
GW_N = {"wSE12": 11, "wSE34": 6, "wNO": 5, "wFI": 9}
GW_K = {"wDK": 7, "wDEn": 55, "wDEo": 22, "wPL": 11, "wBA": 4, "wNL": 12}


def effekt(v):
    """Ungefärlig effektkurva för många vindkraftverk tillsammans (0–1)."""
    return 1 / (1 + np.exp(-(v - 9.0) / 1.7)) * np.clip((27 - v) / 4, 0, 1)


def _pask(y):
    a, b, c = y % 19, y // 100, y % 100
    d, e = divmod(b, 4)
    g = (b - (b + 8) // 25 + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    return pd.Timestamp(y, (h + l - 7 * m + 114) // 31, (h + l - 7 * m + 114) % 31 + 1)


def helgdagar(ar):
    se, de = set(), set()
    n = pd.Timedelta(days=1)
    for y in ar:
        p = _pask(y)
        ms = next(d for d in pd.date_range(f"{y}-06-19", f"{y}-06-25") if d.dayofweek == 4)
        se |= {pd.Timestamp(y, *md) for md in ((1, 1), (1, 6), (5, 1), (6, 6), (12, 24), (12, 25), (12, 26), (12, 31))} | {p - 2 * n, p, p + n, p + 39 * n, ms, ms + n}
        de |= {pd.Timestamp(y, *md) for md in ((1, 1), (5, 1), (10, 3), (12, 25), (12, 26))} | {p - 2 * n, p + n, p + 39 * n, p + 50 * n}
    return se, de


KALVIKT = 2          # 0–4 provat i bakåttestet: felet sjönk på alla horisonter upp till 2 och ökade sedan igen


def kalender(dagar, se, de):
    """Ungefär hur mycket lägre förbrukningen är än en vanlig vardag, GW per timme: helger, helgdagar, mellandagar och industrisemester.

    Fasta tal efter hur lasten brukar se ut, gånger KALVIKT. Ger {Norden: [dag, timme], kontinenten: [dag, timme]}."""
    n, k = [], []
    for t in dagar:
        v, md = t.dayofweek, (t.month, t.day)
        a, b = (0, 0, 0, 0, 0, -3.0, -3.6)[v], (0, 0, 0, 0, 0, -8.0, -13.0)[v]
        if (12, 27) <= md <= (12, 30):
            a, b = min(a - 1, -2.5), min(b - 1, -7.0)
        elif (1, 2) <= md <= (1, 5):
            a, b = min(a - .5, -1.2), min(b - .5, -4.0)
        elif md == (12, 23):
            a, b = min(a, -1.0), min(b, -3.0)
        elif t.month == 7 and 28 <= t.isocalendar().week <= 31:
            a = min(a - .5, -2.5)
        if t in se:
            a = min(a, -3.0 if md == (12, 31) else -4.2)
        if t in de or md in ((12, 24), (12, 31)):
            b = min(b, -13.0 if t in de else -8.0)
        n.append(a), k.append(b)
    p = np.where((TIM >= 6) & (TIM < 20), 1.35, .51) * KALVIKT
    return {"rN": np.outer(n, p), "rK": np.outer(k, p)}


def dygnstabell(s, dagar):
    """Serie i UTC -> [dag, timme] i svensk tid. Sommartidens saknade timme fylls från grannarna."""
    i = s.index.tz_convert(TZ)
    t = pd.DataFrame({"d": i.tz_localize(None).normalize(), "h": i.hour, "v": s.values}).groupby(["d", "h"]).v.mean().unstack().reindex(index=dagar, columns=TIM)
    ok = t.notna().sum(axis=1) >= 22
    return t.interpolate(axis=1, limit=2, limit_direction="both").where(ok, np.nan, axis=0).to_numpy("float64")


class Data:
    bytt = None

    def __init__(self):
        p = pd.read_parquet(DATA / "priser.parquet")
        w = pd.read_parquet(DATA / "vader.parquet")
        n = pd.read_parquet(DATA / "vader_nu.parquet")
        lok = lambda t: t.tz_convert(TZ).tz_localize(None).normalize()
        self.dagar = pd.date_range(lok(p.index.min()), lok(n.index.max()), freq="D")
        self.pos = {d: i for i, d in enumerate(self.dagar)}
        self.P = {z: dygnstabell(p[z], self.dagar) for z in p.columns}
        self.W, self.N = {}, {}
        grupper = [(VIND, "W"), (TEMP, "T"), (SOL, "R")]
        for g, v in grupper:
            for namn, pkt in g.items():
                f = (lambda x: effekt(x)) if v == "W" else (lambda x: x)
                for a in range(1, 8):
                    self.W[namn, a] = dygnstabell(f(w[[f"{q}|{v}|{a}" for q in pkt]].astype("float64")).mean(axis=1, skipna=False), self.dagar)
                self.N[namn] = dygnstabell(f(n[[f"{q}|{v}" for q in pkt]].astype("float64")).mean(axis=1, skipna=False), self.dagar)
        for lager in [lambda k, a=a: (k, a) for a in range(1, 8)]:
            self._index(self.W, lager)
        self._index(self.N, lambda k: k)
        self.namn = sorted({k for k in self.N})
        kanda = np.isfinite(self.P["SE3"]).all(axis=1)
        self.sista = self.dagar[np.where(kanda)[0].max()]
        ar = range(self.dagar[0].year, self.dagar[-1].year + 1)
        self.se, self.de = helgdagar(ar)
        self.kal = kalender(self.dagar, self.se, self.de)

    @staticmethod
    def _index(t, k):
        grad = lambda x: np.maximum(17 - x, 0)
        t[k("vN")] = sum(g * t[k(z)] for z, g in GW_N.items())
        t[k("vK")] = sum(g * t[k(z)] for z, g in GW_K.items())
        t[k("rN")] = .4 * grad(t[k("tSE")]) + .1 * grad(t[k("tN")]) + .3 * grad(t[k("tNO")]) + .15 * grad(t[k("tFI")]) - t[k("vN")]
        t[k("rK")] = 1.2 * grad(t[k("tKO")]) - t[k("vK")] - .08 * t[k("rDE")]

    # Det som kan bytas mot hur det var senaste veckan, för att se hur mycket det påverkar priset
    UTAN = {"vind": list(GW_N) + list(GW_K), "temp": list(TEMP), "karn": [], "kalender": []}

    def utan(self, vad, D):
        """Kopia där en sak i dagens prognos är utbytt mot senaste veckans läge (kalender: en vanlig onsdag). Används bara med nu=True."""
        c = copy.copy(self)
        c.N, c.bytt = dict(self.N), vad
        K = self.pos[D] + 1
        fyll = lambda n, a, i: np.where(np.isnan(self.W[n, a][i]), self.N[n][i], self.W[n, a][i])
        for n in self.UTAN[vad]:
            c.N[n] = self.N[n].copy()
            c.N[n][K + 1:K + 7] = np.nanmean(np.stack([fyll(n, 1, K - i) for i in range(1, 7)] + [fyll(n, 2, K)]), axis=0)
        self._index(c.N, lambda k: k)
        return c

    def _system(self, D, nu):
        """Kraftsystemet som det var känt vid utfärdandet. Ger {namn: (fd [K, 6 måldagar], f7 skillnad mot senaste veckan)}."""
        ut = {}
        if {"kk", "tr", "kr"} & set(GRUPPER) and (DATA / "umm.parquet").exists():
            import umm
            tid = [pd.Timestamp.now("UTC")] * len(D) if nu else [d.tz_localize(TZ) + pd.Timedelta(hours=13) for d in D]
            tab = umm.tabeller(list(D), tid, 48 if "ra" in GRUPPER else 0)
            if "kr" in GRUPPER:
                v = tab["kk_SE"] + tab["kk_FI"]
                if self.bytt == "karn":
                    v = np.concatenate([v[:, :10], np.repeat(v[:, 3:10].mean(axis=1, keepdims=True), v.shape[1] - 10, 1)], axis=1)
                ut["_kr"] = (v[:, 10:16], v[:, 10:16] - v[:, 3:10].mean(axis=1, keepdims=True), v[:, 10:16] - v[:, 9:10])
            for k, v in tab.items():
                if k[:2] in GRUPPER:
                    bas = v[:, 3:10].mean(axis=1, keepdims=True)              # D-5 … D+1, samma vecka som prisnivån
                    ut[k] = (v[:, 10:16], v[:, 10:16] - bas)                  # D+2 … D+7
        if "ga" in GRUPPER and (DATA / "gas.parquet").exists():               # gaspriset t.o.m. gasdygnet före utfärdandet
            g = pd.read_parquet(DATA / "gas.parquet").gas
            g = g.reindex(pd.date_range(g.index.min(), max(g.index.max(), D.max()))).ffill(limit=6)
            n1, n7 = g.shift(1), g.rolling(7, min_periods=4).mean().shift(2)
            a, b = n1.reindex(D).to_numpy("float64"), n7.reindex(D).to_numpy("float64")
            ut["ga"] = (np.repeat(a[:, None], 6, 1), np.repeat((a - b)[:, None], 6, 1))
        fil = DATA / "entsoe.parquet"
        if {"va", "la", "kk"} & set(GRUPPER) and fil.exists():
            e = pd.read_parquet(fil)
            e = e.reindex(pd.date_range(e.index.min(), e.index.max()))
            sen = lambda k, dagar, n: np.array([e[k].reindex(pd.date_range(d - pd.Timedelta(days=dagar + n - 1), d - pd.Timedelta(days=dagar))).mean() for d in D]) / 1000 if k in e else None
            platt = lambda v: np.repeat(v[:, None], 6, 1)
            if "kk" in GRUPPER:                                               # verklig produktion i går, fångar upprampning och nedreglering
                for k in ("karn_se", "karn_fi"):
                    a = sen(k, 1, 1)
                    if a is not None:
                        ut["kk_" + k] = (platt(a), platt(a - sen(k, 1, 7)))
            if "va" in GRUPPER:
                a = sen("vatten_se", 1, 1)
                if a is not None:
                    ut["va_prod"] = (platt(a), platt(a - sen("vatten_se", 1, 7)))
                for k in ("mag_se", "mag_no"):                                # veckovärden, publiceras med några dagars fördröjning
                    if k in e:
                        m = e[k].ffill(limit=14)
                        a = np.array([m.get(d - pd.Timedelta(days=10), np.nan) for d in D]) / 1e6
                        b = np.array([m.get(d - pd.Timedelta(days=38), np.nan) for d in D]) / 1e6
                        ut["va_" + k] = (platt(a), platt(a - b))
            if "la" in GRUPPER:
                for k in ("last_se3", "last_de"):
                    if k in e:
                        # veckoprognosen (mån–sön) läggs ut på fredagen innan: före det är bara innevarande vecka känd
                        kand = [d + pd.Timedelta(days=6 - d.dayofweek + (7 if d.dayofweek >= 4 else 0)) for d in D]
                        v = np.array([[e[k].get(d + pd.Timedelta(days=L), np.nan) if d + pd.Timedelta(days=L) <= z else np.nan for L in LAG] for d, z in zip(D, kand)]) / 1000
                        ut["la_" + k] = (v, v - sen(k, -1, 7)[:, None])
        return ut

    def rader(self, utf=None, nu=False):
        """En rad per (D, T, timme). utf: lista med utfärdandedagar, annars alla. nu=True: senaste väderprognosen för måldagen."""
        S = self.P["SE3"]
        K = np.array([self.pos[d] + 1 for d in (utf if utf is not None else self.dagar[28:]) if self.pos[d] + 1 < len(self.dagar)])
        K = K[(K >= 28)]
        K = K[np.isfinite(S[K]).all(axis=1)]
        rull = lambda A, n: np.nanmean(np.stack([A[K - i] for i in range(n)]), axis=0)   # [K, 24]
        dyg = lambda x: np.repeat(np.nanmean(x, axis=1, keepdims=True), 24, 1)
        bas = {f"lvl{n}": dyg(rull(S, n)) for n in (1, 3, 7, 14, 28)}
        bas |= {"h1": S[K], "h7": rull(S, 7), "h28": rull(S, 28)}
        d7 = np.stack([np.nanmean(S[K - i], axis=1) for i in range(7)])
        full = lambda x: np.repeat(np.asarray(x, "float64")[:, None], 24, 1)
        bas |= {"min7": full(d7.min(0)), "max7": full(d7.max(0)), "spann1": full(np.nanmax(S[K], 1) - np.nanmin(S[K], 1))}
        for z in ("SE2", "SE4", "NO2", "DK1", "DE"):
            if z in self.P:
                bas |= {f"{z}_1": dyg(self.P[z][K]), f"{z}_7": dyg(rull(self.P[z], 7)), f"{z}_h7": rull(self.P[z], 7)}
        # vid skarp körning finns inget arkiv för de sista dagarna: fyll med den senaste prognosen
        W = {k: np.where(np.isnan(v), self.N[k[0]], v) for k, v in self.W.items()} if nu else self.W
        sys = self._system(self.dagar[K - 1], nu)
        delar = []
        with np.errstate(all="ignore"):
            for L in LAG:
                T = K - 1 + L
                ok = T < len(self.dagar)
                t = np.where(ok, T, 0)
                f = dict(bas)
                f |= {"L": full(np.full(len(K), L)), "h": np.tile(TIM, (len(K), 1)).astype("float64")}
                dag = self.dagar[t]
                f |= {"dag": full(dag.dayofweek), "helg": full([(x in self.se) or x.dayofweek == 6 for x in dag]), "lor": full(dag.dayofweek == 5),
                      "helgDE": full([x in self.de for x in dag]), "sa": full(np.sin(2 * np.pi * dag.dayofyear / 365)), "ca": full(np.cos(2 * np.pi * dag.dayofyear / 365))}
                if self.bytt == "kalender":
                    f |= {"dag": full(np.full(len(K), 2)), "helg": full(np.zeros(len(K))), "lor": full(np.zeros(len(K))), "helgDE": full(np.zeros(len(K)))}
                f["fv"] = S[t - 7]
                alder = np.minimum(np.where(TIM <= 13, L, L + 1), 7)
                for q in self.namn:
                    v = self.N[q][t] if nu else np.stack([W[q, a][t, h] for h, a in zip(TIM, alder)], axis=1)
                    vd = np.nanmean(v, axis=1)
                    forr = np.stack([W[q, 1][K - i] for i in range(1, 7)] + [W[q, 2][K]])       # [7, K, 24]
                    fd = np.nanmean(forr, axis=2)
                    f |= {q: v, q + "_d": full(vd), q + "_7": full(vd - np.nanmean(fd, axis=0)), q + "_1": full(vd - fd[-1])}
                    if q in ("rN", "rK", "rDE"):
                        f[q + "_t7"] = v - np.nanmean(forr, axis=0)
                if "_kr" in sys:
                    n, n7, n1 = (full(x[:, L - 2]) for x in sys["_kr"])
                    f |= {"rN": f["rN"] - n, "rN_d": f["rN_d"] - n, "rN_7": f["rN_7"] - n7, "rN_t7": f["rN_t7"] - n7, "rN_1": f["rN_1"] - n1}
                if "ka" in GRUPPER:
                    for q, kv in self.kal.items():
                        v = np.zeros((len(K), 24)) if self.bytt == "kalender" else kv[t]
                        forr = np.stack([kv[K - i] for i in range(7)])                              # [7, K, 24], i dag och bakåt
                        f |= {q: f[q] + v, q + "_d": f[q + "_d"] + full(v.mean(1)), q + "_7": f[q + "_7"] + full(v.mean(1) - forr.mean((0, 2))),
                              q + "_t7": f[q + "_t7"] + v - forr.mean(0), q + "_1": f[q + "_1"] + full(v.mean(1) - forr[0].mean(1))}
                for q, (v, v7) in ((a, b) for a, b in sys.items() if a != "_kr"):
                    f |= {f"x_{q}": full(v[:, L - 2]), f"x_{q}_7": full(v7[:, L - 2])}
                y = np.where(ok[:, None], S[t], np.nan)
                df = pd.DataFrame({k: v.ravel() for k, v in f.items()}).astype("float32")
                df["y"] = y.ravel()
                df["D"] = np.repeat(self.dagar[K - 1], 24)
                df["T"] = np.repeat(dag, 24)
                delar.append(df[np.repeat(ok, 24)])
        X = pd.concat(delar, ignore_index=True)
        X["s"] = np.maximum(X.lvl14, 18.0)
        return X[X["rN"].notna() & X["rK"].notna()].reset_index(drop=True)


LGB = dict(objective="l1", learning_rate=.05, num_leaves=31, min_data_in_leaf=60, feature_fraction=.4, bagging_fraction=.7, bagging_freq=1, lambda_l2=5, verbosity=-1, num_threads=4, seed=7)
PRIS = ["lvl1", "lvl3", "lvl7", "lvl14", "lvl28", "h1", "h7", "h28", "fv", "spann1", "SE2_1", "SE2_7", "SE4_1", "SE4_7", "NO2_1", "NO2_7", "DE_1", "DE_7", "SE4_h7", "DE_h7"]


def _lin(X):
    k = [c for c in PRIS if c in X]
    v = [c for c in X if c[-2:] in ("_7", "_1") and c[0] in "wtrv" and c not in k] + ["wSE34", "wDK", "wDEn", "rN_t7", "rK_t7", "rDE_t7", "helg", "lor", "helgDE", "sa", "ca"] + [c for c in X if c[:2] == "x_" and c[-2:] == "_7"]
    Z = X[k].div(X.s, axis=0).clip(-1, 12)
    return pd.concat([Z, X[v]], axis=1).fillna(0)


def _mono(fe):
    """+1: priset får bara stiga med uppgiften, -1: bara sjunka, 0: fritt."""
    r = lambda c: 1 if c[:2] in ("rN", "rK") else -1 if c[:2] in ("vN", "vK") or c[0] == "w" or c[:2] == "x_" and "kk" in c else 0
    return [r(c) for c in fe]


def trana_och_gissa(tr, te, nu, halv=300):
    """Tränar på tr och gissar te. Returnerar EUR/MWh från de tre modellerna och deras medel."""
    fe = [c for c in tr if c not in ("y", "D", "T", "s")]
    par, skala = dict(LGB), dict(LGB)
    if {"mo", "hu"} & set(GRUPPER):                     # riktade samband kräver huber i stället för l1
        extra = dict(monotone_constraints=_mono(fe), monotone_constraints_method="intermediate") if "mo" in GRUPPER else {}
        par, skala = dict(LGB, objective="huber", alpha=8.0, **extra), dict(LGB, objective="huber", alpha=.12, **extra)
    w = .5 ** ((nu - tr["T"]).dt.days.to_numpy() / halv)
    a = lgb.train(par, lgb.Dataset(tr[fe], tr.y, weight=w), 450).predict(te[fe])
    mal = ((tr.y - tr.h7) / tr.s).clip(-6, 6)
    b = te.h7 + te.s * lgb.train(skala, lgb.Dataset(tr[fe], mal, weight=w * tr.s / tr.s.mean()), 350).predict(te[fe])
    Zr, Ze = _lin(tr), _lin(te)
    m, sd = Zr.mean(), Zr.std() + 1e-6
    Zr, Ze = ((Zr - m) / sd).to_numpy("float64"), ((Ze - m) / sd).clip(-5, 5).to_numpy("float64")
    yc, c = mal.clip(-2.5, 2.5).to_numpy(), np.zeros(len(te))
    for L in LAG:
        for h in range(24):
            i = ((tr.L == L) & (((tr.h - h + 36) % 24 - 12).abs() <= 1)).to_numpy()
            j = ((te.L == L) & (te.h == h)).to_numpy()
            if j.any():
                c[j] = Ridge(alpha=300).fit(Zr[i], yc[i], sample_weight=w[i]).predict(Ze[j])
    c = te.h7 + te.s * c
    o = te[["D", "T", "L", "h", "y", "h1", "h7", "fv", "lvl7", "lvl14", "s"]].copy()
    o["A"], o["B"], o["C"] = a, np.maximum(b, -5), np.maximum(c, 0)
    o["M"] = vag(o)
    return o


# Delmodellernas vikt (A, B, C) per dygn framåt. Den linjära (C) är stark nära, trädmodellen A längre fram.
# Valda på felen före 2026 och kontrollerade på 2026 (vikter.py).
VIKT = {2: (.3, .2, .5), 3: (.4, .2, .4), 4: (.5, .2, .3), 5: (.6, .1, .3), 6: (.7, 0, .3), 7: (.7, 0, .3)}


def vag(o, vikt=None):
    w = np.array([(vikt or VIKT)[int(L)] for L in o.L], "float64")
    return (o[["A", "B", "C"]].to_numpy("float64") * w).sum(axis=1) / w.sum(axis=1)


KOMB = np.array([(i, j, k, 10 - i - j - k) for i in range(11) for j in range(11 - i) for k in range(11 - i - j) if i + j + k >= 5]) / 10


def anpassa(o, fonster=21, bland=.5):
    """Vikter som följer hur A, B, C och timmens veckosnitt har träffat de senaste tre veckorna, hälften-hälften med de fasta.

    För varje utfärdandedag D används bara utfall som var kända då (t.o.m. D+1). Returnerar viktat pris för alla rader i o.
    """
    ut = pd.Series(np.nan, o.index)
    dygn = pd.Timedelta(days=1)
    for L, x in o.groupby("L"):
        L = int(L)
        P = x[["A", "B", "C", "h7"]].to_numpy("float64")
        w0 = np.append(np.array(VIKT[L], "float64") / sum(VIKT[L]), 0)
        klar = x.y.notna().to_numpy()
        e = pd.DataFrame(np.abs(P[klar] @ KOMB.T - x.y.to_numpy()[klar, None])).groupby(x["T"].to_numpy()[klar]).mean()
        kum = np.vstack([np.zeros(len(KOMB)), e.to_numpy().cumsum(0)])
        for D, r in x.groupby("D").indices.items():
            D = pd.Timestamp(D)
            j, i = e.index.searchsorted(D + dygn, "right"), e.index.searchsorted(D + (1 - fonster) * dygn, "right")
            w = w0
            if j - i >= min(20, fonster - 1):
                w = bland * KOMB[np.argsort(kum[j] - kum[i], kind="stable")[:10]].mean(0) + (1 - bland) * w0
            ut.loc[x.index[r]] = P[r] @ w
    return ut


def band(oos, te, andel=.8, dygn=240):
    """Osäkerhetsband: spridningen i tidigare prognosfel vid samma antal dygn framåt och liknande prisnivå."""
    k = oos[oos.y.notna() & (oos["T"] > oos["T"].max() - pd.Timedelta(days=dygn))]
    lo, hi = np.full(len(te), np.nan), np.full(len(te), np.nan)
    kn, tn = (k.M / k.s).to_numpy(), (te.M / te.s).to_numpy()
    r = ((k.y - k.M) / k.s).to_numpy()
    for L in LAG:
        i, j = np.where(k.L == L)[0], np.where(te.L == L)[0]
        i = i[np.argsort(kn[i], kind="stable")]
        n = min(700, len(i) // 4)                                      # de 2n felen närmast i prisnivå
        mitt = np.clip(np.searchsorted(kn[i], tn[j]), n, len(i) - n)
        for x, c in zip(j, mitt):
            lo[x], hi[x] = np.quantile(r[i[c - n:c + n]], [(1 - andel) / 2, (1 + andel) / 2])
    return te.M.to_numpy() + lo * te.s.to_numpy(), te.M.to_numpy() + hi * te.s.to_numpy()


def bakattest(X, start="2025-06-01", steg=14, skriv=True):
    ut = []
    for R in pd.date_range(start, X.D.max(), freq=f"{steg}D"):
        tr = X[(X["T"] <= R) & X.y.notna()]
        te = X[(X.D > R) & (X.D <= R + pd.Timedelta(days=steg))]
        if len(te):
            ut.append(trana_och_gissa(tr, te, R))
            if skriv:
                print(f"  {R:%Y-%m-%d} {len(tr)} rader", flush=True)
    return pd.concat(ut, ignore_index=True)


def betyg(o, kol="M", k=1.11):
    """Medelfel i öre/kWh per dygn framåt."""
    g = o[o.y.notna()].groupby("L")
    ut = pd.DataFrame({"pris": g.y.mean() * k, "veckosnitt": g.apply(lambda d: (d.y - d.h7).abs().mean()) * k, "sammadygn": g.apply(lambda d: (d.y - d.fv).abs().mean()) * k})
    for c in (kol if isinstance(kol, (list, tuple)) else [kol]):
        ut[c] = g.apply(lambda d: (d.y - d[c]).abs().mean()) * k
    return ut.round(1)


def dygnsval(o, kol="M"):
    """Hur ofta pekas det billigaste av de sex dygnen ut?"""
    g = o[o.y.notna()].groupby(["D", "T"])[["y", kol]].mean().reset_index()
    tr = []
    for _, d in g.groupby("D"):
        if len(d) == 6:
            r = d.y.rank()[d[kol].idxmin()]
            tr.append((r == 1, r <= 2))
    return np.mean(tr, axis=0).round(3), len(tr)
