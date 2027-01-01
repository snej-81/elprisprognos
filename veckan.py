"""Veckans elpris i ord: varför priset väntas bli som det blir de närmaste dagarna, skrivet av prognosens egna data.

Hur mycket varje sak betyder räknas av modellen själv. Samma dagar räknas om med senaste veckans vind, temperatur, kärnkraft
eller utan helger, och skillnaden är sakens del. Skillnader i öre står som {e:25} i texten (spot exkl. moms), så att sidan
som visar den kan räkna om dem till pris med avgifter. Priserna för varje dag skriver sidan själv.
"""
import json

import numpy as np
import pandas as pd

import modell as m

VDAG = ["måndag", "tisdag", "onsdag", "torsdag", "fredag", "lördag", "söndag"]
MAN = ["januari", "februari", "mars", "april", "maj", "juni", "juli", "augusti", "september", "oktober", "november", "december"]
DYGN = pd.Timedelta(days=1)


def tal(x):
    return f"{x:.0f}".replace("-", "−") if round(x) else "0"


def grader(x):
    return ("+" if round(x) > 0 else "") + tal(x)


def lista(x):
    x = list(x)
    return " och ".join(([", ".join(x[:-1])] if len(x) > 1 else []) + x[-1:])


def stor(s):
    return s[:1].upper() + s[1:]


def ore(x):
    return "{e:%d}" % round(x)


def helgnamn(t):
    """Namnet på en svensk helgdag eller helgafton, annars None."""
    fast = {(12, 24): "julafton", (12, 25): "juldagen", (12, 26): "annandag jul", (12, 31): "nyårsafton", (1, 1): "nyårsdagen",
            (1, 6): "trettondagen", (5, 1): "första maj", (6, 6): "nationaldagen"}
    if (t.month, t.day) in fast:
        return fast[t.month, t.day]
    n = (t - m._pask(t.year)).days
    if n in (-2, -1, 0, 1, 39):
        return {-2: "långfredagen", -1: "påskafton", 0: "påskdagen", 1: "annandag påsk", 39: "Kristi himmelsfärdsdag"}[n]
    if t.month == 6 and ((t.dayofweek == 4 and 19 <= t.day <= 25) or (t.dayofweek == 5 and 20 <= t.day <= 26)):
        return "midsommarafton" if t.dayofweek == 4 else "midsommardagen"
    return None


def dag(t):
    """Så här nämns dagen i texten: helgens namn om den har ett, annars veckodagen."""
    return helgnamn(t) or VDAG[t.dayofweek]


# ---------- vind och temperatur ----------

def historik(d, namn, skala):
    """Dygnsmedel ur prognosarkivet (ett dygn i förväg), i procent av full effekt."""
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore")
        return pd.Series(np.nanmean(d.W[namn, 1], axis=1) / skala * 100, d.dagar)


def arstid(s, t, fonster=45):
    """Samma tid på året, alla år som finns, fram till t."""
    a = np.abs(s.index.dayofyear.to_numpy() - t.dayofyear)
    return s[(np.minimum(a, 365 - a) <= fonster) & (s.index < t)].dropna()


STYRKA = ["nästan vindstilla", "svag vind", "normal vind", "blåsigt", "mycket blåsigt"]


def vindklass(s, t, v):
    q = (arstid(s, t) < v).mean()
    return int(np.searchsorted([.1, .3, .7, .9], q, "right"))


def vindord(a, b):
    if a == b:
        return "normalt med vind" if a == 2 else STYRKA[a] + " både i Norden och på kontinenten"
    return f"{STYRKA[a]} i Norden, {STYRKA[b]} på kontinenten"


def forlopp(v, T, minst, enhet, ord_, sort=tal):
    """Beskriver en serie dag för dag. ord_ = (jämnt, faller, stiger, högst, lägst)."""
    v = np.asarray(v, "float64")
    i, j, sp = int(v.argmax()), int(v.argmin()), v.max() - v.min()
    r = np.corrcoef(np.arange(len(v)), pd.Series(v).rank())[0, 1] if sp > 0 else 0
    if sp < minst:
        return f"{ord_[0]} runt {sort(v.mean())}{enhet}"
    if abs(r) >= .8 and abs(v[0] - v[-1]) >= .7 * sp:
        return f"{ord_[1] if r < 0 else ord_[2]} från {sort(v[0])}{enhet} på {dag(T[0])} till {sort(v[-1])}{enhet} på {dag(T[-1])}"
    return f"{ord_[3]} på {dag(T[i])} ({sort(v[i])}{enhet}) och {ord_[4]} på {dag(T[j])} ({sort(v[j])}{enhet})"


def paverkan(e, T, upp, ner, vad):
    """En mening om hur mycket en sak flyttar priset. upp/ner = orsaken när priset höjs respektive sänks, vad = när det skiftar."""
    e = np.asarray(e, "float64")
    i, j, med = int(e.argmax()), int(e.argmin()), float(np.mean(e))
    if np.abs(e).max() < 8:
        return "Det påverkar priset bara lite."
    if e.max() >= 8 and e.min() <= -8:
        d1, d2 = f"sänker {vad} priset på {dag(T[j])} (−{ore(-e[j])} öre)", f"höjer {vad} priset på {dag(T[i])} (+{ore(e[i])} öre)"
        a, b = (d1, d2.replace(f"{vad} priset", "det")) if j < i else (d2, d1.replace(f"{vad} priset", "det"))
        return f"Jämfört med senaste veckan {a} och {b}."
    h = e.max() >= 8
    k, s = (i, stor(upp) + " höjer") if h else (j, stor(ner) + " sänker")
    if abs(med) < 5 or abs(e[k]) >= 2.2 * abs(med):
        return f"{s} priset främst på {dag(T[k])}, med ungefär {ore(abs(e[k]))} öre."
    if abs(e[k]) - abs(med) < 5:
        return f"{s} priset med ungefär {ore(abs(med))} öre."
    return f"{s} priset med i snitt {ore(abs(med))} öre, mest på {dag(T[k])} ({ore(abs(e[k]))} öre)."


def om_vind(T, vn, vk, sn, sk, e):
    veck = lambda s: s.rolling(len(T), min_periods=len(T)).mean()
    lage = lambda s, v: int(np.searchsorted([.25, .75], (arstid(veck(s), T[0]) < np.mean(v)).mean(), "right"))
    o = ("ligger", "avtar", "ökar", "starkast", "svagast")
    niva = ["svagare än normalt för årstiden", "ungefär som normalt för årstiden", "starkare än normalt för årstiden"]
    bind = lambda f: (" och " if f.startswith(("ligger", "avtar", "ökar")) else ", ") + f
    a = f"Vinden i Norden är {niva[lage(sn, vn)]}{bind(forlopp(vn, T, 10, ' %', o)).replace(' %', ' % av full effekt', 1)}."
    b = f"På kontinenten är den {niva[lage(sk, vk)]}{bind(forlopp(vk, T, 10, ' %', o))}."
    return f"{a} {b} {paverkan(e, T, 'mindre vind än senaste veckan', 'mer vind än senaste veckan', 'vinden')}"


def om_temp(T, t, forra, e):
    med = float(np.mean(t))
    if med > 14 and np.abs(e).max() < 15:
        return None
    f = forlopp(t, T, 3, "", ("ligger", "går", "går", "varmast", "kallast"), grader)
    f = f.replace("ligger runt ", "runt ").replace("går från", "från")
    if abs(med - forra) < 1.5:
        a = f"Ungefär samma temperatur i södra Sverige som senaste veckan: {f} grader." if f.startswith("runt") else f"Ungefär samma temperatur i södra Sverige som senaste veckan ({grader(forra)} grader), {f}."
    elif f.startswith("från") and (t[-1] - t[0]) * (med - forra) < 0:
        a = f"{'Först kallt, sedan mildare' if med < forra else 'Först milt, sedan kallare'} i södra Sverige: {f}, mot {grader(forra)} grader i snitt senaste veckan."
    else:
        a = f"Det blir {'kallare' if med < forra else 'mildare'} i södra Sverige: {f}, mot {grader(forra)} grader i snitt senaste veckan."
    lika = abs(med - forra) < 1.5 or med > 12
    return f"{a} {paverkan(e, T, 'temperaturen' if lika else 'kylan', 'temperaturen' if lika else 'mildvädret', 'temperaturen')}"


# ---------- kärnkraft ----------

def stopp(nu, land="SE", fram=8):
    """Reaktorer som står still eller går ner i effekt från nu och några dagar framåt, enligt Nord Pools meddelanden just nu."""
    import umm
    d = pd.read_parquet(m.DATA / "umm.parquet")
    d = d[d.enhet.isin(umm.KARN[land]) & (d["pub"] <= nu)]
    sen = d.groupby("id").ver.transform("max") == d.ver
    ut = []
    for enhet, full in umm.KARN[land].items():
        q = d[sen & (d.enhet == enhet) & (d.status == 1) & (d.slut > nu) & (d.start < nu + fram * DYGN) & (d.kvar < .85 * full)]
        q = q[(q.slut - q.start) >= pd.Timedelta(hours=12)]
        if q.empty:
            continue
        r = q.sort_values("slut").iloc[-1]                                      # det stopp som slutar sist
        gammal = d[(d.id == r.id) & (d.ver < r.ver)].sort_values("ver")
        forut = gammal.slut.iloc[-1] if len(gammal) and nu - r["pub"] < pd.Timedelta(hours=60) else None
        ut.append(dict(namn=enhet.replace("Block", ""), kvar=float(q.kvar.min()), full=full, start=q.start.min(), slut=r.slut, publ=r["pub"], forut=forut))
    return ut


def datum(t, tid=True):
    """'sent den 6 januari'"""
    t = t.tz_convert(m.TZ)
    del_ = "" if not tid else "tidigt " if t.hour < 7 else "sent " if t.hour >= 19 else ""
    return f"{del_}den {t.day} {MAN[t.month - 1]}"


def om_karn(nu, T, karn, e, full=6.94):
    gw = lambda x: f"{x:.1f}".replace(".", ",")
    S, slut = stopp(nu), (T[-1] + DYGN).tz_localize(m.TZ)
    if not S and karn[0] > .96 * full:
        return "All svensk kärnkraft är i drift."
    ut = [f"{gw(karn[0])} av {gw(full)} GW svensk kärnkraft är i drift."]
    still = lambda r: r["kvar"] < .1 * r["full"]
    lange = [r for r in S if still(r) and r["start"] <= nu and r["slut"] >= slut]
    if lange:
        ut.append(f"{lange[0]['namn']} står still hela perioden och väntas tillbaka {datum(lange[0]['slut'])}." if len(lange) == 1 else
                  f"{lista(r['namn'] + ' (till ' + datum(r['slut'], False) + ')' for r in lange)} står still hela perioden.")
    for r in S:
        if r in lange:
            continue
        if r["start"] > nu:
            samma = datum(r["start"], False) == datum(r["slut"], False)
            ater = ("samma kväll" if r["slut"].tz_convert(m.TZ).hour >= 18 else "samma dag") if samma else datum(r["slut"])
            x = f"{r['namn']} {'stannar' if still(r) else 'går ner i effekt'} {datum(r['start'], False)} {'men' if samma else 'och'} väntas tillbaka {ater}."
        elif still(r):
            x = f"{r['namn']} står still och väntas tillbaka {datum(r['slut'])}" + (", sedan tar det två till tre dygn att nå full effekt." if r["slut"] - r["start"] >= DYGN else ".")
        else:
            x = f"{r['namn']} går på {tal(r['kvar'])} av {tal(r['full'])} MW till {datum(r['slut'])}."
        ut.append(x)
    # det senaste beskedet om att en start flyttats
    F = [r for r in S if r["forut"] is not None and still(r) and abs(r["slut"] - r["forut"]) >= pd.Timedelta(hours=18)]
    if F:
        r = max(F, key=lambda r: r["publ"])
        a, b = datum(r["publ"], False), datum(r["forut"], False)
        ut.append(f"{'Det beskedet' if len(S) == 1 else 'Beskedet om ' + r['namn']} kom {a}, innan dess var planen {'samma dag' if a == b else b}.")
    for r in stopp(nu, "FI"):
        if r["full"] - r["kvar"] >= 800 and r["start"] <= nu:
            ut.append(f"I Finland saknas {gw((r['full'] - r['kvar']) / 1000)} GW ({r['namn']}) till {datum(r['slut'])}.")
    if np.abs(e).max() >= 8:
        ut.append(paverkan(e, T, "mindre kärnkraft än senaste veckan", "mer kärnkraft än senaste veckan", "kärnkraften"))
    return " ".join(ut)


# ---------- kalender och gas ----------

STORHELG = {"påskhelgen": ("långfredagen", "påskafton", "påskdagen", "annandag påsk"), "julhelgen": ("julafton", "juldagen", "annandag jul"),
            "nyårshelgen": ("nyårsafton", "nyårsdagen"), "midsommarhelgen": ("midsommarafton", "midsommardagen")}


def om_helg(d, T, e):
    ledig = [t for t in T if helgnamn(t) or t.dayofweek >= 5]
    if not ledig:
        return None
    namn, kvar = [], list(ledig)
    for storhelg, delar in STORHELG.items():
        x = [t for t in ledig if helgnamn(t) in delar]
        if len(x) >= 2:
            while x[-1] + DYGN in kvar and x[-1] + DYGN not in x:          # lördagen och söndagen direkt efter räknas in
                x.append(x[-1] + DYGN)
            namn.append(f"{storhelg} ({VDAG[x[0].dayofweek]} till {VDAG[x[-1].dayofweek]})")
            kvar = [t for t in kvar if t not in x]
    namn += [helgnamn(t) for t in kvar if helgnamn(t)]
    L = [t for t in kvar if not helgnamn(t)]
    if L:
        namn.append("helgen" if len(L) > 1 or not namn else VDAG[L[0].dayofweek] + "en")
    x = float(np.mean([e[T.index(t)] for t in ledig]))
    s = f"{stor(lista(namn))} drar ner förbrukningen"
    if x <= -5:
        s += f" och sänker priset med ungefär {ore(-x)} öre per dag jämfört med en vanlig vardag"
        if any(t.dayofweek == 0 and t not in ledig and t > ledig[0] for t in T):
            s += ". Den effekten är borta när arbetsveckan börjar på måndag"
    return s + "."


def om_gas(idag):
    fil = m.DATA / "gas.parquet"
    if not fil.exists():
        return None
    g = pd.read_parquet(fil).gas.dropna()
    g = g[g.index <= idag]
    if g.empty or (idag - g.index.max()).days > 6:
        return None
    nu = g.iloc[-1]
    tva = g[(g.index <= idag - 12 * DYGN) & (g.index >= idag - 18 * DYGN)]
    ar = g[(g.index >= idag - 380 * DYGN) & (g.index <= idag - 350 * DYGN)]
    s = f"Gasen kostar {tal(nu)} euro per MWh"
    if len(tva):
        a = tva.mean()
        s += ", ungefär som för två veckor sedan" if abs(nu / a - 1) < .05 else f", {'upp' if nu > a else 'ner'} från {tal(a)} för två veckor sedan"
    if len(ar) and abs(nu / ar.mean() - 1) >= .15:
        q = nu / ar.mean()
        andrad = len(tva) and abs(nu / tva.mean() - 1) >= .05
        men = " men" if andrad and (nu > tva.mean()) != (q > 1) else " och"
        s += f"{men} {'ungefär dubbelt så dyr som' if 1.8 <= q < 2.3 else 'mycket dyrare än' if q >= 2.3 else 'dyrare än' if q > 1 else 'billigare än'} för ett år sedan ({tal(ar.mean())})"
    return s + ". Den styr ofta elpriset på kontinenten när det inte blåser."


# ---------- rubrik ----------

def rubrik(p, E, T, d):
    """p = [dygn] spot i öre: sista kända dygnet och de sex i prognosen. En rad om vart priset är på väg och varför."""
    p = np.asarray(p, "float64")
    dagar = [T[0] - DYGN] + list(T)
    # med avgifter är vardagar november–mars dyrare (höglast): en dag pekas bara ut om den sticker ut på båda sätten
    avg = 1.25 * p + [30.7 if t.month in (11, 12, 1, 2, 3) and t.dayofweek < 5 and t not in d.se else 0 for t in dagar]
    a, b = p[:3].mean(), p[-3:].mean()
    ord_ = {1: {"vind": "vinden mojnar", "temp": "det blir kallare", "karn": "kärnkraft faller bort", "kalender": "helgen är över"},
            -1: {"vind": "det blåser upp", "temp": "det blir mildare", "karn": "mer kärnkraft kommer igång", "kalender": "helgen kommer"}}
    if abs(b - a) >= max(15, .22 * max(a, b)):
        t = 1 if b > a else -1
        # saker som drar åt samma håll: antingen ändras de under perioden eller så skiljer de sig från veckan före
        kraft = {}
        for x, e in E.items():
            e = np.asarray(e, "float64")
            under, mot = t * (e[-3:].mean() - e[:2].mean()), t * e.mean()
            kraft[x] = .8 * under if x == "kalender" else max(under, .6 * mot)
        k = [x for x in sorted(kraft, key=kraft.get, reverse=True) if kraft[x] >= .2 * abs(b - a)][:2]
        return ("Stigande pris" if t > 0 else "Sjunkande pris") + (" när " + lista(ord_[t][x] for x in k) if k else " de närmaste dagarna")

    def topp(x, t):
        """Dagarna runt högsta (t=1) eller lägsta (t=-1) priset, om de sticker ut från resten."""
        i = int((t * x).argmax())
        g = [j for j in range(len(x)) if t * (x[j] - x[i]) >= -.1 * abs(x[i]) - 4]
        rest = [x[j] for j in range(len(x)) if j not in g]
        if len(g) > 3 or g != list(range(g[0], g[-1] + 1)) or not rest or t * (x[i] / max(np.mean(rest), 1) - 1) < (.25 if t > 0 else .3):
            return None
        return g
    for t, ord2 in ((1, "Dyrast"), (-1, "Billigast")):
        g = topp(p, t)
        if g and topp(avg, t) == g:
            n = dag(dagar[g[0]]) if len(g) == 1 else f"{dag(dagar[g[0]])} {'och' if len(g) == 2 else 'till'} {dag(dagar[g[-1]])}"
            return f"{ord2} på {n}" + (", sedan lugnare" if t > 0 and g[-1] <= 2 else ", sedan stiger det igen" if t < 0 and g[-1] <= 2 else "")
    if p.max() - p.min() >= max(40, .6 * p.mean()):
        return "Priset svänger mycket från dag till dag"
    return "Ganska jämnt pris de närmaste dagarna"


# ---------- spann och veckosnitt ----------

ANDEL = [.08, .92]        # ger 8 av 10 rätt i bakåttestet (10–90 räcker bara till ungefär 77 %)


def dygnsspann(oos, o, dygn=300):
    """Troligt spann för dygnssnittet, efter hur fel det har varit lika många dygn framåt. EUR/MWh: [[lägst, högst], ...]"""
    g = oos[oos.y.notna()].groupby(["D", "T", "L"])[["y", "M", "s"]].mean().reset_index()
    g = g[g.D > g.D.max() - dygn * DYGN]
    q = ((g.y - g.M) / g.s).groupby(g.L.astype(int)).quantile(ANDEL).unstack()
    x = o.groupby("T")[["M", "s", "L"]].mean()
    return [[max(r.M + q.loc[int(r.L), a] * r.s, 0) for a in ANDEL] for r in x.itertuples()]


def veckofel(oos, n, dygn=300):
    """Samma sak för snittet av de n närmaste prognosdygnen, som andel av prisnivån."""
    q = oos[oos.y.notna() & (oos.L <= n + 1)].groupby(["D", "T"])[["y", "M", "s"]].mean().groupby("D")
    g, antal = q.mean(), q.size()
    g = g[(antal == n) & (g.index > g.index.max() - dygn * DYGN)]
    return tuple(np.quantile((g.y - g.M) / g.s, ANDEL)) if len(g) >= 40 else (-.4, .4)


def veckolista(d, oos, logg, k, antal=6):
    """Hur bra veckosnitten har blivit: [år, vecka, vår prognos på söndagen innan, utfall, 1 = bakåttest]. Utfall är null tills veckan är slut."""
    dyg = lambda t: float(np.mean(d.P["SE3"][d.pos[t]])) * k if t in d.pos and np.isfinite(d.P["SE3"][d.pos[t]]).all() else None
    man = d.sista - pd.Timedelta(days=d.sista.dayofweek)
    ut = []
    for i in range(antal):
        w = man - 7 * i * DYGN
        dagar = [w + j * DYGN for j in range(7)]
        x, test = logg[(logg.sista == w)].groupby("T").p.mean(), 0
        if len(x) < 6:
            y = oos[oos.D == w - DYGN]
            x, test = y.groupby("T").M.mean() * k, 1
        if dyg(w) is None or any(t not in x.index for t in dagar[1:]):
            continue
        utfall = [dyg(t) for t in dagar]
        iso = w.isocalendar()
        ut.append([int(iso.year), int(iso.week), round((dyg(w) + sum(float(x[t]) for t in dagar[1:])) / 7), None if None in utfall else round(sum(utfall) / 7), test])
    return ut


# ---------- allt ihop ----------

def text(d, o, E, k, oos, logg, nu=None):
    """o: dagens prognos med Mo (öre). E: {sak: del i öre per prognosdygn}. Ger delen 'vecka' i prognos.json."""
    nu = nu or pd.Timestamp.now("UTC")
    idag = nu.tz_convert(m.TZ).tz_localize(None).normalize()
    T = [pd.Timestamp(t) for t in sorted(o["T"].unique())]
    p = o.groupby("T").Mo.mean()
    K = d.sista
    sn, sk = historik(d, "vN", sum(m.GW_N.values())), historik(d, "vK", sum(m.GW_K.values()))
    N = lambda namn, t: float(np.nanmean(d.N[namn][d.pos[t]]))
    vn = lambda t: 100 * N("vN", t) / sum(m.GW_N.values())
    vk = lambda t: 100 * N("vK", t) / sum(m.GW_K.values())
    forra = [K - i * DYGN for i in range(7)]
    hist = lambda namn, t: float(np.nanmean(np.where(np.isnan(d.W[namn, 1][d.pos[t]]), d.N[namn][d.pos[t]], d.W[namn, 1][d.pos[t]])))
    ts = [N("tSE", t) for t in T]
    tf = float(np.mean([hist("tSE", t) for t in forra]))
    # en liten ändring åt ena hållet kan ge brus åt det andra: kyla ska inte sänka priset, och mer kärnkraft ska inte höja det
    E = dict(E)
    E["temp"] = np.where((np.array(ts) - tf) * np.asarray(E["temp"]) < 0, E["temp"], 0)
    E["kalender"] = np.minimum(E["kalender"], 0)

    noter = []
    for t in pd.date_range(max(idag, K - DYGN), T[-1]):
        if t not in d.pos or not np.isfinite(d.N["vN"][d.pos[t]]).any():
            continue
        h = helgnamn(t)
        noter.append([f"{t:%Y-%m-%d}", (stor(h) + ". " if h else "") + stor(vindord(vindklass(sn, t, vn(t)), vindklass(sk, t, vk(t)))), round(N("tSE", t))])

    varfor = [["Vind", om_vind(T, [vn(t) for t in T], [vk(t) for t in T], sn, sk, E["vind"])]]
    x = om_temp(T, ts, tf, E["temp"])
    if x:
        varfor.append(["Temperatur", x])
    if (m.DATA / "umm.parquet").exists():
        import umm
        karn = umm.tabeller([idag], [nu])["kk_SE"][0, 8:]
        varfor.append(["Kärnkraft", om_karn(nu, T, karn, E["karn"])])
    x = om_helg(d, T, E["kalender"])
    if x:
        varfor.append(["Helg", x])
    x = om_gas(idag)
    if x:
        varfor.append(["Gas", x])

    kand = lambda t: float(np.mean(d.P["SE3"][d.pos[t]])) * k
    fore = [[f"{t:%Y-%m-%d}", round(kand(t), 1)] for t in pd.date_range(K - 13 * DYGN, K) if np.isfinite(d.P["SE3"][d.pos[t]]).all()]
    # kalenderveckan som första prognosdygnet ligger i
    man = T[0] - pd.Timedelta(days=T[0].dayofweek)
    v = [man + i * DYGN for i in range(7)]
    okand = [t for t in v if t in p.index]
    med = [kand(t) if t <= K else float(p[t]) for t in v if t <= K or t in p.index]
    lo, hi = veckofel(oos, len(okand))
    s = float(o.s.mean()) * k * len(okand) / len(med)
    # vad som ändrats sedan prognosen dygnet före
    for_ = logg[logg.sista == K - DYGN].groupby("T").p.mean() if len(logg) else pd.Series(dtype=float)
    sedan = [[f"{t:%Y-%m-%d}", round(float(p[t] - for_[t]))] for t in T if t in for_.index]
    iso = man.isocalendar()
    return {
        "nr": [int(iso.year), int(iso.week)], "band": [round(max(np.mean(med) + lo * s, 0)), round(np.mean(med) + hi * s)],
        "spann": [[round(a * k), round(b * k)] for a, b in dygnsspann(oos, o)],
        "rubrik": rubrik([kand(K)] + [float(p[t]) for t in T], E, T, d), "varfor": varfor, "noter": noter,
        "del": {a: [round(float(x)) for x in b] for a, b in E.items()}, "fore": fore, "sedan": sedan, "veckor": veckolista(d, oos, logg, k),
    }


if __name__ == "__main__":
    print(json.dumps(json.loads(open("ut/prognos.json", encoding="utf-8").read()).get("vecka"), ensure_ascii=False, indent=1))
