"""Nord Pools öppna marknadsmeddelanden (UMM): planerade och oplanerade stopp i kärnkraft och överföring.

Alla versioner av varje meddelande sparas med publiceringstid. Därför går det att räkna ut vad som var känt en viss dag,
till exempel vilket datum en reaktor då väntades tillbaka.
"""
import json
import pathlib
import time
import urllib.parse

import numpy as np
import pandas as pd

D = pathlib.Path("data")
URL = "https://ummapi.nordpoolgroup.com/messages?"
OMR = {"SE2": "10Y1001A1001A45N", "SE3": "10Y1001A1001A46L", "SE4": "10Y1001A1001A47J", "FI": "10YFI-1--------U"}
START = "2023-01-01"
KARN = {"SE": {"Forsmark Block1": 1040, "Forsmark Block2": 1121, "Forsmark Block3": 1172, "Oskarshamn 3": 1400, "Ringhals Block3": 1074, "Ringhals Block4": 1134},
        "FI": {"Olkiluoto 1": 890, "Olkiluoto 2": 890, "Olkiluoto 3": 1600, "Loviisa 1": 507, "Loviisa 2": 507}}
LED = {"n": {("SE2", "SE3"): 7300}, "syd": {("SE3", "SE4"): 6200},
       "ut": {("SE3", "FI"): 1200, ("SE3", "NO1"): 2095, ("SE3", "DK1"): 715, ("SE4", "DE"): 615, ("SE4", "PL"): 600, ("SE4", "LT"): 700, ("SE4", "DK2"): 1300},
       "in": {("FI", "SE3"): 1200, ("NO1", "SE3"): 2145, ("DK1", "SE3"): 715, ("DE", "SE4"): 615, ("PL", "SE4"): 600, ("LT", "SE4"): 700, ("DK2", "SE4"): 1700}}


def _enhet(namn):
    n = (namn or "").lower().replace("block ", "block")
    for land in KARN.values():
        for k in land:
            a, b = k.lower().split()
            if n.startswith(a) and (b in n or n.rstrip().endswith(b[-1])):
                return k
    return None


def _rader(m):
    ut = []
    bas = (m["messageId"], int(m["version"]), m["publicationDate"], int(m["eventStatus"]))
    for u in (m.get("productionUnits") or []) + (m.get("generationUnits") or []):
        k = _enhet(u.get("productionUnitName") or u.get("name"))
        if k and u.get("fuelType") == 14:
            ut += [(*bas, k, p["eventStart"], p["eventStop"], p.get("availableCapacity"), u.get("installedCapacity")) for p in u.get("timePeriods") or []]
    for u in m.get("transmissionUnits") or []:
        k = "{}>{}".format(*(str(u.get(x)).split("-")[0] for x in ("outAreaName", "inAreaName")))
        a, b = str(u.get("name")).split("→") if "→" in str(u.get("name")) else k.split(">")
        k = f"{a.strip().split('-')[0]}>{b.strip().split('-')[0]}"
        ut += [(*bas, k, p["eventStart"], p["eventStop"], p.get("availableCapacity"), u.get("installedCapacity")) for p in u.get("timePeriods") or []]
    return ut


def hamta():
    from hamta import get
    fil = D / "umm.parquet"
    gammal = pd.read_parquet(fil) if fil.exists() else None
    nu = pd.Timestamp.now("UTC")
    start = pd.Timestamp(START, tz="UTC") if gammal is None else nu - pd.Timedelta(days=12)
    alla = []
    for q in ([{"fuelTypes": 14, "areas": OMR[z]} for z in ("SE3", "FI")] + [{"messageTypes": 3, "areas": OMR[z]} for z in ("SE3", "SE4")]):
        a = start
        while a < nu:
            b = min(a + pd.Timedelta(days=120), nu + pd.Timedelta(hours=1))
            skip = 0
            while True:
                r = get(URL + urllib.parse.urlencode({"limit": 1000, "skip": skip, "includeOutdated": "true", "publicationStartDate": f"{a:%Y-%m-%dT%H:%M:%SZ}", "publicationStopDate": f"{b:%Y-%m-%dT%H:%M:%SZ}", **q}))
                it = r["items"]
                for m in it:
                    alla += _rader(m)
                skip += len(it)
                if not it or skip >= r["total"]:
                    break
                time.sleep(.3)
            a = b
            time.sleep(.3)
    d = pd.DataFrame(alla, columns=["id", "ver", "pub", "status", "enhet", "start", "slut", "kvar", "inst"])
    for k in ("pub", "start", "slut"):
        d[k] = pd.to_datetime(d[k], utc=True, format="ISO8601")
    d["kvar"] = pd.to_numeric(d.kvar)
    if gammal is not None:
        d = pd.concat([gammal, d])
    d = d.drop_duplicates(["id", "ver", "enhet", "start", "slut"], keep="last").sort_values("pub").reset_index(drop=True)
    d.to_parquet(fil)
    return d


def tillganglig(d, enhet, max_mw, utf, dagar, tider, fram=8, bak=8, upp=0):
    """[utfärdande, dag -bak…+fram] tillgänglig effekt i medeltal per svenskt dygn, enligt det som var publicerat vid utfärdandet.

    upp: timmar från att en reaktor kopplas in efter ett helt stopp till full effekt (meddelandena säger oftast 20–100, i mitten runt 48)."""
    q = d[d.enhet == enhet]
    n = bak + fram + 1
    ut = np.full((len(utf), n), float(max_mw))
    if q.empty:
        return ut
    ns = lambda s: s.astype("int64").to_numpy() if hasattr(s, "astype") else s
    tim = lambda s: s.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy().astype("datetime64[m]").astype("int64") / 60
    pub, a, b = tim(q.pub), tim(q.start), tim(q.slut)
    kod, _ = pd.factorize(q.id)
    ver, st, kv = q.ver.to_numpy(), q.status.to_numpy(), q.kvar.to_numpy("float64")
    for i, (D0, t) in enumerate(zip(utf, tider)):
        t0 = (D0 - pd.Timedelta(days=bak)).tz_localize("Europe/Stockholm").tz_convert("UTC").tz_localize(None)
        t0 = np.datetime64(t0, "m").astype("int64") / 60
        ti = np.datetime64(t.tz_convert("UTC").tz_localize(None), "m").astype("int64") / 60
        s = np.where((pub <= ti) & (b > t0 - upp) & (a < t0 + n * 24))[0]
        if not len(s):
            continue
        # senaste versionen av varje meddelande: även versioner som flyttat stoppet utanför fönstret räknas
        kn = np.where(pub <= ti)[0]
        sen = {}
        for r in kn[np.isin(kod[kn], kod[s])]:
            if ver[r] > sen.get(kod[r], -1):
                sen[kod[r]] = ver[r]
        x = np.full(n * 24, float(max_mw))
        for r in s:
            if st[r] == 1 and sen[kod[r]] == ver[r] and np.isfinite(kv[r]):
                p0, p1 = max(0, int(round(a[r] - t0))), max(0, min(n * 24, int(round(b[r] - t0))))
                x[p0:p1] = np.minimum(x[p0:p1], kv[r])
                if upp and kv[r] < .1 * max_mw and b[r] - a[r] >= 24:
                    z = np.arange(p1, min(n * 24, int(b[r] - t0) + upp + 1))
                    x[z] = np.minimum(x[z], np.clip((z + .5 - (b[r] - t0)) / upp, 0, 1) * max_mw)
        ut[i] = x.reshape(n, 24).mean(axis=1)
    return ut


def tabeller(utf, tider, upp=0):
    """Samlade tabeller i GW: kärnkraft SE/FI och överföring norrifrån, söderut, ut ur och in till södra Sverige."""
    d = pd.read_parquet(D / "umm.parquet")
    g = {f"kk_{l}": {k: v for k, v in e.items()} for l, e in KARN.items()}
    g |= {f"tr_{l}": {f"{a}>{b}": v for (a, b), v in e.items()} for l, e in LED.items()}
    return {k: sum(tillganglig(d, e, mw, utf, None, tider, upp=upp if k[:2] == "kk" else 0) for e, mw in v.items()) / 1000 for k, v in g.items()}


if __name__ == "__main__":
    try:
        d = hamta()
        print("meddelanden", d.id.nunique(), "rader", len(d), d.pub.min(), "–", d.pub.max())
    except Exception as e:                 # utan nya meddelanden används de som redan finns
        print("::warning::kunde inte hämta marknadsmeddelanden:", type(e).__name__, str(e)[:120])
    if not (D / "umm.parquet").exists():
        raise SystemExit(0)
    nu = pd.Timestamp.now("UTC")
    dag = nu.tz_convert("Europe/Stockholm").tz_localize(None).normalize()
    for k, v in tabeller([dag], [nu]).items():
        print(k, "från i dag:", v.round(2).tolist()[0][8:])
