"""Hämtar öppna data: arkiverade väderprognoser (Open-Meteo) och spotpriser (Energi Data Service, elprisetjustnu.se).

Allt sparas i data/, som ligger i GitHubs cache och inte i repot. Saknas cachen byggs historiken upp på nytt.
"""
import datetime as dt
import http.client
import json
import pathlib
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent import futures

import pandas as pd

D = pathlib.Path("data")
TZ = "Europe/Stockholm"
START = "2024-04-01"
UA = {"User-Agent": "elprisprognos (github.com/snej-81/elprisprognos)"}
VAR = {"W": "wind_speed_100m", "T": "temperature_2m", "R": "shortwave_radiation"}

# namn: (latitud, longitud, variabler)  W = vind på 100 m, T = temperatur, R = solinstrålning
PUNKTER = {
    "se1_markbygden": (65.4, 20.6, "W"), "se1_lulea": (65.6, 22.1, "T"),
    "se2_blakliden": (64.1, 18.0, "W"), "se2_jamtland": (63.2, 14.6, "WT"), "se2_sundsvall": (62.4, 16.3, "W"),
    "se3_stockholm": (59.3, 18.0, "TR"), "se3_goteborg": (57.7, 12.0, "WT"), "se3_dalarna": (60.6, 14.6, "W"),
    "se3_vastergotland": (58.3, 13.2, "WR"), "se3_ostergotland": (58.3, 15.6, "W"),
    "se4_malmo": (55.6, 13.1, "WTR"), "se4_smaland": (56.8, 15.9, "W"),
    "no1_oslo": (59.9, 10.7, "T"), "no2_lista": (58.2, 7.0, "WT"), "no3_fosen": (63.9, 10.3, "W"), "no5_bergen": (60.4, 5.3, "T"),
    "fi_osterbotten": (64.3, 24.5, "W"), "fi_satakunta": (62.0, 21.9, "W"), "fi_helsingfors": (60.2, 24.9, "T"),
    "dk1_land": (56.3, 9.0, "WR"), "dk1_hornsrev": (55.5, 7.9, "W"), "dk2_kriegers": (55.0, 12.8, "W"), "dk2_sjalland": (55.6, 12.1, "WT"),
    "de_nordsjon": (54.2, 6.8, "W"), "de_schleswig": (54.5, 9.0, "W"), "de_niedersachsen": (53.0, 8.5, "WT"),
    "de_brandenburg": (52.5, 13.0, "WR"), "de_nrw": (51.5, 7.5, "TR"), "de_bayern": (48.5, 11.5, "TR"),
    "pl_pommern": (54.2, 17.5, "W"), "pl_warszawa": (52.2, 21.0, "TR"),
    "lt_litauen": (55.5, 21.8, "WT"), "ee_estland": (58.6, 24.0, "W"), "nl_nordholland": (52.8, 5.0, "W"),
}


def get(url, forsok=12):
    """JSON med lugna omförsök. Open-Meteos minut- och timgränser respekteras genom att vänta."""
    vanta = 3
    for i in range(forsok):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=45) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            txt = e.read()[:300].decode("utf8", "replace")
            if e.code == 404:
                return None
            if e.code == 429 and "aily" in txt:      # dagsgränsen gäller GitHubs dator, som många delar: nästa körning hamnar på en annan
                raise RuntimeError(f"dagsgränsen är nådd: {url[:60]}")
            if e.code == 429:
                vanta = 900 if "ourly" in txt else 65
            elif e.code < 500:
                raise RuntimeError(f"{e.code} {txt} {url[:160]}")
            print(f"  försök {i + 1}: {e.code} {txt[:90]!r}", flush=True)
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, json.JSONDecodeError) as e:
            print(f"  försök {i + 1}: {str(e)[:90]}", flush=True)
        if i == forsok - 1:
            raise RuntimeError(f"inget svar efter {forsok} försök: {url[:160]}")
        time.sleep(vanta)
        vanta = min(vanta * 2, 30)


BAS = {"tidigare": "https://previous-runs-api.open-meteo.com/v1/forecast?", "nu": "https://api.open-meteo.com/v1/forecast?"}


def _vader(tjanst, namn, vs, falt, **tid):
    """En fråga för flera platser med samma variabler. falt(v) ger {kolumnändelse: fältnamn}."""
    f = {k: x for v in vs for k, x in falt(v).items()}
    r = get(BAS[tjanst] + urllib.parse.urlencode(dict(
        latitude=",".join(str(PUNKTER[n][0]) for n in namn), longitude=",".join(str(PUNKTER[n][1]) for n in namn),
        hourly=",".join(f.values()), wind_speed_unit="ms", timezone="UTC", **tid), safe=","))
    r = r if isinstance(r, list) else [r]
    return pd.concat([pd.DataFrame({f"{n}|{k}": h["hourly"][x] for k, x in f.items()}, index=pd.to_datetime(h["hourly"]["time"], utc=True), dtype="float32")
                      for n, h in zip(namn, r)], axis=1)


def _grupper(namn):
    g = {}
    for n in namn:
        g.setdefault(PUNKTER[n][2], []).append(n)
    return [(v[i:i + 9], k) for k, v in g.items() for i in range(0, len(v), 9)]


TIDIGARE = lambda v: {f"{v}|{n}": f"{VAR[v]}_previous_day{n}" for n in range(1, 8)}


def vader_historik():
    """Prognoserna som de såg ut 1–7 dygn i förväg. Kolumner: punkt|variabel|dygn. En fil per plats, så att avbrott inte kostar något."""
    (D / "vader").mkdir(exist_ok=True)
    idag = pd.Timestamp.now("UTC").normalize().tz_localize(None)
    fil = lambda n: D / "vader" / f"{n}.parquet"
    lock, t0 = threading.Lock(), time.time()

    def bygg(n):
        delar, start = [], pd.Timestamp(START)
        while start <= idag:
            slut = min(start + pd.Timedelta(days=180), idag)
            delar.append(_vader("tidigare", [n], PUNKTER[n][2], TIDIGARE, start_date=f"{start:%Y-%m-%d}", end_date=f"{slut:%Y-%m-%d}"))
            start = slut + pd.Timedelta(days=1)
        pd.concat(delar).to_parquet(fil(n))
        with lock:
            print(f"  {n}: byggd, {time.time() - t0:.0f} s", flush=True)

    saknas = [n for n in PUNKTER if not fil(n).exists()]
    with futures.ThreadPoolExecutor(4) as ex:
        list(ex.map(bygg, saknas))
    finns = [n for n in PUNKTER if n not in saknas]
    if finns:
        sen = min(pd.read_parquet(fil(n)).dropna().index.max() for n in finns).tz_localize(None).normalize() - pd.Timedelta(days=2)
        for grupp, vs in _grupper(finns):
            ny = _vader("tidigare", grupp, vs, TIDIGARE, start_date=f"{sen:%Y-%m-%d}", end_date=f"{idag:%Y-%m-%d}")
            for n in grupp:
                k = [c for c in ny if c.startswith(n + "|")]
                ny[k].combine_first(pd.read_parquet(fil(n))).astype("float32").to_parquet(fil(n))
    ut = pd.concat([pd.read_parquet(fil(n)) for n in PUNKTER], axis=1).sort_index()
    ut.to_parquet(D / "vader.parquet")
    return ut


def vader_nu():
    """Senaste prognosen, 9 dygn framåt. Kolumner: punkt|variabel."""
    n = pd.concat([_vader("nu", g, vs, lambda v: {v: VAR[v]}, forecast_days=10, past_days=1) for g, vs in _grupper(PUNKTER)], axis=1)
    n.to_parquet(D / "vader_nu.parquet")
    return n


def _eds(dataset, tid, pris, start):
    zoner = ["SE3", "SE4", "NO2", "DK1", "DK2", "DE"]
    q = urllib.parse.urlencode({"start": start, "filter": json.dumps({"PriceArea": zoner}), "columns": f"{tid},PriceArea,{pris}", "limit": 0, "timezone": "UTC"})
    r = get(f"https://api.energidataservice.dk/dataset/{dataset}?{q}")["records"]
    if not r:
        return pd.DataFrame()
    d = pd.DataFrame(r)
    d[tid] = pd.to_datetime(d[tid], utc=True).dt.floor("h")
    return d.pivot_table(index=tid, columns="PriceArea", values=pris, aggfunc="mean")


def _justnu(zon, dag):
    r = get(f"https://www.elprisetjustnu.se/api/v1/prices/{dag:%Y}/{dag:%m-%d}_{zon}.json", 4)
    if not r:
        return None, None
    s = pd.Series([x["EUR_per_kWh"] * 1000 for x in r], index=pd.to_datetime([x["time_start"] for x in r], utc=True))
    return s.groupby(s.index.floor("h")).mean(), r[-1].get("EXR")


def priser():
    """Timpriser i EUR/MWh samt senaste EUR/SEK-kurs."""
    fil = D / "priser.parquet"
    gammal = pd.read_parquet(fil) if fil.exists() else pd.DataFrame()
    nu = pd.Timestamp.now(TZ).tz_localize(None).normalize()
    if gammal.empty:
        delar = [_eds("Elspotprices", "HourUTC", "SpotPriceEUR", START)]
        delar.append(_eds("DayAheadPrices", "TimeUTC", "DayAheadPriceEUR", "2025-09-30"))
        p = delar[1].combine_first(delar[0])
    else:
        p = _eds("DayAheadPrices", "TimeUTC", "DayAheadPriceEUR", f"{nu - pd.Timedelta(days=6):%Y-%m-%d}").combine_first(gammal)
    # SE2 (norra Sverige) och reserv för SE3 från elprisetjustnu.se
    se2 = p["SE2"].dropna() if "SE2" in p else pd.Series(dtype=float)
    d = pd.Timestamp(START) if se2.empty else se2.index.max().tz_convert(TZ).tz_localize(None).normalize()
    nya, kurs = {}, None
    while d <= nu + pd.Timedelta(days=1):
        s, _ = _justnu("SE2", d)
        if s is not None:
            nya.update(s.to_dict())
        d += pd.Timedelta(days=1)
        time.sleep(.12)
    if nya:
        p = pd.concat([p, pd.DataFrame({"SE2ny": pd.Series(nya)})], axis=1, sort=True)
        p["SE2"] = p["SE2ny"].combine_first(p["SE2"]) if "SE2" in p else p["SE2ny"]
        p = p.drop(columns="SE2ny")
    for k in (1, 0):
        s, e = _justnu("SE3", nu + pd.Timedelta(days=k))
        if s is not None:
            kurs = kurs or e
            p = p.reindex(p.index.union(s.index))
            p["SE3"] = p["SE3"].combine_first(s)
    p.index.name = "tid"
    p = p.sort_index().astype("float64")
    p.to_parquet(fil)
    if kurs:
        (D / "kurs.json").write_text(json.dumps(kurs))
    return p


def gas():
    """Gaspriset på kontinenten, EUR/MWh per gasdygn (EEX spotindex, ur Energinets öppna data)."""
    q = urllib.parse.urlencode({"start": "2023-10-01", "columns": "GasDay,EEXSpotIndexEUR_MWh", "limit": 0})
    r = pd.DataFrame(get(f"https://api.energidataservice.dk/dataset/GasDailyBalancingPrice?{q}", 4)["records"])
    g = pd.Series(pd.to_numeric(r["EEXSpotIndexEUR_MWh"]).to_numpy(), pd.to_datetime(r["GasDay"]).dt.normalize(), name="gas").dropna()
    g = g[~g.index.duplicated()].sort_index().to_frame()
    g.to_parquet(D / "gas.parquet")
    return g


if __name__ == "__main__":
    D.mkdir(exist_ok=True)
    try:
        g = gas()
        print("gas", len(g), g.index.min().date(), "–", g.index.max().date(), g.gas.tail(5).round(1).tolist())
    except Exception as e:           # gasen är inte nödvändig: förra filen används
        print("::warning::kunde inte hämta gaspriset:", type(e).__name__, str(e)[:120])
    p = priser()
    t = time.time()
    print("priser", p.shape, p.index.min(), "–", p.index.max(), "saknas:", p.isna().sum().to_dict())
    try:
        n = vader_nu()
    except RuntimeError as e:        # tillfälligt avbrott hos vädertjänsten: väder från samma halvdygn duger, annars försök igen nästa gång
        fil = D / "vader_nu.parquet"
        alder = (time.time() - fil.stat().st_mtime) / 3600 if fil.exists() else 99
        print(f"::warning::{e} (förra väderprognosen är {alder:.1f} timmar gammal)")
        if alder > 12:
            (D / "avbrott").write_text("1")
            raise SystemExit(0)
        n = pd.read_parquet(fil)
    (D / "avbrott").unlink(missing_ok=True)
    print("prognos nu", n.shape, n.index.max(), "saknas:", int(n.isna().sum().sum()), f"{time.time() - t:.0f} s", flush=True)
    try:
        w = vader_historik()
    except RuntimeError as e:        # arkivet är inte nödvändigt för dagens prognos om det redan finns
        if not (D / "vader.parquet").exists():
            raise
        print("::warning::", e)
        w = pd.read_parquet(D / "vader.parquet")
    print("väderhistorik", w.shape, w.index.min(), "–", w.index.max(), "saknas:", round(float(w.isna().mean().mean()), 4))
