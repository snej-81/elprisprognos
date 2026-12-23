"""Engångsprov: svarar källorna, vilka fält och licenser gäller?"""
import json, time, urllib.request, urllib.error
def get(u):
    try:
        with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "elprisprognos (github.com/snej-81/elprisprognos)"}), timeout=60) as r:
            return json.load(r)
    except urllib.error.HTTPError as e: return {"FEL": e.code, "text": e.read()[:300].decode("utf8", "replace")}
    except Exception as e: return {"FEL": repr(e)[:200]}
print("== Energy-Charts")
for z in "SE1 SE2 SE3 SE4 NO1 NO2 NO3 NO4 NO5 DK1 DK2 FI EE LT LV PL DE-LU NL".split():
    r = get(f"https://api.energy-charts.info/price?bzn={z}&start=2024-04-01&end=2024-04-02"); s = get(f"https://api.energy-charts.info/price?bzn={z}&start=2026-12-23&end=2026-12-24")
    print(z, len(r.get("price", [])), len(s.get("price", [])), (s.get("price") or [None])[-1], s.get("license_info"), {k: v for k, v in r.items() if k in ("FEL", "text")}); time.sleep(1.5)
print("== Energi Data Service")
r = get('https://api.energidataservice.dk/dataset/DayAheadPrices?limit=12&sort=TimeUTC%20desc'); print(json.dumps(r)[:900])
print("== Open-Meteo tidigare körningar")
v = ",".join(f"{x}_previous_day{n}" for x in ("temperature_2m", "wind_speed_100m", "shortwave_radiation") for n in (1, 4, 7))
for m in ("", "&models=ecmwf_ifs025", "&models=icon_seamless", "&models=gfs_seamless"):
    for d in ("2024-02-10", "2024-05-10", "2025-06-10", "2026-12-22"):
        r = get(f"https://previous-runs-api.open-meteo.com/v1/forecast?latitude=57.7,54.2&longitude=12.0,6.8&hourly={v}&start_date={d}&end_date={d}&wind_speed_unit=ms")
        r = r if isinstance(r, list) else [r]
        r2 = get(f"https://previous-runs-api.open-meteo.com/v1/forecast?latitude=57.7,54.2&longitude=12.0,6.8&hourly={v}&start_date={d}&end_date={d}&wind_speed_unit=ms{m}") if m else r
        r2 = r2 if isinstance(r2, list) else [r2]
        h = r2[0].get("hourly"); print(m or "standard", d, {k.replace("_previous_day", "~"): sum(x is not None for x in a) for k, a in h.items() if k != "time"} if h else r2[0])
print("== Open-Meteo prognos")
r = get("https://api.open-meteo.com/v1/forecast?latitude=57.7&longitude=12.0&hourly=temperature_2m,wind_speed_100m,shortwave_radiation&forecast_days=10&wind_speed_unit=ms"); h = r.get("hourly", {}); print({k: sum(x is not None for x in a) for k, a in h.items()} or r)
