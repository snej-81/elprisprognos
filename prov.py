"""Prov: vad finns hos ENTSO-E för vår del av Europa?"""
import os, time, warnings
import pandas as pd
from entsoe import EntsoePandasClient
warnings.filterwarnings("ignore")
nyckel = os.environ.get("ENTSOE_TOKEN", "")
print("nyckel finns:", bool(nyckel), "längd", len(nyckel.strip()))
c = EntsoePandasClient(api_key=nyckel.strip(), retry_count=2, retry_delay=5, timeout=60)
TZ = "Europe/Stockholm"; T = lambda s: pd.Timestamp(s, tz=TZ)
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 34)
def prov(namn, f, visa=3):
    t = time.time()
    try:
        r = f(); n = getattr(r, "shape", "?"); print(f"\n## {namn}: {n} {time.time()-t:.0f} s"); print(r.tail(visa).to_string()[:1500])
    except Exception as e: print(f"\n## {namn}: FEL {type(e).__name__} {str(e).replace(nyckel, '***')[:160]}")
    time.sleep(.5)
a, b = T("2026-12-20"), T("2026-12-24"); a4 = T("2024-06-03")
for z in ("SE", "SE_3", "FI"): prov(f"produktion {z}", lambda: c.query_generation(z, start=a, end=b).resample("D").mean().round(0))
prov("produktion SE_3 2024", lambda: c.query_generation("SE_3", start=a4, end=a4 + pd.Timedelta(days=2)).resample("D").mean().round(0))
for z in ("SE", "SE_3", "NO", "NO_2"): prov(f"magasin {z}", lambda: c.query_aggregate_water_reservoirs_and_hydro_storage(z, start=T("2026-10-01"), end=b), 4)
for z in ("SE_3", "DE_LU"):
    prov(f"lastprognos {z}", lambda: c.query_load_forecast(z, start=a, end=T("2026-12-26")).resample("D").mean())
    prov(f"lastprognos vecka {z}", lambda: c.query_load_forecast(z, start=a, end=T("2027-01-03"), process_type="A31"), 8)
prov("vindprognos SE_3", lambda: c.query_wind_and_solar_forecast("SE_3", start=a, end=T("2026-12-26")).resample("D").mean())
par = [("SE_2", "SE_3"), ("SE_3", "SE_4"), ("SE_3", "NO_1"), ("SE_3", "FI"), ("SE_3", "DK_1"), ("SE_4", "DE_LU"), ("SE_4", "PL"), ("SE_4", "LT")]
for x, y in par:
    prov(f"NTC dag {x}>{y}", lambda: c.query_net_transfer_capacity_dayahead(x, y, start=a, end=b).to_frame("mw").resample("D").mean(), 2)
prov("NTC vecka SE_3>FI", lambda: c.query_net_transfer_capacity_weekahead("SE_3", "FI", start=a, end=T("2027-01-03")).to_frame("mw"), 3)
prov("flöde SE_2>SE_3", lambda: c.query_crossborder_flows("SE_2", "SE_3", start=a, end=b).to_frame("mw").resample("D").mean(), 2)
for z in ("SE", "SE_3", "FI"):
    prov(f"avbrott aggregat {z}", lambda: (lambda d: d[d.plant_type == "Nuclear"][[k for k in ("businesstype", "production_resource_name", "start", "end", "avail_qty", "nominal_power", "docstatus", "revision") if k in d]])(c.query_unavailability_of_generation_units(z, start=a, end=T("2027-01-05"))), 14)
prov("avbrott aggregat SE_3 hösten 2024", lambda: (lambda d: d[d.plant_type == "Nuclear"][[k for k in ("businesstype", "production_resource_name", "start", "end", "avail_qty", "docstatus", "revision") if k in d]])(c.query_unavailability_of_generation_units("SE_3", start=T("2024-09-01"), end=T("2024-09-10"))), 10)
prov("avbrott överföring SE_3>FI", lambda: c.query_unavailability_transmission("SE_3", "FI", start=a, end=T("2027-01-05")), 4)
