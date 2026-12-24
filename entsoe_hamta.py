"""Hämtar kraftsystemdata från ENTSO-E: kärnkraft, vatten, last, överföringskapacitet och flöden.

Varje serie sparas för sig och byggs på dag för dag. Svarar ENTSO-E inte behålls det som redan finns,
och prognosen görs ändå. Nyckeln läses ur miljövariabeln ENTSOE_TOKEN och skrivs aldrig ut.
"""
import os
import pathlib
import time
import warnings
from concurrent import futures

import pandas as pd

warnings.filterwarnings("ignore")
D = pathlib.Path("data/entsoe")
TZ = "Europe/Stockholm"
START = "2024-04-01"

GRANSER = [("SE_2", "SE_3"), ("SE_3", "SE_4"), ("SE_3", "NO_1"), ("SE_3", "FI"), ("SE_3", "DK_1"), ("SE_4", "DE_LU"), ("SE_4", "PL"), ("SE_4", "LT")]


def _serie(x, kol=0):
    if isinstance(x, pd.DataFrame):
        x = x.iloc[:, kol]
    return x.astype("float64")


def serier(c):
    s = {
        "karn_se": lambda a, b: _serie(c.query_generation("SE_3", start=a, end=b, psr_type="B14")),
        "karn_fi": lambda a, b: _serie(c.query_generation("FI", start=a, end=b, psr_type="B14")),
        "vatten_se": lambda a, b: _serie(c.query_generation("SE", start=a, end=b, psr_type="B12")),
        "mag_se": lambda a, b: _serie(c.query_aggregate_water_reservoirs_and_hydro_storage("SE", start=a, end=b)),
        "mag_no": lambda a, b: _serie(c.query_aggregate_water_reservoirs_and_hydro_storage("NO", start=a, end=b)),
        "last_se3": lambda a, b: _serie(c.query_load_forecast("SE_3", start=a, end=b, process_type="A31"), 1),
        "last_de": lambda a, b: _serie(c.query_load_forecast("DE_LU", start=a, end=b, process_type="A31"), 1),
        "flode_SE_2_SE_3": lambda a, b: _serie(c.query_crossborder_flows("SE_2", "SE_3", start=a, end=b)),
    }
    for x, y in GRANSER:
        s[f"ntc_{x}_{y}"] = lambda a, b, x=x, y=y: _serie(c.query_net_transfer_capacity_weekahead(x, y, start=a, end=b))
        s[f"ntc_{y}_{x}"] = lambda a, b, x=x, y=y: _serie(c.query_net_transfer_capacity_weekahead(y, x, start=a, end=b))
    return s


def _dygn(s):
    """Dygnsmedel i svensk tid; en framåtblickande serie får behålla framtida dagar."""
    s = s[~s.index.duplicated(keep="last")].tz_convert(TZ)
    return s.groupby(s.index.tz_localize(None).normalize()).mean()


def hamta(namn, f, tid):
    from entsoe.exceptions import NoMatchingDataError
    fil = D / f"{namn}.parquet"
    gammal = pd.read_parquet(fil)["v"] if fil.exists() else pd.Series(dtype="float64")
    slut = pd.Timestamp.now(TZ).normalize() + pd.Timedelta(days=9 if namn.startswith(("ntc", "last")) else 0)
    bak = 35 if namn.startswith("mag") else 9
    a = pd.Timestamp(START, tz=TZ) if gammal.empty else (min(gammal.index.max().tz_localize(TZ), slut) - pd.Timedelta(days=bak))
    fel = None
    while a < slut and time.time() < tid:
        b = min(a + pd.Timedelta(days=180), slut)
        for i in range(5):
            try:
                ny = _dygn(f(a, b))
                gammal = ny.combine_first(gammal)
                pd.DataFrame({"v": gammal.sort_index()}).to_parquet(fil)
                break
            except NoMatchingDataError:
                break
            except Exception as e:                       # felets text kan innehålla frågans adress, så bara typen skrivs ut
                fel = type(e).__name__
                if time.time() > tid:
                    break
                time.sleep(4 * (i + 1))
        else:
            return f"{namn}: gav upp vid {a:%Y-%m-%d} ({fel}), har {len(gammal)} dygn"
        a = b
    return f"{namn}: {len(gammal)} dygn" + (f", {gammal.index.min():%Y-%m-%d} – {gammal.index.max():%Y-%m-%d}, senast {gammal.iloc[-1]:.0f}" if len(gammal) else "")


def main(minuter=60):
    from entsoe import EntsoePandasClient
    nyckel = os.environ.get("ENTSOE_TOKEN", "").strip()
    if not nyckel:
        print("ingen ENTSO-E-nyckel, hoppar över")
        return
    D.mkdir(parents=True, exist_ok=True)
    import logging
    logging.disable(logging.CRITICAL)
    c = EntsoePandasClient(api_key=nyckel, retry_count=1, timeout=75)
    t0, tid = time.time(), time.time() + minuter * 60
    with futures.ThreadPoolExecutor(5) as ex:
        for r in ex.map(lambda k: hamta(k[0], k[1], tid), serier(c).items()):
            print(" ", r, f"{time.time() - t0:.0f} s", flush=True)
    alla = {p.stem: pd.read_parquet(p)["v"] for p in sorted(D.glob("*.parquet"))}
    if alla:
        pd.DataFrame(alla).to_parquet("data/entsoe.parquet")


if __name__ == "__main__":
    import sys
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 60)
