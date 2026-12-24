"""Prov: Nord Pools öppna marknadsmeddelanden (UMM) om kärnkraft."""
import json, urllib.request, urllib.error
def get(u):
    try:
        with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "elprisprognos (github.com/snej-81/elprisprognos)", "Accept": "application/json"}), timeout=60) as r: return json.load(r)
    except urllib.error.HTTPError as e: return {"FEL": e.code, "t": e.read()[:300].decode("utf8", "replace")}
    except Exception as e: return {"FEL": repr(e)[:200]}
B = "https://ummapi.nordpoolgroup.com/messages"
r = get(B + "?limit=1"); print(json.dumps(r)[:3500])
for q in ("?limit=3&fuelTypes=14", "?limit=3&fuelTypes=14&areas=10Y1001A1001A46L", "?limit=3&fuelTypes=14&areas=10Y1001A1001A46L&status=Active", "?limit=3&fuelTypes=14&areas=10Y1001A1001A46L&publicationStartDate=2024-09-01T00:00:00Z&publicationStopDate=2024-09-20T00:00:00Z", "?limit=3&fuelTypes=14&areas=10Y1001A1001A46L&includeOutdated=true"):
    r = get(B + q); it = r.get("items") if isinstance(r, dict) else r
    print("\n##", q, r.get("total") if isinstance(r, dict) else "", str(r)[:200] if not it else "")
    for m in (it or [])[:3]: print("  ", json.dumps({k: m.get(k) for k in ("messageId", "version", "isOutdated", "publicationDate", "eventStatus", "eventStart", "eventStop", "unavailabilityType", "messageType", "reasonCode", "remarks")}, ensure_ascii=False)[:500]); print("      ", json.dumps(m.get("productionUnits") or m.get("generationUnits"), ensure_ascii=False)[:700])
