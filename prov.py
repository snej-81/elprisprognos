"""Prov: Nord Pools öppna marknadsmeddelanden (UMM) om överföring."""
import json, urllib.request, urllib.error, collections
def get(u):
    try:
        with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "elprisprognos (github.com/snej-81/elprisprognos)", "Accept": "application/json"}), timeout=90) as r: return json.load(r)
    except urllib.error.HTTPError as e: return {"FEL": e.code, "t": e.read()[:300].decode("utf8", "replace")}
    except Exception as e: return {"FEL": repr(e)[:200]}
B = "https://ummapi.nordpoolgroup.com/messages"
SE3 = "10Y1001A1001A46L"
for q in ("?limit=1&messageTypes=3", "?limit=1&messageTypes=Transmission", "?limit=1&messageTypes=TransmissionUnavailability", f"?limit=1&messageTypes=3&areas={SE3}", f"?limit=1&messageTypes=3&areas={SE3}&includeOutdated=true"):
    r = get(B + q); print("##", q, r.get("total"), str(r)[:900] if r.get("items") else str(r)[:300])
n = collections.Counter(); ex = {}
for a, z in (("SE3", SE3), ("SE4", "10Y1001A1001A47J")):
    r = get(B + f"?limit=2000&messageTypes=3&areas={z}&includeOutdated=true&publicationStartDate=2026-06-01T00:00:00Z&publicationStopDate=2026-12-24T10:00:00Z"); print(a, r.get("total"), len(r.get("items") or []))
    for m in r.get("items") or []:
        for t in m.get("transmissionUnits") or []:
            k = (t.get("name"), t.get("outAreaName"), t.get("inAreaName"), t.get("installedCapacity")); n[k] += 1; ex[k] = m
for k, v in n.most_common(60): print(v, k)
k = n.most_common(1)[0][0] if n else None
if k: print(json.dumps(ex[k], ensure_ascii=False)[:1500])
r = get(B + f"?limit=2000&fuelTypes=14&areas={SE3}&includeOutdated=true"); it = r.get("items") or []; print("kärnkraft", r.get("total"), len(it), collections.Counter((m["eventStatus"], m["messageType"]) for m in it), it and it[-1]["publicationDate"])
r = get(B + f"?limit=2000&skip=2000&fuelTypes=14&areas={SE3}&includeOutdated=true"); it = r.get("items") or []; print("nästa sida", len(it), it and it[-1]["publicationDate"])
for m in it[:0]: pass
r = get(B + f"?limit=2000&fuelTypes=14&areas={SE3}&includeOutdated=true&publicationStartDate=2026-04-01T00:00:00Z&publicationStopDate=2026-12-24T10:00:00Z")
for m in sorted(r.get("items") or [], key=lambda m: m["publicationDate"]):
    for u in (m.get("productionUnits") or []) + (m.get("generationUnits") or []):
        if "Ringhals Block3" in u["name"]: print(m["publicationDate"][:16], m["version"], m["eventStatus"], [(p["eventStart"][:13], p["eventStop"][:13], p["availableCapacity"]) for p in u["timePeriods"]][:3])
