"""One-off look at LTA DataMall near the checkpoints (prints to the log; nothing is saved). Needs LTA_DATAMALL_KEY."""
import json, math, os, urllib.request

BASE = "https://datamall2.mytransport.sg/ltaodataservice/"
CPS = {"woodlands": (1.4453, 103.7690), "tuas": (1.3485, 103.6365)}

def get(path, skip=0):
    req = urllib.request.Request(f"{BASE}{path}?$skip={skip}", headers={"AccountKey": os.environ["LTA_DATAMALL_KEY"], "accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["value"]

def all_rows(path):
    rows, skip = [], 0
    while True:
        v = get(path, skip); rows += v; skip += 500
        if len(v) < 500: return rows

def km(a, b):
    return math.hypot((a[0] - b[0]) * 111.2, (a[1] - b[1]) * 111.2 * math.cos(math.radians(a[0])))

k = os.environ.get("LTA_DATAMALL_KEY", "")
print(f"key present: {bool(k)}, length {len(k)}, has spaces/newlines at the ends: {k != k.strip()}")
print(f"ends with '=': {k.strip().endswith('=')}, only letters and digits: {k.strip().isalnum()}")
os.environ["LTA_DATAMALL_KEY"] = k.strip()
import hashlib
print("key fingerprint (first 8 of sha256, to tell keys apart):", hashlib.sha256(k.strip().encode()).hexdigest()[:8])
for path in ("v3/BusArrival?BusStopCode=83139", "EstTravelTimes", "v4/TrafficSpeedBands", "VMS", "Traffic-Imagesv2", "v2/TrafficIncidents"):
    try:
        req = urllib.request.Request(BASE + path, headers={"AccountKey": k.strip(), "accept": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r: print(path, r.status)
    except Exception as e:
        print(path, "->", e)
print("== Estimated travel times (rows that end at a checkpoint, and every BKE/AYE row)")
for r in all_rows("EstTravelTimes"):
    if "CHECKPOINT" in (r.get("FarEndPoint", "") + r.get("EndPoint", "")) or r.get("Name") in ("BKE", "AYE"):
        print(json.dumps(r))

print("== VMS signs mentioning the checkpoints")
for r in all_rows("VMS"):
    m = r.get("Message", "")
    if any(w in m.upper() for w in ("CHECKPOINT", "CAUSEWAY", "WOODLANDS", "TUAS", "JOHOR", "2ND LINK", "SECOND LINK")):
        print(json.dumps(r))

print("== Speed bands within 3 km of each checkpoint")
sb = all_rows("v4/TrafficSpeedBands")
print("total links", len(sb))
for name, cp in CPS.items():
    near = []
    for r in sb:
        s, e = (float(r["StartLat"]), float(r["StartLon"])), (float(r["EndLat"]), float(r["EndLon"]))
        d = min(km(s, cp), km(e, cp))
        if d <= 3:
            near.append((round(d, 2), r["RoadName"], r["RoadCategory"], r["SpeedBand"], r["LinkID"], round(s[0], 5), round(s[1], 5), round(e[0], 5), round(e[1], 5)))
    print(f"-- {name}: {len(near)} links")
    for x in sorted(near): print(*x, sep=" | ")
