"""Singapore's live road data near the checkpoints, from LTA DataMall (needs a free AccountKey in LTA_DATAMALL_KEY).

- Traffic Speed Bands (every 5 min): how many km of the roads leading to each checkpoint, and of the Singapore half
  of each bridge, are crawling (speed band 1-2, under 20 km/h). This reaches beyond what the cameras see.
- Estimated Travel Times: minutes for the last expressway stretches to each checkpoint (AYE to Tuas, BKE to Woodlands).
- VMS / EMAS: the overhead expressway signs, kept word for word when they mention a checkpoint.

Contains information from LTA DataMall, made available under the Singapore Open Data Licence version 1.0.
"""
from __future__ import annotations

import json
import math
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "https://datamall2.mytransport.sg/ltaodataservice/"
PAGE = 500
SLOW_BAND = 2          # speed bands 1-2 = under 20 km/h
SIGN_WORDS = ("CHECKPOINT", "CAUSEWAY", "2ND LINK", "SECOND LINK", "JOHOR", "WOODLANDS CP", "TUAS CP", "BSI", "MALAYSIA")


def _get(path: str, key: str, skip: int = 0) -> list:
    sep = "&" if "?" in path else "?"
    req = urllib.request.Request(f"{BASE}{path}{sep}$skip={skip}",
                                 headers={"AccountKey": key, "accept": "application/json"})
    with urllib.request.urlopen(req, timeout=45) as r:
        return json.load(r).get("value", [])


def _all(path: str, key: str, parallel: int = 1) -> list:
    """Every page of a DataMall feed (500 rows a page); `parallel` pages are fetched at a time."""
    rows, skip = [], 0
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        while True:
            pages = list(ex.map(lambda s: _get(path, key, s), range(skip, skip + PAGE * parallel, PAGE)))
            for p in pages:
                rows += p
            if any(len(p) < PAGE for p in pages):
                return rows
            skip += PAGE * parallel


def _km(a, b) -> float:
    return math.hypot((a[0] - b[0]) * 111.2, (a[1] - b[1]) * 111.2 * math.cos(math.radians(a[0])))


def _matches(link: dict, rule: dict, cp) -> bool:
    if link.get("RoadName") not in rule["roads"]:
        return False
    s = (float(link["StartLat"]), float(link["StartLon"]))
    e = (float(link["EndLat"]), float(link["EndLon"]))
    lat0, lat1, lon0, lon1 = rule["box"]
    if not all(lat0 <= p[0] <= lat1 and lon0 <= p[1] <= lon1 for p in (s, e)):
        return False
    if min(_km(s, cp), _km(e, cp)) < rule.get("min_km", 0):   # inside the checkpoint compound: always slow
        return False
    toward = _km(e, cp) < _km(s, cp)
    return toward if rule["heading"] == "toward" else not toward


def fetch(cfg: dict) -> dict | None:
    """{crossing: {direction: {"parts": [{"label", "slow_km", "km"}], "slow_km", "expressway": {...}|None}},
    "_signs": [...]} or None without a key / when DataMall is down."""
    key = os.environ.get("LTA_DATAMALL_KEY", "").strip()
    if not key:
        return None
    try:
        bands = _all("v4/TrafficSpeedBands", key, parallel=16)
        times = _all("EstTravelTimes", key)
        signs = _all("VMS", key)
    except Exception as e:  # DataMall down or key refused: the camera counts still go ahead
        print(f"::warning::LTA DataMall unavailable: {e}")
        return None
    out: dict = {}
    for c, spec in cfg.items():
        if c.startswith("_"):
            continue
        cp = tuple(spec["checkpoint"])
        for d, rules in spec.get("roads", {}).items():
            parts = []
            for rule in rules:
                links = [x for x in bands if _matches(x, rule, cp)]
                length = lambda x: _km((float(x["StartLat"]), float(x["StartLon"])), (float(x["EndLat"]), float(x["EndLon"])))
                parts.append({"label": rule["label"], "km": round(sum(length(x) for x in links), 2),
                              "slow_km": round(sum(length(x) for x in links if int(x["SpeedBand"]) <= SLOW_BAND), 2)})
            out.setdefault(c, {})[d] = {"parts": parts, "slow_km": round(sum(p["slow_km"] for p in parts), 2),
                                        "expressway": None}
        ex = spec.get("expressway")
        if ex:
            segs = [t for t in times if t.get("Name") == ex["name"] and int(t.get("Direction", 0)) == ex["direction"]
                    and t.get("StartPoint") in ex["from"]]
            if segs:
                out[c].setdefault(ex["for"], {"parts": [], "slow_km": 0.0})["expressway"] = {
                    "label": ex["label"], "minutes": sum(int(t.get("EstTime", 0)) for t in segs)}
    out["_signs"] = sorted({s.get("Message", "").strip() for s in signs
                            if any(w in s.get("Message", "").upper() for w in SIGN_WORDS)} - {""})
    return out
