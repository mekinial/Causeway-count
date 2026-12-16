"""Causeway Count: one run = fetch the latest LTA checkpoint camera photos, count vehicles per direction,
update the website's data files in docs/data/.

Run:  python counter/count.py            (from the repo root)
Env:  DATA_GOV_SG_API_KEY  optional free data.gov.sg key, sent if set (higher rate limits)
"""
from __future__ import annotations

import csv
import io
import json
import os
import statistics
import sys
import time
import urllib.request
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from detect import KINDS, RIDER, Crowd, Detector, inside, merge, riders_to_motorcycles  # noqa: E402
import lta  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "docs" / "data"
HIST = DATA / "history"
SGT = ZoneInfo("Asia/Singapore")
API = "https://api.data.gov.sg/v1/transport/traffic-images"
MODELS = ROOT / "models"
DIRS = ("sg_jb", "jb_sg")
FIELDS = ["time", "crossing", "direction", "total", "car", "motorcycle", "bus_lorry", "bike_queue",
          "road_slow_km", "expressway_min"]
SLOT_MIN = 30          # "usual" is worked out per 30-minute slot of the week
USUAL_WEEKS = 8        # ...from the last 8 weeks of counts
MIN_SAMPLES = 3
KIND_KEYS = ("car", "bus_lorry", "motorcycle")   # cars/vans · heavy vehicles & buses · motorbikes (detector)
USUAL_KEYS = ("total", "car", "bus_lorry", "bike_queue", "road_slow_km", "expressway_min")
# "total" = cars + heavy vehicles & buses. Motorbikes in packed queues can't be counted, so they get a queue
# level from bike_queue (the crowd model's signal), placed against its own last 8 weeks:
BIKE_BANDS = (0.5, 0.75, 0.9)   # below the median: Light · to 75th pct: Moderate · to 90th: Heavy · above: Packed
FULL_PCT = 0.9         # a count at or above the 90th percentile of the last 8 weeks = the queue may run past the cameras


def get(url: str, tries: int = 3, timeout: int = 30) -> bytes:
    headers = {"User-Agent": "causeway-count/1.0 (+github actions)"}
    if os.environ.get("DATA_GOV_SG_API_KEY"):
        headers["x-api-key"] = os.environ["DATA_GOV_SG_API_KEY"]
    last = None
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
                return r.read()
        except Exception as e:  # network blips: retry with backoff
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"could not fetch {url}: {last}")


def polys(lane) -> list:
    """A lane is one polygon [[x,y],...] or a list of polygons."""
    return [lane] if isinstance(lane[0][0], (int, float)) else lane


def lanes_at(cam: dict, t: datetime) -> dict:
    """The lanes to count at time t: a camera's "contraflow" lanes apply on its days between its from/to times."""
    cf = cam.get("contraflow")
    if cf and t.weekday() in cf["days"] and cf["from"] <= t.strftime("%H:%M") < cf["to"]:
        return cf["lanes"]
    return cam["lanes"]


GLARE_SHARE = 0.2   # share of near-white pixels in the lanes above which floodlights/headlights wash the photo out


def glare_share(img, lanes: dict) -> float:
    """Share of the counted lanes that is near-white (>= 200 of 255). Normally 2-9%; a lit-up night queue under
    floodlights reaches 20-30%, and then the detector finds only a fraction of the vehicles."""
    import numpy as np
    from PIL import ImageDraw
    m = Image.new("L", img.size, 0)
    dr = ImageDraw.Draw(m)
    for ps in lanes.values():
        for poly in ps:
            dr.polygon([tuple(q) for q in poly], fill=255)
    a, mk = np.asarray(img.convert("L")), np.asarray(m) > 0
    return float(np.mean(a[mk] >= 200)) if mk.any() else 0.0


def kind_of(c: int) -> str:
    return "" if c == RIDER else KINDS.get(c, "")


def slot_key(t: datetime) -> str:
    return f"{t.weekday()}-{(t.hour * 60 + t.minute) // SLOT_MIN}"


def read_history(since: datetime) -> list[dict]:
    rows = []
    for f in sorted(HIST.glob("*.csv")):
        # file name YYYY-MM; skip whole months before `since`
        if f.stem < since.strftime("%Y-%m"):
            continue
        with f.open(newline="") as fh:
            for r in csv.DictReader(fh):
                t = datetime.fromisoformat(r["time"])
                if t >= since:
                    r["t"] = t
                    rows.append(r)
    return rows


def build_usual(rows: list[dict]) -> dict:
    """For each crossing/direction and each of total/car/bus_lorry/motorcycle: the median count per 30-min slot of
    the week ("week"), with an any-day fallback per slot ("any"). Also "full": the 90th percentile of totals."""
    week, anyday, totals, bikes = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    for r in rows:
        slot = slot_key(r["t"])
        totals[(r["crossing"], r["direction"])].append(int(r["total"]))
        for kind in USUAL_KEYS:
            if r.get(kind) in (None, ""):
                continue
            k = (r["crossing"], r["direction"], kind)
            week[k + (slot,)].append(float(r[kind]))
            anyday[k + (slot.split("-")[1],)].append(float(r[kind]))
        if r.get("bike_queue") not in (None, ""):
            bikes[(r["crossing"], r["direction"])].append(float(r["bike_queue"]))
    out: dict = {}
    for src, name in ((week, "week"), (anyday, "any")):
        for (c, d, kind, s), v in src.items():
            if len(v) >= MIN_SAMPLES:
                out.setdefault(c, {}).setdefault(d, {}).setdefault(kind, {}).setdefault(name, {})[s] = \
                    round(statistics.median(v), 1)
    for (c, d), v in totals.items():
        if len(v) >= 50:
            out.setdefault(c, {}).setdefault(d, {})["full"] = sorted(v)[int(FULL_PCT * (len(v) - 1))]
    for (c, d), v in bikes.items():
        if len(v) >= 200:
            v = sorted(v)
            out.setdefault(c, {}).setdefault(d, {})["bike_bands"] = [round(v[int(q * (len(v) - 1))], 1) for q in BIKE_BANDS]
    return out


def bike_level(x: float, bands) -> str:
    if not bands:
        return "learning"
    if x < max(bands[0], 5):   # a near-empty lane is light whatever the history says
        return "light"
    return "light" if x < bands[0] else "moderate" if x < bands[1] else "heavy" if x < bands[2] else "packed"


def usual_for(usual: dict, crossing: str, d: str, t: datetime, kind: str = "total"):
    u = usual.get(crossing, {}).get(d, {}).get(kind, {})
    k = slot_key(t)
    if k in u.get("week", {}):
        return u["week"][k], "this time of week"
    if k.split("-")[1] in u.get("any", {}):
        return u["any"][k.split("-")[1]], "this time of day"
    return None, None


def level(total: int, usual) -> str:
    if usual is None:
        return "learning"
    if usual < 3:  # near-empty roads: ratios are meaningless
        return "busier" if total >= usual + 6 else "usual"
    r = total / usual
    return "much busier" if r >= 1.6 else "busier" if r >= 1.2 else "quieter" if r <= 0.75 else "usual"


def load_crowd() -> Crowd:
    return Crowd(str(MODELS / "crowd-dmcount.onnx"))


def load_detectors() -> list:
    # cars, vans, buses, lorries: a model trained on VisDrone (dense, small traffic seen from above).
    # Motorbikes are read by the crowd model instead (see load_crowd), so no separate bike detector is needed.
    return [Detector(str(MODELS / "vehicles-visdrone-yolo11s.onnx"))]


def count_at(dets: list, cfg: dict, at: datetime | None, crowd: Crowd | None = None):
    """Count the photos the feed has for time `at` (None = now). Returns (time, totals, cameras) or None."""
    crowd = crowd or load_crowd()
    q = f"?date_time={at.strftime('%Y-%m-%dT%H:%M:%S')}" if at else ""
    try:
        item = json.loads(get(API + q))["items"][0]
    except Exception as e:
        print(f"::warning::camera feed unavailable for {at or 'now'}: {e}")
        return None
    by_id = {c["camera_id"]: c for c in item["cameras"]}
    # live counts take the time the photos were taken (they change every 5 minutes), so a photo is never counted twice
    taken = [by_id[c["id"]]["timestamp"] for c in cfg["cameras"] if by_id.get(c["id"], {}).get("timestamp")]
    when = at or (datetime.fromisoformat(max(taken)).astimezone(SGT) if taken
                  else datetime.now(SGT).replace(microsecond=0))
    totals = {c: {d: {"total": 0, "car": 0, "motorcycle": 0, "bus_lorry": 0, "bike_queue": 0.0, "cams": 0}
                  for d in DIRS}
              for c in cfg["crossings"]}
    cams_out = []
    for cam in cfg["cameras"]:
        src = by_id.get(cam["id"])
        if not src:
            print(f"::warning::camera {cam['id']} missing from the feed at {when:%H:%M}")
            continue
        try:
            img = Image.open(io.BytesIO(get(src["image"]))).convert("RGB")
        except Exception as e:
            print(f"::warning::camera {cam['id']} photo failed: {e}")
            continue
        if img.size != (1920, 1080):
            img = img.resize((1920, 1080))
        lanes = {d: polys(lanes_at(cam, when)[d]) for d in DIRS if d in lanes_at(cam, when)}
        pts = [p for ps in lanes.values() for poly in ps for p in poly]
        roi = (max(0, min(p[0] for p in pts) - 16), max(0, min(p[1] for p in pts) - 16),
               min(1920, max(p[0] for p in pts) + 16), min(1080, max(p[1] for p in pts) + 16))
        boxes, scores, classes = merge([d.raw(img, roi) for d in dets])
        keep, classes = riders_to_motorcycles(boxes, classes)
        out_boxes = []
        for b, c in zip(boxes[keep], classes[keep]):
            k = kind_of(int(c))
            if not k:
                continue
            px, py = (b[0] + b[2]) / 2, b[3]
            if any(inside((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, poly) for poly in cam.get("ignore", [])):
                continue  # a fixed object the detector mistakes for a vehicle (e.g. an overhead signboard)
            for d, ps in lanes.items():
                if any(inside(px, py, poly) for poly in ps):
                    t = totals[cam["crossing"]][d]
                    t[k] += 1
                    if k != "motorcycle":
                        t["total"] += 1
                    out_boxes.append([int(b[0]), int(b[1]), int(b[2]), int(b[3]), k, d])
                    break
        dens = crowd.density(img, roi)
        glare = glare_share(img, lanes) >= GLARE_SHARE
        for d in lanes:
            totals[cam["crossing"]][d]["cams"] += 1
            totals[cam["crossing"]][d]["glare"] = totals[cam["crossing"]][d].get("glare", False) or glare
            totals[cam["crossing"]][d]["bike_queue"] += crowd.sum_in(dens, roi, lanes[d])
        cams_out.append({"id": cam["id"], "crossing": cam["crossing"], "name": cam["name"], "glare": glare,
                         "image": src["image"], "taken": src.get("timestamp", item.get("timestamp")),
                         "lanes": lanes, "boxes": out_boxes})
    if not cams_out:
        print(f"::warning::no camera photos could be read for {when}")
        return None
    return when, totals, cams_out


def road_values(road: dict | None, c: str, d: str):
    """(km of approach road crawling, expressway minutes) from LTA for one crossing/direction; blanks if none."""
    r = (road or {}).get(c, {}).get(d)
    if not r:
        return "", ""
    ex = r.get("expressway")
    return (r["slow_km"] if r.get("parts") else ""), (ex["minutes"] if ex else "")


def history_rows(when: datetime, totals: dict, road: dict | None = None) -> list[list]:
    return [[when.isoformat(), c, d, t["total"], t["car"], t["motorcycle"], t["bus_lorry"], round(t["bike_queue"], 1),
             *road_values(road, c, d)]
            for c, dd in totals.items() for d, t in dd.items() if t["cams"]]


def drop_days(days: set) -> None:
    """Remove every stored row for these dates (YYYY-MM-DD), so a re-count replaces those days whole."""
    for f in HIST.glob("*.csv"):
        with f.open(newline="") as fh:
            rows = list(csv.reader(fh))
        keep = [r for r in rows[1:] if r and r[0][:10] not in days]
        if len(keep) != len(rows) - 1:
            with f.open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(FIELDS)
                w.writerows(keep)


def append_history(rows: list[list]) -> None:
    """Add rows to docs/data/history/YYYY-MM.csv, keeping each file sorted with one row per time/crossing/direction."""
    HIST.mkdir(parents=True, exist_ok=True)
    by_month = defaultdict(list)
    for r in rows:
        by_month[r[0][:7]].append([str(x) for x in r])
    for month, new in by_month.items():
        f = HIST / f"{month}.csv"
        old = []
        if f.exists():
            with f.open(newline="") as fh:
                old = list(csv.reader(fh))[1:]
        merged = {(r[0], r[1], r[2]): r for r in old + new}
        with f.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(FIELDS)
            w.writerows(sorted(merged.values()))


def refresh(now: datetime, totals: dict | None = None, cams_out: list | None = None, road: dict | None = None) -> dict:
    """Rebuild usual.json and recent.json from history; with fresh counts, also write latest.json."""
    cfg = json.loads((ROOT / "counter" / "cameras.json").read_text())
    rows = read_history(now - timedelta(weeks=USUAL_WEEKS))
    usual = build_usual([r for r in rows if r["t"] < now - timedelta(minutes=5)])
    (DATA / "usual.json").write_text(json.dumps(usual, separators=(",", ":")))
    recent = defaultdict(list)
    for r in rows:
        if now - timedelta(hours=36) <= r["t"] <= now:
            recent[f"{r['crossing']}.{r['direction']}"].append(
                [r["time"], int(r["total"])] + [int(r[k]) for k in KIND_KEYS] + [float(r.get("bike_queue") or 0)])
    (DATA / "recent.json").write_text(json.dumps(recent, separators=(",", ":")))
    if totals is None:
        return {}
    cross_out = {}
    for c, dd in totals.items():
        cross_out[c] = {"name": cfg["crossings"][c]["name"]}
        for d, t in dd.items():
            u, basis = usual_for(usual, c, d, now)
            full = usual.get(c, {}).get(d, {}).get("full")
            beyond = bool(t["cams"] and full and t["total"] >= full)
            kinds = {}
            bu, _ = usual_for(usual, c, d, now, "bike_queue")
            bands = usual.get(c, {}).get(d, {}).get("bike_bands")
            kinds["bike_queue"] = {"index": round(t["bike_queue"], 1), "usual": bu,
                                   "queue": bike_level(t["bike_queue"], bands) if t["cams"] else "no photo",
                                   "level": level(t["bike_queue"], bu) if t["cams"] else "no photo"}
            for k in ("car", "bus_lorry"):
                ku, _ = usual_for(usual, c, d, now, k)
                kinds[k] = {"n": t[k], "usual": ku, "level": level(t[k], ku) if t["cams"] else "no photo"}
            slow, exm = road_values(road, c, d)
            rd = (road or {}).get(c, {}).get(d)
            road_out = None
            if rd:
                road_out = {"parts": rd.get("parts", []), "slow_km": slow if slow != "" else None,
                            "usual_slow_km": usual_for(usual, c, d, now, "road_slow_km")[0], "expressway": None}
                if rd.get("expressway"):
                    road_out["expressway"] = rd["expressway"] | {"usual": usual_for(usual, c, d, now, "expressway_min")[0]}
            cross_out[c][d] = {k: t[k] for k in ("total",) + KIND_KEYS} | {"bike_queue": round(t["bike_queue"], 1),
                                                                         "road": road_out} | {
                "usual": u, "usual_basis": basis, "level": level(t["total"], u) if t["cams"] else "no photo",
                "beyond_camera": beyond, "kinds": kinds, "glare": bool(t.get("glare")),
                "minutes": minutes_block(c, d, t, usual, now, road_out, beyond, cfg)}
    latest = {"updated": now.isoformat(), "crossings": cross_out, "cameras": cams_out,
              "signs": (road or {}).get("_signs", [])}
    (DATA / "latest.json").write_text(json.dumps(latest, separators=(",", ":")))
    return cross_out


def estimate_minutes(car, bus_lorry, rates):
    """Into-Singapore estimate: the slower of the car queue and the lorry/bus queue at guessed clearing rates."""
    if car is None or bus_lorry is None or not rates.get("car") or not rates.get("bus_lorry"):
        return None
    return round(max(car / rates["car"], bus_lorry / rates["bus_lorry"]))


def minutes_block(c: str, d: str, t: dict, usual: dict, now: datetime, road_out: dict | None, beyond: bool, cfg: dict):
    """The panel's headline: LTA live traffic minutes to the checkpoint (to Johor) or an estimate from the queue in view
    (into Singapore). None when there is nothing to show."""
    if d == "sg_jb":
        ex = (road_out or {}).get("expressway")
        if not ex:
            return None
        return {"value": ex["minutes"], "usual": ex.get("usual"), "source": "lta", "label": ex["label"], "plus": False}
    rates = cfg.get("estimate_per_min", {}).get(c, {})
    v = estimate_minutes(t["car"], t["bus_lorry"], rates) if t["cams"] else None
    if v is None:
        return None
    uc, _ = usual_for(usual, c, d, now, "car")
    ub, _ = usual_for(usual, c, d, now, "bus_lorry")
    return {"value": v, "usual": estimate_minutes(uc, ub, rates), "source": "estimate",
            "label": "estimate from the queue in view", "plus": beyond}


def main(argv: list[str]) -> int:
    """
    count.py                                 count now; update history and the website data
    count.py --at 2026-12-03T07:00 [--dry]   count the photos from that time (Singapore time)
    count.py --backfill FROM TO --out F      count every 30 min from FROM to TO, write rows to F (CSV)
    count.py --merge F [F ...]               add backfilled rows to history and rebuild the website data
    """
    cfg = json.loads((ROOT / "counter" / "cameras.json").read_text())

    def arg(k, n=1):
        return argv[argv.index(k) + n] if k in argv else None

    def parse(s):
        return datetime.fromisoformat(s).replace(tzinfo=SGT)

    if "--merge" in argv:
        rows = []
        for f in argv[argv.index("--merge") + 1:]:
            with open(f, newline="") as fh:
                rows += [r for r in csv.reader(fh) if r and r[0] != "time"]
        drop_days({r[0][:10] for r in rows})
        append_history(rows)
        refresh(datetime.now(SGT).replace(microsecond=0))
        print(f"merged {len(rows)} rows")
        return 0

    dets, crowd = load_detectors(), load_crowd()
    if "--backfill" in argv:
        t, end, out = parse(arg("--backfill")), parse(arg("--backfill", 2)), arg("--out")
        with open(out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(FIELDS)
            while t <= end:
                res = count_at(dets, cfg, t, crowd)
                if res:
                    w.writerows(history_rows(res[0], res[1]))
                    fh.flush()
                    print(t.isoformat(), {c: {d: v["total"] for d, v in dd.items()} for c, dd in res[1].items()})
                t += timedelta(minutes=SLOT_MIN)
        return 0

    at = parse(arg("--at")) if "--at" in argv else None
    res = count_at(dets, cfg, at, crowd)
    if not res:
        return 0  # feed down: change nothing, try again next run
    when, totals, cams_out = res
    summary = json.dumps({c: {d: v["total"] for d, v in dd.items()} for c, dd in totals.items()})
    if "--dry" in argv:
        print("dry", when.isoformat(), summary)
        return 0
    road = lta.fetch(cfg.get("lta", {}))
    append_history(history_rows(when, totals, road))
    refresh(when, totals, cams_out, road)
    print("ok", when.isoformat(), summary)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
