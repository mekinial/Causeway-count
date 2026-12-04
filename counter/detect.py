"""Vehicle detection on one camera photo: tiled YOLO (ONNX) so small, far-off vehicles are found too.

Only needs numpy, Pillow and onnxruntime (no PyTorch), so it installs fast on the free GitHub runner.
Works with any Ultralytics-style ONNX detector; class names come from the model's own metadata
(COCO names if it has none) and are mapped to four kinds: car, motorcycle, bus_lorry, rider.
"""
from __future__ import annotations

import ast
import json

import numpy as np
import onnxruntime as ort
from PIL import Image

RIDER, MOTORCYCLE, CAR, BUS_LORRY = 0, 1, 2, 3
KINDS = {RIDER: "rider", MOTORCYCLE: "motorcycle", CAR: "car", BUS_LORRY: "bus_lorry"}
# model label -> kind. Anything not listed (pedestrian, tricycle, traffic light...) is ignored.
LABEL_KIND = {
    "car": CAR, "van": CAR,
    "truck": BUS_LORRY, "bus": BUS_LORRY,
    "motor": MOTORCYCLE, "motorcycle": MOTORCYCLE, "bicycle": MOTORCYCLE,
    "people": RIDER, "person": RIDER,
}
COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck"]
INPUT = 640


class Detector:
    def __init__(self, model_path: str, conf: float = 0.05, kinds=None, scales=None):
        """kinds: only keep these kinds from this model (e.g. motorbikes only); scales: tile sizes/thresholds."""
        self.only = None if kinds is None else np.array(sorted(kinds))
        self.scales = scales or ((320, 0.15), (640, 0.2))
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        self.name = self.sess.get_inputs()[0].name
        self.conf = conf
        meta = self.sess.get_modelmeta().custom_metadata_map
        labels = None
        if "labels" in meta:
            labels = json.loads(meta["labels"])
        elif "names" in meta:  # Ultralytics export: "{0: 'person', 1: 'bicycle', ...}"
            names = ast.literal_eval(meta["names"])
            labels = [names[i] for i in sorted(names)]
        labels = labels or COCO
        n_cls = self.sess.get_outputs()[0].shape[1] - 4
        self.kind_of_class = np.array([LABEL_KIND.get(labels[i], -1) if i < len(labels) else -1
                                       for i in range(n_cls)])

    def _run(self, tile: Image.Image):
        """One 640x640 pass. Returns (boxes xyxy in tile pixels, scores, kinds)."""
        w, h = tile.size
        x = np.asarray(tile.resize((INPUT, INPUT), Image.BILINEAR), dtype=np.float32) / 255.0
        x = x.transpose(2, 0, 1)[None]
        out = self.sess.run(None, {self.name: x})[0][0].T  # (8400, 4 + classes)
        if out[:, :4].max() <= 2.0:  # some exports give boxes as 0-1 fractions of the input
            out[:, :4] *= INPUT
        cls_scores = out[:, 4:]
        cls = cls_scores.argmax(1)
        score = cls_scores[np.arange(len(cls)), cls]
        kind = self.kind_of_class[cls]
        keep = (score >= self.conf) & (kind >= 0)
        if self.only is not None:
            keep &= np.isin(kind, self.only)
        out, kind, score = out[keep], kind[keep], score[keep]
        cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
        sx, sy = w / INPUT, h / INPUT
        boxes = np.stack([(cx - bw / 2) * sx, (cy - bh / 2) * sy, (cx + bw / 2) * sx, (cy + bh / 2) * sy], 1)
        return boxes, score, kind

    def _tiles(self, img, roi, tile, overlap):
        x0, y0, x1, y1 = roi
        step = int(tile * (1 - overlap))
        xs = list(range(x0, max(x0 + 1, x1 - tile + 1), step))
        ys = list(range(y0, max(y0 + 1, y1 - tile + 1), step))
        if xs[-1] + tile < x1:
            xs.append(max(x0, x1 - tile))
        if ys[-1] + tile < y1:
            ys.append(max(y0, y1 - tile))
        for ty in ys:
            for tx in xs:
                yield tx, ty, img.crop((tx, ty, tx + tile, ty + tile))

    def raw(self, img: Image.Image, roi: tuple[int, int, int, int], scales=None):
        """Tile the region of interest at two zoom levels: small tiles (upscaled 2x) find small, far-off
        vehicles; 640 tiles (no scaling) catch big buses and lorries near the camera.
        Returns (boxes, scores, kinds) before merging duplicates."""
        all_b, all_s, all_c = [], [], []
        for tile, conf in scales or self.scales:
            for tx, ty, crop in self._tiles(img, roi, tile, 0.25):
                b, s, c = self._run(crop)
                k = s >= conf
                b, s, c = b[k], s[k], c[k]
                if len(b):
                    # drop boxes cut by a tile edge (unless it is the region edge): the next tile sees them whole
                    m = 3
                    cut = ((b[:, 0] < m) & (tx > roi[0])) | ((b[:, 1] < m) & (ty > roi[1])) | \
                          ((b[:, 2] > tile - m) & (tx + tile < roi[2])) | ((b[:, 3] > tile - m) & (ty + tile < roi[3]))
                    b, s, c = b[~cut], s[~cut], c[~cut]
                    b[:, [0, 2]] += tx
                    b[:, [1, 3]] += ty
                    all_b.append(b), all_s.append(s), all_c.append(c)
        if not all_b:
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
        return np.concatenate(all_b), np.concatenate(all_s), np.concatenate(all_c)

    def detect(self, img, roi, scales=None):
        return merge([self.raw(img, roi, scales)])


def merge(parts):
    """Combine detections (from one or more models) and remove duplicates."""
    parts = [p for p in parts if len(p[0])]
    if not parts:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    boxes = np.concatenate([p[0] for p in parts])
    scores = np.concatenate([p[1] for p in parts])
    kinds = np.concatenate([p[2] for p in parts])
    keep = nms(boxes, scores, kinds)
    return boxes[keep], scores[keep], kinds[keep]


def nms(boxes, scores, kinds, iou_thr: float = 0.5, contain_thr: float = 0.7):
    """Greedy NMS. Cars and buses/lorries are one group (the model mixes them up); also drops a box
    mostly inside a similar-sized one (the same vehicle seen by two tiles)."""
    order = scores.argsort()[::-1]
    groups = np.where(kinds == BUS_LORRY, CAR, kinds)
    areas = (boxes[:, 2] - boxes[:, 0]).clip(0) * (boxes[:, 3] - boxes[:, 1]).clip(0)
    keep = []
    suppressed = np.zeros(len(boxes), bool)
    for i in order:
        if suppressed[i]:
            continue
        keep.append(i)
        same = (groups == groups[i]) & ~suppressed
        xx1 = np.maximum(boxes[i, 0], boxes[:, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[:, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[:, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[:, 3])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        iou = inter / (areas[i] + areas - inter + 1e-9)
        contained = inter / (areas + 1e-9)
        similar = np.minimum(areas, areas[i]) / (np.maximum(areas, areas[i]) + 1e-9) > 0.4
        hit = same & ((iou > iou_thr) | ((contained > contain_thr) & similar))
        hit[i] = False
        suppressed |= hit
    return np.array(keep, int)


def riders_to_motorcycles(boxes, kinds):
    """Sometimes only the rider is found, not the bike. A rider box that doesn't overlap a motorcycle box
    counts as one motorcycle; a rider on a detected bike is the same vehicle and is dropped.
    (No pedestrians walk on these roads.) Returns (keep mask, kinds)."""
    bikes = boxes[kinds == MOTORCYCLE]
    out = kinds.copy()
    drop = np.zeros(len(kinds), bool)
    for i in np.where(kinds == RIDER)[0]:
        b = boxes[i]
        if len(bikes):
            xx1 = np.maximum(b[0], bikes[:, 0]); yy1 = np.maximum(b[1], bikes[:, 1])
            xx2 = np.minimum(b[2], bikes[:, 2]); yy2 = np.minimum(b[3], bikes[:, 3])
            inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
            area = (b[2] - b[0]) * (b[3] - b[1]) + 1e-9
            if (inter / area).max() > 0.2:
                drop[i] = True
                continue
        out[i] = MOTORCYCLE
    return ~drop, out


def inside(px, py, poly) -> bool:
    """Point-in-polygon (ray casting)."""
    n, ok = len(poly), False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > py) != (yj > py) and px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi:
            ok = not ok
        j = i
    return ok


class Crowd:
    """Motorbike-queue signal: DM-Count (NeurIPS 2020, MIT licence), a crowd-counting model that estimates a density
    map of people. Riders packed in a motorbike queue look like a crowd of heads, where detectors give up.
    It undercounts (especially at dawn and night, when only headlights show), so it is used as a queue *level*,
    compared with its own history, never as a count of bikes."""
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, model_path: str, scale: float = 2.0):
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        self.name = self.sess.get_inputs()[0].name
        self.scale = scale

    def density(self, img: Image.Image, box: tuple[int, int, int, int]):
        """Density map over `box` (photo pixels); each cell covers 8/scale photo pixels from the box's corner."""
        crop = img.crop(box)
        w, h = int(crop.width * self.scale), int(crop.height * self.scale)
        big = np.asarray(crop.resize((w, h), Image.BICUBIC), np.float32) / 255
        dens = np.zeros((-(-h // 512) * 64, -(-w // 512) * 64), np.float32)
        for ty in range(0, h, 512):
            for tx in range(0, w, 512):
                t = np.zeros((512, 512, 3), np.float32)
                p = big[ty:ty + 512, tx:tx + 512]
                t[:p.shape[0], :p.shape[1]] = p
                x = ((t - self.MEAN) / self.STD).transpose(2, 0, 1)[None]
                dens[ty // 8:ty // 8 + 64, tx // 8:tx // 8 + 64] = self.sess.run(None, {self.name: x})[0][0, 0]
        return dens

    def sum_in(self, dens, box, polys, size=(1920, 1080)) -> float:
        """Add up the density cells whose centres fall inside the polygons."""
        from PIL import ImageDraw
        m = Image.new("L", size, 0)
        dr = ImageDraw.Draw(m)
        for p in polys:
            dr.polygon([tuple(q) for q in p], fill=255)
        mask = np.asarray(m) > 0
        ys, xs = np.mgrid[0:dens.shape[0], 0:dens.shape[1]]
        step = 8 / self.scale
        py = np.clip((box[1] + (ys + .5) * step).astype(int), 0, size[1] - 1)
        px = np.clip((box[0] + (xs + .5) * step).astype(int), 0, size[0] - 1)
        return float(dens[mask[py, px]].sum())
