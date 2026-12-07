"""Try soccer-specific detectors next to the current one, WITHOUT touching the pipeline.

If one of them beats what the pipeline uses today on OUR footage, it gets wired into pipeline/track.py afterwards.

Candidates compared by `eval`:
  current (COCO)        the YOLO the pipeline uses today: person + sports ball, same settings as pipeline/track.py
  roboflow players      a YOLO trained on Roboflow's football-players-detection: player / goalkeeper / referee / ball
  ball (tiled)          a YOLO trained on Roboflow's football-ball-detection, run on 640 px tiles of the FULL-resolution
                        frame, so a ball a few pixels wide is not shrunk away first
  roboflow players + ball (tiled)   people from the players model, the ball from the ball model

Steps, run from inside soccer-cv/ (everything is written under experiments/data/, which git ignores):

  1. python -m experiments.soccer_models frames wide.mp4 goal.mp4 test.mp4
       evaluation frames -> experiments/data/eval/images, COCO pre-labels -> experiments/data/eval/prelabels
  2. python -m experiments.label_tool
       check and correct the pre-labels in your browser; each checked frame is saved to experiments/data/eval/labels.
       Only frames with a file there are scored.
  3. ROBOFLOW_API_KEY=... python -m experiments.soccer_models download players
     ROBOFLOW_API_KEY=... python -m experiments.soccer_models download ball
  4. python -m experiments.soccer_models tile-ball experiments/data/datasets/ball
  5. python -m experiments.soccer_models train players experiments/data/datasets/players/data.yaml   (best on a GPU)
     python -m experiments.soccer_models train ball experiments/data/datasets/ball_tiles/data.yaml
  6. python -m experiments.soccer_models eval --players <players best.pt> --ball <ball best.pt>
       -> table in the terminal; report.md, metrics.json and side-by-side pictures in experiments/data/eval/results

Fine-tuning the CURRENT model on our own footage (Dec 2026; the one route left after the above lost to COCO):

  A. python -m experiments.soccer_models train-frames Test_clips.mp4 --avoid truth/Test_clips_events.json
       ~300 frames spread over the clip, at least 30 s away from the answer-key stretches (so the answer key still
       scores the model fairly), with pre-labels from the current model -> experiments/data/train/
  B. python -m experiments.label_tool --set train
       fix the boxes. What matters most: EVERY match ball has a box, however small or blurred (draw one if missing),
       and no box sits on something that isn't the ball. People: fix only what's clearly wrong; roles don't matter here.
  C. python -m experiments.soccer_models train-set
       the checked frames -> a YOLO dataset that keeps COCO's 80 class ids (people 0, ball 32), so the trained model
       drops into pipeline/track.py with no other change -> experiments/data/datasets/ours.zip, for Colab (Part C)
  D. back from Colab with ours.pt: score it on the sideline eval frames (test/goal/wide, never trained on) and on the
       answer key, against the current model.

Steps 3-5 also work on Colab: copy this one file there and run it as `python soccer_models.py ...` (only `frames` and
`eval` need the rest of the package).

Labelling rules (so every model is scored the same way):
  * player / goalkeeper / referee: every person ON or right next to the pitch, including assistant referees
  * ball: the match ball only. Spare balls lying by the touchline are not labelled: draw an `ignore` box over them
  * ignore: draw boxes over the crowd, benches, spare balls, anything nobody should be scored on. Detections that lie
    mostly inside an ignore box are dropped before scoring, for every model alike.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
EVAL = DATA / "eval"
TRAIN_SET = DATA / "train"     # our own frames for fine-tuning (never the eval clips: those check other footage)

PLAYER, GK, REF, BALL, IGNORE = range(5)  # our class ids, whatever the model calls them
NAMES = ["player", "goalkeeper", "referee", "ball", "ignore"]
PEOPLE = (PLAYER, GK, REF)

PEOPLE_IOU = 0.5      # a person is found when a box overlaps the label this much (the usual "AP50")
BALL_NEAR_MIN = 6.0   # px: a ball is found when the box centre is within one ball diameter (at least this) of the label;
                      # IoU is too harsh on a box a few pixels wide
ROLE_CONF = 0.25      # detections at least this sure count towards the role confusion table
SHOW_CONF = 0.3       # drawn in the side-by-side pictures (balls: BALL_SHOW_CONF)
BALL_SHOW_CONF = 0.2
PRELABEL_CONF = 0.25  # pre-labels: sure enough that correcting them is quicker than drawing from scratch
TILE = 640            # ball model: tile size in full-resolution pixels (and its training size)
TILE_OVERLAP = 0.2    # neighbouring tiles overlap this share, so a ball on a seam is whole in one of them
NEG_TILES = 0.1       # tile-ball: share of tiles WITHOUT a ball kept for training, so it learns what isn't a ball
BALL_SIZES = (10, 20) # px: ball recall is reported for balls smaller than 10, 10-20 and 20+ px across

DEFAULT_DATASETS = {"players": "roboflow-jvuqo/football-players-detection-3zvbc",   # workspace/project[/version]
                    "ball": "roboflow-jvuqo/football-ball-detection-rejhg"}
TRAIN = {"ours": dict(base="yolov8m.pt", imgsz=1920, epochs=60, batch=4),    # the pipeline's model at the pipeline's size
         "players": dict(base="yolov8m.pt", imgsz=1280, epochs=50, batch=8),
         "ball": dict(base="yolov8s.pt", imgsz=TILE, epochs=50, batch=16)}

COLOURS = {PLAYER: (255, 255, 255), GK: (0, 165, 255), REF: (0, 255, 255), BALL: (255, 0, 255), IGNORE: (128, 128, 128)}


# ---------------------------------------------------------------------------------------------------- boxes and labels

def class_map(names, coco=False):
    """{model class id: our class id} from the model's class names. Classes we don't use are left out.
    COCO knows no roles: person -> player, sports ball -> ball."""
    items = names.items() if isinstance(names, dict) else enumerate(names)
    out = {}
    for i, n in items:
        n = str(n).lower()
        if coco:
            c = PLAYER if n == "person" else BALL if n == "sports ball" else None
        elif "ball" in n:
            c = BALL
        elif "goal" in n or "keeper" in n:
            c = GK
        elif "ref" in n:
            c = REF
        elif "player" in n:
            c = PLAYER
        else:
            c = None
        if c is not None:
            out[int(i)] = c
    return out


def iou(a, b):
    """(N, 4) and (M, 4) boxes x1 y1 x2 y2 -> (N, M) intersection over union."""
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:4] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:4] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None] - inter + 1e-9)


def centres(b):
    return np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2]


def sizes(b):
    return np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])


def tile_grid(w, h, size=TILE, overlap=TILE_OVERLAP):
    """Tiles (x0, y0, x1, y1) covering a w x h picture; the last row and column are flush with the edge."""
    def starts(n):
        if n <= size:
            return [0]
        s = list(range(0, n - size, max(1, int(size * (1 - overlap)))))
        return s + [n - size]
    return [(x, y, min(x + size, w), min(y + size, h)) for y in starts(h) for x in starts(w)]


def merge_points(d):
    """Detections [x1 y1 x2 y2 conf cls] of a small object found more than once (overlapping tiles): keep the surest
    of any that lie within one object size of each other. Centre distance, not IoU: half a ball cut by a tile's edge
    barely overlaps the whole ball found in the next tile."""
    if len(d) < 2:
        return d
    d = d[np.argsort(-d[:, 4])]
    c, s = centres(d), np.maximum(sizes(d), 1.0)
    alive, keep = np.ones(len(d), bool), []
    for i in range(len(d)):
        if alive[i]:
            keep.append(i)
            alive &= np.linalg.norm(c - c[i], axis=1) > s[i]
    return d[keep]


def drop_ignored(d, ignore, share=0.5):
    """Detections lying mostly (this share of their area) inside any ignore box are dropped."""
    if not len(d) or not len(ignore):
        return d
    tl = np.maximum(d[:, None, :2], ignore[None, :, :2])
    br = np.minimum(d[:, None, 2:4], ignore[None, :, 2:4])
    inside = np.prod(np.clip(br - tl, 0, None), axis=2) / (np.prod(d[:, 2:4] - d[:, :2], axis=1)[:, None] + 1e-9)
    return d[(inside < share).all(axis=1)]


def read_yolo(path, w, h):
    """YOLO label file -> (M, 5) [x1 y1 x2 y2 cls] in pixels. A missing or empty file is no boxes."""
    path = Path(path)
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            p = line.split()
            if len(p) >= 5:
                c, cx, cy, bw, bh = int(float(p[0])), *map(float, p[1:5])
                rows.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h, c])
    return np.array(rows, float).reshape(-1, 5)


def write_yolo(path, boxes, w, h):
    """(M, >=5) [x1 y1 x2 y2 ... cls (last column)] in pixels -> YOLO label file."""
    lines, boxes = [], np.asarray(boxes, float)
    for b in (boxes if boxes.size else []):
        x1, y1, x2, y2, c = b[0], b[1], b[2], b[3], int(b[-1])
        lines.append(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""))


# ------------------------------------------------------------------------------------------------------------ scoring

def match(pred, gt, people=True):
    """Greedy, surest detection first, each label used once. pred (N, 6), gt (M, 5), both one group already.
    -> (tp (N,) bool, matched label index per detection or -1)."""
    tp, gi = np.zeros(len(pred), bool), np.full(len(pred), -1)
    if not len(pred) or not len(gt):
        return tp, gi
    if people:
        score = iou(pred[:, :4], gt[:, :4])
        ok = score >= PEOPLE_IOU
    else:
        dist = np.linalg.norm(centres(pred)[:, None] - centres(gt)[None], axis=2)
        ok, score = dist <= np.maximum(sizes(gt), BALL_NEAR_MIN)[None], -dist
    used = np.zeros(len(gt), bool)
    for i in np.argsort(-pred[:, 4]):
        cand = np.flatnonzero(ok[i] & ~used)
        if len(cand):
            j = cand[np.argmax(score[i, cand])]
            used[j], tp[i], gi[i] = True, True, j
    return tp, gi


def ap_stats(conf, tp, n_gt):
    """Average precision (all-point), recall with every detection kept, and the best-F1 operating point."""
    if n_gt == 0:
        return None
    conf, tp = np.asarray(conf, float), np.asarray(tp, bool)
    if not len(conf):
        return {"ap50": 0.0, "max_recall": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0, "threshold": None,
                "labels": int(n_gt), "detections": 0}
    o = np.argsort(-conf, kind="stable")
    conf, tp = conf[o], tp[o]
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    rec, prec = ctp / n_gt, ctp / (ctp + cfp)
    mrec, mpre = np.r_[0.0, rec, 1.0], np.r_[0.0, prec, 0.0]
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    step = np.flatnonzero(mrec[1:] != mrec[:-1])
    ap = float(np.sum((mrec[step + 1] - mrec[step]) * mpre[step + 1]))
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    b = int(np.argmax(f1))
    return {"ap50": ap, "max_recall": float(rec[-1]), "f1": float(f1[b]), "precision": float(prec[b]),
            "recall": float(rec[b]), "threshold": float(conf[b]), "labels": int(n_gt), "detections": int(len(conf))}


GROUPS = [("people (any role)", PEOPLE, "people"), ("player", (PLAYER,), "roles"), ("goalkeeper", (GK,), "roles"),
          ("referee", (REF,), "roles"), ("ball", (BALL,), "ball")]


class Score:
    """Collects one candidate's detections against the labels, frame by frame."""

    def __init__(self, people, roles, ball):
        self.does = {"people": people, "roles": roles, "ball": ball}
        self.groups = {g: {"conf": [], "tp": [], "n": 0} for g, _, need in GROUPS if self.does[need]}
        self.ball_found = []                       # (label size px, found)
        self.roles = np.zeros((3, 3), int)         # [label role, detected role] for people found with conf >= ROLE_CONF

    def add(self, d, gt):
        for g, classes, need in GROUPS:
            if g not in self.groups:
                continue
            p, t = d[np.isin(d[:, 5], classes)], gt[np.isin(gt[:, 4], classes)]
            tp, gi = match(p, t, people=need != "ball")
            s = self.groups[g]
            s["conf"] += p[:, 4].tolist()
            s["tp"] += tp.tolist()
            s["n"] += len(t)
            if g == "ball":
                hit = set(gi[gi >= 0].tolist())
                self.ball_found += [(float(z), j in hit) for j, z in enumerate(sizes(t))]
            if g == "people (any role)" and self.does["roles"]:
                for i in np.flatnonzero(tp & (p[:, 4] >= ROLE_CONF)):
                    self.roles[int(t[gi[i], 4]), int(p[i, 5])] += 1

    def result(self):
        out = {g: ap_stats(s["conf"], s["tp"], s["n"]) for g, s in self.groups.items()}
        if self.does["ball"]:
            edges = (0,) + BALL_SIZES + (np.inf,)
            out["ball recall by size"] = {}
            for lo, hi in zip(edges[:-1], edges[1:]):
                f = [found for z, found in self.ball_found if lo <= z < hi]
                key = f"{lo:g}-{hi:g} px" if np.isfinite(hi) else f"{lo:g}+ px"
                out["ball recall by size"][key] = {"labels": len(f), "recall": (sum(f) / len(f)) if f else None}
        if self.does["roles"]:
            out["role confusion"] = {NAMES[i]: {NAMES[j]: int(self.roles[i, j]) for j in range(3)} for i in range(3)}
        return out


# ------------------------------------------------------------------------------------------------------------- models

def best_device():
    import torch
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Yolo:
    """A YOLO whose output is always (N, 6) [x1 y1 x2 y2 conf cls] with OUR class ids."""

    def __init__(self, weights, coco=False, imgsz=1280, conf=0.08, iou=0.5, device=None, only=None):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.map = class_map(self.model.names, coco)
        if only is not None:
            self.map = {k: v for k, v in self.map.items() if v in only}
        if not self.map:
            sys.exit(f"{weights}: none of its classes {dict(self.model.names)} is one we use")
        self.imgsz, self.conf, self.iou, self.device = imgsz, conf, iou, device or best_device()

    def _ours(self, data):
        d = data[:, :6].astype(np.float64)
        d[:, 5] = [self.map[int(c)] for c in d[:, 5]]
        return d

    def _predict(self, images):
        return self.model.predict(images, classes=list(self.map), conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                                  device=self.device, verbose=False)

    def __call__(self, img):
        return self._ours(self._predict(img)[0].boxes.data.cpu().numpy())


class TiledBall(Yolo):
    """The ball model run on overlapping full-resolution tiles; balls found twice on a seam are merged."""

    def __init__(self, weights, tile=TILE, conf=0.08, iou=0.5, device=None, batch=16):
        super().__init__(weights, False, tile, conf, iou, device, only=(BALL,))
        self.batch = batch

    def __call__(self, img):
        h, w = img.shape[:2]
        tiles, out = tile_grid(w, h, self.imgsz), []
        for k in range(0, len(tiles), self.batch):
            chunk = tiles[k:k + self.batch]
            for (x0, y0, x1, y1), r in zip(chunk, self._predict([img[y0:y1, x0:x1] for x0, y0, x1, y1 in chunk])):
                d = self._ours(r.boxes.data.cpu().numpy())
                d[:, [0, 2]] += x0
                d[:, [1, 3]] += y0
                out.append(d)
        return merge_points(np.vstack(out) if out else np.zeros((0, 6)))


# ----------------------------------------------------------------------------------------------------------- commands

def cmd_frames(a):
    """Evenly spread frames from each clip (no black or repeated ones), cropped like the pipeline crops them."""
    import cv2
    from pipeline import camera, track

    images, pre = EVAL / "images", EVAL / "prelabels"
    images.mkdir(parents=True, exist_ok=True)
    (EVAL / "labels").mkdir(exist_ok=True)
    (EVAL / "classes.txt").write_text("\n".join(NAMES) + "\n")
    saved = []
    for clip in a.clips:
        cap = cv2.VideoCapture(clip)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            print(f"  {clip}: can't read it, skipped")
            continue
        want = set(np.linspace(0, total - 1, a.per_clip + 2)[1:-1].astype(int).tolist())
        box, last, owed, n, got = None, None, 0, 0, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            owed += n in want                     # a wanted frame that is black or a repeat passes it to the next one
            n += 1
            if not owed:
                continue
            small = cv2.cvtColor(frame[::8, ::8], cv2.COLOR_BGR2GRAY).astype(np.int16)
            if small.mean() < 25 or (last is not None and np.abs(small - last).mean() < 2 * track.REPEAT_DIFF):
                continue
            if box is None:
                box = camera.content_box(frame)
            x0, y0, x1, y1 = box
            p = images / f"{Path(clip).stem}_{n - 1:06d}.jpg"
            if not p.exists():
                cv2.imwrite(str(p), frame[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved.append(p)
            last, owed, got = small, owed - 1, got + 1
        cap.release()
        print(f"  {clip}: {got} frames")
    print(f"{len(saved)} frames in {images}")
    if a.no_prelabel or not saved:
        return
    pre.mkdir(exist_ok=True)
    model = Yolo(a.coco, coco=True, imgsz=track.IMGSZ, conf=PRELABEL_CONF, iou=track.DET_IOU)
    for p in saved:
        img = cv2.imread(str(p))
        write_yolo(pre / (p.stem + ".txt"), model(img), img.shape[1], img.shape[0])
    print(f"pre-labels (everyone is 'player'; fix roles, add missed people and balls) in {pre}\n"
          f"corrected labels go in {EVAL / 'labels'}; classes: {', '.join(NAMES)}")


def _get(url, key, **kw):
    """GET a Roboflow API url without ever printing the key (a raised HTTPError would include it in its message)."""
    import requests
    r = requests.get(url, params={"api_key": key}, timeout=120, **kw)
    if r.status_code != 200:
        sys.exit(f"Roboflow answered {r.status_code} for {url}: {r.text[:300]}")
    return r


def cmd_download(a):
    """A Roboflow dataset in YOLOv8 format -> experiments/data/datasets/<which>, with a data.yaml that works from here."""
    import zipfile

    import yaml
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        sys.exit("set ROBOFLOW_API_KEY first (Roboflow -> Settings -> API Keys; a free account is enough)")
    parts = (a.dataset or DEFAULT_DATASETS[a.which]).strip("/").split("/")
    ws, proj = parts[0], parts[1]
    if len(parts) > 2:
        ver = parts[2]
    else:
        versions = _get(f"https://api.roboflow.com/{ws}/{proj}", key).json().get("versions", [])
        nums = sorted(int(v["id"].rsplit("/", 1)[-1]) for v in versions if "id" in v)
        if not nums:
            sys.exit(f"{ws}/{proj} has no versions you can download; give one as workspace/project/version")
        ver = str(nums[-1])
        print(f"  versions available: {nums}; taking {ver}")
    dest = DATA / "datasets" / a.which
    if dest.exists() and any(dest.iterdir()) and not a.force:
        sys.exit(f"{dest} already holds a dataset (use --force to replace it)")
    for attempt in range(60):                    # Roboflow builds the export on the first request: wait for it
        link = (_get(f"https://api.roboflow.com/{ws}/{proj}/{ver}/yolov8", key).json().get("export") or {}).get("link")
        if link:
            break
        print("  waiting for Roboflow to prepare the export ...", flush=True)
        time.sleep(5)
    else:
        sys.exit("Roboflow didn't finish preparing the export; try again in a few minutes")
    import requests
    zpath = DATA / "datasets" / f"{a.which}.zip"
    zpath.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(link, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(zpath, "wb") as f:
            for block in r.iter_content(1 << 20):
                f.write(block)
    if dest.exists():
        import shutil
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(dest)                       # zipfile strips absolute paths and '..'
    zpath.unlink()
    cfg = yaml.safe_load(open(dest / "data.yaml"))
    cfg["path"] = str(dest)
    for split, folder in (("train", "train"), ("val", "valid"), ("test", "test")):
        if (dest / folder / "images").exists():
            cfg[split] = f"{folder}/images"
        else:
            cfg.pop(split, None)
    yaml.safe_dump(cfg, open(dest / "data.yaml", "w"), sort_keys=False)
    counts = {s: len(list((dest / s / "images").glob("*"))) for s in ("train", "valid", "test") if (dest / s).exists()}
    print(f"{ws}/{proj} version {ver}: classes {cfg.get('names')}, images {counts}\n  -> {dest / 'data.yaml'}")


def cmd_tile_ball(a):
    """Cut a ball dataset into TILE x TILE full-resolution tiles: the ball keeps its real size in pixels, as it will
    when the trained model runs on tiles of our frames. Every tile with a ball is kept, and NEG_TILES of the rest."""
    import cv2
    import yaml
    src = Path(a.dataset)
    cfg = yaml.safe_load(open(src / "data.yaml"))
    balls = [k for k, v in class_map(cfg["names"]).items() if v == BALL]
    if not balls:
        sys.exit(f"no ball class among {cfg['names']}")
    out = Path(a.out) if a.out else src.parent / f"{src.name}_tiles"
    rng = np.random.default_rng(0)
    counts = {}
    for split in ("train", "valid", "test"):
        imgs = sorted((src / split / "images").glob("*")) if (src / split / "images").exists() else []
        if not imgs:
            continue
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)
        pos = neg = 0
        for p in imgs:
            img = cv2.imread(str(p))
            if img is None:
                continue
            h, w = img.shape[:2]
            gt = read_yolo(src / split / "labels" / f"{p.stem}.txt", w, h)
            gt = gt[np.isin(gt[:, 4], balls)]
            c = centres(gt)
            for k, (x0, y0, x1, y1) in enumerate(tile_grid(w, h, a.tile)):
                inside = (c[:, 0] >= x0) & (c[:, 0] < x1) & (c[:, 1] >= y0) & (c[:, 1] < y1)
                if not inside.any() and rng.random() >= a.negatives:
                    continue
                b = gt[inside].copy()
                b[:, [0, 2]] = np.clip(b[:, [0, 2]], x0, x1) - x0
                b[:, [1, 3]] = np.clip(b[:, [1, 3]], y0, y1) - y0
                b[:, 4] = 0
                name = f"{p.stem}_t{k}"
                cv2.imwrite(str(out / split / "images" / f"{name}.jpg"), img[y0:y1, x0:x1])
                write_yolo(out / split / "labels" / f"{name}.txt", b, x1 - x0, y1 - y0)
                pos, neg = pos + inside.any(), neg + (not inside.any())
        counts[split] = {"with ball": int(pos), "without": int(neg)}
    if not counts:
        sys.exit(f"no images under {src}/train|valid|test/images")
    cfg = {"path": str(out.resolve()), "names": ["ball"]}
    for split, key in (("train", "train"), ("valid", "val"), ("test", "test")):
        if split in counts:
            cfg[key] = f"{split}/images"
    yaml.safe_dump(cfg, open(out / "data.yaml", "w"), sort_keys=False)
    print(f"tiles {counts}\n  -> {out / 'data.yaml'}")


def place_tile(box, w, h, size, rng):
    """Top-left corner of a size x size tile inside a w x h picture that holds the whole box, at a random place
    (so the ball isn't always in the middle of the tile)."""
    def pick(a, b, n):            # box from a to b along a side of length n
        first, last = max(0, int(np.ceil(b - size))), min(n - size, int(a))   # starts that keep box and tile inside
        if last >= first:
            return int(rng.integers(first, last + 1))
        return int(np.clip((a + b) / 2 - size / 2, 0, max(0, n - size)))      # box bigger than a tile: centre it
    return pick(box[0], box[2], w), pick(box[1], box[3], h)


def cmd_soccertrack(a):
    """SoccerTrack v1 (Kaggle, wide_view) -> ball training tiles in YOLO format.

    The clips are 6500 x 1000 panoramas at 25 fps with a ball box in almost every frame, but the ball is only about
    8 px across there and 10-30 px in our frames, so frames are first enlarged `--scale` times. Neighbouring frames
    are near-copies: `--per-second` frames are taken from each second. Each one gives one tile holding the ball, at a
    random place in the tile, and `--negatives` tiles without it, half of them centred on a player (heads and boots
    are what a ball detector confuses with a ball). Every 10th clip goes to validation, so no match moment is in both.
    Referees and goalkeepers aren't labelled in SoccerTrack, so only the ball is used."""
    import csv

    import cv2
    import yaml
    src = Path(a.dataset)
    vids = sorted((src / "wide_view" / "videos").glob("*.mp4"))
    if not vids:
        sys.exit(f"no videos in {src / 'wide_view' / 'videos'}")
    out = Path(a.out) if a.out else src.parent / "soccertrack_ball"
    rng = np.random.default_rng(0)
    counts = {"train": [0, 0], "valid": [0, 0]}
    T = a.tile
    for k, v in enumerate(vids):
        split = "valid" if k % 10 == 0 else "train"
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)
        rows = list(csv.reader(open(src / "wide_view" / "annotations" / f"{v.stem}.csv")))
        team, pid, attr = rows[0], rows[1], rows[2]
        ball_cols = {attr[i]: i for i in range(1, len(attr)) if team[i] == "BALL"}
        player_cols = {}
        for i in range(1, len(attr)):
            if team[i] != "BALL":
                player_cols.setdefault((team[i], pid[i]), {})[attr[i]] = i
        by_frame = {int(r[0]): r for r in rows[3:] if r and r[0].isdigit()}

        def box(r, cols):
            try:
                x, y, w, h = (float(r[cols[c]]) * a.scale for c in ("bb_left", "bb_top", "bb_width", "bb_height"))
            except (ValueError, KeyError):
                return None
            return (x, y, x + w, y + h) if w > 0 and h > 0 else None

        cap = cv2.VideoCapture(str(v))
        step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 25) / a.per_second))
        n = -1
        while True:
            ok = cap.grab()
            n += 1
            if not ok:
                break
            r = by_frame.get(n + 1)                      # the CSV counts frames from 1
            if n % step or r is None:
                continue
            ok, img = cap.retrieve()
            if not ok:
                break
            img = cv2.resize(img, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_LINEAR)
            H, W = img.shape[:2]
            ball = box(r, ball_cols)
            name = f"{v.stem}_{n:05d}"
            if ball:
                x0, y0 = place_tile(ball, W, H, T, rng)
                b = np.array([[ball[0] - x0, ball[1] - y0, ball[2] - x0, ball[3] - y0, 0]])
                cv2.imwrite(str(out / split / "images" / f"{name}_b.jpg"), img[y0:y0 + T, x0:x0 + T],
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
                write_yolo(out / split / "labels" / f"{name}_b.txt", b, T, T)
                counts[split][0] += 1
            players = [p for p in (box(r, c) for c in player_cols.values()) if p]
            for j in range(a.negatives):
                for _ in range(20):                      # a tile that doesn't hold the ball
                    if j % 2 == 0 and players:
                        p = players[int(rng.integers(len(players)))]
                        cx, cy = (p[0] + p[2]) / 2 + rng.normal(0, T / 6), (p[1] + p[3]) / 2 + rng.normal(0, T / 6)
                        x0, y0 = int(np.clip(cx - T / 2, 0, W - T)), int(np.clip(cy - T / 2, 0, H - T))
                    else:
                        x0, y0 = int(rng.integers(0, W - T + 1)), int(rng.integers(0, H - T + 1))
                    if not ball or not (x0 - 4 < ball[2] and ball[0] < x0 + T + 4 and y0 - 4 < ball[3] and ball[1] < y0 + T + 4):
                        cv2.imwrite(str(out / split / "images" / f"{name}_n{j}.jpg"), img[y0:y0 + T, x0:x0 + T],
                                    [cv2.IMWRITE_JPEG_QUALITY, 90])
                        write_yolo(out / split / "labels" / f"{name}_n{j}.txt", [], T, T)
                        counts[split][1] += 1
                        break
        cap.release()
        print(f"  {k + 1}/{len(vids)} {v.stem}: {split}", flush=True)
    yaml.safe_dump({"path": str(out.resolve()), "train": "train/images", "val": "valid/images", "names": ["ball"]},
                   open(out / "data.yaml", "w"), sort_keys=False)
    print(f"tiles (with ball, without): {counts}\n  -> {out / 'data.yaml'}")


def _stretches(avoid):
    """[(start s, end s)] of the answer-key stretches in a truth file (scripts/log_events.py), if given."""
    if not avoid:
        return []
    doc = json.load(open(avoid))
    return [(s["start"], s["end"]) for s in doc.get("stretches") or []] or [(0.0, doc.get("reviewed_until") or 1e9)]


def cmd_train_frames(a):
    """Frames for fine-tuning, spread evenly over each clip but kept MARGIN_S away from the answer-key stretches, with
    pre-labels from the current model: people as 'player' (sure ones only), balls from a lower confidence, as a ball
    the model is unsure of is exactly the one worth checking."""
    import cv2
    from pipeline import track

    images, pre = TRAIN_SET / "images", TRAIN_SET / "prelabels"
    images.mkdir(parents=True, exist_ok=True)
    pre.mkdir(exist_ok=True)
    (TRAIN_SET / "labels").mkdir(exist_ok=True)
    (TRAIN_SET / "classes.txt").write_text("\n".join(NAMES) + "\n")
    keep_out = _stretches(a.avoid)
    model = None if a.no_prelabel else Yolo(a.coco, coco=True, imgsz=track.IMGSZ, conf=a.ball_conf, iou=track.DET_IOU)
    for clip in a.clips:
        cap = cv2.VideoCapture(clip)
        total, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 30.0
        ok_frames = [n for n in range(total) if all(not (s - a.margin <= n / fps <= e + a.margin) for s, e in keep_out)]
        want = [ok_frames[int(i)] for i in np.linspace(0, len(ok_frames) - 1, a.count)] if ok_frames else []
        got = 0
        for n in want:
            p = images / f"{Path(clip).stem}_{n:06d}.jpg"
            if p.exists():
                got += 1
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, n)
            ok, frame = cap.read()
            if not ok or frame.min(axis=2).mean() < 10:     # unreadable or a black buffering frame
                continue
            cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if model is not None:
                d = model(frame)
                d = d[(d[:, 5] == BALL) | (d[:, 4] >= PRELABEL_CONF)]
                write_yolo(pre / (p.stem + ".txt"), d, frame.shape[1], frame.shape[0])
            got += 1
            if got % 25 == 0:
                print(f"  {clip}: {got} of {len(want)} frames", flush=True)
        cap.release()
        print(f"  {clip}: {got} frames ({len(ok_frames) / fps / 60:.1f} of {total / fps / 60:.1f} min usable)")
    print(f"next: python -m experiments.label_tool --set train")


def cmd_train_set(a):
    """Checked training frames -> YOLO dataset with COCO's class ids (person 0, sports ball 32; ignore boxes are greyed
    out of the picture), split train/val by frame, zipped for Colab."""
    import shutil
    import cv2
    import yaml
    from ultralytics import YOLO

    labels = sorted((TRAIN_SET / "labels").glob("*.txt"))
    if not labels:
        sys.exit(f"no checked frames in {TRAIN_SET / 'labels'}: label some first (python -m experiments.label_tool --set train)")
    coco_names = YOLO(a.coco).names
    to_coco = {PLAYER: 0, GK: 0, REF: 0, BALL: 32}
    out = DATA / "datasets" / "ours"
    if out.exists():
        shutil.rmtree(out)
    rng = np.random.default_rng(0)
    val = set(rng.choice(len(labels), max(1, round(a.val * len(labels))), replace=False).tolist())
    counts = {"train": [0, 0], "valid": [0, 0]}
    for i, lp in enumerate(labels):
        split = "valid" if i in val else "train"
        img = cv2.imread(str(TRAIN_SET / "images" / f"{lp.stem}.jpg"))
        h, w = img.shape[:2]
        boxes = read_yolo(lp, w, h)
        for x1, y1, x2, y2, c in boxes[boxes[:, 4] == IGNORE]:
            img[int(y1):int(y2), int(x1):int(x2)] = 114            # YOLO's own padding grey
        keep = boxes[boxes[:, 4] != IGNORE]
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / split / "images" / f"{lp.stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows = [f"{to_coco[int(c)]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
                for x1, y1, x2, y2, c in keep if int(c) in to_coco]
        (out / split / "labels" / f"{lp.stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
        counts[split][0] += 1
        counts[split][1] += int((keep[:, 4] == BALL).sum())
    yaml.safe_dump({"path": ".", "train": "train/images", "val": "valid/images",
                    "names": {int(k): v for k, v in coco_names.items()}}, open(out / "data.yaml", "w"), sort_keys=False)
    z = shutil.make_archive(str(out), "zip", out.parent, "ours")
    for k, (n, b) in counts.items():
        print(f"  {k}: {n} frames, {b} balls")
    print(f"-> {z}\nupload it to My Drive/soccer-cv-models/ and run Part C of experiments/train_on_colab.ipynb")


def cmd_combine(a):
    """One data.yaml that trains on several datasets at once (they must have the same classes). Paths are taken from
    where each dataset's folder is NOW, so datasets made on another computer work."""
    import yaml
    out = DATA / "datasets" / a.name
    out.mkdir(parents=True, exist_ok=True)
    names, train, val = None, [], []
    for d in map(Path, a.datasets):
        c = yaml.safe_load(open(d / "data.yaml"))
        n = list(c["names"].values()) if isinstance(c["names"], dict) else list(c["names"])
        if names is not None and n != names:
            sys.exit(f"{d} has classes {n}, the others {names}: can't combine them")
        names = n
        for key, acc in (("train", train), ("val", val)):
            if c.get(key):
                for p in (c[key] if isinstance(c[key], list) else [c[key]]):
                    acc.append(str((d / p).resolve()))
        sizes = {s: len(list((d / s / "images").glob("*"))) for s in ("train", "valid") if (d / s / "images").exists()}
        print(f"  {d}: images {sizes}")
    yaml.safe_dump({"path": str(out.resolve()), "train": train, "val": val, "names": names},
                   open(out / "data.yaml", "w"), sort_keys=False)
    print(f"  -> {out / 'data.yaml'}")


def yaml_load(p):
    import yaml
    return yaml.safe_load(open(p))


def yaml_dump(d, p):
    import yaml
    yaml.safe_dump(d, open(p, "w"), sort_keys=False)


def cmd_train(a):
    """Fine-tune a YOLO on a dataset; prints where the best weights end up."""
    from ultralytics import YOLO
    cfg = dict(TRAIN[a.which])
    for k in ("base", "imgsz", "epochs", "batch"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    data = Path(a.data).resolve()
    c = yaml_load(data)
    if not Path(c.get("path", ".")).is_absolute():   # relative to the data.yaml (Ultralytics would read it from the
        c["path"] = str((data.parent / c.get("path", ".")).resolve())   # current folder), wherever it was unpacked
        data = data.with_name("data_resolved.yaml")
        yaml_dump(c, data)
    model = YOLO(cfg.pop("base"))
    model.train(data=str(data), device=a.device or best_device(), project=str(DATA / "runs"),
                name=a.name or a.which, plots=True, **cfg)
    print(f"best weights: {Path(model.trainer.save_dir) / 'weights' / 'best.pt'}")


def _panel(img, boxes, title, truth=False, width=960):
    import cv2
    out = img.copy()
    for b in boxes:
        c = int(b[-1])
        if not truth and b[4] < (BALL_SHOW_CONF if c == BALL else SHOW_CONF):
            continue
        x1, y1, x2, y2 = (int(round(v)) for v in b[:4])
        if c == BALL:
            r = max(10, int(max(x2 - x1, y2 - y1)))
            cv2.circle(out, ((x1 + x2) // 2, (y1 + y2) // 2), r, COLOURS[c], 3)
        else:
            cv2.rectangle(out, (x1, y1), (x2, y2), COLOURS[c], 2)
        if c in (GK, REF):
            cv2.putText(out, NAMES[c][:3], (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOURS[c], 2)
    out = cv2.resize(out, (width, int(out.shape[0] * width / out.shape[1])))
    cv2.rectangle(out, (0, 0), (width, 34), (0, 0, 0), -1)
    cv2.putText(out, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return out


def _grid(panels, cols=2):
    blank = np.zeros_like(panels[0])
    panels = panels + [blank] * (-len(panels) % cols)
    return np.vstack([np.hstack(panels[i:i + cols]) for i in range(0, len(panels), cols)])


def _fmt(x, pct=True):
    return "-" if x is None else f"{100 * x:.1f}" if pct else f"{x:.2f}"


def report(results, times, n_frames):
    lines = [f"# Detector comparison on {n_frames} labelled frames", "",
             "AP50: area under precision-recall (people: box overlap >= 0.5; ball: centre within one ball diameter).",
             "Max recall: share of labels found with every detection kept (conf >= the pipeline's 0.08) - what the",
             "tracker and ball-path code get to work with. Best F1: the best single confidence cut-off.", ""]
    for g, _, _ in GROUPS:
        rows = [(n, r[g]) for n, r in results.items() if r.get(g)]
        if not rows:
            continue
        lines += [f"## {g} ({rows[0][1]['labels']} labels)", "",
                  "| candidate | AP50 | max recall | best F1 | precision | recall | at conf |", "|---|---|---|---|---|---|---|"]
        lines += [f"| {n} | {_fmt(s['ap50'])} | {_fmt(s['max_recall'])} | {_fmt(s['f1'])} | {_fmt(s['precision'])} | "
                  f"{_fmt(s['recall'])} | {_fmt(s['threshold'], False)} |" for n, s in rows]
        lines.append("")
    rows = [(n, r["ball recall by size"]) for n, r in results.items() if "ball recall by size" in r]
    if rows:
        keys = list(rows[0][1])
        lines += ["## ball recall by ball size", "", "| candidate | " + " | ".join(
            f"{k} ({rows[0][1][k]['labels']})" for k in keys) + " |", "|---" * (len(keys) + 1) + "|"]
        lines += [f"| {n} | " + " | ".join(_fmt(v[k]["recall"]) for k in keys) + " |" for n, v in rows]
        lines.append("")
    for n, r in results.items():
        if "role confusion" in r:
            cm = r["role confusion"]
            lines += [f"## roles: {n} (rows: label, columns: detected)", "",
                      "| | " + " | ".join(NAMES[:3]) + " |", "|---|---|---|---|"]
            lines += [f"| {k} | " + " | ".join(str(v) for v in row.values()) + " |" for k, row in cm.items()]
            lines.append("")
    lines += ["## speed on this machine", "", "| candidate | ms per frame |", "|---|---|"]
    lines += [f"| {n} | {1000 * np.mean(t):.0f} |" for n, t in times.items() if t]
    return "\n".join(lines) + "\n"


def cmd_eval(a):
    import cv2
    from pipeline import track

    labels = Path(a.labels) if a.labels else EVAL / "labels"
    frames = [(p, labels / f"{p.stem}.txt") for p in sorted((EVAL / "images").glob("*.jpg"))]
    frames = [(p, q) for p, q in frames if q.exists()]
    if a.limit:
        frames = frames[:a.limit]
    if not frames:
        sys.exit(f"no labelled frames: run `frames`, then put corrected labels in {labels}")
    device = a.device or track.best_device()
    models, does = {}, {}
    if a.coco:
        models["current (COCO)"] = Yolo(a.coco, True, track.IMGSZ, track.DET_CONF, track.DET_IOU, device)
        does["current (COCO)"] = (True, False, True)
    if a.ours:
        models["ours (fine-tuned)"] = Yolo(a.ours, True, track.IMGSZ, track.DET_CONF, track.DET_IOU, device)
        does["ours (fine-tuned)"] = (True, False, True)
    if a.players:
        models["roboflow players"] = Yolo(a.players, False, a.players_imgsz, track.DET_CONF, track.DET_IOU, device)
        does["roboflow players"] = (True, True, BALL in models["roboflow players"].map.values())
    if a.ball:
        models["ball (tiled)"] = TiledBall(a.ball, a.tile, track.DET_CONF, track.DET_IOU, device)
        does["ball (tiled)"] = (False, False, True)
    combo = "roboflow players + ball (tiled)"
    if a.players and a.ball:
        does[combo] = (True, True, True)
    if not does:
        sys.exit("nothing to compare: give --coco, --ours, --players and/or --ball")
    scores = {n: Score(*d) for n, d in does.items()}
    times = {n: [] for n in does}
    out = Path(a.out) if a.out else EVAL / "results"
    (out / "pictures").mkdir(parents=True, exist_ok=True)
    warm = cv2.imread(str(frames[0][0]))
    for m in models.values():                    # first call loads weights onto the device: don't time it
        m(warm)
    print(f"scoring {len(frames)} frames on {device} ...", flush=True)
    for k, (p, q) in enumerate(frames):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gt = read_yolo(q, w, h)
        ignore, gt = gt[gt[:, 4] == IGNORE, :4], gt[gt[:, 4] != IGNORE]
        dets = {}
        for n, m in models.items():
            t = time.perf_counter()
            dets[n] = drop_ignored(m(img), ignore)
            times[n].append(time.perf_counter() - t)
        if combo in does:
            people = dets["roboflow players"]
            dets[combo] = np.vstack([people[people[:, 5] != BALL], dets["ball (tiled)"]])
            times[combo].append(times["roboflow players"][-1] + times["ball (tiled)"][-1])
        for n, d in dets.items():
            scores[n].add(d, gt)
        if k < a.pictures:
            panels = [_panel(img, np.c_[gt[:, :4], np.ones(len(gt)), gt[:, 4]], "labels", truth=True)]
            panels += [_panel(img, d, n) for n, d in dets.items()]
            cv2.imwrite(str(out / "pictures" / f"{p.stem}.jpg"), _grid(panels), [cv2.IMWRITE_JPEG_QUALITY, 85])
    results = {n: s.result() for n, s in scores.items()}
    text = report(results, times, len(frames))
    (out / "report.md").write_text(text)
    json.dump({"frames": len(frames), "labels": str(labels), "results": results,
               "ms_per_frame": {n: 1000 * float(np.mean(t)) for n, t in times.items() if t},
               "models": {"coco": a.coco, "ours": a.ours, "players": a.players, "ball": a.ball}},
              open(out / "metrics.json", "w"), indent=2)
    print(text)
    print(f"-> {out / 'report.md'}, {out / 'metrics.json'}, pictures in {out / 'pictures'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("frames", help="pull evaluation frames from clips, with COCO pre-labels")
    s.add_argument("clips", nargs="+")
    s.add_argument("--per-clip", type=int, default=40)
    s.add_argument("--coco", default="yolov8m.pt", help="weights for the pre-labels")
    s.add_argument("--no-prelabel", action="store_true")

    s = sub.add_parser("train-frames", help="pull frames for fine-tuning, away from the answer key, with pre-labels")
    s.add_argument("clips", nargs="+")
    s.add_argument("--avoid", help="truth file whose stretches to keep away from (scripts/log_events.py)")
    s.add_argument("--margin", type=float, default=30.0, help="seconds kept clear either side of each stretch")
    s.add_argument("--count", type=int, default=300, help="frames per clip")
    s.add_argument("--coco", default="yolov8m.pt", help="weights for the pre-labels")
    s.add_argument("--ball-conf", type=float, default=0.15, help="pre-label balls from this confidence")
    s.add_argument("--no-prelabel", action="store_true")

    s = sub.add_parser("train-set", help="checked training frames -> YOLO dataset (COCO class ids) + zip for Colab")
    s.add_argument("--val", type=float, default=0.15, help="share of frames kept for validation")
    s.add_argument("--coco", default="yolov8m.pt", help="model whose class names the dataset keeps")

    s = sub.add_parser("download", help="download a Roboflow dataset (needs ROBOFLOW_API_KEY)")
    s.add_argument("which", choices=list(DEFAULT_DATASETS))
    s.add_argument("--dataset", help="workspace/project[/version]; default: the public football one, newest version")
    s.add_argument("--force", action="store_true")

    s = sub.add_parser("tile-ball", help="cut a ball dataset into full-resolution tiles for training")
    s.add_argument("dataset", help="folder holding data.yaml")
    s.add_argument("--out")
    s.add_argument("--tile", type=int, default=TILE)
    s.add_argument("--negatives", type=float, default=NEG_TILES)

    s = sub.add_parser("soccertrack", help="SoccerTrack v1 wide-view clips -> ball training tiles")
    s.add_argument("dataset", help="folder holding wide_view/videos and wide_view/annotations")
    s.add_argument("--out")
    s.add_argument("--scale", type=float, default=2.0, help="enlarge frames first (ball ~8 px there, 10-30 px in ours)")
    s.add_argument("--per-second", type=float, default=1.0, help="frames taken from each second of video")
    s.add_argument("--negatives", type=int, default=2, help="tiles without the ball per frame")
    s.add_argument("--tile", type=int, default=TILE)

    s = sub.add_parser("combine", help="one data.yaml training on several datasets with the same classes")
    s.add_argument("name", help="new dataset name, under experiments/data/datasets/")
    s.add_argument("datasets", nargs="+", help="dataset folders, each holding a data.yaml")

    s = sub.add_parser("train", help="fine-tune a YOLO (players: full frames; ball: tiles)")
    s.add_argument("which", choices=list(TRAIN))
    s.add_argument("data", help="data.yaml")
    s.add_argument("--name", help="run name (default: players / ball)")
    s.add_argument("--base")
    s.add_argument("--imgsz", type=int)
    s.add_argument("--epochs", type=int)
    s.add_argument("--batch", type=int)
    s.add_argument("--device")

    s = sub.add_parser("eval", help="score the candidates on the labelled frames")
    s.add_argument("--coco", default="yolov8m.pt", help="the current model ('' to leave it out)")
    s.add_argument("--ours", help="our fine-tuned weights (COCO class ids, like --coco)")
    s.add_argument("--out", help="results folder (default experiments/data/eval/results)")
    s.add_argument("--players", help="weights trained on football-players-detection")
    s.add_argument("--players-imgsz", type=int, default=TRAIN["players"]["imgsz"])
    s.add_argument("--ball", help="weights trained on ball tiles")
    s.add_argument("--tile", type=int, default=TILE)
    s.add_argument("--labels", help=f"label folder (default {EVAL / 'labels'})")
    s.add_argument("--pictures", type=int, default=30, help="side-by-side pictures for this many frames")
    s.add_argument("--limit", type=int, help="only the first N labelled frames")
    s.add_argument("--device")

    a = ap.parse_args(argv)
    {"frames": cmd_frames, "train-frames": cmd_train_frames, "train-set": cmd_train_set, "download": cmd_download, "tile-ball": cmd_tile_ball, "soccertrack": cmd_soccertrack,
     "combine": cmd_combine, "train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
