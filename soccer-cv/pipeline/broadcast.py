"""Follow a broadcast camera through a whole half, checked against the white pitch lines.

A streamed match (one camera at midfield that pans, tilts and zooms hard: tight on throw-ins and corners, right in on
the far goal, whip-pans after long balls) breaks the frame-to-frame follow in pipeline.camera: blurred pans leave nothing
to match, and a tight view re-found in the wrong place carries the error on (Nov 2026 pilot: more than a picture width
off at 3 minutes). So here the camera is followed in PITCH METRES and every KEY_EVERY frames the position is checked
against the paint:

  * the white soccer lines are projected through the current fit; if they sit on white paint the fit is confirmed,
    if they are slightly off it is snapped onto the paint (pipeline.lines.refine), otherwise it is not confirmed;
  * only confirmed views are stored for finding the camera again, and a view found again must itself be confirmed;
  * a frame is VALID only near a confirmed check (TRUST_FRAMES either side, with the follow unbroken in between).
    Tight close-ups (only one line, or none) are left out: nobody there can be placed reliably.

The follow starts at the calibration frame (where the clicks fix the fit exactly), runs forward to the end, then
backward to the start, reading the part before the calibration frame in short chunks.

    path = follow("half.mp4", "calib_half.json", ignore=camera.overlay_boxes("half.mp4"), extra=["calib_left.json", "calib_centre.json"])

When the camera is lost it looks again every KEY_EVERY frames, among the views nearest to where it last pointed, the
views sharing the most features with the picture (one search over the whole library) and the calibration frames.
More calibrations (`extra`: the other goal, midfield) give it confirmed views there from the start.
"""
import json

import cv2
import numpy as np

from . import camera
from . import homography as hg
from . import lines

EVERY = 3              # follow on every 3rd frame (as pipeline.camera)
KEY_EVERY = 15         # check against the lines every 15th frame (0.5 s at 30 fps)
REANCHOR_INLIERS = 150 # below this the confirmed view is losing overlap: also try the previous sample
RELOCATE_INLIERS = 60  # a stored view must agree this well before the lines are asked to confirm it
RELOCATE_NEAR = 6      # when lost, the stored views tried: this many nearest to where the camera last pointed ...
RELOCATE_VOTED = 6     # ... plus this many that share the most features with the picture (one search over them all)
LOST_LOOK_EVERY = 15   # while lost, look for the camera on every this-many-th frame (a multiple of EVERY)
INDEX_PER_VIEW = 500   # features per stored view in that search
REINDEX_AFTER = 5      # the search is rebuilt once this many views have been stored since
MAX_JUMP = 0.25        # between neighbouring samples the picture can't move more than this share of its width
MIN_ON = 4             # a fit is confirmed with at least this many line pieces on the paint ...
ON_SHARE = 0.7         # ... and this share of the paint found sitting on its lines
ON_PAINT_M = 0.5       # a piece is on the paint if its ridge is within this many metres of the projected line ...
ON_PAINT_MIN_PX = 3.0  # ... or this many pixels, whichever is more
PIECES = 4             # each visible line is checked in this many pieces ...
PIECE_MIN = 8          # ... of at least this many samples
RIDGE_REACH_M = 1.5    # metres either side of a projected line searched for the paint ...
RIDGE_MIN_PX = 5       # ... but at least this many pixels
RIDGE_MAX_PX = 30      # ... and at most this many
RIDGE_MIN = 10.0       # the averaged ridge must stand this far above the profile's median ...
RIDGE_SNR = 4.0        # ... and this many times above its spread (wet grass at night is speckled, paint is a ridge)
MAX_UNCONFIRMED = 4    # this many failed checks in a row (2 s): stop trusting the follow, find the camera again
TRUST_FRAMES = 30      # a frame is valid within this many frames of a confirmed check (both sides)
MAX_LIBRARY = 200      # confirmed views kept for finding the camera again (about 1.5 MB each)
CHUNK = 150            # frames read at a time when going backward
CIRCLE_R = 9.15        # m: the centre circle, also checked (Dec 2026): in midfield it is often the only paint that runs
CIRCLE_ARCS = 12       # ... along the pitch as well as across (the far touchline is too faint at night), so without it
CIRCLE_PTS = 16        # ... a view panning through midfield could neither be confirmed nor corrected. In this many arcs,
                       # ... each checked at this many points (a 30-degree arc bends too much to treat as a straight piece)
CIRCLE = "centre circle"
_ACROSS = {name: abs(abc[0]) > 0.5 for name, abc, _, _ in lines.soccer_lines()}   # x = const lines (goal, halfway, boxes)


def ridges(white, G, width, length, size, reach_m=RIDGE_REACH_M):
    """Where the paint is, near each soccer line projected through G (frame pixels -> pitch metres).
    Each visible line is cut into PIECES; across each piece the whiteness is AVERAGED along the piece, so the grass
    texture, rain and shirts (which make single pixels look like paint at night) average out and only a real painted
    line stands out as a ridge. The search reaches `reach_m` metres either side (in pixels at that spot: far away the
    box lines are only ~20 px apart), and takes the NEAREST clear ridge, not the brightest (a neighbouring line).
    -> [(line name, piece sample pixels (k,2), unit normal, offset px or None, tolerance px)], offset = how far the
    ridge sits from the projected line (None: no clear ridge within reach), tolerance = ON_PAINT_M in pixels there."""
    out = []
    box = (0, 0, size[0], size[1])
    for name, abc, p0, p1 in lines.soccer_lines(width, length):
        img, pit = lines._visible_samples(G, p0, p1, box, n=60)
        if len(img) < 2 * PIECE_MIN or np.linalg.norm(img[-1] - img[0]) < 80:
            continue
        idx = np.array_split(np.arange(len(img)), max(1, min(PIECES, len(img) // PIECE_MIN)))
        for ii in idx:
            piece = img[ii]
            u = piece[-1] - piece[0]
            if np.linalg.norm(u) < 30:
                continue
            u /= np.linalg.norm(u)
            nrm = np.array([-u[1], u[0]])
            reach = int(np.clip(np.median(lines._search_radius_px(G, pit[ii], abc, reach_m)), RIDGE_MIN_PX, RIDGE_MAX_PX))
            sg = np.arange(-reach - 6, reach + 7)          # a little wider, to see the background either side
            xs = (piece[:, 0:1] + sg[None, :] * nrm[0]).astype(np.float32)
            ys = (piece[:, 1:2] + sg[None, :] * nrm[1]).astype(np.float32)
            prof = cv2.remap(white, xs, ys, cv2.INTER_LINEAR, borderValue=0).astype(np.float64).mean(0)
            base = np.median(prof)
            noise = np.median(np.abs(prof - base)) + 1.0
            need = max(RIDGE_MIN, RIDGE_SNR * noise)
            peaks = [k for k in range(1, len(sg) - 1) if abs(sg[k]) <= reach and prof[k] >= prof[k - 1]
                     and prof[k] >= prof[k + 1] and prof[k] - base >= need]
            off = float(sg[min(peaks, key=lambda k: abs(sg[k]))]) if peaks else None
            tol = max(ON_PAINT_MIN_PX, float(np.median(lines._search_radius_px(G, pit[ii], abc, ON_PAINT_M))))
            out.append((name, piece, nrm, off, tol))
    return out + _circle_ridges(white, G, length, size, reach_m)


def _circle_ridges(white, G, length, size, reach_m=RIDGE_REACH_M):
    """As ridges, for the arcs of the centre circle: across each arc the whiteness is averaged along it, measured at
    each point along the circle's radius (so the profile follows the curve). -> [(CIRCLE, pixels, normals (k,2), offset
    px or None, tolerance px)]."""
    out = []
    Gi = np.linalg.inv(G)
    centre = np.array([105 - length / 2, 34.0])
    w_ref = (np.array([size[0] / 2, size[1], 1.0]) @ G.T)[2]

    def to_img(pit):
        q = np.c_[pit, np.ones(len(pit))] @ Gi.T
        return q[:, :2] / q[:, 2:], (np.sign(q[:, 2]) == np.sign(1 / w_ref)) if w_ref else np.ones(len(pit), bool)

    for k in range(CIRCLE_ARCS):
        a = np.linspace(2 * np.pi * k / CIRCLE_ARCS, 2 * np.pi * (k + 1) / CIRCLE_ARCS, CIRCLE_PTS)
        radial = np.c_[np.cos(a), np.sin(a)]
        pit = centre + CIRCLE_R * radial
        img, front = to_img(pit)
        ok = front & (img[:, 0] >= 8) & (img[:, 0] < size[0] - 8) & (img[:, 1] >= 8) & (img[:, 1] < size[1] - 8)
        if ok.sum() < CIRCLE_PTS * 3 // 4:
            continue
        img, pit, radial = img[ok], pit[ok], radial[ok]
        if np.linalg.norm(img[-1] - img[0]) < 30:
            continue
        step = lambda m: to_img(pit + m * radial)[0] - img      # noqa: E731  (pixels moved by m metres outward)
        d = step(0.1)
        nrm = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        reach = int(np.clip(np.median(np.linalg.norm(step(reach_m), axis=1)), RIDGE_MIN_PX, RIDGE_MAX_PX))
        sg = np.arange(-reach - 6, reach + 7)
        xs = (img[:, 0:1] + sg[None, :] * nrm[:, 0:1]).astype(np.float32)
        ys = (img[:, 1:2] + sg[None, :] * nrm[:, 1:2]).astype(np.float32)
        prof = cv2.remap(white, xs, ys, cv2.INTER_LINEAR, borderValue=0).astype(np.float64).mean(0)
        base = np.median(prof)
        noise = np.median(np.abs(prof - base)) + 1.0
        need = max(RIDGE_MIN, RIDGE_SNR * noise)
        peaks = [j for j in range(1, len(sg) - 1) if abs(sg[j]) <= reach and prof[j] >= prof[j - 1]
                 and prof[j] >= prof[j + 1] and prof[j] - base >= need]
        off = float(sg[min(peaks, key=lambda j: abs(sg[j]))]) if peaks else None
        tol = max(ON_PAINT_MIN_PX, float(np.median(np.linalg.norm(step(ON_PAINT_M), axis=1))))
        out.append((CIRCLE, img, nrm, off, tol))
    return out


def _verdict(rs):
    """Is this fit on the paint? Pieces where paint was found either sit on the projected line (within ON_PAINT_M) or
    not; pieces with no clear paint (faint, hidden by players) don't count either way. Confirmed: at least MIN_ON
    pieces on the paint, at least ON_SHARE of the paint found on the lines, and the lines on the paint run both
    ACROSS the pitch and ALONG it (one line alone, or only parallel lines, can't pin the view down)."""
    on = [name for name, _, _, off, tol in rs if off is not None and abs(off) <= tol]
    off_ = [name for name, _, _, off, tol in rs if off is not None and abs(off) > tol]
    if len(on) < MIN_ON or len(on) < ON_SHARE * (len(on) + len(off_)):
        return False
    base = lambda n: n.replace(" (other end)", "")   # noqa: E731
    # the centre circle runs both ways, so it pins the view down on its own
    return (any(n == CIRCLE or _ACROSS[base(n)] for n in on)
            and any(n == CIRCLE or not _ACROSS[base(n)] for n in on))


def confirm(frame, G, width, length, white=None):
    """-> (confirmed?, fit). G: frame pixels -> pitch metres. When the lines are a little off, the fit is moved onto
    the ridges found (up to RIDGE_REACH px) and checked again."""
    size = frame.shape[1::-1]
    white = lines.whiteness(frame) if white is None else white
    rs = ridges(white, G, width, length, size)
    if _verdict(rs):
        return True, G
    for _ in range(2):                      # move onto the ridges, then check (twice: the first move can be partial)
        lpx, lco = [], []
        abc = {name: c for name, c, _, _ in lines.soccer_lines(width, length)}
        for name, piece, nrm, off, _ in rs:
            if off is not None and name in abc:     # straight lines only: the circle helps judge, not move
                lpx += (piece + off * nrm).tolist()
                lco += [abc[name]] * len(piece)
        if len(lpx) < 8:
            return False, G
        G2 = hg.fit(hg.Obs([], [], np.float64(lpx), np.float64(lco)), init=G)
        if G2 is None:
            return False, G
        G2 = G2 / G2[2, 2]
        if camera._jump(np.linalg.inv(G) @ G2, size) > MAX_JUMP:
            return False, G
        rs = ridges(white, G2, width, length, size)
        if _verdict(rs):
            return True, G2
        G = G2
    return False, G


def _centre(G, size):
    return hg.to_pitch(G, np.float64([[size[0] / 2, size[1] / 2]]))[0]


def _scale(G, size):
    """Metres per pixel at the picture's centre (how far zoomed in)."""
    c = np.float64([[size[0] / 2, size[1] / 2], [size[0] / 2 + 100, size[1] / 2]])
    p = hg.to_pitch(G, c)
    return float(np.linalg.norm(p[1] - p[0])) / 100


def _forward(cap, start, end):
    """(n, frame) for the sampled frames start..end-1, reading straight through."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for n in range(start, end):
        ok, frame = cap.read()
        if not ok:
            return
        if n % EVERY == 0:
            yield n, frame


def _backward(cap, start):
    """(n, frame) for the sampled frames before `start`, last first, read CHUNK frames at a time."""
    hi = start
    while hi > 0:
        lo = max(0, hi - CHUNK)
        chunk = list(_forward(cap, lo, hi))
        yield from reversed(chunk)
        hi = lo


class _Follower:
    def __init__(self, feats, size, width, length, library, seeds=()):
        self.feats, self.size, self.width, self.length = feats, size, width, length
        self.library = library          # confirmed views: (features, G, centre m, metres per px)
        self.seeds = list(seeds)        # the calibration frames' views: always tried when lost, never dropped
        self.stored, self._index = 0, None

    def run(self, frames, start):
        """Follow over `frames` (processing order) from the confirmed start = (features, G).
        -> [(n, G, inliers, confirmed, segment)] for the samples it could place."""
        out, segment = [], 0
        anchor = last = start
        lost, lost_tries, unconfirmed = False, 0, 0
        for n, frame in frames:
            key = n % KEY_EVERY == 0
            if lost and n % LOST_LOOK_EVERY:
                continue                        # while lost, look for the camera only every LOST_LOOK_EVERY frames
            cur = self.feats(frame, (0, 0, self.size[0], self.size[1]))
            G, inl, ok = None, 0, False
            if not lost:
                Hm, inl = self.feats.match(cur, anchor[0])
                G = anchor[1] @ Hm if Hm is not None else None
                if inl < REANCHOR_INLIERS and last is not anchor:
                    H2, inl2 = self.feats.match(cur, last[0])
                    if H2 is not None and inl2 > inl:
                        G, inl = last[1] @ H2, inl2
                if G is not None and camera._jump(np.linalg.inv(last[1]) @ G, self.size) > MAX_JUMP:
                    G = None                    # the picture can't jump like that between samples
                if G is not None and key:
                    ok, G = confirm(frame, G, self.width, self.length)
                    unconfirmed = 0 if ok else unconfirmed + 1
                    if unconfirmed > MAX_UNCONFIRMED:
                        G = None                # 2 s without a confirmed check: don't trust where we think we are
                if G is None:
                    lost, lost_tries, segment = True, 0, segment + 1
            else:
                lost_tries += 1
                G, inl, ok = self._relocate(frame, cur, last)
                if G is not None:
                    lost, unconfirmed = False, 0
            if G is None:
                continue
            G = G / G[2, 2]
            out.append((n, G, inl, ok, segment))
            last = (cur, G)
            if ok:
                anchor = last
                self._store(cur, G)
        return out

    def _relocate(self, frame, cur, last):
        """Find the camera again among the confirmed views; the lines must confirm the result. Tried: the views nearest
        to where the camera last pointed, the views sharing the most features with the picture, and the calibrations."""
        if not self.library and not self.seeds:
            return None, 0, False
        c = _centre(last[1], self.size)
        near = sorted(range(len(self.library)), key=lambda i: np.linalg.norm(self.library[i][2] - c))[:RELOCATE_NEAR]
        tried = dict.fromkeys(near + self._voted(cur))
        best = (None, RELOCATE_INLIERS - 1)
        for v in [self.library[i] for i in tried] + self.seeds:
            Hm, inl = self.feats.match(cur, v[0])
            if Hm is not None and inl > best[1]:
                best = (v[1] @ Hm, inl)
        if best[0] is None:
            return None, 0, False
        ok, G = confirm(frame, best[0], self.width, self.length)
        return (G, best[1], True) if ok else (None, 0, False)

    def _voted(self, cur):
        """Indices of the RELOCATE_VOTED stored views that share the most features with `cur`: every feature of the
        picture votes for the view holding its nearest feature, in one search over all of them (instead of matching
        the picture against each of up to MAX_LIBRARY views in turn, which made a lost camera cost hours)."""
        des = cur[1]
        if des is None or len(des) < 8 or not self.library:
            return []
        if self._index is None or self.stored - self._index[2] >= REINDEX_AFTER or self._index[3] != len(self.library):
            parts, owner = [], []
            for i, v in enumerate(self.library):
                d = v[0][1]
                if d is None or not len(d):
                    continue
                d = d[::max(1, len(d) // INDEX_PER_VIEW)][:INDEX_PER_VIEW]
                parts.append(d)
                owner.append(np.full(len(d), i))
            if not parts:
                return []
            m = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=32))
            m.add([np.vstack(parts).astype(np.float32)])
            m.train()
            self._index = (m, np.concatenate(owner), self.stored, len(self.library))
        m, owner = self._index[0], self._index[1]
        hits = [mm[0].trainIdx for mm in m.knnMatch(des.astype(np.float32), k=1) if mm]
        votes = np.bincount(owner[hits], minlength=len(self.library))
        return [int(i) for i in np.argsort(-votes)[:RELOCATE_VOTED] if votes[i] > 0]

    def _store(self, cur, G):
        """Keep a confirmed view if no stored one looks at the same spot at the same zoom."""
        c, s = _centre(G, self.size), _scale(G, self.size)
        for v in self.library:
            if np.linalg.norm(v[2] - c) < 3.0 and 0.77 < s / v[3] < 1.3:
                return
        self.library.append((cur, G, c, s))
        self.stored += 1
        del self.library[:-MAX_LIBRARY]


def _trusted(samples):
    """Which samples are near a confirmed check, with the follow unbroken in between (same segment)."""
    trust = np.zeros(len(samples), bool)
    order = sorted(range(len(samples)), key=lambda i: samples[i][0])
    ns = np.array([samples[i][0] for i in order])
    seg = np.array([samples[i][4] for i in order])
    ok = np.array([samples[i][3] for i in order])
    for j in range(len(order)):
        near = (np.abs(ns - ns[j]) <= TRUST_FRAMES) & (seg == seg[j]) & ok
        before, after = near & (ns <= ns[j]), near & (ns >= ns[j])
        trust[order[j]] = before.any() and after.any()
    return trust


def other_end(H, length):
    """A calibration of the OTHER goal (calibrate.py saves whichever goal was clicked at x = 105, with the camera's
    touchline on the far side when that goal is on the camera's left) -> the same view in the main calibration's pitch
    frame: turned half a circle about the centre spot, so that goal sits at x = 105 - length on the camera's side."""
    half = 105 - length / 2
    R = np.array([[-1.0, 0, 2 * half], [0, -1.0, 68.0], [0, 0, 1.0]])
    G = R @ H
    return G / G[2, 2]


def oriented(H, length, size):
    """Any extra calibration -> its view in the main calibration's pitch frame. calibrate.py puts the camera's
    touchline on the near side (large y) unless the clicked goal was on the camera's left; then it is on the far side
    and the view belongs to the other end (other_end). The bottom of the picture is always nearest the camera."""
    p = hg.to_pitch(H, np.float64([[size[0] / 2, size[1] - 1], [size[0] / 2, size[1] / 2]]))
    return other_end(H, length) if p[0, 1] < p[1, 1] else H / H[2, 2]


def _read(cap, n):
    cap.set(cv2.CAP_PROP_POS_FRAMES, n)
    ok, frame = cap.read()
    return frame if ok else None


def follow(video, calib, ignore=(), progress=None, extra=()):
    """-> (CameraPath with to_ref = frame pixels -> calibration-frame pixels, report dict).
    extra: more calibrations of the same video (the other goal, midfield), so the camera is found again quickly there
    too. Each is turned into the main calibration's pitch frame (see oriented) and checked against the lines."""
    H = hg.load(calib)
    c = json.load(open(calib))
    width, length, ref = c.get("pitch_width", 68.0), c.get("pitch_length", 105.0), c.get("frame", 0)
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    feats = camera._Features(size, ignore, enhance=True)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"can't read the calibration frame {ref} of {video}")
    start = (feats(frame, (0, 0) + size), H / H[2, 2])
    library = [(start[0], start[1], _centre(start[1], size), _scale(start[1], size))]
    seeds, extra_report = [start], []
    for path_e in extra:
        ce = json.load(open(path_e))
        if (ce.get("pitch_width"), ce.get("pitch_length")) != (width, length):
            raise SystemExit(f"{path_e} was made for a {ce.get('pitch_length')} x {ce.get('pitch_width')} field, "
                             f"{calib} for {length} x {width}: calibrate both with the same --width and --length")
        frame_e = _read(cap, ce.get("frame", 0))
        if frame_e is None:
            raise SystemExit(f"can't read the calibration frame {ce.get('frame')} of {video}")
        Ge = oriented(hg.load(path_e), length, size)
        ok_e, _ = confirm(frame_e, Ge, width, length)
        extra_report.append({"calib": path_e, "frame": ce.get("frame", 0), "lines_agree": bool(ok_e),
                             "looks_at_m": np.round(_centre(Ge, size), 1).tolist()})
        seeds.append((feats(frame_e, (0, 0) + size), Ge))
        library.append((seeds[-1][0], Ge, _centre(Ge, size), _scale(Ge, size)))
    f = _Follower(feats, size, width, length, library, seeds)

    def counted(frames, label):
        for i, item in enumerate(frames):
            if progress and i % 3000 == 0 and i:
                progress(f"{label}: frame {item[0]}")
            yield item

    ref_s = ref - ref % EVERY
    fwd = f.run(counted(_forward(cap, ref_s, total), "forward"), start)
    back = f.run(counted(_backward(cap, ref_s), "backward"), start)
    cap.release()
    # samples from the two passes use separate segment numbers
    samples = fwd + [(n, G, inl, ok, s + 10 ** 6) for n, G, inl, ok, s in back]
    # the calibration frame itself, confirmed, at the start of both passes (it joins each pass's first segment)
    samples.append((ref_s, H / H[2, 2], 9999, True, 0))
    samples.append((ref_s, H / H[2, 2], 9999, True, 10 ** 6))
    trust = _trusted(samples)
    Hinv = np.linalg.inv(H)
    known = {n: (Hinv @ G / (Hinv @ G)[2, 2], inl) for (n, G, inl, _, _), t in zip(samples, trust) if t}
    path = camera.CameraPath.from_samples(known, total, smooth=0, max_gap=2 * EVERY)
    keys = [s for s in samples if s[0] % KEY_EVERY == 0]
    report = {"frames": total, "valid_share": round(float(path.valid.mean()), 3),
              "checks": len(keys), "confirmed_share": round(float(np.mean([s[3] for s in keys])), 3) if keys else 0,
              "stored_views": len(library)}
    if extra_report:
        report["extra_calibrations"] = extra_report
    return path, report
