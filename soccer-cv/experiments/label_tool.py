"""A small labelling page for the evaluation frames, in your own browser. Nothing leaves this computer.

    python -m experiments.label_tool          (from soccer-cv/; opens http://127.0.0.1:8765)

Each frame opens with what's already there: your saved labels if you've checked it, otherwise the pre-labels. Fix the
boxes, press Enter, and the frame is saved to experiments/data/eval/labels and you move to the next one. Frames are
listed round-robin across the clips, so stopping part-way still leaves a balanced set (eval only scores checked frames).
"""
import argparse
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from .soccer_models import EVAL, NAMES

IMAGES, LABELS, PRELABELS = EVAL / "images", EVAL / "labels", EVAL / "prelabels"


def frame_order(stems):
    """Round-robin across clips (goal_000012, test_000058, wide_000011, goal_000025, ...)."""
    clips = {}
    for s in sorted(stems):
        clips.setdefault(s.rsplit("_", 1)[0], []).append(s)
    out, k = [], 0
    while any(k < len(v) for v in clips.values()):
        out += [v[k] for v in clips.values() if k < len(v)]
        k += 1
    return out


def read_boxes(stem):
    """-> (boxes [{c, cx, cy, w, h}] normalised, where they came from)."""
    for folder, source in ((LABELS, "checked"), (PRELABELS, "pre-label")):
        p = folder / f"{stem}.txt"
        if p.exists():
            boxes = []
            for line in p.read_text().splitlines():
                v = line.split()
                if len(v) >= 5:
                    boxes.append({"c": int(float(v[0])), "cx": float(v[1]), "cy": float(v[2]),
                                  "w": float(v[3]), "h": float(v[4])})
            return boxes, source
    return [], "none"


def write_boxes(stem, boxes):
    LABELS.mkdir(parents=True, exist_ok=True)
    lines = []
    for b in boxes:
        c, cx, cy, w, h = int(b["c"]), *(min(max(float(b[k]), 0.0), 1.0) for k in ("cx", "cy", "w", "h"))
        if 0 <= c < len(NAMES) and w > 0 and h > 0:
            lines.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    (LABELS / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))


class Handler(BaseHTTPRequestHandler):
    def _send(self, body, ctype="application/json", code=200):
        if isinstance(body, (dict, list)):
            body = json.dumps(body)
        if isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _stem(self, prefix):
        stem = unquote(self.path[len(prefix):]).removesuffix(".jpg")
        return stem if (IMAGES / f"{stem}.jpg").is_file() and "/" not in stem and ".." not in stem else None

    def do_GET(self):
        if self.path == "/":
            return self._send(PAGE, "text/html; charset=utf-8")
        if self.path == "/api/frames":
            stems = [p.stem for p in IMAGES.glob("*.jpg")]
            return self._send({"names": NAMES, "frames": [{"stem": s, "done": (LABELS / f"{s}.txt").exists()}
                                                          for s in frame_order(stems)]})
        if self.path.startswith("/img/") and (stem := self._stem("/img/")):
            return self._send((IMAGES / f"{stem}.jpg").read_bytes(), "image/jpeg")
        if self.path.startswith("/api/labels/") and (stem := self._stem("/api/labels/")):
            boxes, source = read_boxes(stem)
            return self._send({"boxes": boxes, "source": source})
        self._send({"error": "not found"}, code=404)

    def do_POST(self):
        if self.path.startswith("/api/labels/") and (stem := self._stem("/api/labels/")):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            write_boxes(stem, body.get("boxes", []))
            return self._send({"ok": True})
        self._send({"error": "not found"}, code=404)

    def log_message(self, *args):
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(description="label the evaluation frames in your browser")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--set", choices=("eval", "train"), default="eval",
                    help="eval: the scoring frames (default); train: our own frames for fine-tuning")
    a = ap.parse_args(argv)
    if a.set == "train":
        from .soccer_models import TRAIN_SET
        global IMAGES, LABELS, PRELABELS
        IMAGES, LABELS, PRELABELS = TRAIN_SET / "images", TRAIN_SET / "labels", TRAIN_SET / "prelabels"
    if not any(IMAGES.glob("*.jpg")):
        raise SystemExit(f"no frames in {IMAGES}: run `python -m experiments.soccer_models "
                         f"{'train-frames' if a.set == 'train' else 'frames'} ...` first")
    for port in range(a.port, a.port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    else:
        raise SystemExit("no free port")
    url = f"http://127.0.0.1:{port}"
    print(f"labelling at {url}  (Ctrl+C here to stop; everything is saved as you go)")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Frame Labeller</title>
<style>
  :root { --bg:#16181d; --panel:#1f2229; --text:#e8e8ea; --muted:#9aa0aa; --line:#33363f; --accent:#4f8cff; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font:14px/1.4 -apple-system, system-ui, sans-serif;
         display:flex; height:100vh; overflow:hidden; }
  #side { width:300px; background:var(--panel); border-right:1px solid var(--line); display:flex; flex-direction:column; }
  #side > div { padding:12px 14px; border-bottom:1px solid var(--line); }
  h1 { font-size:15px; margin:0 0 4px; }
  .muted { color:var(--muted); font-size:12px; }
  .bar { height:6px; background:var(--line); border-radius:3px; margin-top:6px; overflow:hidden; }
  .bar i { display:block; height:100%; background:var(--accent); }
  .cls { display:flex; align-items:center; gap:8px; width:100%; padding:6px 8px; margin:2px 0; border-radius:6px;
         background:none; border:1px solid transparent; color:var(--text); cursor:pointer; font:inherit; text-align:left; }
  .cls.on { border-color:var(--accent); background:#2a2f3a; }
  .cls kbd, .help kbd { background:#2c3039; border:1px solid #444; border-radius:4px; padding:0 5px; font-size:11px; }
  .sw { width:12px; height:12px; border-radius:3px; display:inline-block; }
  .cls .n { margin-left:auto; color:var(--muted); }
  .help { font-size:12px; color:var(--muted); line-height:1.7; }
  #list { flex:1; overflow:auto; padding:6px 8px !important; }
  #list div { padding:2px 6px; border-radius:4px; cursor:pointer; font-size:12px; font-family:ui-monospace, monospace; }
  #list div.cur { background:#2a2f3a; }
  #list div.done::before { content:"\2713  "; color:#5bd18b; }
  #list div:not(.done)::before { content:"\00b7  "; color:var(--muted); }
  #main { flex:1; display:flex; flex-direction:column; min-width:0; }
  #top { padding:8px 14px; display:flex; gap:12px; align-items:center; border-bottom:1px solid var(--line); }
  #src { padding:2px 8px; border-radius:10px; font-size:12px; }
  #src.pre { background:#5a4413; color:#ffd27a; }
  #src.ok { background:#18432c; color:#7ee2a8; }
  button.act { background:var(--accent); color:white; border:0; border-radius:6px; padding:6px 12px; font:inherit; cursor:pointer; }
  button.ghost { background:none; color:var(--text); border:1px solid var(--line); border-radius:6px; padding:6px 10px; font:inherit; cursor:pointer; }
  #cv { flex:1; width:100%; display:block; cursor:crosshair; }
</style></head>
<body>
<div id="side">
  <div><h1>Frame labeller</h1><div class="muted" id="prog"></div><div class="bar"><i id="progbar"></i></div></div>
  <div id="classes"></div>
  <div class="help">
    <b style="color:var(--text)">Check each frame</b><br>
    Every person on/next to the pitch has a box with the right role. The match ball has a box. Crowd, benches and
    spare balls are covered by an <i>ignore</i> box.<br><br>
    <kbd>drag</kbd> on empty space: new box (current class)<br>
    <kbd>click</kbd> with <i>ball</i> selected: small ball box<br>
    <kbd>click</kbd> a box: select &middot; drag it to move, corners to resize<br>
    <kbd>1</kbd>&ndash;<kbd>5</kbd> set class &middot; <kbd>Del</kbd>/<kbd>&#9003;</kbd> delete box<br>
    <kbd>scroll</kbd>/pinch zoom &middot; <kbd>space</kbd>+drag or right-drag: pan &middot; <kbd>F</kbd> fit<br>
    <kbd>C</kbd> copy ignore boxes from this clip's previous frame<br>
    <kbd>H</kbd> hide boxes &middot; <kbd>&#8984;Z</kbd> undo<br>
    <kbd>Enter</kbd> save &amp; next &middot; <kbd>&larr;</kbd> back
  </div>
  <div id="list"></div>
</div>
<div id="main">
  <div id="top"><b id="name"></b><span id="src"></span><span class="muted" id="msg"></span>
    <span style="flex:1"></span><button class="ghost" id="back">&larr; Back</button>
    <button class="act" id="next">Save &amp; next (Enter)</button></div>
  <canvas id="cv"></canvas>
</div>
<script>
const COLORS = ['#ffffff', '#ff9f1a', '#f5f500', '#ff3df5', '#8a8f99'];
const BALL = 3, IGNORE = 4, BALL_SIZE = 14, HANDLE = 8;
let NAMES = [], frames = [], idx = -1, boxes = [], sel = -1, cls = 0, dirty = false, hist = [], hide = false;
let view = {s: 1, ox: 0, oy: 0}, drag = null, space = false;
const img = new Image(), cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const $ = id => document.getElementById(id);

function W() { return img.naturalWidth || 1; }
function H() { return img.naturalHeight || 1; }

async function init() {
  const r = await (await fetch('/api/frames')).json();
  NAMES = r.names; frames = r.frames;
  const first = frames.findIndex(f => !f.done);
  renderList(); await load(first < 0 ? 0 : first);
}

function renderClasses() {
  const n = NAMES.map((_, c) => boxes.filter(b => b.c === c).length);
  $('classes').innerHTML = NAMES.map((name, c) =>
    `<button class="cls ${c === cls ? 'on' : ''}" data-c="${c}"><kbd>${c + 1}</kbd>` +
    `<span class="sw" style="background:${COLORS[c]}"></span>${name}<span class="n">${n[c]}</span></button>`).join('');
  document.querySelectorAll('.cls').forEach(b => b.onclick = () => setClass(+b.dataset.c));
}

function renderList() {
  const done = frames.filter(f => f.done).length;
  $('prog').textContent = `${done} of ${frames.length} frames checked`;
  $('progbar').style.width = (100 * done / Math.max(frames.length, 1)) + '%';
  $('list').innerHTML = frames.map((f, i) =>
    `<div data-i="${i}" class="${f.done ? 'done' : ''} ${i === idx ? 'cur' : ''}">${f.stem}</div>`).join('');
  document.querySelectorAll('#list div').forEach(d => d.onclick = () => go(+d.dataset.i, false));
  const cur = document.querySelector('#list div.cur');
  if (cur) cur.scrollIntoView({block: 'nearest'});
}

function toBoxes(list) {   // normalised centre/size -> pixel corners
  return list.map(b => ({c: b.c, x1: (b.cx - b.w / 2) * W(), y1: (b.cy - b.h / 2) * H(),
                         x2: (b.cx + b.w / 2) * W(), y2: (b.cy + b.h / 2) * H()}));
}
function fromBoxes() {
  return boxes.map(b => ({c: b.c, cx: (b.x1 + b.x2) / 2 / W(), cy: (b.y1 + b.y2) / 2 / H(),
                          w: (b.x2 - b.x1) / W(), h: (b.y2 - b.y1) / H()}));
}

async function load(i) {
  idx = i; sel = -1; hist = []; dirty = false;
  const stem = frames[i].stem;
  const [lab] = await Promise.all([
    fetch('/api/labels/' + encodeURIComponent(stem)).then(r => r.json()),
    new Promise(ok => { img.onload = ok; img.src = '/img/' + encodeURIComponent(stem) + '.jpg'; })]);
  boxes = toBoxes(lab.boxes);
  $('name').textContent = stem;
  const src = $('src');
  src.textContent = lab.source === 'checked' ? 'checked' : 'not checked yet';
  src.className = lab.source === 'checked' ? 'ok' : 'pre';
  $('msg').textContent = '';
  fit(); renderClasses(); renderList();
}

async function save() {
  const stem = frames[idx].stem;
  const r = await fetch('/api/labels/' + encodeURIComponent(stem),
    {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({boxes: fromBoxes()})});
  if (!r.ok) { $('msg').textContent = 'SAVE FAILED - is the terminal still running?'; throw new Error('save'); }
  frames[idx].done = true; dirty = false;
}

async function go(i, saveFirst) {
  if (i < 0 || i >= frames.length) return;
  if (saveFirst || dirty) await save();
  await load(i);
}

function snapshot() { hist.push(JSON.stringify(boxes)); if (hist.length > 100) hist.shift(); dirty = true; }
function setClass(c) {
  cls = c;
  if (sel >= 0 && boxes[sel].c !== c) { snapshot(); boxes[sel].c = c; }
  renderClasses(); draw();
}

function fit() {
  const cw = cv.clientWidth, ch = cv.clientHeight;
  view.s = Math.min(cw / W(), ch / H());
  view.ox = (cw - W() * view.s) / 2; view.oy = (ch - H() * view.s) / 2;
  draw();
}

function draw() {
  const dpr = devicePixelRatio || 1;
  if (cv.width !== cv.clientWidth * dpr || cv.height !== cv.clientHeight * dpr) {
    cv.width = cv.clientWidth * dpr; cv.height = cv.clientHeight * dpr;
  }
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = '#0d0e11'; ctx.fillRect(0, 0, cv.width, cv.height);
  ctx.setTransform(dpr * view.s, 0, 0, dpr * view.s, dpr * view.ox, dpr * view.oy);
  if (img.complete) ctx.drawImage(img, 0, 0);
  const px = 1 / view.s;
  const shown = hide ? [] : boxes.map((b, i) => [b, i]);
  if (drag && drag.mode === 'draw') shown.push([norm(drag.box), -2]);
  for (const [b, i] of shown) {
    const c = COLORS[b.c];
    if (b.c === IGNORE) { ctx.fillStyle = 'rgba(138,143,153,0.28)'; ctx.fillRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1); }
    ctx.lineWidth = (i === sel ? 3 : 1.5) * px; ctx.strokeStyle = c;
    if (i === -2) ctx.setLineDash([6 * px, 4 * px]);
    ctx.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
    ctx.setLineDash([]);
    if (b.c === BALL) {   // a ring around it, so a tiny ball box is easy to see
      ctx.lineWidth = 1.5 * px; ctx.beginPath();
      ctx.arc((b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2, Math.max(b.x2 - b.x1, 18 * px), 0, 7); ctx.stroke();
    }
    if (b.c === 1 || b.c === 2) {
      ctx.fillStyle = c; ctx.font = `${12 * px}px system-ui`;
      ctx.fillText(b.c === 1 ? 'GK' : 'REF', b.x1, b.y1 - 3 * px);
    }
    if (i === sel) {
      ctx.fillStyle = c;
      for (const [x, y] of corners(b)) ctx.fillRect(x - HANDLE / 2 * px, y - HANDLE / 2 * px, HANDLE * px, HANDLE * px);
    }
  }
}

function corners(b) { return [[b.x1, b.y1], [b.x2, b.y1], [b.x1, b.y2], [b.x2, b.y2]]; }
function norm(b) { return {c: b.c, x1: Math.min(b.x1, b.x2), y1: Math.min(b.y1, b.y2), x2: Math.max(b.x1, b.x2), y2: Math.max(b.y1, b.y2)}; }
function clampBox(b) {
  b = norm(b);
  return {c: b.c, x1: Math.max(0, b.x1), y1: Math.max(0, b.y1), x2: Math.min(W(), b.x2), y2: Math.min(H(), b.y2)};
}
function toImg(e) {
  const r = cv.getBoundingClientRect();
  return {x: (e.clientX - r.left - view.ox) / view.s, y: (e.clientY - r.top - view.oy) / view.s, sx: e.clientX, sy: e.clientY};
}

cv.addEventListener('contextmenu', e => e.preventDefault());
cv.addEventListener('mousedown', e => {
  const p = toImg(e);
  if (e.button !== 0 || space) { drag = {mode: 'pan', sx: p.sx, sy: p.sy, ox: view.ox, oy: view.oy}; return; }
  if (sel >= 0) {
    const k = corners(boxes[sel]).findIndex(([x, y]) => Math.hypot(x - p.x, y - p.y) * view.s <= HANDLE + 2);
    if (k >= 0) { snapshot(); drag = {mode: 'resize', k}; return; }
  }
  // the smallest box under the cursor, so a ball inside a player's box can still be picked
  let hit = -1, area = Infinity;
  boxes.forEach((b, i) => {
    const a = (b.x2 - b.x1) * (b.y2 - b.y1);
    if (p.x >= b.x1 && p.x <= b.x2 && p.y >= b.y1 && p.y <= b.y2 && a < area) { hit = i; area = a; }
  });
  if (hit >= 0) {
    const wasDirty = dirty;
    sel = hit; cls = boxes[hit].c; snapshot();
    drag = {mode: 'move', p, orig: {...boxes[hit]}, moved: false, wasDirty};
    renderClasses(); draw(); return;
  }
  sel = -1;
  drag = {mode: 'draw', p, box: {c: cls, x1: p.x, y1: p.y, x2: p.x, y2: p.y}};
  renderClasses(); draw();
});
window.addEventListener('mousemove', e => {
  if (!drag) return;
  const p = toImg(e);
  if (drag.mode === 'pan') { view.ox = drag.ox + p.sx - drag.sx; view.oy = drag.oy + p.sy - drag.sy; }
  else if (drag.mode === 'draw') { drag.box.x2 = p.x; drag.box.y2 = p.y; }
  else if (drag.mode === 'move') {
    const dx = p.x - drag.p.x, dy = p.y - drag.p.y, o = drag.orig;
    drag.moved = drag.moved || Math.hypot(dx, dy) * view.s > 2;
    if (drag.moved) boxes[sel] = {c: o.c, x1: o.x1 + dx, y1: o.y1 + dy, x2: o.x2 + dx, y2: o.y2 + dy};
  } else if (drag.mode === 'resize') {
    const b = boxes[sel];
    if (drag.k % 2) b.x2 = p.x; else b.x1 = p.x;
    if (drag.k < 2) b.y1 = p.y; else b.y2 = p.y;
  }
  draw();
});
window.addEventListener('mouseup', () => {
  if (!drag) return;
  const d = drag; drag = null;
  if (d.mode === 'draw') {
    const b = d.box, small = Math.abs(b.x2 - b.x1) * view.s < 4 && Math.abs(b.y2 - b.y1) * view.s < 4;
    if (small && cls === BALL) {
      snapshot(); const h = BALL_SIZE / 2;
      boxes.push(clampBox({c: BALL, x1: b.x1 - h, y1: b.y1 - h, x2: b.x1 + h, y2: b.y1 + h})); sel = boxes.length - 1;
    } else if (!small) {
      snapshot(); boxes.push(clampBox(b)); sel = boxes.length - 1;
    }
  } else if (d.mode === 'move' && !d.moved) {
    hist.pop(); dirty = d.wasDirty;  // just a click to select: nothing changed
  } else if (sel >= 0) {
    boxes[sel] = clampBox(boxes[sel]);
  }
  renderClasses(); draw();
});
cv.addEventListener('wheel', e => {
  e.preventDefault();
  const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
  const f = Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.002));
  const s = Math.min(Math.max(view.s * f, 0.05), 20), k = s / view.s;
  view.ox = mx - (mx - view.ox) * k; view.oy = my - (my - view.oy) * k; view.s = s;
  draw();
}, {passive: false});

async function copyIgnore() {
  const stem = frames[idx].stem, clip = stem.replace(/_\d+$/, '');
  const prev = frames.map(f => f.stem).filter(s => s.replace(/_\d+$/, '') === clip && s < stem).sort().pop();
  if (!prev) { $('msg').textContent = 'no earlier frame from this clip'; return; }
  const lab = await (await fetch('/api/labels/' + encodeURIComponent(prev))).json();
  const add = toBoxes(lab.boxes.filter(b => b.c === IGNORE));
  if (!add.length) { $('msg').textContent = `${prev} has no ignore boxes`; return; }
  snapshot(); boxes.push(...add);
  $('msg').textContent = `copied ${add.length} ignore box(es) from ${prev} - check they still fit`;
  renderClasses(); draw();
}

window.addEventListener('keydown', async e => {
  if (e.key === ' ') { space = true; cv.style.cursor = 'grab'; e.preventDefault(); return; }
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
    if (hist.length) { boxes = JSON.parse(hist.pop()); sel = -1; dirty = true; renderClasses(); draw(); }
    e.preventDefault(); return;
  }
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key >= '1' && e.key <= '5') setClass(+e.key - 1);
  else if ((e.key === 'Delete' || e.key === 'Backspace') && sel >= 0) {
    snapshot(); boxes.splice(sel, 1); sel = -1; renderClasses(); draw(); e.preventDefault();
  }
  else if (e.key === 'Escape') { sel = -1; draw(); }
  else if (e.key === 'Enter' || e.key === 'ArrowRight') { e.preventDefault(); await go(idx + 1 < frames.length ? idx + 1 : idx, true); }
  else if (e.key === 'ArrowLeft') { e.preventDefault(); await go(idx - 1, false); }
  else if (e.key.toLowerCase() === 'f') fit();
  else if (e.key.toLowerCase() === 'h') { hide = !hide; draw(); }
  else if (e.key.toLowerCase() === 'c') await copyIgnore();
});
window.addEventListener('keyup', e => { if (e.key === ' ') { space = false; cv.style.cursor = 'crosshair'; } });
window.addEventListener('resize', draw);
window.addEventListener('beforeunload', e => { if (dirty) e.preventDefault(); });
$('next').onclick = () => go(idx + 1 < frames.length ? idx + 1 : idx, true);
$('back').onclick = () => go(idx - 1, false);
init();
</script></body></html>
"""

if __name__ == "__main__":
    main()
