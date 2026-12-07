"""The scoring and tiling helpers of experiments/soccer_models.py, on made-up boxes (no models, no video)."""
import numpy as np

from experiments import soccer_models as sm


def test_class_map_by_name():
    assert sm.class_map({0: "person", 1: "bicycle", 32: "sports ball"}, coco=True) == {0: sm.PLAYER, 32: sm.BALL}
    rf = sm.class_map(["ball", "goalkeeper", "player", "referee"])
    assert rf == {0: sm.BALL, 1: sm.GK, 2: sm.PLAYER, 3: sm.REF}
    assert sm.class_map(["football"]) == {0: sm.BALL}


def test_tile_grid_covers_the_picture():
    tiles = sm.tile_grid(2880, 1620, 640, 0.2)
    cover = np.zeros((1620, 2880), bool)
    for x0, y0, x1, y1 in tiles:
        assert x1 - x0 <= 640 and y1 - y0 <= 640
        cover[y0:y1, x0:x1] = True
    assert cover.all()
    assert sm.tile_grid(500, 400, 640) == [(0, 0, 500, 400)]


def test_merge_points_keeps_one_ball_per_place():
    d = np.array([[100, 100, 110, 110, 0.9, sm.BALL],
                  [102, 101, 109, 110, 0.5, sm.BALL],     # same ball, from the neighbouring tile
                  [400, 300, 410, 310, 0.4, sm.BALL]])    # another ball
    m = sm.merge_points(d)
    assert len(m) == 2 and m[0, 4] == 0.9


def test_drop_ignored():
    d = np.array([[0, 0, 10, 10, 0.9, 0], [100, 100, 110, 110, 0.9, 0]], float)
    kept = sm.drop_ignored(d, np.array([[95, 95, 200, 200]], float))
    assert len(kept) == 1 and kept[0, 0] == 0


def test_perfect_detector_scores_one_and_a_late_false_alarm_doesnt_hurt_ap():
    gt = np.array([[0, 0, 10, 20, sm.PLAYER], [50, 0, 60, 20, sm.PLAYER]], float)
    pred = np.array([[0, 0, 10, 20, 0.9, sm.PLAYER], [50, 0, 60, 20, 0.8, sm.PLAYER],
                     [200, 0, 210, 20, 0.1, sm.PLAYER]])
    tp, gi = sm.match(pred, gt)
    assert tp.tolist() == [True, True, False] and gi.tolist() == [0, 1, -1]
    s = sm.ap_stats(pred[:, 4], tp, len(gt))
    assert s["ap50"] == 1.0 and s["max_recall"] == 1.0 and s["threshold"] == 0.8


def test_missed_label_halves_recall():
    gt = np.array([[0, 0, 10, 20, 0], [50, 0, 60, 20, 0]], float)
    pred = np.array([[0, 0, 10, 20, 0.9, 0]])
    tp, _ = sm.match(pred, gt)
    s = sm.ap_stats(pred[:, 4], tp, len(gt))
    assert s["max_recall"] == 0.5 and abs(s["ap50"] - 0.5) < 1e-9


def test_ball_is_found_by_distance_not_overlap():
    gt = np.array([[100, 100, 106, 106, sm.BALL]], float)
    near = np.array([[104, 104, 110, 110, 0.5, sm.BALL]])      # IoU ~0.06, but centres 4 px apart
    far = np.array([[130, 130, 136, 136, 0.5, sm.BALL]])
    assert sm.match(near, gt, people=False)[0].tolist() == [True]
    assert sm.match(far, gt, people=False)[0].tolist() == [False]


def test_score_counts_roles_and_ball_sizes():
    s = sm.Score(people=True, roles=True, ball=True)
    gt = np.array([[0, 0, 10, 20, sm.GK], [50, 0, 60, 20, sm.PLAYER], [100, 100, 106, 106, sm.BALL]], float)
    d = np.array([[0, 0, 10, 20, 0.9, sm.REF], [50, 0, 60, 20, 0.9, sm.PLAYER]])   # keeper called a referee; ball missed
    s.add(d, gt)
    r = s.result()
    assert r["people (any role)"]["max_recall"] == 1.0
    assert r["goalkeeper"]["max_recall"] == 0.0
    assert r["role confusion"]["goalkeeper"]["referee"] == 1
    assert r["ball"]["max_recall"] == 0.0
    assert r["ball recall by size"]["0-10 px"] == {"labels": 1, "recall": 0.0}


def test_yolo_labels_round_trip(tmp_path):
    boxes = np.array([[10, 20, 50, 100, sm.PLAYER], [200, 150, 206, 156, sm.BALL]], float)
    sm.write_yolo(tmp_path / "a.txt", boxes, 640, 360)
    assert np.allclose(sm.read_yolo(tmp_path / "a.txt", 640, 360), boxes, atol=0.01)
    sm.write_yolo(tmp_path / "empty.txt", np.zeros((0, 6)), 640, 360)
    assert sm.read_yolo(tmp_path / "empty.txt", 640, 360).shape == (0, 5)
    assert sm.read_yolo(tmp_path / "missing.txt", 640, 360).shape == (0, 5)


def test_place_tile_keeps_the_ball_inside():
    rng = np.random.default_rng(1)
    for box in ([5, 5, 13, 13], [12980, 1990, 12990, 1999], [6000, 900, 6010, 910]):
        for _ in range(50):
            x0, y0 = sm.place_tile(box, 13000, 2000, 640, rng)
            assert 0 <= x0 <= 13000 - 640 and 0 <= y0 <= 2000 - 640
            assert x0 <= box[0] and box[2] <= x0 + 640 and y0 <= box[1] and box[3] <= y0 + 640


def test_train_set_keeps_coco_ids_and_greys_out_ignore_boxes(tmp_path, monkeypatch):
    """Checked training frames -> YOLO dataset with COCO ids (people 0, ball 32), so the model drops into the pipeline."""
    import cv2
    import numpy as np
    import yaml
    from experiments import soccer_models as sm
    ts, data = tmp_path / "train", tmp_path / "data"
    (ts / "images").mkdir(parents=True)
    (ts / "labels").mkdir()
    monkeypatch.setattr(sm, "TRAIN_SET", ts)
    monkeypatch.setattr(sm, "DATA", data)
    for k in range(4):
        cv2.imwrite(str(ts / "images" / f"clip_{k:06d}.jpg"), np.full((100, 200, 3), 200, np.uint8))
        # a goalkeeper, a ball, and an ignore box over the left quarter
        (ts / "labels" / f"clip_{k:06d}.txt").write_text(
            f"{sm.GK} 0.5 0.5 0.1 0.4\n{sm.BALL} 0.7 0.5 0.02 0.04\n{sm.IGNORE} 0.125 0.5 0.25 1.0\n")
    sm.main(["train-set", "--val", "0.25"])
    out = data / "datasets" / "ours"
    names = yaml.safe_load(open(out / "data.yaml"))["names"]
    assert names[0] == "person" and names[32] == "sports ball"
    lab = sorted((out / "train" / "labels").glob("*.txt")) + sorted((out / "valid" / "labels").glob("*.txt"))
    assert len(lab) == 4 and len(list((out / "valid" / "labels").glob("*.txt"))) == 1
    assert [l.split()[0] for l in lab[0].read_text().split("\n") if l] == ["0", "32"]
    img = cv2.imread(str(next((out / "train" / "images").glob("*.jpg"))))
    assert abs(int(img[50, 20, 0]) - 114) < 4 and abs(int(img[50, 150, 0]) - 200) < 4   # greyed only where ignored
    assert (data / "datasets" / "ours.zip").exists()


def test_train_reads_a_relative_dataset_path_from_the_yaml_folder(tmp_path, monkeypatch):
    """train-set writes path: . ; Ultralytics would read that from the current folder (Colab: /content)."""
    import sys
    import types
    import yaml
    from experiments import soccer_models as sm
    ds = tmp_path / "datasets" / "ours"
    ds.mkdir(parents=True)
    yaml.safe_dump({"path": ".", "train": "train/images", "val": "valid/images", "names": {0: "person"}},
                   open(ds / "data.yaml", "w"))
    got = {}

    class FakeYolo:
        def __init__(self, base):
            self.trainer = types.SimpleNamespace(save_dir=tmp_path)

        def train(self, data, **kw):
            got["path"] = yaml.safe_load(open(data))["path"]

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYolo))
    monkeypatch.chdir(tmp_path)
    sm.main(["train", "ours", "datasets/ours/data.yaml", "--device", "cpu"])
    assert got["path"] == str(ds.resolve())
