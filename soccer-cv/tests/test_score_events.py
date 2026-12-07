"""Scoring pipeline events against hand-logged ones (scripts/score_events.py, scripts/log_events.py)."""
from scripts import log_events, score_events as se


def test_match_pairs_same_type_closest_first_and_uses_each_once():
    truth = [{"t": 1.0, "type": "pass"}, {"t": 1.6, "type": "pass"}, {"t": 5.0, "type": "turnover"}]
    found = [{"t": 1.5, "type": "pass"}, {"t": 5.2, "type": "pass"}, {"t": 9.0, "type": "pass"}]
    pairs, miss, extra = se.match(truth, found, tol=1.0)
    assert pairs == [(1, 0)]            # 1.6 is closer to 1.5 than 1.0 is; 5.2 is a pass, not a turnover
    assert miss == [0, 2] and extra == [1, 2]


def test_score_counts_only_the_watched_part(monkeypatch):
    found = [{"t": 2.0, "type": "pass", "team": 0}, {"t": 4.0, "type": "turnover", "team": 1},
             {"t": 30.0, "type": "pass", "team": 0}]           # after reviewed_until: not scored
    monkeypatch.setattr(se.ev, "detect", lambda tracks: [dict(e, frame=0, player=1, data={}) for e in found])
    truth = {"reviewed_until": 10.0, "events": [{"t": 2.3, "type": "pass", "team": 1},
                                                 {"t": 7.0, "type": "pass", "team": 0}]}
    frames = [{"t": i / 10, "ball": {"x": 0, "y": 0, "filled": i % 2 == 0}} for i in range(100)]
    s = se.score(truth, {"frames": frames})
    assert s["rows"]["pass"] == {"yours": 2, "pipeline": 1, "matched": 1, "team_ok": 0}
    assert [e["t"] for e in s["misses"]] == [7.0] and [e["t"] for e in s["false_alarms"]] == [4.0]
    assert abs(s["misses"][0]["ball_seen"] - 0.5) < 0.1 and len(s["wrong_team"]) == 1


def test_logger_keeps_only_well_formed_events():
    body = {"reviewed_until": 12.345, "events": [{"t": 3.21, "type": "pass", "team": 1},
                                                 {"t": 1.0, "type": "turnover", "team": 0},
                                                 {"t": 2.0, "type": "dribble", "team": 0},
                                                 {"t": 2.0, "type": "pass", "team": 5}]}
    out = log_events.clean(body, "clips/test.mp4")
    assert out["video"] == "test.mp4" and out["reviewed_until"] == 12.35
    assert out["events"] == [{"t": 1.0, "type": "turnover", "team": 0}, {"t": 3.21, "type": "pass", "team": 1}]


def test_stretch_parsing_and_logger_keeps_progress_per_stretch():
    assert log_events.parse_stretch("7:00-10:30") == {"start": 420.0, "end": 630.0}
    assert log_events.parse_stretch("90-120") == {"start": 90.0, "end": 120.0}
    for bad in ("10:00-7:00", "7:00"):
        try:
            log_events.parse_stretch(bad)
            assert False, bad
        except ValueError:
            pass
    stretches = [{"start": 600.0, "end": 700.0}, {"start": 100.0, "end": 200.0}]
    body = {"events": [], "stretches": [{"start": 100.0, "end": 200.0, "reviewed_until": 150.0},
                                        {"start": 600.0, "end": 650.0, "reviewed_until": 640.0}]}  # old, changed end
    out = log_events.clean(body, "Test_clips.mp4", stretches)
    assert out["stretches"] == [{"start": 100.0, "end": 200.0, "reviewed_until": 150.0},
                                {"start": 600.0, "end": 700.0, "reviewed_until": 600.0}]


def test_score_counts_only_the_watched_part_of_each_stretch(monkeypatch):
    found = [{"t": 99.6, "type": "pass", "team": 0},     # just before stretch 1, matches yours at 100.2
             {"t": 99.0, "type": "pass", "team": 1},     # just before, matches nothing: not scored at all
             {"t": 120.0, "type": "shot", "team": 1},    # in the watched part: a false alarm
             {"t": 170.0, "type": "pass", "team": 0},    # stretch 1, but past what was watched
             {"t": 300.0, "type": "pass", "team": 0},    # between the stretches
             {"t": 610.0, "type": "turnover", "team": 1}]
    monkeypatch.setattr(se.ev, "detect", lambda tracks: [dict(e, frame=0, player=1, data={}) for e in found])
    truth = {"stretches": [{"start": 100.0, "end": 200.0, "reviewed_until": 150.0},
                           {"start": 600.0, "end": 700.0, "reviewed_until": 700.0}],
             "events": [{"t": 100.2, "type": "pass", "team": 0}, {"t": 300.0, "type": "pass", "team": 0},
                        {"t": 610.3, "type": "turnover", "team": 1}, {"t": 650.0, "type": "pass", "team": 1}]}
    frames = [{"t": i / 10, "ball": None} for i in range(8000)]
    s = se.score(truth, {"frames": frames})
    assert s["rows"]["pass"] == {"yours": 2, "pipeline": 1, "matched": 1, "team_ok": 1}
    assert s["rows"]["turnover"]["matched"] == 1
    assert [e["t"] for e in s["misses"]] == [650.0] and [e["t"] for e in s["false_alarms"]] == [120.0]
    assert [(p["yours"], p["matched"]) for p in s["stretches"]] == [(1, 1), (2, 1)]
    se.report(s)   # prints without crashing
