import numpy as np

import engine


def _vec(*vals):
    v = np.zeros(128)
    v[: len(vals)] = vals
    return v


def test_dbscan_rejects_far_outlier():
    tight = [_vec(0.0), _vec(0.05), _vec(0.1), _vec(0.08)]
    outlier = _vec(2.0)
    kept = engine._dbscan_largest_cluster(tight + [outlier], eps=0.45, min_samples=2)
    assert len(kept) == 4
    assert all(not np.array_equal(k, outlier) for k in kept)


def test_dbscan_keeps_all_when_similar():
    encs = [_vec(0.0), _vec(0.05), _vec(0.1)]
    kept = engine._dbscan_largest_cluster(encs, eps=0.45, min_samples=2)
    assert len(kept) == 3


def test_dbscan_no_cluster_returns_everything():
    encs = [_vec(0.0), _vec(2.0), _vec(4.0)]
    kept = engine._dbscan_largest_cluster(encs, eps=0.45, min_samples=2)
    assert len(kept) == 3


def test_prepare_encodings_drops_outlier_and_adds_master():
    encs = [[0.0] * 128, [0.05] + [0.0] * 127, [0.1] + [0.0] * 127, [2.0] + [0.0] * 127]
    result = engine.prepare_encodings(encs)
    # 3 kept references + 1 master DNA
    assert len(result) == 4


def test_ensemble_match_accepts_close_and_rejects_far():
    known = [_vec(0.0), _vec(0.05)]
    ok, dist, _ = engine._ensemble_match(_vec(0.02), known, tolerance=0.5)
    assert ok and dist < 0.5
    ok, dist, _ = engine._ensemble_match(_vec(2.0), known, tolerance=0.5)
    assert not ok


def test_confidence_from_distance_is_anchored_on_tolerance():
    assert engine.confidence_from_distance(0.0, 0.45) == 100.0
    assert engine.confidence_from_distance(0.45, 0.45) == 50.0
    assert engine.confidence_from_distance(0.9, 0.45) == 0.0
    # Closer face = higher score; never outside 0-100
    assert engine.confidence_from_distance(0.1, 0.45) > engine.confidence_from_distance(0.3, 0.45)
    assert engine.confidence_from_distance(5.0, 0.45) == 0.0
