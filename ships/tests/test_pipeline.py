"""Unit tests of the counting pipeline's logic (no trained model needed, runs on CPU in seconds).

  .venv/bin/python -m pytest tests -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/eval"))

from evaluate_scenes import counting, greedy_match, gt_size, iou_matrix  # noqa: E402
from inference.tiled import (RawScene, Detection, _tta_vote, _unview, _view, merge, poly_nms,  # noqa: E402
                             tile_origins)


def box(x, y, w, h):
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float32)


def test_tiles_cover_whole_image_with_overlap():
    w, h = 4000, 2703
    o = tile_origins(w, h, 1024, 256)
    cover = np.zeros((h, w), bool)
    for x, y in o:
        cover[y:y + 1024, x:x + 1024] = True
    assert cover.all()
    xs = sorted({x for x, _ in o})
    assert all(b - a <= 768 for a, b in zip(xs, xs[1:]))  # step never exceeds tile - overlap


def test_small_image_single_tile():
    assert tile_origins(800, 600, 1024, 256) == [(0, 0)]


def test_every_short_object_fits_whole_in_some_tile():
    # an object no longer than the overlap must lie completely inside at least one tile
    o = tile_origins(5000, 5000, 1024, 256)
    rng = np.random.default_rng(0)
    for _ in range(500):
        x, y = rng.uniform(0, 5000 - 256, 2)
        assert any(x >= tx and x + 256 <= tx + 1024 and y >= ty and y + 256 <= ty + 1024 for tx, ty in o)


def test_poly_nms_removes_duplicates_keeps_neighbours():
    d = [Detection(box(0, 0, 50, 50), 0.9), Detection(box(2, 2, 50, 50), 0.8),  # duplicate
         Detection(box(60, 0, 50, 50), 0.85)]                                     # neighbour
    k = poly_nms(d, 0.3)
    assert len(k) == 2 and {round(x.conf, 2) for x in k} == {0.9, 0.85}


def test_poly_nms_removes_contained_partial_box():
    d = [Detection(box(0, 0, 100, 40), 0.9), Detection(box(0, 0, 40, 40), 0.7)]  # IoU 0.4, contained 100%
    assert len(poly_nms(d, 0.5)) == 1


def _raw(polys, confs, border, n_tiles=4, cls=None):
    return RawScene(np.array(polys, np.float32), np.array(confs, np.float32), np.array(border, bool),
                    2000, 2000, n_tiles, 0.0, 0.0, None if cls is None else np.array(cls, np.int64))


def test_merge_fallback_restores_vehicle_cut_in_every_tile():
    # a long vehicle (e.g. a trailer) seen only as two truncated halves (both flagged border) must be counted exactly once
    halves = [box(700, 100, 330, 60), box(770, 100, 330, 60)]
    raw = _raw(halves, [0.8, 0.78], [True, True])
    assert len(merge(raw, 0.5, border_mode="fallback")[0]) == 1
    assert len(merge(raw, 0.5, border_mode="drop")[0]) == 0


def test_merge_fallback_does_not_double_count():
    # complete copy in one tile + truncated copy in the neighbour -> one vehicle
    raw = _raw([box(800, 100, 60, 60), box(800, 100, 30, 60)], [0.9, 0.85], [False, True])
    dets, restored = merge(raw, 0.5)
    assert len(dets) == 1 and restored == 0


def test_merge_threshold():
    raw = _raw([box(0, 0, 50, 50), box(200, 0, 50, 50)], [0.9, 0.4], [False, False])
    assert len(merge(raw, 0.5)[0]) == 1 and len(merge(raw, 0.3)[0]) == 2


@pytest.mark.parametrize("v", ["id", "hflip", "vflip", "rot180"])
def test_tta_view_roundtrip(v):
    img = np.zeros((1024, 1024, 3), np.uint8)
    img[100:150, 300:400] = 255                              # a bright object
    seen = _view(img, v)
    ys, xs = np.nonzero(seen[..., 0])
    p = box(xs.min(), ys.min(), xs.max() + 1 - xs.min(), ys.max() + 1 - ys.min())
    back = _unview(p[None], v, 1024)[0]
    assert np.allclose(np.sort(back[:, 0]), np.sort(box(300, 100, 100, 50)[:, 0]))
    assert np.allclose(np.sort(back[:, 1]), np.sort(box(300, 100, 100, 50)[:, 1]))


def test_tta_vote_averages_scores():
    a = box(0, 0, 50, 50)
    z = (np.zeros((0, 4, 2)), np.zeros(0), np.zeros(0, np.int64))
    views = [(a[None], np.array([0.9]), np.array([1])), (a[None] + 1, np.array([0.8]), np.array([0])), z, z]
    p, c, k = _tta_vote(views)
    assert len(p) == 1 and np.isclose(c[0], (0.9 + 0.8) / 4)
    assert k[0] == 1  # class of the most confident member


def test_iou_and_matching():
    g = np.stack([box(0, 0, 10, 10), box(100, 100, 10, 10)])
    p = np.stack([box(0, 0, 10, 10), box(1, 1, 10, 10), box(500, 500, 5, 5)])  # TP, duplicate, FP
    m = iou_matrix(p, g, "obb")
    assert np.isclose(m[0, 0], 1.0) and m[2].max() == 0
    tp, gt_of = greedy_match(m, 0.5)
    assert tp.tolist() == [True, False, False] and gt_of[0] == 0
    assert np.allclose(iou_matrix(p, g, "hbb"), m, atol=1e-6)  # axis-aligned boxes: both geometries agree


def test_rotated_iou_differs_from_enclosing_box_iou():
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    r = (box(-50, -10, 100, 20) @ np.array([[c, s], [-s, c]])) + 200
    assert iou_matrix(r[None], r[None], "obb")[0, 0] == pytest.approx(1.0)
    shifted = r + [8, 0]
    assert iou_matrix(shifted[None], r[None], "obb")[0, 0] < iou_matrix(shifted[None], r[None], "hbb")[0, 0]


def test_counting_metrics():
    m = counting(np.array([10, 0, 5]), np.array([10, 2, 4]))
    assert m["MAE"] == pytest.approx(1.0) and m["exact_count_acc_%"] == pytest.approx(100 / 3)
    assert m["MAPE_%"] == pytest.approx((0 + 1 + 0.25) / 3 * 100)
    assert m["mean_signed_error"] == pytest.approx(-1 / 3)


def test_gt_size_is_longest_side():
    assert gt_size(box(0, 0, 30, 70)[None])[0] == pytest.approx(70)


def _rows_seen(fn, i, h=16):
    x = torch.randn(1, 4, h, h, requires_grad=True)
    fn(x)[0, 0, i, 7].backward()
    g = x.grad[0, 0].abs()
    assert (g.sum(0) > 0).sum() == 1  # MRC-H never mixes columns
    return int((g[:, 7] > 0).sum())


def test_mrc_receptive_field_as_specified():
    """Literal mirrored splice: output row i sees max(H - i, i) rows (whole column only for i = 0)."""
    from models.mrc import MRC
    torch.manual_seed(0)
    m = MRC(4, 16, "h").eval()
    seen = [_rows_seen(m, i) for i in range(16)]
    assert seen == [max(16 - i, i) for i in range(16)]
    assert sum(seen) / 16 == 12.0


def test_ring_splice_would_be_fully_global():
    """The ParC-style ring splice concat([x, x]) gives every output row the full column (suggested fix)."""
    import torch.nn.functional as F
    w = torch.randn(4, 1, 16, 1)

    def ring(x):
        return F.conv2d(torch.cat([x, x], 2), w, groups=4)[:, :, :16]
    assert all(_rows_seen(ring, i) == 16 for i in range(16))


# ----------------------------------------------------------------------------- ships (Project 3)
def test_scene_result_counts_ships():
    from inference.tiled import SceneResult
    r = SceneResult([Detection(box(0, 0, 60, 12), 0.9), Detection(box(100, 0, 300, 40), 0.8)])
    assert r.count == 2 and r.count_by_class == {"ship": 2}


def test_raw_without_classes_defaults_to_ship():
    raw = _raw([box(0, 0, 60, 12)], [0.9], [False])
    assert merge(raw, 0.5)[0][0].cls == 0


def test_boats_moored_side_by_side_are_not_merged():
    """Boats 60 x 12 px moored hull to hull with a 2 px gap: NMS at IoU 0.3 must keep every boat."""
    row = [Detection(box(0, 14 * i, 60, 12), 0.9 - 0.001 * i) for i in range(25)]
    assert len(poly_nms(row, 0.3)) == 25


def test_tanker_longer_than_overlap_counted_once():
    """A 900 px tanker (x 300-1200) seen by tiles [0, 1024) and [768, 1792): truncated in both (both border);
    the two pieces share the 256 px overlap zone, so they must merge into one ship."""
    raw = _raw([box(300, 500, 724, 40), box(768, 500, 432, 40)], [0.8, 0.7], [True, True])
    dets, restored = merge(raw, 0.5)
    assert len(dets) == 1 and restored == 1


def test_large_ship_rule_uses_metres():
    """Website/evaluation rule: length = long side x GSD, >= 50 m is a large ship (fixed in Phase 1)."""
    from evaluate_scenes import LARGE_SHIP_M
    lengths_px = gt_size(np.stack([box(0, 0, 100, 20), box(0, 0, 250, 40)]).astype(np.float64))
    assert LARGE_SHIP_M == 50.0
    assert list(lengths_px * 0.3 >= LARGE_SHIP_M) == [False, True]   # 30 m boat, 75 m ship


def test_counting_total_error():
    m = counting(np.array([90, 110]), np.array([100, 100]))
    assert m["total_error_%"] == pytest.approx(0.0) and m["MAPE_%"] == pytest.approx(10.0)


def test_half_size_pass_replaces_pieces_of_a_long_ship():
    """A 900 px warship seen as two halves at full size and whole at half size is counted once; a small boat moored
    beside it, and a boat elsewhere, stay; a long half-size box with no full-size support is still added."""
    from inference.tiled import merge_two_scale

    def box(cx, cy, L, W):
        return np.array([[cx - L / 2, cy - W / 2], [cx + L / 2, cy - W / 2], [cx + L / 2, cy + W / 2],
                         [cx - L / 2, cy + W / 2]], np.float32)

    def raw(polys, confs):
        return RawScene(np.array(polys, np.float32), np.array(confs, np.float32), np.zeros(len(confs), bool),
                        3000, 3000, 16, 0.0, 0.0)

    fine = raw([box(780, 500, 440, 60), box(1230, 500, 440, 60), box(1000, 560, 40, 12), box(2500, 2500, 40, 12)],
               [0.8, 0.8, 0.7, 0.7])
    coarse = raw([box(1000, 500, 900, 60), box(1000, 1500, 600, 50)], [0.75, 0.6])
    dets, _, n_long = merge_two_scale(fine, coarse, 0.5)
    assert n_long == 2 and len(dets) == 4  # long ship once, second long ship, moored boat, far boat
    # without the half-size pass the two halves count as two ships
    halves = [d for d in merge_two_scale(fine, None, 0.5)[0] if d.poly[:, 1].mean() == 500]
    assert len(halves) == 2
    # one-tile scenes are already seen whole: the half-size pass is ignored
    one = raw(fine.polys, fine.confs)
    one.n_tiles = 1
    assert merge_two_scale(one, coarse, 0.5)[2] == 0


def test_multiclass_model_counts_only_ships():
    """B2 also detects look-alikes (1 harbor, 2 truck, 6 container, 7 crane): they must never be counted, and a big
    harbor box around moored ships must not remove those ships in the cross-tile merge."""
    harbor = box(0, 0, 1500, 300)
    ships = [box(100 + 150 * i, 120, 120, 30) for i in range(5)]
    truck, container = box(1600, 500, 40, 12), box(1700, 600, 60, 25)
    raw = _raw([harbor, *ships, truck, container], [0.9] + [0.7] * 5 + [0.8, 0.8], [False] * 8, n_tiles=4,
               cls=[1, 0, 0, 0, 0, 0, 2, 6])
    dets, _ = merge(raw, 0.5)
    assert len(dets) == 5 and all(d.cls == 0 for d in dets)
