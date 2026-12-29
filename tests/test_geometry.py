from __future__ import annotations

import math
import unittest

import torch
from torchfont import ElementType, Outline

from flowvecfont.common.geometry import (
    contour_signed_areas,
    measure_contour_closure,
    measure_g1_continuity,
    measure_handle_axis_drift,
    measure_intersections,
    measure_segment_stats,
    measure_winding_and_area,
    snap_contour_closures,
)


def _make_outline(
    elements: list[tuple[ElementType, tuple[float, float, float, float, float, float]]],
) -> Outline:
    types = torch.tensor(
        [e.value for e, _ in elements] + [ElementType.END.value], dtype=torch.long
    )
    coords = torch.tensor(
        [list(c) for _, c in elements] + [[0.0] * 6], dtype=torch.float32
    )
    return Outline(types, coords)


def _rect_elements(
    x0: float, y0: float, x1: float, y1: float, *, cw: bool = True
) -> list[tuple[ElementType, tuple[float, float, float, float, float, float]]]:
    corners = (
        [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]
        if cw
        else [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    )
    elems: list[tuple[ElementType, tuple[float, float, float, float, float, float]]] = [
        (ElementType.MOVE_TO, (0.0, 0.0, 0.0, 0.0, corners[0][0], corners[0][1]))
    ]
    elems.extend(
        (ElementType.LINE_TO, (0.0, 0.0, 0.0, 0.0, x, y)) for x, y in corners[1:]
    )
    elems.append((ElementType.CLOSE, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)))
    return elems


def _circle_outline(
    cx: float = 0.5,
    cy: float = 0.5,
    r: float = 0.4,
    *,
    cw: bool = True,
    kink_deg: float = 0.0,
) -> Outline:
    """4-cubic circle approximation (exact G1 at all 4 extrema when kink_deg=0)."""
    k = 0.5522847498 * r
    pts = [
        (cx - r, cy),
        (cx, cy + r),
        (cx + r, cy),
        (cx, cy - r),
    ]
    handles = [
        ((cx - r, cy + k), (cx - k, cy + r)),
        ((cx + k, cy + r), (cx + r, cy + k)),
        ((cx + r, cy - k), (cx + k, cy - r)),
        ((cx - k, cy - r), (cx - r, cy - k)),
    ]
    if not cw:
        pts = [pts[0], pts[3], pts[2], pts[1]]
        handles = [
            ((cx - r, cy - k), (cx - k, cy - r)),
            ((cx + k, cy - r), (cx + r, cy - k)),
            ((cx + r, cy + k), (cx + k, cy + r)),
            ((cx - k, cy + r), (cx - r, cy + k)),
        ]

    if kink_deg != 0.0:
        rad = math.radians(kink_deg)
        c1 = handles[1][0]
        dx = c1[0] - pts[1][0]
        dy = c1[1] - pts[1][1]
        rx = dx * math.cos(rad) - dy * math.sin(rad)
        ry = dx * math.sin(rad) + dy * math.cos(rad)
        handles[1] = ((pts[1][0] + rx, pts[1][1] + ry), handles[1][1])

    elems: list[tuple[ElementType, tuple[float, float, float, float, float, float]]] = [
        (ElementType.MOVE_TO, (0.0, 0.0, 0.0, 0.0, pts[0][0], pts[0][1]))
    ]
    for i in range(4):
        c1, c2 = handles[i]
        end = pts[(i + 1) % 4]
        elems.append(
            (ElementType.CURVE_TO, (c1[0], c1[1], c2[0], c2[1], end[0], end[1]))
        )
    elems.append((ElementType.CLOSE, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)))
    return _make_outline(elems)


class GeometryMetricsTests(unittest.TestCase):
    def test_signed_area_and_winding_outer_and_hole(self) -> None:
        valid = _make_outline(
            _rect_elements(0.0, 0.0, 1.0, 1.0, cw=True)
            + _rect_elements(0.25, 0.25, 0.75, 0.75, cw=False)
        )
        areas = contour_signed_areas(valid)
        self.assertEqual(len(areas), 2)
        self.assertAlmostEqual(areas[0], 1.0, places=6)
        self.assertAlmostEqual(areas[1], -0.25, places=6)

        stats = measure_winding_and_area(valid, valid)
        self.assertFalse(stats.has_winding_error)
        self.assertEqual(stats.wrong_winding_contours, 0)
        self.assertAlmostEqual(stats.net_signed_area, 0.75, places=6)
        self.assertAlmostEqual(stats.rel_net_area_err or 0.0, 0.0, places=6)

        bad_hole = _make_outline(
            _rect_elements(0.0, 0.0, 1.0, 1.0, cw=True)
            + _rect_elements(0.25, 0.25, 0.75, 0.75, cw=True)
        )
        bad_stats = measure_winding_and_area(bad_hole, valid)
        self.assertTrue(bad_stats.has_winding_error)
        self.assertEqual(bad_stats.wrong_winding_contours, 1)
        self.assertAlmostEqual(bad_stats.net_signed_area, 1.25, places=6)
        self.assertAlmostEqual(
            bad_stats.signed_net_area_bias or 0.0, 0.5 / 0.75, places=5
        )

    def test_cubic_circle_exact_area_g1_and_handle_axis(self) -> None:
        circle = _circle_outline(r=0.4, cw=True, kink_deg=0.0)
        areas = contour_signed_areas(circle)
        self.assertEqual(len(areas), 1)
        self.assertAlmostEqual(areas[0], math.pi * 0.16, delta=1e-3)

        g1 = measure_g1_continuity(circle, circle)
        self.assertEqual(g1.num_curve_joins, 4)
        self.assertEqual(g1.num_near_smooth, 4)
        self.assertAlmostEqual(g1.smooth_exact_frac or 0.0, 1.0, places=6)
        self.assertAlmostEqual(g1.kink_frac or 0.0, 0.0, places=6)
        self.assertEqual(g1.matched_g1_count, 4)
        self.assertAlmostEqual(g1.matched_g1_mean_deg or 0.0, 0.0, places=4)

        handles = measure_handle_axis_drift(circle)
        self.assertEqual(handles.num_handles, 8)
        self.assertAlmostEqual(handles.mean_drift_em or 0.0, 0.0, places=6)
        self.assertAlmostEqual(handles.exact_frac or 0.0, 1.0, places=6)

    def test_g1_kink_detected_on_circle(self) -> None:
        clean = _circle_outline(r=0.4, cw=True, kink_deg=0.0)
        kinked = _circle_outline(r=0.4, cw=True, kink_deg=8.0)

        g1 = measure_g1_continuity(kinked, clean)
        self.assertEqual(g1.num_curve_joins, 4)
        self.assertAlmostEqual(g1.kink_frac or 0.0, 0.25, places=6)
        self.assertAlmostEqual(g1.near_smooth_max_deg or 0.0, 8.0, places=3)
        self.assertEqual(g1.matched_g1_count, 4)
        self.assertAlmostEqual(g1.matched_g1_gt5deg_frac or 0.0, 0.25, places=6)
        self.assertAlmostEqual(g1.matched_g1_max_deg or 0.0, 8.0, places=3)

    def test_intersections_clean_vs_bowtie_vs_overlap(self) -> None:
        clean = _make_outline(
            _rect_elements(0.0, 0.0, 1.0, 1.0, cw=True)
            + _rect_elements(0.25, 0.25, 0.75, 0.75, cw=False)
        )
        clean_stats = measure_intersections(clean)
        self.assertFalse(clean_stats.has_any_intersection)
        self.assertEqual(clean_stats.intra_crossings, 0)
        self.assertEqual(clean_stats.inter_crossings, 0)
        self.assertAlmostEqual(clean_stats.overlap_area_frac or 0.0, 0.0, places=5)

        bowtie = _make_outline(
            [
                (ElementType.MOVE_TO, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
                (ElementType.LINE_TO, (0.0, 0.0, 0.0, 0.0, 1.0, 1.0)),
                (ElementType.LINE_TO, (0.0, 0.0, 0.0, 0.0, 1.0, 0.0)),
                (ElementType.LINE_TO, (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)),
                (ElementType.CLOSE, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
            ]
        )
        bowtie_stats = measure_intersections(bowtie)
        self.assertTrue(bowtie_stats.has_self_intersection)
        self.assertEqual(bowtie_stats.intra_crossings, 1)
        self.assertEqual(bowtie_stats.inter_crossings, 0)

        overlap = _make_outline(
            _rect_elements(0.0, 0.0, 0.6, 0.6, cw=True)
            + _rect_elements(0.3, 0.3, 0.9, 0.9, cw=True)
        )
        ov_stats = measure_intersections(overlap)
        self.assertFalse(ov_stats.has_self_intersection)
        self.assertTrue(ov_stats.has_contour_overlap)
        self.assertEqual(ov_stats.inter_crossings, 2)
        self.assertIsNotNone(ov_stats.overlap_area_frac)
        self.assertGreater(ov_stats.overlap_area_frac or 0.0, 0.1)

    def test_segment_stats_counts_and_tiny_segments(self) -> None:
        gt = _make_outline(_rect_elements(0.0, 0.0, 1.0, 1.0, cw=True))
        pred = _make_outline(
            [
                (ElementType.MOVE_TO, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
                (ElementType.LINE_TO, (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)),
                (ElementType.LINE_TO, (0.0, 0.0, 0.0, 0.0, 1.0, 1.0)),
                (ElementType.LINE_TO, (0.0, 0.0, 0.0, 0.0, 1.0, 0.0)),
                (ElementType.LINE_TO, (0.0, 0.0, 0.0, 0.0, 0.001, 0.0)),
                (ElementType.CLOSE, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
            ]
        )
        stats = measure_segment_stats(pred, gt)
        self.assertEqual(stats.num_contours, 1)
        self.assertEqual(stats.num_segments, 5)
        self.assertEqual(stats.gt_num_segments, 4)
        self.assertAlmostEqual(stats.seg_count_ratio or 0.0, 1.25, places=6)
        self.assertEqual(stats.tiny_segments, 1)

    def test_contour_closure_and_snap(self) -> None:
        # Rectangle whose last LINE_TO misses MOVE_TO(0, 0) by 0.008 EM (8 units)
        open_rect = _make_outline(
            [
                (ElementType.MOVE_TO, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
                (ElementType.LINE_TO, (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)),
                (ElementType.LINE_TO, (0.0, 0.0, 0.0, 0.0, 1.0, 1.0)),
                (ElementType.LINE_TO, (0.0, 0.0, 0.0, 0.0, 1.0, 0.0)),
                (ElementType.LINE_TO, (0.0, 0.0, 0.0, 0.0, 0.008, 0.0)),
                (ElementType.CLOSE, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
            ]
        )
        closure = measure_contour_closure(open_rect)
        self.assertEqual(closure.num_closed_contours, 1)
        self.assertAlmostEqual(closure.max_gap_em or 0.0, 0.008, places=6)
        self.assertAlmostEqual(closure.gt_5u_frac or 0.0, 1.0, places=6)
        self.assertAlmostEqual(closure.gt_10u_frac or 0.0, 0.0, places=6)

        snapped = snap_contour_closures(open_rect, max_gap_em=0.05)
        snapped_closure = measure_contour_closure(snapped)
        self.assertAlmostEqual(snapped_closure.max_gap_em or 0.0, 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
