from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import pathops
from torchfont import ElementType

from flowvecfont.common.alignment import DEFAULT_ALIGNMENT_TOL, slant_to_tan_theta

if TYPE_CHECKING:
    from torchfont import Outline

type Point2D = tuple[float, float]
type SegmentKind = Literal["line", "cubic"]

DEFAULT_TINY_SEG_EM = 2e-3
DEFAULT_DEGENERATE_AREA = 1e-6
DEFAULT_G1_EXACT_DEG = 1.5
DEFAULT_G1_SMOOTH_MAX_DEG = 25.0
DEFAULT_G1_MATCH_RADIUS = 0.05
DEFAULT_HANDLE_MIN_LEN = 0.02
DEFAULT_HANDLE_MAX_ANGLE_DEG = 15.0
DEFAULT_FLATTEN_STEPS = 12
DEFAULT_CLOSE_SNAP_EM = 0.05

_EPS = 1e-9
_TANGENT_EPS = 1e-7
_ON_CURVE_TYPES = frozenset(
    {
        ElementType.MOVE_TO,
        ElementType.LINE_TO,
        ElementType.QUAD_TO,
        ElementType.CURVE_TO,
    }
)


@dataclass(frozen=True)
class ContourSegment:
    """Normalized line or cubic Bezier segment belonging to a closed contour."""

    kind: SegmentKind
    p0: Point2D
    p1: Point2D
    p2: Point2D
    p3: Point2D


@dataclass(frozen=True)
class WindingAreaStats:
    """Signed area and winding consistency metrics (TrueType CW-outer convention)."""

    num_contours: int
    num_nondeg_contours: int
    wrong_winding_contours: int
    has_winding_error: bool
    net_signed_area: float
    abs_area_sum: float
    rel_net_area_err: float | None
    signed_net_area_bias: float | None
    contour_count_diff: int | None


@dataclass(frozen=True)
class SegmentStats:
    """Segment complexity and degenerate-element metrics."""

    num_contours: int
    num_segments: int
    num_curves: int
    num_lines: int
    tiny_segments: int
    zero_area_contours: int
    short_handles: int
    gt_num_segments: int | None
    seg_count_ratio: float | None
    seg_count_diff: int | None


@dataclass(frozen=True)
class IntersectionStats:
    """Self-intersection and contour-overlap metrics."""

    intra_crossings: int
    inter_crossings: int
    has_self_intersection: bool
    has_contour_overlap: bool
    has_any_intersection: bool
    overlap_area_frac: float | None


@dataclass(frozen=True)
class G1Stats:
    """G1 tangent continuity metrics at curve-curve and curve-line joins."""

    num_curve_joins: int
    num_near_smooth: int
    smooth_exact_frac: float | None
    kink_frac: float | None
    cc_kink_frac: float | None
    cl_kink_frac: float | None
    near_smooth_mean_deg: float | None
    near_smooth_max_deg: float | None
    matched_g1_count: int
    matched_g1_mean_deg: float | None
    matched_g1_max_deg: float | None
    matched_g1_gt2deg_frac: float | None
    matched_g1_gt5deg_frac: float | None


@dataclass(frozen=True)
class HandleAxisStats:
    """Off-axis drift (in EM) on near-vertical/near-horizontal cubic handles."""

    num_v_handles: int
    num_h_handles: int
    mean_drift_em: float | None
    max_drift_em: float | None
    exact_frac: float | None

    @property
    def num_handles(self) -> int:
        return self.num_v_handles + self.num_h_handles


@dataclass(frozen=True)
class ClosureStats:
    """Gap (in EM) between each contour's final on-curve point and its MOVE_TO."""

    num_closed_contours: int
    mean_gap_em: float | None
    max_gap_em: float | None
    gt_2u_frac: float | None
    gt_5u_frac: float | None
    gt_10u_frac: float | None


def _is_finite_pt(pt: Point2D) -> bool:
    return math.isfinite(pt[0]) and math.isfinite(pt[1])


def _dist(a: Point2D, b: Point2D) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _cross(a: Point2D, b: Point2D) -> float:
    return a[0] * b[1] - a[1] * b[0]


def _make_line(p0: Point2D, p3: Point2D) -> ContourSegment:
    p1 = (p0[0] + (p3[0] - p0[0]) / 3.0, p0[1] + (p3[1] - p0[1]) / 3.0)
    p2 = (p0[0] + 2.0 * (p3[0] - p0[0]) / 3.0, p0[1] + 2.0 * (p3[1] - p0[1]) / 3.0)
    return ContourSegment("line", p0, p1, p2, p3)


def _quad_to_cubic(p0: Point2D, q: Point2D, p3: Point2D) -> ContourSegment:
    c1 = (p0[0] + (2.0 / 3.0) * (q[0] - p0[0]), p0[1] + (2.0 / 3.0) * (q[1] - p0[1]))
    c2 = (p3[0] + (2.0 / 3.0) * (q[0] - p3[0]), p3[1] + (2.0 / 3.0) * (q[1] - p3[1]))
    return ContourSegment("cubic", p0, c1, c2, p3)


def _close_contour(
    segments: list[ContourSegment],
    current: Point2D | None,
    start: Point2D | None,
) -> list[ContourSegment]:
    if not segments:
        return []
    if current is not None and start is not None and _dist(current, start) > _EPS:
        segments.append(_make_line(current, start))
    return segments


def _parse_segment(
    etype: ElementType,
    current: Point2D,
    row: list[float],
    end_pt: Point2D,
) -> ContourSegment | None:
    if etype is ElementType.LINE_TO:
        return _make_line(current, end_pt)
    if etype is ElementType.QUAD_TO:
        q_pt: Point2D = (float(row[0]), float(row[1]))
        return _quad_to_cubic(current, q_pt, end_pt) if _is_finite_pt(q_pt) else None
    if etype is ElementType.CURVE_TO:
        c1: Point2D = (float(row[0]), float(row[1]))
        c2: Point2D = (float(row[2]), float(row[3]))
        if _is_finite_pt(c1) and _is_finite_pt(c2):
            return ContourSegment("cubic", current, c1, c2, end_pt)
    return None


def extract_contours(outline: Outline) -> list[list[ContourSegment]]:
    """Parse an Outline into closed contours of line and cubic segments."""
    contours: list[list[ContourSegment]] = []
    segs: list[ContourSegment] = []
    current: Point2D | None = None
    start: Point2D | None = None

    def _flush() -> None:
        nonlocal segs, current, start
        if closed := _close_contour(segs, current, start):
            contours.append(closed)
        segs, current, start = [], None, None

    for kind, row in zip(
        outline.types.tolist(), outline.coords.tolist(), strict=True
    ):
        etype = ElementType(kind)
        if etype is ElementType.END:
            break
        if etype is ElementType.CLOSE:
            _flush()
            continue
        if etype not in _ON_CURVE_TYPES:
            continue
        end_pt: Point2D = (float(row[4]), float(row[5]))
        if not _is_finite_pt(end_pt):
            continue
        if etype is ElementType.MOVE_TO:
            _flush()
            current = start = end_pt
        elif current is not None and (
            seg := _parse_segment(etype, current, row, end_pt)
        ) is not None:
            segs.append(seg)
            current = end_pt

    _flush()
    return contours


def _segment_math_signed_area(seg: ContourSegment) -> float:
    """Exact Green's theorem contribution to signed area (CCW > 0, CW < 0)."""
    if seg.kind == "line":
        return 0.5 * _cross(seg.p0, seg.p3)
    p0, p1, p2, p3 = seg.p0, seg.p1, seg.p2, seg.p3
    return (
        6.0 * _cross(p0, p1)
        + 3.0 * _cross(p0, p2)
        + _cross(p0, p3)
        + 3.0 * _cross(p1, p2)
        + 3.0 * _cross(p1, p3)
        + 6.0 * _cross(p2, p3)
    ) / 20.0


def contour_cw_area(contour: list[ContourSegment]) -> float:
    """Exact signed area in TrueType convention (CW outer > 0, CCW hole < 0)."""
    return -sum(_segment_math_signed_area(seg) for seg in contour)


def contour_signed_areas(outline: Outline) -> list[float]:
    """Return exact signed areas per contour (CW outer > 0, CCW hole < 0)."""
    return [contour_cw_area(c) for c in extract_contours(outline)]


def _eval_cubic(seg: ContourSegment, t: float) -> Point2D:
    u = 1.0 - t
    u2 = u * u
    t2 = t * t
    w0 = u2 * u
    w1 = 3.0 * u2 * t
    w2 = 3.0 * u * t2
    w3 = t2 * t
    return (
        w0 * seg.p0[0] + w1 * seg.p1[0] + w2 * seg.p2[0] + w3 * seg.p3[0],
        w0 * seg.p0[1] + w1 * seg.p1[1] + w2 * seg.p2[1] + w3 * seg.p3[1],
    )


def _flatten_contour(
    contour: list[ContourSegment], steps_per_cubic: int = DEFAULT_FLATTEN_STEPS
) -> np.ndarray:
    """Flatten a closed contour into an ``(M, 2)`` polyline (without repeating end)."""
    pts: list[Point2D] = []
    for seg in contour:
        if seg.kind == "line":
            pts.append(seg.p0)
        else:
            pts.extend(
                _eval_cubic(seg, k / steps_per_cubic) for k in range(steps_per_cubic)
            )
    if not pts:
        return np.empty((0, 2), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)


def _point_in_polygon(pt: Point2D, poly: np.ndarray) -> bool:
    """Ray-casting point-in-polygon test on an ``(M, 2)`` closed vertex ring."""
    if poly.shape[0] < 3:  # noqa: PLR2004
        return False
    px, py = pt
    x1 = poly[:, 0]
    y1 = poly[:, 1]
    x2 = np.roll(x1, -1)
    y2 = np.roll(y1, -1)
    cond = (y1 > py) != (y2 > py)
    if not np.any(cond):
        return False
    dy = y2[cond] - y1[cond]
    x_int = x1[cond] + (py - y1[cond]) * (x2[cond] - x1[cond]) / dy
    return bool(np.count_nonzero(px < x_int) % 2 == 1)


def _sample_contour_probe_points(poly: np.ndarray) -> list[Point2D]:
    n = poly.shape[0]
    if n == 0:
        return []
    indices = sorted({0, n // 3, (2 * n) // 3})
    probes: list[Point2D] = []
    for idx in indices:
        a = poly[idx]
        b = poly[(idx + 1) % n]
        probes.append((0.5 * float(a[0] + b[0]), 0.5 * float(a[1] + b[1])))
    return probes


def _contour_nesting_depths(
    polys: list[np.ndarray], areas: list[float], min_area: float
) -> list[int]:
    n = len(polys)
    depths = [0] * n
    bboxes = [
        (
            float(p[:, 0].min()),
            float(p[:, 1].min()),
            float(p[:, 0].max()),
            float(p[:, 1].max()),
        )
        if p.shape[0] >= 3  # noqa: PLR2004
        else None
        for p in polys
    ]
    probes = [_sample_contour_probe_points(p) for p in polys]

    for i in range(n):
        if abs(areas[i]) < min_area or not probes[i]:
            continue
        depth = 0
        for j in range(n):
            bbox = bboxes[j]
            if i == j or abs(areas[j]) < min_area or bbox is None:
                continue
            # A smaller contour cannot enclose a larger one.
            if abs(areas[j]) <= abs(areas[i]) + _EPS:
                continue
            bx0, by0, bx1, by1 = bbox
            inside = 0
            for px, py in probes[i]:
                if bx0 <= px <= bx1 and by0 <= py <= by1 and _point_in_polygon(
                    (px, py), polys[j]
                ):
                    inside += 1
            if inside * 2 > len(probes[i]):
                depth += 1
        depths[i] = depth
    return depths


def measure_winding_and_area(
    outline: Outline,
    gt_outline: Outline | None = None,
    *,
    min_area: float = DEFAULT_DEGENERATE_AREA,
) -> WindingAreaStats:
    """Measure contour signed area and TrueType CW-outer / CCW-hole winding."""
    contours = extract_contours(outline)
    areas = [contour_cw_area(c) for c in contours]
    polys = [_flatten_contour(c) for c in contours]
    depths = _contour_nesting_depths(polys, areas, min_area)

    nondeg = 0
    wrong = 0
    for area, depth in zip(areas, depths, strict=True):
        if abs(area) < min_area:
            continue
        nondeg += 1
        expected_positive = depth % 2 == 0
        if (area > 0.0) != expected_positive:
            wrong += 1

    net_area = sum(areas)
    abs_sum = sum(abs(a) for a in areas)

    rel_err: float | None = None
    signed_bias: float | None = None
    count_diff: int | None = None
    if gt_outline is not None:
        gt_areas = contour_signed_areas(gt_outline)
        gt_net = sum(gt_areas)
        count_diff = len(areas) - len(gt_areas)
        if abs(gt_net) > min_area:
            signed_bias = (net_area - gt_net) / abs(gt_net)
            rel_err = abs(signed_bias)

    return WindingAreaStats(
        num_contours=len(areas),
        num_nondeg_contours=nondeg,
        wrong_winding_contours=wrong,
        has_winding_error=wrong > 0,
        net_signed_area=net_area,
        abs_area_sum=abs_sum,
        rel_net_area_err=rel_err,
        signed_net_area_bias=signed_bias,
        contour_count_diff=count_diff,
    )


def _segment_approx_length(seg: ContourSegment) -> float:
    if seg.kind == "line":
        return _dist(seg.p0, seg.p3)
    return 0.5 * (
        _dist(seg.p0, seg.p3)
        + _dist(seg.p0, seg.p1)
        + _dist(seg.p1, seg.p2)
        + _dist(seg.p2, seg.p3)
    )


def measure_segment_stats(
    outline: Outline,
    gt_outline: Outline | None = None,
    *,
    tiny_seg_em: float = DEFAULT_TINY_SEG_EM,
    min_area: float = DEFAULT_DEGENERATE_AREA,
) -> SegmentStats:
    """Measure segment/contour counts and tiny degenerate segments/handles."""
    contours = extract_contours(outline)
    num_segments = 0
    num_curves = 0
    num_lines = 0
    tiny_segments = 0
    short_handles = 0
    zero_area_contours = 0

    for contour in contours:
        if abs(contour_cw_area(contour)) < min_area:
            zero_area_contours += 1
        for seg in contour:
            num_segments += 1
            if seg.kind == "cubic":
                num_curves += 1
                h1 = _dist(seg.p0, seg.p1)
                h2 = _dist(seg.p2, seg.p3)
                if _TANGENT_EPS < h1 < tiny_seg_em:
                    short_handles += 1
                if _TANGENT_EPS < h2 < tiny_seg_em:
                    short_handles += 1
            else:
                num_lines += 1
            if _segment_approx_length(seg) < tiny_seg_em:
                tiny_segments += 1

    gt_segs: int | None = None
    ratio: float | None = None
    diff: int | None = None
    if gt_outline is not None:
        gt_contours = extract_contours(gt_outline)
        gt_segs = sum(len(c) for c in gt_contours)
        diff = num_segments - gt_segs
        ratio = num_segments / gt_segs if gt_segs > 0 else None

    return SegmentStats(
        num_contours=len(contours),
        num_segments=num_segments,
        num_curves=num_curves,
        num_lines=num_lines,
        tiny_segments=tiny_segments,
        zero_area_contours=zero_area_contours,
        short_handles=short_handles,
        gt_num_segments=gt_segs,
        seg_count_ratio=ratio,
        seg_count_diff=diff,
    )


def _outline_to_pathops(contours: list[list[ContourSegment]]) -> pathops.Path:
    path = pathops.Path()
    for contour in contours:
        if not contour:
            continue
        path.moveTo(*contour[0].p0)
        for seg in contour:
            if seg.kind == "line":
                path.lineTo(*seg.p3)
            else:
                path.cubicTo(*seg.p1, *seg.p2, *seg.p3)
        path.close()
    return path


def _pathops_overlap_area_frac(
    contours: list[list[ContourSegment]], min_area: float
) -> float | None:
    """Compute ``|area(WINDING) - area(EVEN_ODD)| / area(WINDING)``.

    For any non-overlapping, properly nested outline, winding and even-odd fills
    have identical area. Doubly-wound overlaps or self-crossing regions create
    a strictly positive difference.
    """
    if not contours:
        return None
    try:
        raw_path = _outline_to_pathops(contours)
        winding = pathops.simplify(
            raw_path, fix_winding=False, keep_starting_points=False
        )
        eo_path = pathops.Path()
        eo_path.addPath(raw_path)
        eo_path.fillType = pathops.FillType.EVEN_ODD
        even_odd = pathops.simplify(
            eo_path, fix_winding=False, keep_starting_points=False
        )
        a_w = abs(float(winding.area))
        a_eo = abs(float(even_odd.area))
    except (ValueError, RuntimeError, pathops.PathOpsError):
        return None
    if a_w <= min_area:
        return None
    return abs(a_w - a_eo) / a_w


def _build_micro_segments(
    contours: list[list[ContourSegment]], steps_per_cubic: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    starts: list[Point2D] = []
    ends: list[Point2D] = []
    c_ids: list[int] = []
    ring_pos: list[int] = []
    ring_lens: list[int] = []

    for cid, contour in enumerate(contours):
        poly = _flatten_contour(contour, steps_per_cubic=steps_per_cubic)
        m = poly.shape[0]
        if m < 2:  # noqa: PLR2004
            continue
        # Drop zero-length micro-edges while preserving ring order
        valid_edges: list[tuple[Point2D, Point2D]] = []
        for k in range(m):
            a = (float(poly[k, 0]), float(poly[k, 1]))
            b = (float(poly[(k + 1) % m, 0]), float(poly[(k + 1) % m, 1]))
            if _dist(a, b) > _EPS:
                valid_edges.append((a, b))
        rlen = len(valid_edges)
        for pos, (a, b) in enumerate(valid_edges):
            starts.append(a)
            ends.append(b)
            c_ids.append(cid)
            ring_pos.append(pos)
            ring_lens.append(rlen)

    if not starts:
        empty_pts = np.empty((0, 2), dtype=np.float64)
        empty_i = np.empty((0,), dtype=np.int64)
        return empty_pts, empty_pts, empty_i, empty_i

    return (
        np.asarray(starts, dtype=np.float64),
        np.asarray(ends, dtype=np.float64),
        np.asarray(c_ids, dtype=np.int64),
        np.stack(
            (
                np.asarray(ring_pos, dtype=np.int64),
                np.asarray(ring_lens, dtype=np.int64),
            ),
            axis=1,
        ),
    )


def measure_intersections(
    outline: Outline,
    *,
    steps_per_cubic: int = DEFAULT_FLATTEN_STEPS,
    min_area: float = DEFAULT_DEGENERATE_AREA,
) -> IntersectionStats:
    """Detect intra-contour self-intersections and inter-contour crossings."""
    contours = extract_contours(outline)
    p0, p1, c_ids, ring_info = _build_micro_segments(contours, steps_per_cubic)
    n = p0.shape[0]
    intra = 0
    inter = 0

    if n >= 2:  # noqa: PLR2004
        min_x = np.minimum(p0[:, 0], p1[:, 0])
        max_x = np.maximum(p0[:, 0], p1[:, 0])
        min_y = np.minimum(p0[:, 1], p1[:, 1])
        max_y = np.maximum(p0[:, 1], p1[:, 1])

        # Upper triangle pair mask via AABB overlap
        i_idx, j_idx = np.triu_indices(n, k=1)
        aabb_hit = (
            (max_x[i_idx] >= min_x[j_idx] - _EPS)
            & (max_x[j_idx] >= min_x[i_idx] - _EPS)
            & (max_y[i_idx] >= min_y[j_idx] - _EPS)
            & (max_y[j_idx] >= min_y[i_idx] - _EPS)
        )
        i_cand = i_idx[aabb_hit]
        j_cand = j_idx[aabb_hit]

        if i_cand.size > 0:
            same_c = c_ids[i_cand] == c_ids[j_cand]
            pos_diff = np.abs(ring_info[i_cand, 0] - ring_info[j_cand, 0])
            rlen = ring_info[i_cand, 1]
            ring_dist = np.minimum(pos_diff, rlen - pos_diff)
            non_adj = (~same_c) | (ring_dist >= 2)  # noqa: PLR2004
            i_cand = i_cand[non_adj]
            j_cand = j_cand[non_adj]

        if i_cand.size > 0:
            a = p0[i_cand]
            b = p1[i_cand]
            c = p0[j_cand]
            d = p1[j_cand]
            r = b - a
            s = d - c
            denom = r[:, 0] * s[:, 1] - r[:, 1] * s[:, 0]
            ca = c - a
            non_parallel = np.abs(denom) > 1e-12  # noqa: PLR2004
            if np.any(non_parallel):
                denom_np = denom[non_parallel]
                t = (
                    ca[non_parallel, 0] * s[non_parallel, 1]
                    - ca[non_parallel, 1] * s[non_parallel, 0]
                ) / denom_np
                u = (
                    ca[non_parallel, 0] * r[non_parallel, 1]
                    - ca[non_parallel, 1] * r[non_parallel, 0]
                ) / denom_np
                # Strictly interior crossing avoids false hits on tangent touches
                margin = 1e-6
                hit = (
                    (t > margin)
                    & (t < 1.0 - margin)
                    & (u > margin)
                    & (u < 1.0 - margin)
                )
                if np.any(hit):
                    hi = i_cand[non_parallel][hit]
                    hj = j_cand[non_parallel][hit]
                    same_hit = c_ids[hi] == c_ids[hj]
                    intra = int(np.count_nonzero(same_hit))
                    inter = int(np.count_nonzero(~same_hit))

    overlap_frac = _pathops_overlap_area_frac(contours, min_area)
    return IntersectionStats(
        intra_crossings=intra,
        inter_crossings=inter,
        has_self_intersection=intra > 0,
        has_contour_overlap=inter > 0,
        has_any_intersection=(intra + inter) > 0,
        overlap_area_frac=overlap_frac,
    )


def _incoming_tangent(seg: ContourSegment) -> Point2D | None:
    if seg.kind == "line":
        dx, dy = seg.p3[0] - seg.p0[0], seg.p3[1] - seg.p0[1]
    else:
        dx, dy = seg.p3[0] - seg.p2[0], seg.p3[1] - seg.p2[1]
        if math.hypot(dx, dy) <= _TANGENT_EPS:
            dx, dy = seg.p3[0] - seg.p1[0], seg.p3[1] - seg.p1[1]
        if math.hypot(dx, dy) <= _TANGENT_EPS:
            dx, dy = seg.p3[0] - seg.p0[0], seg.p3[1] - seg.p0[1]
    norm = math.hypot(dx, dy)
    if norm <= _TANGENT_EPS:
        return None
    return (dx / norm, dy / norm)


def _outgoing_tangent(seg: ContourSegment) -> Point2D | None:
    if seg.kind == "line":
        dx, dy = seg.p3[0] - seg.p0[0], seg.p3[1] - seg.p0[1]
    else:
        dx, dy = seg.p1[0] - seg.p0[0], seg.p1[1] - seg.p0[1]
        if math.hypot(dx, dy) <= _TANGENT_EPS:
            dx, dy = seg.p2[0] - seg.p0[0], seg.p2[1] - seg.p0[1]
        if math.hypot(dx, dy) <= _TANGENT_EPS:
            dx, dy = seg.p3[0] - seg.p0[0], seg.p3[1] - seg.p0[1]
    norm = math.hypot(dx, dy)
    if norm <= _TANGENT_EPS:
        return None
    return (dx / norm, dy / norm)


def _collect_curve_joins(
    outline: Outline,
) -> list[tuple[Point2D, float, Literal["cc", "cl"]]]:
    """Return ``(join_point, turn_angle_deg, join_type)`` for curve-adjacent joins."""
    joins: list[tuple[Point2D, float, Literal["cc", "cl"]]] = []
    for contour in extract_contours(outline):
        m = len(contour)
        if m < 2:  # noqa: PLR2004
            continue
        for idx in range(m):
            prev_seg = contour[idx - 1]
            next_seg = contour[idx]
            if prev_seg.kind != "cubic" and next_seg.kind != "cubic":
                continue
            u = _incoming_tangent(prev_seg)
            v = _outgoing_tangent(next_seg)
            if u is None or v is None:
                continue
            dot = u[0] * v[0] + u[1] * v[1]
            cross = abs(u[0] * v[1] - u[1] * v[0])
            angle_deg = math.degrees(math.atan2(cross, dot))
            both_cubic = prev_seg.kind == "cubic" and next_seg.kind == "cubic"
            join_kind: Literal["cc", "cl"] = "cc" if both_cubic else "cl"
            joins.append((next_seg.p0, angle_deg, join_kind))
    return joins


def measure_g1_continuity(
    outline: Outline,
    gt_outline: Outline | None = None,
    *,
    exact_deg: float = DEFAULT_G1_EXACT_DEG,
    smooth_max_deg: float = DEFAULT_G1_SMOOTH_MAX_DEG,
    match_radius: float = DEFAULT_G1_MATCH_RADIUS,
) -> G1Stats:
    """Measure G1 tangent continuity on curve-curve and curve-line joins."""
    joins = _collect_curve_joins(outline)
    near_smooth = [ang for _pt, ang, _kind in joins if ang <= smooth_max_deg]
    cc_near = [
        ang for _pt, ang, kind in joins if kind == "cc" and ang <= smooth_max_deg
    ]
    cl_near = [
        ang for _pt, ang, kind in joins if kind == "cl" and ang <= smooth_max_deg
    ]

    smooth_exact_frac = (
        sum(ang <= exact_deg for ang in near_smooth) / len(near_smooth)
        if near_smooth
        else None
    )
    kink_frac = (
        sum(ang > exact_deg for ang in near_smooth) / len(near_smooth)
        if near_smooth
        else None
    )
    cc_kink_frac = (
        sum(ang > exact_deg for ang in cc_near) / len(cc_near) if cc_near else None
    )
    cl_kink_frac = (
        sum(ang > exact_deg for ang in cl_near) / len(cl_near) if cl_near else None
    )

    matched_angles: list[float] = []
    if gt_outline is not None and joins:
        gt_smooth = [
            pt
            for pt, ang, _kind in _collect_curve_joins(gt_outline)
            if ang <= exact_deg
        ]
        max_r2 = match_radius * match_radius
        for gx, gy in gt_smooth:
            best_ang: float | None = None
            best_d2 = max_r2
            for (px, py), ang, _kind in joins:
                d2 = (px - gx) ** 2 + (py - gy) ** 2
                if d2 <= best_d2:
                    best_d2 = d2
                    best_ang = ang
            if best_ang is not None:
                matched_angles.append(best_ang)

    return G1Stats(
        num_curve_joins=len(joins),
        num_near_smooth=len(near_smooth),
        smooth_exact_frac=smooth_exact_frac,
        kink_frac=kink_frac,
        cc_kink_frac=cc_kink_frac,
        cl_kink_frac=cl_kink_frac,
        near_smooth_mean_deg=(
            sum(near_smooth) / len(near_smooth) if near_smooth else None
        ),
        near_smooth_max_deg=max(near_smooth) if near_smooth else None,
        matched_g1_count=len(matched_angles),
        matched_g1_mean_deg=(
            sum(matched_angles) / len(matched_angles) if matched_angles else None
        ),
        matched_g1_max_deg=max(matched_angles) if matched_angles else None,
        matched_g1_gt2deg_frac=(
            sum(a > 2.0 for a in matched_angles) / len(matched_angles)  # noqa: PLR2004
            if matched_angles
            else None
        ),
        matched_g1_gt5deg_frac=(
            sum(a > 5.0 for a in matched_angles) / len(matched_angles)  # noqa: PLR2004
            if matched_angles
            else None
        ),
    )


def measure_handle_axis_drift(
    outline: Outline,
    *,
    slant_deg: float | None = 0.0,
    min_length: float = DEFAULT_HANDLE_MIN_LEN,
    max_angle_deg: float = DEFAULT_HANDLE_MAX_ANGLE_DEG,
    exact_tol: float = DEFAULT_ALIGNMENT_TOL,
) -> HandleAxisStats:
    """Measure off-axis drift (in EM) on near-vertical/near-horizontal handles."""
    tan_theta = slant_to_tan_theta(slant_deg)
    max_tan = math.tan(math.radians(max_angle_deg))
    min_len_sq = min_length * min_length

    v_drifts: list[float] = []
    h_drifts: list[float] = []

    for contour in extract_contours(outline):
        for seg in contour:
            if seg.kind != "cubic":
                continue
            for base, ctrl in ((seg.p0, seg.p1), (seg.p3, seg.p2)):
                bxp = base[0] - base[1] * tan_theta
                cxp = ctrl[0] - ctrl[1] * tan_theta
                dx = abs(cxp - bxp)
                dy = abs(ctrl[1] - base[1])
                if dx * dx + dy * dy < min_len_sq:
                    continue
                if dy > 0.0 and dx <= dy * max_tan:
                    v_drifts.append(dx)
                elif dx > 0.0 and dy <= dx * max_tan:
                    h_drifts.append(dy)

    all_drifts = v_drifts + h_drifts
    if not all_drifts:
        return HandleAxisStats(0, 0, None, None, None)
    exact_count = sum(d <= exact_tol for d in all_drifts)
    return HandleAxisStats(
        num_v_handles=len(v_drifts),
        num_h_handles=len(h_drifts),
        mean_drift_em=sum(all_drifts) / len(all_drifts),
        max_drift_em=max(all_drifts),
        exact_frac=exact_count / len(all_drifts),
    )


def measure_contour_closure(outline: Outline) -> ClosureStats:
    """Measure closure gap between each contour's last segment end and MOVE_TO."""
    gaps: list[float] = []
    start_pt: Point2D | None = None
    last_pt: Point2D | None = None

    for kind, row in zip(
        outline.types.tolist(), outline.coords.tolist(), strict=True
    ):
        etype = ElementType(kind)
        if etype is ElementType.END:
            break
        if etype is ElementType.MOVE_TO:
            pt = (float(row[4]), float(row[5]))
            start_pt = pt if _is_finite_pt(pt) else None
            last_pt = None
        elif etype in {
            ElementType.LINE_TO,
            ElementType.QUAD_TO,
            ElementType.CURVE_TO,
        }:
            pt = (float(row[4]), float(row[5]))
            if _is_finite_pt(pt):
                last_pt = pt
        elif etype is ElementType.CLOSE:
            if start_pt is not None and last_pt is not None:
                gaps.append(_dist(last_pt, start_pt))
            start_pt = last_pt = None

    if not gaps:
        return ClosureStats(0, None, None, None, None, None)
    n = len(gaps)
    return ClosureStats(
        num_closed_contours=n,
        mean_gap_em=sum(gaps) / n,
        max_gap_em=max(gaps),
        gt_2u_frac=sum(g > 0.002 for g in gaps) / n,  # noqa: PLR2004
        gt_5u_frac=sum(g > 0.005 for g in gaps) / n,  # noqa: PLR2004
        gt_10u_frac=sum(g > 0.010 for g in gaps) / n,  # noqa: PLR2004
    )


def snap_contour_closures(
    outline: Outline, *, max_gap_em: float = DEFAULT_CLOSE_SNAP_EM
) -> Outline:
    """Snap each contour's final on-curve endpoint onto MOVE_TO if within max_gap_em."""
    types = outline.types.clone()
    coords = outline.coords.clone()
    start_pt: Point2D | None = None
    last_idx: int | None = None

    for idx, kind in enumerate(types.tolist()):
        etype = ElementType(kind)
        if etype is ElementType.END:
            break
        if etype is ElementType.MOVE_TO:
            pt = (float(coords[idx, 4]), float(coords[idx, 5]))
            start_pt = pt if _is_finite_pt(pt) else None
            last_idx = None
        elif etype in {
            ElementType.LINE_TO,
            ElementType.QUAD_TO,
            ElementType.CURVE_TO,
        }:
            last_idx = idx
        elif etype is ElementType.CLOSE:
            if start_pt is not None and last_idx is not None:
                end_pt = (float(coords[last_idx, 4]), float(coords[last_idx, 5]))
                if _is_finite_pt(end_pt) and _dist(end_pt, start_pt) <= max_gap_em:
                    coords[last_idx, 4] = start_pt[0]
                    coords[last_idx, 5] = start_pt[1]
            start_pt = last_idx = None

    return type(outline)(types, coords)


__all__ = [
    "DEFAULT_CLOSE_SNAP_EM",
    "DEFAULT_DEGENERATE_AREA",
    "DEFAULT_FLATTEN_STEPS",
    "DEFAULT_G1_EXACT_DEG",
    "DEFAULT_G1_MATCH_RADIUS",
    "DEFAULT_G1_SMOOTH_MAX_DEG",
    "DEFAULT_HANDLE_MAX_ANGLE_DEG",
    "DEFAULT_HANDLE_MIN_LEN",
    "DEFAULT_TINY_SEG_EM",
    "ClosureStats",
    "ContourSegment",
    "G1Stats",
    "HandleAxisStats",
    "IntersectionStats",
    "SegmentStats",
    "WindingAreaStats",
    "contour_cw_area",
    "contour_signed_areas",
    "extract_contours",
    "measure_contour_closure",
    "measure_g1_continuity",
    "measure_handle_axis_drift",
    "measure_intersections",
    "measure_segment_stats",
    "measure_winding_and_area",
    "snap_contour_closures",
]
