from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchfont import ElementType

if TYPE_CHECKING:
    from torchfont import Outline

    from flowvecfont.common.nodes import NodeOutline

_ON_CURVE_TYPES = frozenset(
    {
        ElementType.MOVE_TO,
        ElementType.LINE_TO,
        ElementType.QUAD_TO,
        ElementType.CURVE_TO,
    }
)

# 2e-3 EM = 2 units at 1000 UPEM, accommodating integer grid rounding and
# rounded post.italicAngle on slanted italic stems while staying well below
# real stem/bar spacing.
DEFAULT_ALIGNMENT_TOL = 2e-3

# SmoothL1 (Huber) transition point in sigma-normalized EM units (when sigma is
# supplied) or raw EM units (when sigma is omitted). Keeps small alignment errors
# quadratic while bounding outlier/decorative glyph gradients linearly.
DEFAULT_ALIGN_HUBER_BETA = 0.02

# Lower clamp on sigma when normalizing residuals by sigma, preventing tiny
# sigma -> 0 from amplifying frozen-VAE round-trip / posterior noise.
DEFAULT_ALIGN_SIGMA_FLOOR = 0.05


@dataclass(frozen=True)
class AlignmentGroups:
    """Groups of on-curve element indices sharing deslanted X' or Y coordinates."""

    x_groups: list[list[int]]
    y_groups: list[list[int]]
    tan_theta: float


@dataclass(frozen=True)
class AlignmentGapStats:
    """Alignment gap statistics (in EM units) on GT alignment groups."""

    num_x_groups: int
    num_y_groups: int
    mean_span_em: float | None
    max_span_em: float | None
    x_max_span_em: float | None
    y_max_span_em: float | None
    mean_gt_err_em: float | None
    max_gt_err_em: float | None

    @property
    def num_groups(self) -> int:
        return self.num_x_groups + self.num_y_groups


@dataclass(frozen=True)
class AxisDriftStats:
    """Intrinsic off-axis drift (in EM) on near-vertical/near-horizontal segments."""

    num_v_segs: int
    num_h_segs: int
    mean_drift_em: float | None
    max_drift_em: float | None
    exact_frac: float | None

    @property
    def num_segs(self) -> int:
        return self.num_v_segs + self.num_h_segs


def slant_to_tan_theta(slant_deg: float | None) -> float:
    """Convert OpenType slant angle (negative for right-leaning italic) to tan(theta).

    With ``theta = -radians(slant_deg)``, right-leaning italics have ``theta > 0``
    and deslanted coordinates satisfy ``x' = x - y * tan(theta)``.
    """
    if slant_deg is None or not math.isfinite(slant_deg) or slant_deg == 0.0:
        return 0.0
    return math.tan(-math.radians(slant_deg))


def scaled_slant_deg(
    slant_deg: float | None,
    scale_x: float,
    scale_y: float,
) -> float | None:
    """Update OpenType slant angle after anisotropic (scale_x, scale_y) scaling."""
    if slant_deg is None or not math.isfinite(slant_deg) or slant_deg == 0.0:
        return slant_deg
    if scale_y == 0.0:
        return slant_deg
    new_tan = slant_to_tan_theta(slant_deg) * (scale_x / scale_y)
    return -math.degrees(math.atan(new_tan))


def _cluster_1d(
    values_with_indices: list[tuple[float, int]],
    *,
    tol: float,
) -> list[list[int]]:
    if len(values_with_indices) < 2:  # noqa: PLR2004
        return []
    ordered = sorted(values_with_indices, key=lambda pair: (pair[0], pair[1]))
    groups: list[list[int]] = []
    cluster_min = ordered[0][0]
    cluster_indices = [ordered[0][1]]

    for value, idx in ordered[1:]:
        if value - cluster_min <= tol:
            cluster_indices.append(idx)
        else:
            if len(cluster_indices) >= 2:  # noqa: PLR2004
                groups.append(sorted(cluster_indices))
            cluster_min = value
            cluster_indices = [idx]

    if len(cluster_indices) >= 2:  # noqa: PLR2004
        groups.append(sorted(cluster_indices))
    return groups


def extract_alignment_groups(
    outline: Outline,
    *,
    slant_deg: float | None = 0.0,
    tol: float = DEFAULT_ALIGNMENT_TOL,
    max_len: int | None = None,
) -> AlignmentGroups:
    """Find on-curve point index groups with matching deslanted X' or Y coordinates."""
    tan_theta = slant_to_tan_theta(slant_deg)
    types_list = outline.types.tolist()
    coords_list = outline.coords.tolist()
    limit = len(types_list) if max_len is None else min(len(types_list), max_len)

    x_items: list[tuple[float, int]] = []
    y_items: list[tuple[float, int]] = []

    for idx in range(limit):
        element_type = ElementType(types_list[idx])
        if element_type is ElementType.END:
            break
        if element_type not in _ON_CURVE_TYPES:
            continue
        x = float(coords_list[idx][4])
        y = float(coords_list[idx][5])
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        x_prime = x - y * tan_theta
        x_items.append((x_prime, idx))
        y_items.append((y, idx))

    return AlignmentGroups(
        x_groups=_cluster_1d(x_items, tol=tol),
        y_groups=_cluster_1d(y_items, tol=tol),
        tan_theta=tan_theta,
    )


def extract_node_alignment_groups(
    nodes: NodeOutline,
    *,
    slant_deg: float | None = 0.0,
    tol: float = DEFAULT_ALIGNMENT_TOL,
    max_len: int | None = None,
) -> AlignmentGroups:
    """Find on-curve node index groups sharing deslanted X' or Y coordinates."""
    from flowvecfont.common.nodes import NodeType  # noqa: PLC0415

    tan_theta = slant_to_tan_theta(slant_deg)
    types_list = nodes.types.tolist()
    coords_list = nodes.coords.tolist()
    limit = len(types_list) if max_len is None else min(len(types_list), max_len)

    x_items: list[tuple[float, int]] = []
    y_items: list[tuple[float, int]] = []

    for idx in range(limit):
        ntype = NodeType(types_list[idx])
        if ntype is NodeType.END:
            break
        if ntype not in {
            NodeType.CORNER_LINE,
            NodeType.CORNER_CURVE,
            NodeType.SMOOTH_LINE,
            NodeType.SMOOTH_CURVE,
        }:
            continue
        x = float(coords_list[idx][0])
        y = float(coords_list[idx][1])
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        x_items.append((x - y * tan_theta, idx))
        y_items.append((y, idx))

    return AlignmentGroups(
        x_groups=_cluster_1d(x_items, tol=tol),
        y_groups=_cluster_1d(y_items, tol=tol),
        tan_theta=tan_theta,
    )


def encode_alignment_groups(
    groups: AlignmentGroups,
    max_len: int,
) -> tuple[Tensor, Tensor]:
    """Encode alignment groups as 1-indexed ``(max_len,)`` ID tensors (0 = none)."""
    x_group_ids = torch.zeros(max_len, dtype=torch.long)
    y_group_ids = torch.zeros(max_len, dtype=torch.long)

    for gid, indices in enumerate(groups.x_groups, start=1):
        for idx in indices:
            if idx < max_len:
                x_group_ids[idx] = gid

    for gid, indices in enumerate(groups.y_groups, start=1):
        for idx in indices:
            if idx < max_len:
                y_group_ids[idx] = gid

    return x_group_ids, y_group_ids


def _group_residual_loss_and_count(
    values: Tensor,
    group_ids: Tensor,
    *,
    scale: Tensor | float,
    huber_beta: float,
) -> tuple[Tensor, Tensor]:
    batch_size = values.size(0)
    max_g = int(group_ids.max().item())
    if max_g == 0:
        return values.new_zeros(batch_size), values.new_zeros(batch_size)

    valid = (group_ids > 0).to(values.dtype)
    counts = values.new_zeros((batch_size, max_g + 1))
    sums = values.new_zeros((batch_size, max_g + 1))
    counts.scatter_add_(1, group_ids, valid)
    sums.scatter_add_(1, group_ids, values * valid)

    means = sums / counts.clamp_min(1.0)
    group_means = means.gather(1, group_ids)
    residuals = (values - group_means) / scale
    if huber_beta > 0.0:
        point_loss = (
            F.smooth_l1_loss(
                residuals,
                torch.zeros_like(residuals),
                reduction="none",
                beta=huber_beta,
            )
            * valid
        )
    else:
        point_loss = residuals.abs() * valid
    return point_loss.sum(dim=1), valid.sum(dim=1)


def alignment_loss(
    pred_coords: Tensor,
    x_group_ids: Tensor,
    y_group_ids: Tensor,
    tan_thetas: Tensor,
    *,
    sigma: Tensor | None = None,
    sample_mask: Tensor | None = None,
    huber_beta: float = DEFAULT_ALIGN_HUBER_BETA,
    sigma_floor: float = DEFAULT_ALIGN_SIGMA_FLOOR,
    xy_offset: int = 4,
) -> Tensor:
    """Compute per-point normalized Huber alignment loss on deslanted X' and Y coords.

    For each alignment group ``G`` of on-curve points, computes the group-centered
    residual ``r_i = pred_i - mean(pred_G)`` on both ``x' = x - y * tan(theta)``
    and ``y``. When ``sigma`` is provided, residuals are normalized by
    ``max(sigma, sigma_floor)`` so gradients w.r.t. flow velocity stay uniform
    across low noise levels instead of vanishing as ``sigma^2``. Applies
    SmoothL1 (``huber_beta``; pure L1 if ``0``), averages across each glyph's
    aligned point memberships (preventing high-point-count decorative glyphs from
    dominating), and averages across active samples with at least one group.
    ``xy_offset`` selects the on-curve ``(x, y)`` channel start (``4`` for SVG
    outlines, ``0`` for cyclic node outlines).
    """
    coords_f = pred_coords.float()
    x = coords_f[:, :, xy_offset]
    y = coords_f[:, :, xy_offset + 1]
    tan_t = tan_thetas.to(device=coords_f.device, dtype=coords_f.dtype).unsqueeze(1)
    x_prime = x - y * tan_t

    scale: Tensor | float
    if sigma is not None:
        scale = (
            sigma.reshape(coords_f.size(0), 1)
            .to(device=coords_f.device, dtype=coords_f.dtype)
            .clamp_min(sigma_floor)
        )
    else:
        scale = 1.0

    loss_x, count_x = _group_residual_loss_and_count(
        x_prime, x_group_ids, scale=scale, huber_beta=huber_beta
    )
    loss_y, count_y = _group_residual_loss_and_count(
        y, y_group_ids, scale=scale, huber_beta=huber_beta
    )
    total_counts = count_x + count_y
    per_sample = (loss_x + loss_y) / total_counts.clamp_min(1.0)
    has_groups = total_counts > 0

    if sample_mask is not None:
        active = sample_mask.to(device=per_sample.device, dtype=torch.bool) & has_groups
    else:
        active = has_groups
    mask_f = active.to(dtype=per_sample.dtype)
    denom = mask_f.sum().clamp_min(1.0)
    return (per_sample * mask_f).sum() / denom


def compute_flow_alignment_loss(
    vae_decoder: nn.Module,
    noisy_data: Tensor,
    sigma: Tensor,
    predicted_velocity: Tensor,
    target_types: Tensor,
    cond_valid_mask: Tensor,
    x_group_ids: Tensor,
    y_group_ids: Tensor,
    tan_thetas: Tensor,
    *,
    align_min_t: float,
    huber_beta: float = DEFAULT_ALIGN_HUBER_BETA,
    sigma_floor: float = DEFAULT_ALIGN_SIGMA_FLOOR,
    compile_model: bool = False,
    representation: Literal["svg", "node"] = "svg",
) -> Tensor:
    """Decode low-noise flow predictions through a frozen VAE and score alignment.

    Shared across CLS and STR flow modules. When ``compile_model=True`` the full
    batch is decoded to keep shapes static for CUDA graphs.
    """
    max_sigma = 1.0 - align_min_t
    sigma_flat = sigma.flatten()
    align_mask = (sigma_flat <= max_sigma) & cond_valid_mask
    if not align_mask.any():
        return predicted_velocity.new_zeros((), dtype=torch.float32)

    xy_offset = 0 if representation == "node" else 4
    z0_hat = noisy_data - sigma.to(noisy_data.dtype) * predicted_velocity
    if compile_model:
        decoded_logits, decoded_coords = vae_decoder(z0_hat)
        with torch.no_grad():
            pred_types = decoded_logits.argmax(dim=-1)
            aligned_pos = (x_group_ids > 0) | (y_group_ids > 0)
            type_ok = ((pred_types == target_types) | ~aligned_pos).all(dim=1)
        return alignment_loss(
            decoded_coords,
            x_group_ids,
            y_group_ids,
            tan_thetas,
            sigma=sigma_flat,
            sample_mask=align_mask & type_ok,
            huber_beta=huber_beta,
            sigma_floor=sigma_floor,
            xy_offset=xy_offset,
        )

    active = align_mask.nonzero().flatten()
    decoded_logits, decoded_coords = vae_decoder(z0_hat[active])
    active_xg = x_group_ids[active]
    active_yg = y_group_ids[active]
    with torch.no_grad():
        pred_types = decoded_logits.argmax(dim=-1)
        aligned_pos = (active_xg > 0) | (active_yg > 0)
        type_ok = ((pred_types == target_types[active]) | ~aligned_pos).all(dim=1)
    return alignment_loss(
        decoded_coords,
        active_xg,
        active_yg,
        tan_thetas[active],
        sigma=sigma_flat[active],
        sample_mask=type_ok,
        huber_beta=huber_beta,
        sigma_floor=sigma_floor,
        xy_offset=xy_offset,
    )


def measure_alignment_gap(
    gt_outline: Outline,
    pred_outline: Outline,
    *,
    slant_deg: float | None = 0.0,
    tol: float = DEFAULT_ALIGNMENT_TOL,
) -> AlignmentGapStats:
    """Measure internal spread and GT drift (in EM) across GT alignment groups.

    For each alignment group ``G`` extracted from ``gt_outline`` (deslanted
    ``x' = x - y * tan(theta)`` and ``y``), computes the predicted span
    ``max(pred_G) - min(pred_G)`` and per-point absolute drift ``|pred_i - gt_i|``
    over indices where ``pred_outline`` also has an on-curve element.
    """
    groups = extract_alignment_groups(gt_outline, slant_deg=slant_deg, tol=tol)
    tan_theta = groups.tan_theta

    gt_coords = gt_outline.coords.tolist()
    pred_types = pred_outline.types.tolist()
    pred_coords = pred_outline.coords.tolist()
    pred_len = len(pred_types)

    def _eval_axis(
        axis_groups: list[list[int]], *, is_x: bool
    ) -> tuple[list[float], list[float]]:
        spans: list[float] = []
        gt_errs: list[float] = []
        for indices in axis_groups:
            pred_vals: list[float] = []
            gt_vals: list[float] = []
            for idx in indices:
                if idx >= pred_len:
                    continue
                if ElementType(pred_types[idx]) not in _ON_CURVE_TYPES:
                    continue
                px = float(pred_coords[idx][4])
                py = float(pred_coords[idx][5])
                if not (math.isfinite(px) and math.isfinite(py)):
                    continue
                gx = float(gt_coords[idx][4])
                gy = float(gt_coords[idx][5])
                if is_x:
                    pred_vals.append(px - py * tan_theta)
                    gt_vals.append(gx - gy * tan_theta)
                else:
                    pred_vals.append(py)
                    gt_vals.append(gy)
            if len(pred_vals) < 2:  # noqa: PLR2004
                continue
            spans.append(max(pred_vals) - min(pred_vals))
            gt_errs.extend(
                abs(p - g) for p, g in zip(pred_vals, gt_vals, strict=True)
            )
        return spans, gt_errs

    x_spans, x_errs = _eval_axis(groups.x_groups, is_x=True)
    y_spans, y_errs = _eval_axis(groups.y_groups, is_x=False)
    all_spans = x_spans + y_spans
    all_errs = x_errs + y_errs

    return AlignmentGapStats(
        num_x_groups=len(x_spans),
        num_y_groups=len(y_spans),
        mean_span_em=sum(all_spans) / len(all_spans) if all_spans else None,
        max_span_em=max(all_spans) if all_spans else None,
        x_max_span_em=max(x_spans) if x_spans else None,
        y_max_span_em=max(y_spans) if y_spans else None,
        mean_gt_err_em=sum(all_errs) / len(all_errs) if all_errs else None,
        max_gt_err_em=max(all_errs) if all_errs else None,
    )


def _collect_on_curve_points(
    outline: Outline, tan_theta: float
) -> list[tuple[float, float, float]]:
    points: list[tuple[float, float, float]] = []
    for kind, row in zip(
        outline.types.tolist(), outline.coords.tolist(), strict=True
    ):
        etype = ElementType(kind)
        if etype is ElementType.END:
            break
        if etype not in _ON_CURVE_TYPES:
            continue
        px, py = float(row[4]), float(row[5])
        if math.isfinite(px) and math.isfinite(py):
            points.append((px, py, px - py * tan_theta))
    return points


def _nearest_point_idx(
    gx: float,
    gy: float,
    pred_points: list[tuple[float, float, float]],
    max_dist_sq: float,
) -> int:
    best_j = -1
    best_d2 = max_dist_sq
    for j, (px, py, _pxp) in enumerate(pred_points):
        d2 = (px - gx) ** 2 + (py - gy) ** 2
        if d2 <= best_d2:
            best_d2 = d2
            best_j = j
    return best_j


def measure_matched_alignment_gap(
    gt_outline: Outline,
    pred_outline: Outline,
    *,
    slant_deg: float | None = 0.0,
    tol: float = DEFAULT_ALIGNMENT_TOL,
    match_radius: float = 0.05,
) -> AlignmentGapStats:
    """Measure alignment gap on GT groups using nearest-neighbor on-curve matching.

    Unlike :func:`measure_alignment_gap`, this works when ``pred_outline`` has a
    different element count or topology from ``gt_outline`` (e.g. freely generated
    glyphs). Each GT point in a group is matched to the closest finite on-curve
    point in ``pred_outline`` within ``match_radius`` (in EM). Groups whose matched
    points collapse to fewer than two distinct predicted points are skipped so
    degenerate collapses cannot report a spurious zero span.
    """
    groups = extract_alignment_groups(gt_outline, slant_deg=slant_deg, tol=tol)
    tan_theta = groups.tan_theta
    gt_coords = gt_outline.coords.tolist()
    pred_points = _collect_on_curve_points(pred_outline, tan_theta)
    if not pred_points:
        return AlignmentGapStats(0, 0, None, None, None, None, None, None)

    max_dist_sq = match_radius * match_radius

    def _eval_axis(
        axis_groups: list[list[int]], *, is_x: bool
    ) -> tuple[list[float], list[float]]:
        spans: list[float] = []
        gt_errs: list[float] = []
        for indices in axis_groups:
            matched_ids: list[int] = []
            pred_vals: list[float] = []
            gt_vals: list[float] = []
            for idx in indices:
                gx = float(gt_coords[idx][4])
                gy = float(gt_coords[idx][5])
                best_j = _nearest_point_idx(gx, gy, pred_points, max_dist_sq)
                if best_j < 0:
                    continue
                matched_ids.append(best_j)
                _px, py, pxp = pred_points[best_j]
                pred_vals.append(pxp if is_x else py)
                gt_vals.append(gx - gy * tan_theta if is_x else gy)
            if len(set(matched_ids)) < 2:  # noqa: PLR2004
                continue
            spans.append(max(pred_vals) - min(pred_vals))
            gt_errs.extend(
                abs(p - g) for p, g in zip(pred_vals, gt_vals, strict=True)
            )
        return spans, gt_errs

    x_spans, x_errs = _eval_axis(groups.x_groups, is_x=True)
    y_spans, y_errs = _eval_axis(groups.y_groups, is_x=False)
    all_spans = x_spans + y_spans
    all_errs = x_errs + y_errs

    return AlignmentGapStats(
        num_x_groups=len(x_spans),
        num_y_groups=len(y_spans),
        mean_span_em=sum(all_spans) / len(all_spans) if all_spans else None,
        max_span_em=max(all_spans) if all_spans else None,
        x_max_span_em=max(x_spans) if x_spans else None,
        y_max_span_em=max(y_spans) if y_spans else None,
        mean_gt_err_em=sum(all_errs) / len(all_errs) if all_errs else None,
        max_gt_err_em=max(all_errs) if all_errs else None,
    )


def _iter_straight_segments(
    outline: Outline, tan_theta: float
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    current: tuple[float, float] | None = None
    start: tuple[float, float] | None = None

    for kind, row in zip(
        outline.types.tolist(), outline.coords.tolist(), strict=True
    ):
        etype = ElementType(kind)
        if etype is ElementType.END:
            break
        if etype is ElementType.CLOSE:
            if current is not None and start is not None:
                segments.append((current, start))
            current = start = None
            continue
        if etype not in _ON_CURVE_TYPES:
            continue
        x, y = float(row[4]), float(row[5])
        if not (math.isfinite(x) and math.isfinite(y)):
            current = None
            continue
        pt = (x - y * tan_theta, y)
        if etype is ElementType.MOVE_TO:
            start = pt
        elif etype is ElementType.LINE_TO and current is not None:
            segments.append((current, pt))
        current = pt
    return segments


def measure_axis_segment_drift(
    outline: Outline,
    *,
    slant_deg: float | None = 0.0,
    min_length: float = 0.03,
    max_angle_deg: float = 15.0,
    exact_tol: float = DEFAULT_ALIGNMENT_TOL,
) -> AxisDriftStats:
    """Measure intrinsic off-axis wobble on near-vertical/near-horizontal lines.

    Walks straight segments (``LINE_TO`` and ``CLOSE``) of length ``>= min_length``
    in deslanted ``(x', y)`` coordinates. Any segment within ``max_angle_deg`` of
    vertical or horizontal contributes its transverse drift (``|dx'|`` or ``|dy|``).
    Requires no ground truth.
    """
    tan_theta = slant_to_tan_theta(slant_deg)
    max_tan = math.tan(math.radians(max_angle_deg))
    min_len_sq = min_length * min_length

    v_drifts: list[float] = []
    h_drifts: list[float] = []
    for p0, p1 in _iter_straight_segments(outline, tan_theta):
        dx = abs(p1[0] - p0[0])
        dy = abs(p1[1] - p0[1])
        if dx * dx + dy * dy < min_len_sq:
            continue
        if dy > 0.0 and dx <= dy * max_tan:
            v_drifts.append(dx)
        elif dx > 0.0 and dy <= dx * max_tan:
            h_drifts.append(dy)

    all_drifts = v_drifts + h_drifts
    if not all_drifts:
        return AxisDriftStats(0, 0, None, None, None)
    exact_count = sum(d <= exact_tol for d in all_drifts)
    return AxisDriftStats(
        num_v_segs=len(v_drifts),
        num_h_segs=len(h_drifts),
        mean_drift_em=sum(all_drifts) / len(all_drifts),
        max_drift_em=max(all_drifts),
        exact_frac=exact_count / len(all_drifts),
    )


def validate_alignment_hparams(
    *,
    align_loss_weight: float,
    align_min_t: float,
    align_huber_beta: float,
    align_sigma_floor: float,
) -> None:
    """Validate alignment-loss hyperparameters shared by Flow modules."""
    if not 0.0 <= align_min_t <= 1.0:
        msg = f"align_min_t must be in [0, 1], got {align_min_t}"
        raise ValueError(msg)
    if align_loss_weight < 0.0:
        msg = f"align_loss_weight must be non-negative, got {align_loss_weight}"
        raise ValueError(msg)
    if align_huber_beta < 0.0:
        msg = f"align_huber_beta must be non-negative, got {align_huber_beta}"
        raise ValueError(msg)
    if align_sigma_floor <= 0.0:
        msg = f"align_sigma_floor must be positive, got {align_sigma_floor}"
        raise ValueError(msg)


__all__ = [
    "DEFAULT_ALIGNMENT_TOL",
    "DEFAULT_ALIGN_HUBER_BETA",
    "DEFAULT_ALIGN_SIGMA_FLOOR",
    "AlignmentGapStats",
    "AlignmentGroups",
    "AxisDriftStats",
    "alignment_loss",
    "compute_flow_alignment_loss",
    "encode_alignment_groups",
    "extract_alignment_groups",
    "extract_node_alignment_groups",
    "measure_alignment_gap",
    "measure_axis_segment_drift",
    "measure_matched_alignment_gap",
    "scaled_slant_deg",
    "slant_to_tan_theta",
    "validate_alignment_hparams",
]
