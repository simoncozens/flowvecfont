from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn import functional as F
from torchfont import ElementType

if TYPE_CHECKING:
    from torchfont import Outline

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
    """
    coords_f = pred_coords.float()
    x = coords_f[:, :, 4]
    y = coords_f[:, :, 5]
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


__all__ = [
    "DEFAULT_ALIGNMENT_TOL",
    "DEFAULT_ALIGN_HUBER_BETA",
    "DEFAULT_ALIGN_SIGMA_FLOOR",
    "AlignmentGapStats",
    "AlignmentGroups",
    "alignment_loss",
    "encode_alignment_groups",
    "extract_alignment_groups",
    "measure_alignment_gap",
    "scaled_slant_deg",
    "slant_to_tan_theta",
]
