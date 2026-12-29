"""Cyclic node-centric vector glyph representation (UFO/Glyphs style).

Replaces SVG-style ``MOVE_TO / LINE_TO / CURVE_TO / CLOSE`` command streams
with cyclic lists of on-curve nodes terminated by ``CLOSE``:

- **7 token types** (:class:`NodeType`):
  ``PAD``, ``CORNER_LINE``, ``CORNER_CURVE``, ``SMOOTH_LINE``,
  ``SMOOTH_CURVE``, ``CLOSE``, ``END``.
- **6 fixed coordinate slots** per token (zero coordinate-chart polymorphism):
  ``(x, y, dx_in, dy_in, dx_out, dy_out)`` where ``(x, y)`` is the absolute
  on-curve position in EM, ``(dx_in, dy_in) = c2_prev - P`` is the relative
  incoming handle offset, and ``(dx_out, dy_out) = c1_curr - P`` is the
  relative outgoing handle offset.

Properties guaranteed by construction:
1. **Exact contour closure** — no ``MOVE_TO``, no duplicate start/end point;
   segment ``i`` connects ``node[i] -> node[(i + 1) % k]``.
2. **Unambiguous segment types** — segment ``i -> i + 1`` is a cubic iff
   ``node[i]`` is ``*_CURVE`` and a straight line iff ``node[i]`` is ``*_LINE``.
3. **Node-local handles** — moving ``(x, y)`` translates both attached handles
   with their node.
4. **Exact G1 continuity on ``SMOOTH_*`` nodes** when ``enforce_g1=True``
   (curve-curve, line-curve, and curve-line tangent joins).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchfont import ElementType, Outline

from flowvecfont.common.geometry import (
    DEFAULT_G1_EXACT_DEG,
    ContourSegment,
    Point2D,
    extract_contours,
)

_TANGENT_EPS = 1e-7
_ZERO_LINE_EPS = 1e-7
_COORD_DIM = 6

type Representation = Literal["svg", "node"]


class NodeType(IntEnum):
    """Discrete token types for the cyclic node representation."""

    PAD = 0
    CORNER_LINE = 1
    CORNER_CURVE = 2
    SMOOTH_LINE = 3
    SMOOTH_CURVE = 4
    CLOSE = 5
    END = 6


_NODE_TYPES = frozenset(
    {
        NodeType.CORNER_LINE,
        NodeType.CORNER_CURVE,
        NodeType.SMOOTH_LINE,
        NodeType.SMOOTH_CURVE,
    }
)
_CURVE_NODE_TYPES = frozenset({NodeType.CORNER_CURVE, NodeType.SMOOTH_CURVE})
_SMOOTH_NODE_TYPES = frozenset({NodeType.SMOOTH_LINE, NodeType.SMOOTH_CURVE})


@dataclass(frozen=True)
class NodeOutline:
    """Node-centric vector outline with ``types`` ``(N,)`` and ``coords`` ``(N, 6)``."""

    types: Tensor
    coords: Tensor

    @property
    def num_elements(self) -> int:
        return int(self.types.size(0))


def _dist(a: Point2D, b: Point2D) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _normalize(dx: float, dy: float) -> Point2D | None:
    norm = math.hypot(dx, dy)
    if norm <= _TANGENT_EPS:
        return None
    return (dx / norm, dy / norm)


def _segment_in_tangent(seg: ContourSegment) -> Point2D | None:
    if seg.kind == "line":
        return _normalize(seg.p3[0] - seg.p0[0], seg.p3[1] - seg.p0[1])
    for src in (seg.p2, seg.p1, seg.p0):
        t = _normalize(seg.p3[0] - src[0], seg.p3[1] - src[1])
        if t is not None:
            return t
    return None


def _segment_out_tangent(seg: ContourSegment) -> Point2D | None:
    if seg.kind == "line":
        return _normalize(seg.p3[0] - seg.p0[0], seg.p3[1] - seg.p0[1])
    for dst in (seg.p1, seg.p2, seg.p3):
        t = _normalize(dst[0] - seg.p0[0], dst[1] - seg.p0[1])
        if t is not None:
            return t
    return None


def _is_smooth_join(
    prev_seg: ContourSegment,
    next_seg: ContourSegment,
    *,
    smooth_tol_deg: float,
) -> bool:
    if prev_seg.kind != "cubic" and next_seg.kind != "cubic":
        return False
    u = _segment_in_tangent(prev_seg)
    v = _segment_out_tangent(next_seg)
    if u is None or v is None:
        return False
    dot = u[0] * v[0] + u[1] * v[1]
    cross = abs(u[0] * v[1] - u[1] * v[0])
    angle_deg = math.degrees(math.atan2(cross, dot))
    return angle_deg <= smooth_tol_deg


def _clean_contour_segments(contour: list[ContourSegment]) -> list[ContourSegment]:
    """Drop strictly zero-length line segments while keeping closed ring integrity."""
    return [
        seg
        for seg in contour
        if seg.kind == "cubic" or _dist(seg.p0, seg.p3) > _ZERO_LINE_EPS
    ]


def outline_to_nodes(
    outline: Outline,
    *,
    smooth_tol_deg: float = DEFAULT_G1_EXACT_DEG,
    max_len: int | None = None,
) -> NodeOutline:
    """Convert a ``torchfont.Outline`` into a cyclic :class:`NodeOutline`.

    Each contour becomes ``[node_0, ..., node_{k-1}, CLOSE]``, where ``node_i``
    sits at ``seg[i].p0`` with incoming segment ``seg[i - 1]`` and outgoing
    segment ``seg[i]``. Contours that would exceed ``max_len`` (leaving room
    for ``CLOSE`` and ``END``) are dropped cleanly at contour boundaries.
    """
    types_list: list[int] = []
    coords_list: list[list[float]] = []

    for raw_contour in extract_contours(outline):
        contour = _clean_contour_segments(raw_contour)
        if not contour:
            continue
        needed = len(contour) + 1  # nodes + CLOSE
        if max_len is not None and len(types_list) + needed + 1 > max_len:
            break

        m = len(contour)
        for idx in range(m):
            prev_seg = contour[idx - 1]
            next_seg = contour[idx]
            px, py = next_seg.p0

            if prev_seg.kind == "cubic":
                dx_in = prev_seg.p2[0] - px
                dy_in = prev_seg.p2[1] - py
            else:
                dx_in = 0.0
                dy_in = 0.0

            if next_seg.kind == "cubic":
                dx_out = next_seg.p1[0] - px
                dy_out = next_seg.p1[1] - py
            else:
                dx_out = 0.0
                dy_out = 0.0

            smooth = _is_smooth_join(
                prev_seg, next_seg, smooth_tol_deg=smooth_tol_deg
            )
            if next_seg.kind == "cubic":
                ntype = NodeType.SMOOTH_CURVE if smooth else NodeType.CORNER_CURVE
            else:
                ntype = NodeType.SMOOTH_LINE if smooth else NodeType.CORNER_LINE

            types_list.append(ntype.value)
            coords_list.append([px, py, dx_in, dy_in, dx_out, dy_out])

        types_list.append(NodeType.CLOSE.value)
        coords_list.append([0.0] * _COORD_DIM)

    types_list.append(NodeType.END.value)
    coords_list.append([0.0] * _COORD_DIM)

    return NodeOutline(
        types=torch.tensor(types_list, dtype=torch.long),
        coords=torch.tensor(coords_list, dtype=torch.float32),
    )


@dataclass
class _DecodedNode:
    ntype: NodeType
    pos: Point2D
    h_in: Point2D
    h_out: Point2D


def _project_contour_g1(contour: list[_DecodedNode]) -> None:
    """In-place exact G1 projection for ``SMOOTH_*`` nodes in a closed contour."""
    m = len(contour)
    if m == 0:
        return

    for idx, node in enumerate(contour):
        if node.ntype not in _SMOOTH_NODE_TYPES:
            continue
        prev_node = contour[idx - 1]
        next_node = contour[(idx + 1) % m]
        in_cubic = prev_node.ntype in _CURVE_NODE_TYPES
        out_cubic = node.ntype in _CURVE_NODE_TYPES

        if in_cubic and out_cubic:
            # Length-weighted outgoing tangent: robust when one handle is short.
            u = _normalize(
                node.h_out[0] - node.h_in[0],
                node.h_out[1] - node.h_in[1],
            )
            if u is None:
                continue
            len_out = math.hypot(*node.h_out)
            len_in = math.hypot(*node.h_in)
            dot_out = node.h_out[0] * u[0] + node.h_out[1] * u[1]
            dot_in = -(node.h_in[0] * u[0] + node.h_in[1] * u[1])
            node.h_out = (
                (len_out * u[0], len_out * u[1]) if dot_out > 0.0 else (0.0, 0.0)
            )
            node.h_in = (
                (-len_in * u[0], -len_in * u[1]) if dot_in > 0.0 else (0.0, 0.0)
            )
        elif not in_cubic and out_cubic:
            # Line in -> curve out: align outgoing handle with incoming line tangent.
            u = _normalize(
                node.pos[0] - prev_node.pos[0],
                node.pos[1] - prev_node.pos[1],
            )
            if u is None:
                continue
            len_out = math.hypot(*node.h_out)
            dot_out = node.h_out[0] * u[0] + node.h_out[1] * u[1]
            node.h_out = (
                (len_out * u[0], len_out * u[1]) if dot_out > 0.0 else (0.0, 0.0)
            )
        elif in_cubic and not out_cubic:
            # Curve in -> line out: align incoming handle opposite outgoing line.
            u = _normalize(
                next_node.pos[0] - node.pos[0],
                next_node.pos[1] - node.pos[1],
            )
            if u is None:
                continue
            len_in = math.hypot(*node.h_in)
            dot_in = -(node.h_in[0] * u[0] + node.h_in[1] * u[1])
            node.h_in = (-len_in * u[0], -len_in * u[1]) if dot_in > 0.0 else (0.0, 0.0)


def _parse_node_contours(nodes: NodeOutline) -> list[list[_DecodedNode]]:
    contours: list[list[_DecodedNode]] = []
    current: list[_DecodedNode] = []

    for kind, row in zip(
        nodes.types.tolist(), nodes.coords.tolist(), strict=True
    ):
        ntype = NodeType(kind)
        if ntype is NodeType.END:
            break
        if ntype is NodeType.PAD:
            continue
        if ntype is NodeType.CLOSE:
            if current:
                contours.append(current)
                current = []
            continue
        if ntype not in _NODE_TYPES:
            continue
        if not all(math.isfinite(float(v)) for v in row):
            continue
        current.append(
            _DecodedNode(
                ntype=ntype,
                pos=(float(row[0]), float(row[1])),
                h_in=(float(row[2]), float(row[3])),
                h_out=(float(row[4]), float(row[5])),
            )
        )

    if current:
        contours.append(current)
    return contours


def nodes_to_outline(nodes: NodeOutline, *, enforce_g1: bool = True) -> Outline:
    """Convert a cyclic :class:`NodeOutline` back into a ``torchfont.Outline``.

    Contours are guaranteed closed by construction (the final segment always
    terminates at ``node[0].pos``). When ``enforce_g1=True``, ``SMOOTH_*``
    handles are projected onto their exact G1 tangent direction.
    """
    contours = _parse_node_contours(nodes)
    types_list: list[int] = []
    coords_list: list[list[float]] = []

    for contour in contours:
        if enforce_g1:
            _project_contour_g1(contour)

        m = len(contour)
        p0 = contour[0].pos
        types_list.append(ElementType.MOVE_TO.value)
        coords_list.append([0.0, 0.0, 0.0, 0.0, p0[0], p0[1]])

        for idx in range(m):
            curr = contour[idx]
            nxt = contour[(idx + 1) % m]
            if curr.ntype in _CURVE_NODE_TYPES:
                c1x = curr.pos[0] + curr.h_out[0]
                c1y = curr.pos[1] + curr.h_out[1]
                c2x = nxt.pos[0] + nxt.h_in[0]
                c2y = nxt.pos[1] + nxt.h_in[1]
                types_list.append(ElementType.CURVE_TO.value)
                coords_list.append([c1x, c1y, c2x, c2y, nxt.pos[0], nxt.pos[1]])
            else:
                types_list.append(ElementType.LINE_TO.value)
                coords_list.append([0.0, 0.0, 0.0, 0.0, nxt.pos[0], nxt.pos[1]])

        types_list.append(ElementType.CLOSE.value)
        coords_list.append([0.0] * _COORD_DIM)

    types_list.append(ElementType.END.value)
    coords_list.append([0.0] * _COORD_DIM)

    return Outline(
        types=torch.tensor(types_list, dtype=torch.long),
        coords=torch.tensor(coords_list, dtype=torch.float32),
    )


def decode_node_outlines(
    types: Tensor,
    coords: Tensor,
    *,
    enforce_g1: bool = True,
) -> list[Outline]:
    """Decode batched node tensors ``(B, L)`` and ``(B, L, 6)`` to ``Outline`` list."""
    types_cpu = types.detach().cpu()
    coords_cpu = coords.detach().to(device="cpu", dtype=torch.float32)
    outlines: list[Outline] = []
    for row_types, row_coords in zip(types_cpu, coords_cpu, strict=True):
        glyph_types, glyph_coords = row_types, row_coords
        ends = (glyph_types == NodeType.END.value).nonzero().flatten()
        if ends.numel():
            end = int(ends[0]) + 1
            glyph_types, glyph_coords = glyph_types[:end], glyph_coords[:end]
        keep = glyph_types != NodeType.PAD.value
        node_outline = NodeOutline(glyph_types[keep], glyph_coords[keep])
        outlines.append(nodes_to_outline(node_outline, enforce_g1=enforce_g1))
    return outlines


def active_node_coord_mask(types: Tensor) -> Tensor:
    """Return ``(..., L, 6)`` boolean mask of active coordinates for node tokens.

    Vectorized and ``torch.compile(fullgraph=True)``-safe (no host syncs):
    - Slots ``0:2`` (``x, y``): active on all node tokens (``1..4``).
    - Slots ``4:6`` (``dx_out, dy_out``): active iff token ``i`` is ``*_CURVE``.
    - Slots ``2:4`` (``dx_in, dy_in``): active iff the cyclic predecessor node
      within the same contour (wrapping from the contour's last node back to its
      first node) is ``*_CURVE``.
    """
    orig_shape = types.shape
    seq_len = orig_shape[-1]
    flat = types.reshape(-1, seq_len)
    batch_size = flat.size(0)

    is_node = (flat >= NodeType.CORNER_LINE.value) & (
        flat <= NodeType.SMOOTH_CURVE.value
    )
    is_curve = (flat == NodeType.CORNER_CURVE.value) | (
        flat == NodeType.SMOOTH_CURVE.value
    )

    prev_is_node = F.pad(is_node[:, :-1], (1, 0), value=False)
    next_is_node = F.pad(is_node[:, 1:], (0, 1), value=False)
    is_start = is_node & ~prev_is_node
    is_end = is_node & ~next_is_node

    contour_id = is_start.to(torch.long).cumsum(dim=1) * is_node.to(torch.long)
    last_curve_table = torch.zeros(
        (batch_size, seq_len + 1), dtype=torch.long, device=types.device
    )
    last_curve_table.scatter_add_(
        1, contour_id, (is_end & is_curve).to(torch.long)
    )
    wrap_is_curve = last_curve_table.gather(1, contour_id).bool()
    shift_is_curve = F.pad(is_curve[:, :-1], (1, 0), value=False)
    prev_is_curve = torch.where(is_start, wrap_is_curve, shift_is_curve) & is_node

    mask = torch.stack(
        (is_node, is_node, prev_is_curve, prev_is_curve, is_curve, is_curve),
        dim=-1,
    )
    return mask.reshape(*orig_shape, _COORD_DIM)


class NodeOutlineEmbedding(nn.Module):
    """Drop-in node-token counterpart to ``torchfont.nn.OutlineEmbedding``."""

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.type_embedding = nn.Embedding(
            len(NodeType),
            embedding_dim,
            padding_idx=NodeType.PAD.value,
        )
        self.coord_projection = nn.Linear(_COORD_DIM, embedding_dim, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(len(NodeType) + _COORD_DIM)
        nn.init.uniform_(self.type_embedding.weight, -bound, bound)
        nn.init.uniform_(self.coord_projection.weight, -bound, bound)
        with torch.no_grad():
            self.type_embedding.weight[NodeType.PAD.value].zero_()

    def forward(self, types: Tensor, coords: Tensor) -> Tensor:  # ty: ignore[invalid-mutable-override]
        active_coords = torch.where(active_node_coord_mask(types), coords, 0.0)
        embedded = self.type_embedding(types) + self.coord_projection(active_coords)
        return torch.where(
            (types != NodeType.PAD.value).unsqueeze(-1), embedded, 0.0
        )


class NodeOutlineLoss(nn.Module):
    """Drop-in node-token counterpart to ``torchfont.nn.OutlineLoss``.

    Matches ``torchfont.nn.OutlineLoss`` reduction semantics: with
    ``reduction="none"`` (the default used by :class:`LitVAE`), type cross-entropy
    and active coordinate errors are **summed** within each outline so their scale
    matches the summed KL divergence term.
    """

    def __init__(
        self,
        *,
        coordinate_loss: str = "l1",
        type_weight: float = 1.0,
        coordinate_weight: float = 3.0,
        reduction: Literal["none", "mean", "sum"] = "none",
    ) -> None:
        super().__init__()
        if coordinate_loss not in {"l1", "l2", "smooth_l1"}:
            msg = f"Unsupported coordinate_loss: {coordinate_loss!r}"
            raise ValueError(msg)
        if reduction not in {"none", "mean", "sum"}:
            msg = f"Unsupported reduction: {reduction!r}"
            raise ValueError(msg)
        self.coordinate_loss = coordinate_loss
        self.type_weight = type_weight
        self.coordinate_weight = coordinate_weight
        self.reduction = reduction

    def forward(  # ty: ignore[invalid-mutable-override]
        self,
        type_logits: Tensor,
        coord_pred: Tensor,
        target_types: Tensor,
        target_coords: Tensor,
    ) -> Tensor:
        type_ce = F.cross_entropy(
            type_logits.transpose(1, 2),
            target_types,
            ignore_index=NodeType.PAD.value,
            reduction="none",
        )
        mask = active_node_coord_mask(target_types)
        if self.coordinate_loss == "l1":
            elem_err = (coord_pred - target_coords).abs()
        elif self.coordinate_loss == "l2":
            elem_err = (coord_pred - target_coords).square()
        else:
            elem_err = F.smooth_l1_loss(coord_pred, target_coords, reduction="none")
        masked_err = torch.where(mask, elem_err, 0.0)

        if self.reduction == "none":
            return (
                self.type_weight * type_ce.sum(dim=1)
                + self.coordinate_weight * masked_err.sum(dim=(1, 2))
            )
        if self.reduction == "sum":
            return (
                self.type_weight * type_ce.sum()
                + self.coordinate_weight * masked_err.sum()
            )
        type_count = (target_types != NodeType.PAD.value).sum().clamp_min(1)
        coord_count = mask.sum().clamp_min(1)
        return (
            self.type_weight * (type_ce.sum() / type_count)
            + self.coordinate_weight * (masked_err.sum() / coord_count)
        )


__all__ = [
    "NodeOutline",
    "NodeOutlineEmbedding",
    "NodeOutlineLoss",
    "NodeType",
    "Representation",
    "active_node_coord_mask",
    "decode_node_outlines",
    "nodes_to_outline",
    "outline_to_nodes",
]
