# ruff: noqa: INP001
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from fontTools.ttLib import TTFont
from matplotlib.patches import PathPatch
from torchfont import ElementType, FontRef, GlyphRef, Outline
from torchfont import transforms as T
from torchfont.transforms.functional import render_bitmap

from flowvecfont.common.evaluation import _outlines
from flowvecfont.common.visualization import _outline_path
from flowvecfont.generate import (
    OutlineStats,
    compute_chamfer,
    outline_to_svg_path,
    parse_codepoint,
    render_clean_svg,
)
from flowvecfont.vae.data import get_transform as get_vae_transform
from flowvecfont.vae.lit_module import LitVAE

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from flowvecfont.vae.model import VAE

ALPHA_TOL = 1e-6


@dataclass(frozen=True)
class LoadedGlyph:
    font_path: Path
    face_index: int
    codepoint: int
    glyph_name: str
    upem: int
    raw_len: int
    outline: Outline

    @property
    def label(self) -> str:
        ch = chr(self.codepoint)
        ch_display = (
            ch if ch.isprintable() and not ch.isspace() else f"U+{self.codepoint:04X}"
        )
        return f"{self.font_path.stem} '{ch_display}' (U+{self.codepoint:04X})"


@dataclass(frozen=True)
class DecodedStep:
    alpha: float
    outline: Outline
    stats: OutlineStats
    bitmap_ok: bool
    chamfer_a: float | None
    chamfer_b: float | None


def resolve_font_path(font_spec: Path, fonts_root: Path) -> Path:
    if font_spec.is_file():
        return font_spec
    candidate = fonts_root / font_spec
    if candidate.is_file():
        return candidate
    msg = f"Font file not found: {font_spec} (also checked {candidate})"
    raise FileNotFoundError(msg)


def load_glyph_outline(
    font_path: Path,
    codepoint: int,
    *,
    max_len: int = 256,
    face_index: int = 0,
) -> LoadedGlyph:
    with TTFont(font_path, fontNumber=face_index, lazy=True) as tt:
        cmap = tt.getBestCmap() or {}
        glyph_name = cmap.get(codepoint)
        if glyph_name is None:
            msg = f"Codepoint U+{codepoint:04X} not found in {font_path}"
            raise ValueError(msg)
        glyph_id = tt.getGlyphID(glyph_name)
        upem = int(getattr(tt["head"], "unitsPerEm", 1000))

    ref = GlyphRef(FontRef(font_path, face_index), glyph_id)
    raw_transform = T.Compose(
        [T.LoadGlyph(location="default"), T.QuadToCubic(merge_curves=True)]
    )
    eval_transform = get_vae_transform("eval", max_len)
    raw_outline = cast("Outline", raw_transform(ref))
    eval_outline = cast("Outline", eval_transform(ref))
    return LoadedGlyph(
        font_path=font_path,
        face_index=face_index,
        codepoint=codepoint,
        glyph_name=glyph_name,
        upem=upem,
        raw_len=raw_outline.num_elements,
        outline=eval_outline,
    )


def pad_outline(outline: Outline, max_len: int) -> tuple[Tensor, Tensor]:
    types = torch.full((1, max_len), ElementType.PAD.value, dtype=torch.long)
    coords = torch.zeros((1, max_len, 6), dtype=torch.float32)
    end = min(outline.num_elements, max_len)
    types[0, :end] = outline.types[:end]
    coords[0, :end] = outline.coords[:end]
    return types, coords


def build_alphas(*, alpha: float, steps: int | None) -> list[float]:
    if steps is None:
        return [0.0, alpha, 1.0]
    min_steps = 2
    if steps < min_steps:
        msg = f"--steps must be at least {min_steps}, got {steps}"
        raise ValueError(msg)
    return [i / (steps - 1) for i in range(steps)]


def interpolate_latents(
    mu_a: Tensor,
    mu_b: Tensor,
    alphas: Sequence[float],
) -> Tensor:
    weights = torch.tensor(alphas, dtype=mu_a.dtype, device=mu_a.device)
    view_shape = (len(alphas),) + (1,) * (mu_a.ndim - 1)
    w = weights.view(view_shape)
    return (1.0 - w) * mu_a + w * mu_b


def _check_bitmap_ok(outline: Outline, size: int = 128) -> bool:
    try:
        render_bitmap(outline, size=size, mode="fixed")
    except ValueError:
        return False
    return True


def _decode_batch(vae: VAE, latents: Tensor) -> list[Outline]:
    with torch.inference_mode():
        logits, pred_coords = vae.decoder(latents)
    return _outlines(logits.argmax(-1), pred_coords)


def _evaluate_step(
    alpha: float,
    outline: Outline,
    glyph_a: LoadedGlyph,
    glyph_b: LoadedGlyph,
    *,
    upem: int,
) -> DecodedStep:
    _, stats = outline_to_svg_path(outline, scale=float(upem))
    return DecodedStep(
        alpha=alpha,
        outline=outline,
        stats=stats,
        bitmap_ok=_check_bitmap_ok(outline),
        chamfer_a=compute_chamfer(outline, glyph_a.outline),
        chamfer_b=compute_chamfer(outline, glyph_b.outline),
    )


def _save_strip(
    glyph_a: LoadedGlyph,
    glyph_b: LoadedGlyph,
    steps: Sequence[DecodedStep],
    out_svg: Path,
    out_png: Path,
) -> None:
    gt_a_title = f"GT A\n{glyph_a.font_path.stem} U+{glyph_a.codepoint:04X}"
    gt_b_title = f"GT B\n{glyph_b.font_path.stem} U+{glyph_b.codepoint:04X}"
    panels: list[tuple[str, Outline, str]] = [(gt_a_title, glyph_a.outline, "#1f77b4")]
    for step in steps:
        status = "ok" if step.bitmap_ok and step.stats.valid else "INVALID"
        counts = f"{step.stats.num_contours}c/{step.stats.num_elements}e ({status})"
        if step.alpha == 0.0:
            header = f"VAE(A) t=0.00\n{counts}"
            color = "#222222"
        elif step.alpha == 1.0:
            header = f"VAE(B) t=1.00\n{counts}"
            color = "#222222"
        else:
            header = f"t={step.alpha:.2f}\n{counts}"
            color = "#d62728" if status == "INVALID" else "#111111"
        panels.append((header, step.outline, color))
    panels.append((gt_b_title, glyph_b.outline, "#1f77b4"))

    ncols = len(panels)
    fig, axes = plt.subplots(1, ncols, figsize=(ncols * 2.4, 3.0), squeeze=False)
    for idx, (title, outline, color) in enumerate(panels):
        ax = axes[0][idx]
        ax.set_xlim(-0.25, 1.25)
        ax.set_ylim(-0.35, 1.15)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#cccccc")
        ax.axhline(0.0, color="#dddddd", linewidth=0.7, zorder=0)
        ax.axvline(0.0, color="#eeeeee", linewidth=0.7, linestyle="--", zorder=0)
        path = _outline_path(outline)
        if path is not None:
            ax.add_patch(PathPatch(path, facecolor=color, edgecolor="none", zorder=1))
        ax.set_title(title, fontsize=8.5)

    fig.suptitle(
        f"VAE Latent Linear Interpolation: {glyph_a.label}  ->  {glyph_b.label}",
        fontsize=10.5,
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out_svg)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def _write_outputs(
    *,
    glyph_a: LoadedGlyph,
    glyph_b: LoadedGlyph,
    target_step: DecodedStep,
    decoded_steps: Sequence[DecodedStep],
    alpha: float,
    emit_all_steps: bool,
    upem: int,
    output_dir: Path,
    output_svg: Path | None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    gt_a_svg, _ = render_clean_svg(
        glyph_a.outline, upem=glyph_a.upem, title=f"GT A: {glyph_a.label}"
    )
    gt_b_svg, _ = render_clean_svg(
        glyph_b.outline, upem=glyph_b.upem, title=f"GT B: {glyph_b.label}"
    )
    recon_a_svg, _ = render_clean_svg(
        decoded_steps[0].outline, upem=glyph_a.upem, title=f"VAE(A): {glyph_a.label}"
    )
    recon_b_svg, _ = render_clean_svg(
        decoded_steps[-1].outline, upem=glyph_b.upem, title=f"VAE(B): {glyph_b.label}"
    )
    mid_svg, _ = render_clean_svg(
        target_step.outline,
        upem=upem,
        title=f"VAE Midpoint (t={alpha:.3f}): {glyph_a.label} <-> {glyph_b.label}",
    )

    (output_dir / "a_gt.svg").write_text(gt_a_svg, encoding="utf-8")
    (output_dir / "b_gt.svg").write_text(gt_b_svg, encoding="utf-8")
    (output_dir / "a_recon.svg").write_text(recon_a_svg, encoding="utf-8")
    (output_dir / "b_recon.svg").write_text(recon_b_svg, encoding="utf-8")
    (output_dir / "midpoint.svg").write_text(mid_svg, encoding="utf-8")
    if output_svg is not None:
        output_svg.parent.mkdir(parents=True, exist_ok=True)
        output_svg.write_text(mid_svg, encoding="utf-8")

    if emit_all_steps:
        for idx, step in enumerate(decoded_steps):
            title = (
                f"VAE Interp t={step.alpha:.3f}: {glyph_a.label} <-> {glyph_b.label}"
            )
            step_svg, _ = render_clean_svg(step.outline, upem=upem, title=title)
            (output_dir / f"step_{idx:02d}_t{step.alpha:.2f}.svg").write_text(
                step_svg, encoding="utf-8"
            )

    _save_strip(
        glyph_a,
        glyph_b,
        decoded_steps,
        output_dir / "strip.svg",
        output_dir / "strip.png",
    )


def _print_summary(
    *,
    glyph_a: LoadedGlyph,
    glyph_b: LoadedGlyph,
    latent_shape: tuple[int, ...],
    std_a: float,
    std_b: float,
    l2_dist: float,
    cos_sim: float,
    decoded_steps: Sequence[DecodedStep],
    output_dir: Path,
    output_svg: Path | None,
) -> None:
    print(  # noqa: T201
        f"A: {glyph_a.label} "
        f"(upem={glyph_a.upem}, len={glyph_a.outline.num_elements}, "
        f"post_std={std_a:.4f})"
    )
    print(  # noqa: T201
        f"B: {glyph_b.label} "
        f"(upem={glyph_b.upem}, len={glyph_b.outline.num_elements}, "
        f"post_std={std_b:.4f})"
    )
    print(  # noqa: T201
        f"Latent space: shape={latent_shape}  L2={l2_dist:.4f}  cos_sim={cos_sim:.4f}"
    )
    print("\nDecoded interpolation steps:")  # noqa: T201
    for step in decoded_steps:
        cd_a = f"{step.chamfer_a:.4f}" if step.chamfer_a is not None else "fail"
        cd_b = f"{step.chamfer_b:.4f}" if step.chamfer_b is not None else "fail"
        print(  # noqa: T201
            f"  t={step.alpha:5.2f} | valid={step.stats.valid!s:5s} "
            f"bitmap={step.bitmap_ok!s:5s} | "
            f"contours={step.stats.num_contours:2d} "
            f"elems={step.stats.num_elements:3d} | "
            f"CD(A)={cd_a}  CD(B)={cd_b}"
        )
    mid_path = output_svg or (output_dir / "midpoint.svg")
    print(f"\nWrote midpoint SVG to {mid_path}")  # noqa: T201
    print(f"Wrote strip & diagnostics to {output_dir}")  # noqa: T201


def run_interpolation(
    *,
    vae_checkpoint: Path,
    font_a: Path,
    codepoint_a: int,
    font_b: Path,
    codepoint_b: int,
    fonts_root: Path,
    output_dir: Path,
    output_svg: Path | None = None,
    face_index_a: int = 0,
    face_index_b: int = 0,
    alpha: float = 0.5,
    steps: int | None = None,
    upem: int = 1000,
    max_len: int | None = None,
) -> tuple[DecodedStep, list[DecodedStep]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lit_vae = LitVAE.load_from_checkpoint(
        vae_checkpoint, map_location="cpu", compile_model=False
    )
    vae = lit_vae.model.eval().to(device)
    effective_max_len = max_len if max_len is not None else vae.max_len

    path_a = resolve_font_path(font_a, fonts_root)
    path_b = resolve_font_path(font_b, fonts_root)
    glyph_a = load_glyph_outline(
        path_a, codepoint_a, max_len=effective_max_len, face_index=face_index_a
    )
    glyph_b = load_glyph_outline(
        path_b, codepoint_b, max_len=effective_max_len, face_index=face_index_b
    )

    for tag, glyph in (("A", glyph_a), ("B", glyph_b)):
        if glyph.raw_len > effective_max_len:
            print(  # noqa: T201
                f"WARNING: Input {tag} truncated from {glyph.raw_len} to "
                f"{glyph.outline.num_elements} elements (max_len={effective_max_len})"
            )

    types_a, coords_a = pad_outline(glyph_a.outline, effective_max_len)
    types_b, coords_b = pad_outline(glyph_b.outline, effective_max_len)
    types_pair = torch.cat([types_a, types_b], dim=0).to(device)
    coords_pair = torch.cat([coords_a, coords_b], dim=0).to(device)

    with torch.inference_mode():
        mu_pair, logvar_pair = vae.encoder(types_pair, coords_pair)

    mu_a, mu_b = mu_pair[0:1], mu_pair[1:2]
    std_a = float(torch.exp(0.5 * logvar_pair[0]).mean().item())
    std_b = float(torch.exp(0.5 * logvar_pair[1]).mean().item())
    l2_dist = float((mu_a - mu_b).norm().item())
    cos_sim = float(
        F.cosine_similarity(mu_a.flatten(1), mu_b.flatten(1), dim=-1).item()
    )

    strip_alphas = build_alphas(alpha=alpha, steps=steps)
    strip_outlines = _decode_batch(vae, interpolate_latents(mu_a, mu_b, strip_alphas))
    decoded_steps = [
        _evaluate_step(a, outline, glyph_a, glyph_b, upem=upem)
        for a, outline in zip(strip_alphas, strip_outlines, strict=True)
    ]

    target_step = next(
        (s for s in decoded_steps if abs(s.alpha - alpha) < ALPHA_TOL),
        None,
    )
    if target_step is None:
        target_outline = _decode_batch(vae, interpolate_latents(mu_a, mu_b, [alpha]))[0]
        target_step = _evaluate_step(alpha, target_outline, glyph_a, glyph_b, upem=upem)

    _write_outputs(
        glyph_a=glyph_a,
        glyph_b=glyph_b,
        target_step=target_step,
        decoded_steps=decoded_steps,
        alpha=alpha,
        emit_all_steps=steps is not None,
        upem=upem,
        output_dir=output_dir,
        output_svg=output_svg,
    )
    _print_summary(
        glyph_a=glyph_a,
        glyph_b=glyph_b,
        latent_shape=tuple(mu_a.shape[1:]),
        std_a=std_a,
        std_b=std_b,
        l2_dist=l2_dist,
        cos_sim=cos_sim,
        decoded_steps=decoded_steps,
        output_dir=output_dir,
        output_svg=output_svg,
    )
    return target_step, decoded_steps


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Encode two (font, codepoint) glyphs with the FlowVecFont VAE, "
            "linearly interpolate in latent space, and emit the decoded midpoint."
        )
    )
    parser.add_argument(
        "font_a",
        type=Path,
        help="Path to first font (direct or relative to --fonts-root)",
    )
    parser.add_argument(
        "codepoint_a",
        type=str,
        help="First character or codepoint (e.g. A, U+0041, 0x20B9)",
    )
    parser.add_argument(
        "font_b",
        type=Path,
        help="Path to second font (direct or relative to --fonts-root)",
    )
    parser.add_argument(
        "codepoint_b",
        type=str,
        help="Second character or codepoint (e.g. A, U+0041, 0x20B9)",
    )
    parser.add_argument(
        "--vae-checkpoint",
        type=Path,
        default=Path("lightning_logs/flowvecfont-vae/model.ckpt"),
        help="Path to LitVAE checkpoint",
    )
    parser.add_argument(
        "--fonts-root",
        type=Path,
        default=Path("third_party/google/fonts"),
        help="Fallback root directory for relative font paths",
    )
    parser.add_argument(
        "--face-index-a",
        type=int,
        default=0,
        help="Face index for font A (.ttc)",
    )
    parser.add_argument(
        "--face-index-b",
        type=int,
        default=0,
        help="Face index for font B (.ttc)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Linear interpolation weight (0=A, 0.5=midpoint, 1=B)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Optional number of evenly spaced steps in [0, 1] for a strip",
    )
    parser.add_argument(
        "--upem",
        type=int,
        default=1000,
        help="Units-per-em scale for the emitted midpoint SVG",
    )
    parser.add_argument(
        "--max-len",
        type=int,
        default=None,
        help="Override VAE max_len (defaults to checkpoint's max_len)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/vae-interpolate"),
        help="Directory for midpoint.svg, endpoint SVGs, and strip.png/svg",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional explicit path to also write the decoded midpoint SVG",
    )
    args = parser.parse_args()

    run_interpolation(
        vae_checkpoint=args.vae_checkpoint,
        font_a=args.font_a,
        codepoint_a=parse_codepoint(args.codepoint_a),
        font_b=args.font_b,
        codepoint_b=parse_codepoint(args.codepoint_b),
        fonts_root=args.fonts_root,
        output_dir=args.output_dir,
        output_svg=args.output,
        face_index_a=args.face_index_a,
        face_index_b=args.face_index_b,
        alpha=args.alpha,
        steps=args.steps,
        upem=args.upem,
        max_len=args.max_len,
    )


if __name__ == "__main__":
    main()
