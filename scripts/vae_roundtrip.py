from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import TYPE_CHECKING, cast

import matplotlib as mpl
import matplotlib.pyplot as plt
import torch
from matplotlib.patches import PathPatch
from torchfont import CodepointData, ElementType, Outline
from torchfont import transforms as T
from torchfont.datasets import CodepointDataset
from torchfont.transforms.functional import render_bitmap

from flowvecfont.common.alignment import measure_alignment_gap
from flowvecfont.common.data import PATTERNS
from flowvecfont.common.evaluation import outlines_from_tensors
from flowvecfont.common.nodes import NodeType, Representation, outline_to_nodes
from flowvecfont.common.visualization import _outline_path
from flowvecfont.generate import (
    compute_chamfer,
    default_glyph_name,
    outline_to_svg_path,
    read_font_upem,
    render_clean_svg,
    render_comparison_svg,
    render_glif,
)
from flowvecfont.vae.data import get_transform as get_vae_transform
from flowvecfont.vae.lit_module import LitVAE

if TYPE_CHECKING:
    from collections.abc import Sequence

from testfonts import TEST_FONTS
DEFAULT_FONTS = TEST_FONTS
# DEFAULT_FONTS = (
#     "ofl/akronim/Akronim-Regular.ttf",
#     "ofl/finlandica/Finlandica[wght].ttf",
#     "ofl/giveyouglory/GiveYouGlory.ttf",
#     "ofl/gwendolyn/Gwendolyn-Regular.ttf",
#     "ofl/hahmlet/Hahmlet[wght].ttf",
# )
DEFAULT_CHARS = ("H", "E", "m", "s")


def _pad_outline(
    outline: Outline,
    max_len: int,
    *,
    representation: Representation = "svg",
    smooth_tol_deg: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    if representation == "node":
        nodes = outline_to_nodes(
            outline, smooth_tol_deg=smooth_tol_deg, max_len=max_len
        )
        types = torch.full((1, max_len), NodeType.PAD.value, dtype=torch.long)
        coords = torch.zeros((1, max_len, 6), dtype=torch.float32)
        end = min(nodes.num_elements, max_len)
        types[0, :end] = nodes.types[:end]
        coords[0, :end] = nodes.coords[:end]
        return types, coords, end

    types = torch.full((1, max_len), ElementType.PAD.value, dtype=torch.long)
    coords = torch.zeros((1, max_len, 6), dtype=torch.float32)
    end = min(outline.num_elements, max_len)
    types[0, :end] = outline.types[:end]
    coords[0, :end] = outline.coords[:end]
    return types, coords, end


def _bitmap_l1(pred: Outline, target: Outline, size: int = 128) -> float | None:
    try:
        pred_img = (255 - render_bitmap(pred, size=size, mode="fixed")).float() / 255.0
        gt_img = (255 - render_bitmap(target, size=size, mode="fixed")).float() / 255.0
    except ValueError:
        return None
    return float((pred_img - gt_img).abs().mean().item())


def _save_overlay_grid(
    records: list[dict[str, object]],
    font_labels: Sequence[str],
    chars: Sequence[str],
    out_svg: Path,
    out_png: Path,
) -> None:
    nrows, ncols = len(font_labels), len(chars)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(ncols * 3.0, nrows * 3.2), squeeze=False
    )
    by_key = {(r["font_label"], r["char"]): r for r in records}
    for r_idx, flabel in enumerate(font_labels):
        for c_idx, ch in enumerate(chars):
            ax = axes[r_idx][c_idx]
            ax.set_xlim(-0.25, 1.25)
            ax.set_ylim(-0.35, 1.15)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#dddddd")
            ax.axhline(0.0, color="#dddddd", linewidth=0.7, zorder=0)
            ax.axvline(0.0, color="#eeeeee", linewidth=0.7, linestyle="--", zorder=0)

            rec = by_key.get((flabel, ch))
            if rec is None:
                ax.set_title(f"{ch} (missing)", fontsize=9)
                continue

            gt_path = _outline_path(cast("Outline", rec["gt_outline"]))
            pred_path = _outline_path(cast("Outline", rec["pred_outline"]))
            if gt_path is not None:
                ax.add_patch(
                    PathPatch(
                        gt_path,
                        facecolor=mpl.colors.to_rgba("#1f77b4", 0.35),
                        edgecolor="#1f77b4",
                        linewidth=1.0,
                        zorder=1,
                    )
                )
            if pred_path is not None:
                ax.add_patch(
                    PathPatch(
                        pred_path,
                        facecolor=mpl.colors.to_rgba("#ff7f0e", 0.35),
                        edgecolor="#ff7f0e",
                        linewidth=1.0,
                        zorder=2,
                    )
                )
            cd = rec["chamfer_distance"]
            cd_str = f"{cd:.4f}" if isinstance(cd, float) else "fail"
            ax.set_title(
                f"'{ch}' | CD={cd_str} | len {rec['gt_len']}->{rec['pred_len']}",
                fontsize=8.5,
            )
            if c_idx == 0:
                ax.set_ylabel(flabel, fontsize=9, fontweight="bold")

    fig.suptitle(
        "VAE Round-Trip Overlay: Ground Truth (blue) vs decode(encode(gt)) (orange)",
        fontsize=12,
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.975))
    fig.savefig(out_svg)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def _save_side_by_side_grid(
    records: list[dict[str, object]],
    font_labels: Sequence[str],
    chars: Sequence[str],
    out_svg: Path,
    out_png: Path,
) -> None:
    nrows, ncols = len(font_labels), len(chars) * 2
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(ncols * 2.1, nrows * 2.6), squeeze=False
    )
    by_key = {(r["font_label"], r["char"]): r for r in records}
    for r_idx, flabel in enumerate(font_labels):
        for c_idx, ch in enumerate(chars):
            rec = by_key.get((flabel, ch))
            for sub, (key, label) in enumerate(
                (("gt_outline", f"'{ch}' GT"), ("pred_outline", f"'{ch}' VAE"))
            ):
                ax = axes[r_idx][c_idx * 2 + sub]
                ax.set_xlim(-0.2, 1.2)
                ax.set_ylim(-0.35, 1.15)
                ax.set_aspect("equal", adjustable="box")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_color("#e0e0e0" if sub == 0 else "#cccccc")
                ax.axhline(0.0, color="#e5e5e5", linewidth=0.6, zorder=0)
                if rec is not None:
                    path = _outline_path(cast("Outline", rec[key]))
                    if path is not None:
                        ax.add_patch(
                            PathPatch(
                                path,
                                facecolor="#111111",
                                edgecolor="none",
                                zorder=1,
                            )
                        )
                if r_idx == 0:
                    ax.set_title(label, fontsize=9, fontweight="bold")
                if c_idx == 0 and sub == 0:
                    ax.set_ylabel(flabel, fontsize=9, fontweight="bold")

    fig.suptitle(
        "VAE Round-Trip Side-by-Side: Ground Truth vs decode(encode(gt))",
        fontsize=12,
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.975))
    fig.savefig(out_svg)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def run_roundtrip(
    *,
    vae_checkpoint: Path,
    fonts_root: Path,
    output_dir: Path,
    font_rel_paths: Sequence[str],
    chars: Sequence[str],
    max_len: int = 256,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lit_vae = LitVAE.load_from_checkpoint(
        vae_checkpoint, map_location="cpu", compile_model=False
    )
    vae = lit_vae.model.eval().to(device)
    rep: Representation = vae.representation
    pad_id = NodeType.PAD.value if rep == "node" else ElementType.PAD.value
    end_id = NodeType.END.value if rep == "node" else ElementType.END.value

    dataset = CodepointDataset(
        root=str(fonts_root), max_length=max_len, patterns=PATTERNS
    )
    font_classes = dataset.font_classes
    character_classes = dataset.character_classes
    font_targets = dataset.font_targets
    char_targets = dataset.character_targets
    root_resolved = fonts_root.resolve()

    rel_to_fidx: dict[str, int] = {}
    for fidx, fref in enumerate(font_classes):
        rel = Path(fref.path).resolve().relative_to(root_resolved).as_posix()
        rel_to_fidx[rel] = fidx

    char_to_cidx = {ch: idx for idx, ch in enumerate(character_classes)}
    eval_transform = get_vae_transform("eval", max_len, representation=rep)
    raw_transform = T.Compose(
        [T.LoadGlyph(location="default"), T.QuadToCubic(merge_curves=True)]
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("compare", "recon", "gt", "glif"):
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    records: list[dict[str, object]] = []
    csv_rows: list[dict[str, object]] = []
    font_labels: list[str] = []

    for rel_path in font_rel_paths:
        if rel_path not in rel_to_fidx:
            msg = f"Font not found in dataset: {rel_path}"
            raise ValueError(msg)
        fidx = rel_to_fidx[rel_path]
        font_abs = Path(font_classes[fidx].path)
        upem = read_font_upem(font_abs, font_classes[fidx].face_index)
        flabel = Path(rel_path).stem
        font_labels.append(flabel)
        font_mask = font_targets == fidx

        for ch in chars:
            cidx = char_to_cidx[ch]
            matches = (font_mask & (char_targets == cidx)).nonzero().flatten().tolist()
            if not matches:
                print(f"MISSING in dataset (likely >max_len={max_len}): {flabel} {ch!r}")  # noqa: T201
                continue
            ds_idx = matches[0]
            raw_sample = cast("CodepointData[Outline]", raw_transform(dataset[ds_idx]))
            gt_sample = cast("CodepointData[Outline]", eval_transform(dataset[ds_idx]))
            gt_outline = gt_sample.data

            types, coords, gt_tok_len = _pad_outline(
                gt_outline, max_len, representation=rep
            )
            with torch.inference_mode():
                logits, pred_coords, mu, logvar = vae(
                    types.to(device), coords.to(device)
                )
            pred_types = logits.argmax(-1)[0].cpu()
            pred_outline = outlines_from_tensors(
                logits.argmax(-1), pred_coords, representation=rep
            )[0]
            pred_ends = (pred_types == end_id).nonzero().flatten()
            pred_tok_len = (
                int(pred_ends[0]) + 1
                if pred_ends.numel()
                else int((pred_types != pad_id).sum().item())
            )

            # Metrics
            cd = compute_chamfer(pred_outline, gt_outline)
            l1 = _bitmap_l1(pred_outline, gt_outline)
            align_gap = measure_alignment_gap(
                gt_outline, pred_outline, slant_deg=gt_sample.slant
            )
            gt_types_pad = types[0]
            non_pad = gt_types_pad != pad_id
            type_acc = float(
                (pred_types[non_pad] == gt_types_pad[non_pad]).float().mean()
            )
            posterior_std = float(torch.exp(0.5 * logvar).mean().item())

            def _fmt_units(em_val: float | None, scale: float) -> str:
                return f"{em_val * scale:.2f}" if em_val is not None else ""

            cp = ord(ch)
            slug = f"{flabel}_{ch}_U{cp:04X}"
            title = f"{flabel} | '{ch}' (U+{cp:04X}) | VAE round-trip"
            gt_svg, _ = render_clean_svg(gt_outline, upem=upem, title=f"{title} GT")
            recon_svg, stats = render_clean_svg(
                pred_outline, upem=upem, title=f"{title} Recon"
            )
            comp_svg = render_comparison_svg(
                pred_outline, gt_outline, upem=upem, title=title
            )
            _, gt_stats = outline_to_svg_path(gt_outline, scale=float(upem))
            glif_xml = render_glif(
                pred_outline,
                codepoint=cp,
                glyph_name=default_glyph_name(cp),
                upem=upem,
                stats=stats,
            )

            (output_dir / "gt" / f"{slug}.svg").write_text(gt_svg, encoding="utf-8")
            (output_dir / "recon" / f"{slug}.svg").write_text(
                recon_svg, encoding="utf-8"
            )
            (output_dir / "compare" / f"{slug}.svg").write_text(
                comp_svg, encoding="utf-8"
            )
            (output_dir / "glif" / f"{slug}.glif").write_text(
                glif_xml, encoding="utf-8"
            )

            records.append(
                {
                    "font_label": flabel,
                    "char": ch,
                    "gt_outline": gt_outline,
                    "pred_outline": pred_outline,
                    "chamfer_distance": cd,
                    "gt_len": gt_tok_len,
                    "pred_len": pred_tok_len,
                    "align_gap": align_gap,
                    "upem": upem,
                }
            )
            csv_rows.append(
                {
                    "font": rel_path,
                    "char": ch,
                    "codepoint": f"U+{cp:04X}",
                    "upem": upem,
                    "raw_len": raw_sample.data.num_elements,
                    "gt_len": gt_tok_len,
                    "pred_len": pred_tok_len,
                    "gt_contours": gt_stats.num_contours,
                    "pred_contours": stats.num_contours,
                    "type_acc": f"{type_acc:.4f}",
                    "chamfer_distance": f"{cd:.6f}" if cd is not None else "",
                    "bitmap_l1": f"{l1:.6f}" if l1 is not None else "",
                    "posterior_mean_std": f"{posterior_std:.4f}",
                    "align_groups": align_gap.num_groups,
                    "align_mean_span_u": _fmt_units(align_gap.mean_span_em, upem),
                    "align_max_span_u": _fmt_units(align_gap.max_span_em, upem),
                    "align_x_max_span_u": _fmt_units(align_gap.x_max_span_em, upem),
                    "align_y_max_span_u": _fmt_units(align_gap.y_max_span_em, upem),
                    "align_max_gt_err_u": _fmt_units(align_gap.max_gt_err_em, upem),
                    "align_mean_span_1000": _fmt_units(align_gap.mean_span_em, 1000.0),
                    "align_max_span_1000": _fmt_units(align_gap.max_span_em, 1000.0),
                    "align_max_gt_err_1000": _fmt_units(align_gap.max_gt_err_em, 1000.0),
                }
            )

    _save_overlay_grid(
        records,
        font_labels,
        chars,
        output_dir / "overlay_grid.svg",
        output_dir / "overlay_grid.png",
    )
    _save_side_by_side_grid(
        records,
        font_labels,
        chars,
        output_dir / "side_by_side_grid.svg",
        output_dir / "side_by_side_grid.png",
    )

    csv_path = output_dir / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"Wrote {len(csv_rows)} round-trips to {output_dir}")  # noqa: T201
    for row in csv_rows:
        span_u = row["align_max_span_u"] or "-"
        span_1000 = row["align_max_span_1000"] or "-"
        gt_err_u = row["align_max_gt_err_u"] or "-"
        print(  # noqa: T201
            f"  {Path(str(row['font'])).stem:22s} '{row['char']}' (upem={row['upem']:4}) | "
            f"len {row['raw_len']}->{row['gt_len']}->{row['pred_len']} | "
            f"CD={row['chamfer_distance']} | L1={row['bitmap_l1']} | "
            f"align(n={row['align_groups']:2}): max_span={span_u}u ({span_1000}@1k) "
            f"max_gt_err={gt_err_u}u"
        )

    max_spans_u = sorted(
        float(r["align_max_span_u"]) for r in csv_rows if r["align_max_span_u"]
    )
    max_spans_1k = sorted(
        float(r["align_max_span_1000"]) for r in csv_rows if r["align_max_span_1000"]
    )
    mean_spans_1k = sorted(
        float(r["align_mean_span_1000"]) for r in csv_rows if r["align_mean_span_1000"]
    )
    max_gt_1k = sorted(
        float(r["align_max_gt_err_1000"]) for r in csv_rows if r["align_max_gt_err_1000"]
    )
    if max_spans_u:
        def _pct(vals: list[float], p: float) -> float:
            idx = min(len(vals) - 1, int(p * (len(vals) - 1)))
            return vals[idx]

        under_4_u = sum(v < 4.0 for v in max_spans_u)
        under_4_1k = sum(v < 4.0 for v in max_spans_1k)
        print("\nAlignment gap summary:")  # noqa: T201
        print(  # noqa: T201
            f"  Native font units  (n={len(max_spans_u)}): "
            f"max_span median={_pct(max_spans_u, 0.5):.2f}u  "
            f"p90={_pct(max_spans_u, 0.9):.2f}u  "
            f"max={max_spans_u[-1]:.2f}u  "
            f"(<4u: {under_4_u}/{len(max_spans_u)})"
        )
        print(  # noqa: T201
            f"  Normalized @1000   (n={len(max_spans_1k)}): "
            f"mean_span median={_pct(mean_spans_1k, 0.5):.2f}u  |  "
            f"max_span median={_pct(max_spans_1k, 0.5):.2f}u  "
            f"p90={_pct(max_spans_1k, 0.9):.2f}u  "
            f"max={max_spans_1k[-1]:.2f}u  "
            f"(<4u: {under_4_1k}/{len(max_spans_1k)})"
        )
        print(  # noqa: T201
            f"  GT drift   @1000   (n={len(max_gt_1k)}): "
            f"max_gt_err median={_pct(max_gt_1k, 0.5):.2f}u  "
            f"p90={_pct(max_gt_1k, 0.9):.2f}u  "
            f"max={max_gt_1k[-1]:.2f}u"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="VAE decode(encode(gt)) round-trip test")
    parser.add_argument(
        "--vae-checkpoint",
        type=Path,
        default=Path("lightning_logs/flowvecfont-vae/model.ckpt"),
    )
    parser.add_argument(
        "--fonts-root",
        type=Path,
        default=Path("third_party/google/fonts"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/vae-roundtrip"),
    )
    parser.add_argument(
        "--chars",
        nargs="+",
        default=list(DEFAULT_CHARS),
        help="Characters to evaluate in round-trip",
    )
    args = parser.parse_args()
    run_roundtrip(
        vae_checkpoint=args.vae_checkpoint,
        fonts_root=args.fonts_root,
        output_dir=args.output_dir,
        font_rel_paths=DEFAULT_FONTS,
        chars=args.chars,
    )


if __name__ == "__main__":
    main()
