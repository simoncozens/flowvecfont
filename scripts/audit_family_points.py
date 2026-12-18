"""Audit normalized glyph element/point counts across families for LATIN_BASIC."""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import statistics
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import cast

from torchfont import CodepointData, ElementType, Outline
from torchfont import transforms as T
from torchfont.datasets import CodepointDataset

from flowvecfont.common.data import build_patterns
from flowvecfont.common.dataset_constants import resolve_codepoints

_ON_CURVE_VALUES = frozenset(
    {
        ElementType.MOVE_TO.value,
        ElementType.LINE_TO.value,
        ElementType.QUAD_TO.value,
        ElementType.CURVE_TO.value,
    }
)
_VAE_MAX_LEN = 256


def _build_norm_pipeline() -> T.Compose:
    return T.Compose(
        [
            T.LoadGlyph(location="default"),
            T.RemoveOverlaps(),
            T.QuadToCubic(merge_curves=True),
            T.NormalizeWinding(),
            T.NormalizeSubpathStartPoints(),
            T.NormalizeSubpathOrder(),
        ]
    )


def _count_points(outline: Outline) -> tuple[int, int, int]:
    """Return (num_elements, num_on_curve_points, num_total_points)."""
    types_list = outline.types.tolist()
    n_elem = 0
    n_on_curve = 0
    n_total = 0
    for t in types_list:
        if t == ElementType.END.value:
            n_elem += 1
            break
        if t == ElementType.PAD.value:
            continue
        n_elem += 1
        if t in _ON_CURVE_VALUES:
            n_on_curve += 1
            if t == ElementType.CURVE_TO.value:
                n_total += 3
            elif t == ElementType.QUAD_TO.value:
                n_total += 2
            else:
                n_total += 1
    return n_elem, n_on_curve, n_total


_WORKER_DATASET: CodepointDataset | None = None
_WORKER_ROOT: Path | None = None


def _audit_one_font_worker(args: tuple[int, list[int]]) -> dict[str, object]:
    fidx, sample_indices = args
    assert _WORKER_DATASET is not None  # noqa: S101
    assert _WORKER_ROOT is not None  # noqa: S101
    return _audit_one_font(_WORKER_DATASET, _WORKER_ROOT, fidx, sample_indices)
def _audit_one_font(
    dataset: CodepointDataset,
    root_resolved: Path,
    fidx: int,
    sample_indices: list[int],
) -> dict[str, object]:
    pipeline = _build_norm_pipeline()
    font_ref = dataset.font_classes[fidx]
    abs_path = Path(font_ref.path).resolve()
    try:
        rel_path = abs_path.relative_to(root_resolved)
    except ValueError:
        rel_path = Path(abs_path.name)
    family_dir = rel_path.parent.name

    elem_counts: list[int] = []
    on_curve_counts: list[int] = []
    total_pt_counts: list[int] = []
    errors = 0

    for idx in sample_indices:
        try:
            sample = cast("CodepointData[Outline]", pipeline(dataset[idx]))
            n_elem, n_on, n_tot = _count_points(sample.data)
            elem_counts.append(n_elem)
            on_curve_counts.append(n_on)
            total_pt_counts.append(n_tot)
        except Exception:  # noqa: BLE001
            errors += 1

    if elem_counts:
        sorted_e = sorted(elem_counts)
        p95_idx = min(len(sorted_e) - 1, int(0.95 * len(sorted_e)))
        mean_elem = statistics.fmean(elem_counts)
        p95_elem = sorted_e[p95_idx]
        max_elem = sorted_e[-1]
        mean_on = statistics.fmean(on_curve_counts)
        mean_tot = statistics.fmean(total_pt_counts)
        over_256 = sum(1 for c in elem_counts if c > _VAE_MAX_LEN)
    else:
        mean_elem = p95_elem = max_elem = mean_on = mean_tot = 0.0
        over_256 = 0

    return {
        "family_dir": family_dir,
        "font_path": rel_path.as_posix(),
        "num_glyphs": len(elem_counts),
        "errors": errors,
        "mean_elements": round(mean_elem, 2),
        "p95_elements": p95_elem,
        "max_elements": max_elem,
        "num_over_256": over_256,
        "mean_on_curve_pts": round(mean_on, 2),
        "mean_total_pts": round(mean_tot, 2),
    }


def run_audit(
    *,
    families_file: Path,
    fonts_root: Path,
    codepoint_set: str,
    output_dir: Path,
    workers: int,
    top_n: int,
) -> None:
    t0 = time.perf_counter()
    patterns = build_patterns(families_file=families_file)
    codepoints = resolve_codepoints(codepoint_set)
    assert codepoints is not None  # noqa: S101

    dataset = CodepointDataset(
        root=str(fonts_root),
        codepoints=codepoints,
        max_length=None,
        patterns=patterns,
    )
    num_fonts = len(dataset.font_classes)
    font_targets = dataset.font_targets.tolist()
    grouped: list[list[int]] = [[] for _ in range(num_fonts)]
    for idx, fidx in enumerate(font_targets):
        grouped[fidx].append(idx)

    print(  # noqa: T201
        f"Auditing {num_fonts} faces across {len(dataset)} glyphs "
        f"({codepoint_set}, {len(codepoints)} codepoints) with {workers} workers...",
        flush=True,
    )
    global _WORKER_DATASET, _WORKER_ROOT  # noqa: PLW0603
    _WORKER_DATASET = dataset
    _WORKER_ROOT = fonts_root.resolve()
    ctx = mp.get_context("fork")
    font_rows: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        for i, row in enumerate(
            pool.map(_audit_one_font_worker, enumerate(grouped), chunksize=16),
            start=1,
        ):
            font_rows.append(row)
            if i % 500 == 0 or i == num_fonts:
                print(  # noqa: T201
                    f"  [{i}/{num_fonts}] elapsed {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

    font_rows.sort(key=lambda r: float(r["mean_elements"]), reverse=True)

    # Aggregate per family
    by_fam: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in font_rows:
        by_fam[str(row["family_dir"])].append(row)

    family_rows: list[dict[str, object]] = []
    for fam, rows in by_fam.items():
        fam_means = [float(r["mean_elements"]) for r in rows]
        fam_on = [float(r["mean_on_curve_pts"]) for r in rows]
        fam_tot = [float(r["mean_total_pts"]) for r in rows]
        family_rows.append(
            {
                "family_dir": fam,
                "num_faces": len(rows),
                "min_glyphs": min(int(r["num_glyphs"]) for r in rows),
                "family_mean_elements": round(statistics.fmean(fam_means), 2),
                "max_face_mean_elements": round(max(fam_means), 2),
                "max_glyph_elements": max(int(r["max_elements"]) for r in rows),
                "total_over_256": sum(int(r["num_over_256"]) for r in rows),
                "family_mean_on_curve_pts": round(statistics.fmean(fam_on), 2),
                "family_mean_total_pts": round(statistics.fmean(fam_tot), 2),
            }
        )
    family_rows.sort(key=lambda r: float(r["max_face_mean_elements"]), reverse=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    fonts_csv = output_dir / "audit_latin_basic_fonts.csv"
    fams_csv = output_dir / "audit_latin_basic_families.csv"
    with fonts_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(font_rows[0].keys()))
        w.writeheader()
        w.writerows(font_rows)
    with fams_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(family_rows[0].keys()))
        w.writeheader()
        w.writerows(family_rows)

    all_means = sorted(float(r["mean_elements"]) for r in font_rows)
    n = len(all_means)

    def pct(p: float) -> float:
        return all_means[min(n - 1, int(p * n))]

    elapsed = time.perf_counter() - t0
    over_256_fams = sum(1 for r in family_rows if int(r["total_over_256"]) > 0)
    print(f"\nCompleted in {elapsed:.1f}s")  # noqa: T201
    print(  # noqa: T201
        f"Face mean_elements distribution (n={n}): "
        f"min={all_means[0]:.1f}, p50={pct(0.50):.1f}, p75={pct(0.75):.1f}, "
        f"p90={pct(0.90):.1f}, p95={pct(0.95):.1f}, p99={pct(0.99):.1f}, "
        f"max={all_means[-1]:.1f}"
    )
    print(  # noqa: T201
        f"Families with any glyph > 256 elements: {over_256_fams}/{len(family_rows)}"
    )
    print(f"\nTop {top_n} outlier families (by max face mean_elements):")  # noqa: T201
    print(  # noqa: T201
        f"{'family_dir':28s} {'faces':>5s} {'mean_el':>8s} {'max_f_el':>8s} "
        f"{'max_g_el':>8s} {'>256':>5s} {'on_pts':>7s} {'tot_pts':>8s}"
    )
    for row in family_rows[:top_n]:
        print(  # noqa: T201
            f"{row['family_dir']!s:28s} {int(row['num_faces']):5d} "
            f"{float(row['family_mean_elements']):8.2f} "
            f"{float(row['max_face_mean_elements']):8.2f} "
            f"{int(row['max_glyph_elements']):8d} "
            f"{int(row['total_over_256']):5d} "
            f"{float(row['family_mean_on_curve_pts']):7.2f} "
            f"{float(row['family_mean_total_pts']):8.2f}"
        )
    print(f"\nWrote {fonts_csv} and {fams_csv}")  # noqa: T201


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Audit normalized point/element counts for LATIN_BASIC across families."
        )
    )
    parser.add_argument(
        "--families-file",
        type=Path,
        default=Path("text_half_families.json"),
    )
    parser.add_argument(
        "--fonts-root",
        type=Path,
        default=Path("third_party/google/fonts"),
    )
    parser.add_argument("--codepoints", default="LATIN_BASIC")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--top", type=int, default=30)
    args = parser.parse_args()
    run_audit(
        families_file=args.families_file,
        fonts_root=args.fonts_root,
        codepoint_set=args.codepoints,
        output_dir=args.output_dir,
        workers=args.workers,
        top_n=args.top,
    )


if __name__ == "__main__":
    main()
