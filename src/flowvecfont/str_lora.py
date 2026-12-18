from __future__ import annotations

import argparse
import csv
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import matplotlib as mpl
import matplotlib.pyplot as plt
import torch
from matplotlib.patches import PathPatch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from torchfont import CodepointData, ElementType, Outline
from torchfont.datasets import CodepointDataset
from torchfont.transforms.functional import render_bitmap

from flowvecfont.common.data import PATTERNS
from flowvecfont.common.evaluation import _outlines
from flowvecfont.common.visualization import _outline_path
from flowvecfont.flow.style_ref.lit_module import LitFlow as StrLitFlow
from flowvecfont.generate import (
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_MAX_LEN,
    DEFAULT_NUM_INFERENCE_STEPS,
    DEFAULT_SEED,
    compute_chamfer,
    default_glyph_name,
    parse_codepoint,
    read_font_upem,
    render_clean_svg,
    render_comparison_svg,
    render_glif,
)
from flowvecfont.lora import (
    ATTN_TARGET_SUFFIXES,
    FF_TARGET_SUFFIXES,
    inject_lora,
    lora_parameters,
    lora_state_dict,
    set_lora_enabled,
)
from flowvecfont.vae.data import get_transform as get_vae_transform

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from matplotlib.axes import Axes

type TargetModules = Literal["attn", "attn+ff"]

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class _EvalGlyph:
    char: str
    codepoint: int
    char_idx: int
    gt_outline: Outline | None


@dataclass(frozen=True)
class _StepEvalResult:
    step: int
    char: str
    outline: Outline
    chamfer: float | None
    bitmap_l1: float | None
    valid: bool


@dataclass(frozen=True)
class _EncodedFontPool:
    mu: Tensor
    logvar: Tensor
    char_ids: Tensor
    chars: tuple[str, ...]


def _parse_char_list(spec: str) -> list[int]:
    """Parse either a literal string of characters ('₹REs') or comma-separated specs."""
    stripped = spec.strip()
    if not stripped:
        return []
    if "," in stripped or stripped.upper().startswith(("U+", "0X")):
        return [parse_codepoint(part) for part in stripped.split(",") if part.strip()]
    return [ord(ch) for ch in stripped]


def _bitmap_l1(pred: Outline, target: Outline, size: int = 128) -> float | None:
    try:
        pred_img = (255 - render_bitmap(pred, size=size, mode="fixed")).float() / 255.0
        gt_img = (255 - render_bitmap(target, size=size, mode="fixed")).float() / 255.0
    except ValueError:
        return None
    return float((pred_img - gt_img).abs().mean().item())


def _enable_block_grad_checkpointing(flow_model: nn.Module) -> None:
    blocks = cast("nn.ModuleList", flow_model.blocks)
    for idx, block in enumerate(blocks):
        orig_forward = cast("Callable[..., Tensor]", block.forward)

        def make_wrapped(fn: Callable[..., Tensor]) -> Callable[..., Tensor]:
            def wrapped(tokens: Tensor, *, timestep: Tensor) -> Tensor:
                if torch.is_grad_enabled():
                    return cast(
                        "Tensor",
                        checkpoint(
                            lambda x, t: fn(x, timestep=t),
                            tokens,
                            timestep,
                            use_reentrant=False,
                        ),
                    )
                return fn(tokens, timestep=timestep)

            return wrapped

        blocks[idx].forward = make_wrapped(orig_forward)


def _resolve_font_idx(
    dataset: CodepointDataset, fonts_root: Path, font_spec: str
) -> tuple[int, Path, Path, int]:
    root_resolved = fonts_root.resolve()
    spec_path = Path(font_spec)
    font_classes = dataset.font_classes

    for fidx, fref in enumerate(font_classes):
        abs_path = Path(fref.path).resolve()
        try:
            rel_path = abs_path.relative_to(root_resolved)
        except ValueError:
            rel_path = Path(abs_path.name)
        if (
            font_spec in {rel_path.as_posix(), abs_path.name, abs_path.stem}
            or abs_path == spec_path.resolve()
        ):
            return fidx, abs_path, rel_path, fref.face_index

    msg = f"Font {font_spec!r} not found in Google Fonts dataset under {fonts_root}"
    raise ValueError(msg)


def _encode_font_glyphs(
    vae: nn.Module,
    dataset: CodepointDataset,
    indices: Sequence[int],
    *,
    max_len: int,
    device: torch.device,
    encode_batch_size: int = 128,
) -> _EncodedFontPool:
    transform = get_vae_transform("eval", max_len)
    character_classes = dataset.character_classes
    mus: list[Tensor] = []
    logvars: list[Tensor] = []
    char_ids_list: list[int] = []
    chars_list: list[str] = []

    with torch.inference_mode():
        for start in range(0, len(indices), encode_batch_size):
            chunk = indices[start : start + encode_batch_size]
            types = torch.full(
                (len(chunk), max_len), ElementType.PAD.value, dtype=torch.long
            )
            coords = torch.zeros((len(chunk), max_len, 6), dtype=torch.float32)
            for row, ds_idx in enumerate(chunk):
                sample = cast("CodepointData[Outline]", transform(dataset[ds_idx]))
                outline = sample.data
                end = min(outline.num_elements, max_len)
                types[row, :end] = outline.types[:end]
                coords[row, :end] = outline.coords[:end]
                char_ids_list.append(sample.character_idx)
                chars_list.append(character_classes[sample.character_idx])

            mu, logvar = cast("Any", vae).encoder(types.to(device), coords.to(device))
            mus.append(mu.float())
            logvars.append(logvar.float())

    return _EncodedFontPool(
        mu=torch.cat(mus, dim=0),
        logvar=torch.cat(logvars, dim=0),
        char_ids=torch.tensor(char_ids_list, dtype=torch.long, device=device),
        chars=tuple(chars_list),
    )


def _select_eval_ref_latents(
    pool: _EncodedFontPool,
    *,
    num_references: int,
    ref_chars: str,
    seed: int,
) -> tuple[Tensor, tuple[str, ...]]:
    char_to_pos = {ch: idx for idx, ch in enumerate(pool.chars)}
    chosen: list[int] = []
    for ch in ref_chars:
        if len(chosen) >= num_references:
            break
        if ch in char_to_pos and char_to_pos[ch] not in chosen:
            chosen.append(char_to_pos[ch])

    remaining = [i for i in range(len(pool.chars)) if i not in chosen]
    gen = torch.Generator().manual_seed(seed)
    if len(chosen) < num_references:
        need = num_references - len(chosen)
        if len(remaining) >= need:
            perm = torch.randperm(len(remaining), generator=gen)[:need].tolist()
            chosen.extend(remaining[p] for p in perm)
        else:
            chosen.extend(remaining)
            still = num_references - len(chosen)
            draws = torch.randint(len(pool.chars), (still,), generator=gen).tolist()
            chosen.extend(draws)

    chosen_idx = torch.tensor(chosen[:num_references], dtype=torch.long)
    ref_latents = pool.mu[chosen_idx.to(pool.mu.device)]
    ref_labels = tuple(pool.chars[i] for i in chosen[:num_references])
    return ref_latents, ref_labels


def _sample_training_batch(
    pool: _EncodedFontPool,
    *,
    batch_size: int,
    num_references: int,
    uncond_prob: float,
    use_posterior_mean: bool,
    generator: torch.Generator,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    n_glyphs = pool.mu.size(0)
    device = pool.mu.device
    target_idx = torch.randint(
        n_glyphs, (batch_size,), generator=generator, device=device
    )

    if n_glyphs > num_references:
        # Sample num_references indices per row excluding target_idx
        raw = torch.randint(
            n_glyphs - 1,
            (batch_size, num_references),
            generator=generator,
            device=device,
        )
        ref_idx = raw + (raw >= target_idx.unsqueeze(1)).long()
    else:
        ref_idx = torch.randint(
            n_glyphs,
            (batch_size, num_references),
            generator=generator,
            device=device,
        )

    mu_t = pool.mu[target_idx]
    if use_posterior_mean:
        target_latents = mu_t
    else:
        logvar_t = pool.logvar[target_idx]
        eps = torch.randn(
            mu_t.shape, generator=generator, device=device, dtype=mu_t.dtype
        )
        target_latents = mu_t + eps * torch.exp(0.5 * logvar_t)
    style_refs = pool.mu[ref_idx]
    char_ids = pool.char_ids[target_idx]

    if uncond_prob > 0.0:
        drop = (
            torch.rand((batch_size,), generator=generator, device=device) < uncond_prob
        )
    else:
        drop = torch.zeros(batch_size, dtype=torch.bool, device=device)
    return target_latents, style_refs, char_ids, drop


@torch.no_grad()
def _evaluate_step(
    model: StrLitFlow,
    eval_glyphs: Sequence[_EvalGlyph],
    ref_latents: Tensor,
    *,
    step: int,
    num_inference_steps: int,
    guidance_scale: float,
    cfg_min_sigma: float,
    seed: int,
    device: torch.device,
) -> list[_StepEvalResult]:
    batch_size = len(eval_glyphs)
    style_refs = ref_latents.unsqueeze(0).expand(batch_size, -1, -1, -1)
    char_ids = torch.tensor(
        [g.char_idx for g in eval_glyphs], dtype=torch.long, device=device
    )
    gen = torch.Generator(device=device).manual_seed(seed)

    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda",
    ):
        latents = model.sample_latents(
            style_refs,
            char_ids,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            cfg_min_sigma=cfg_min_sigma,
            generator=gen,
        )
    logits, pred_coords = model.vae.decoder(latents.float())
    outlines = _outlines(logits.argmax(-1), pred_coords)

    results: list[_StepEvalResult] = []
    for glyph, outline in zip(eval_glyphs, outlines, strict=True):
        cd = (
            compute_chamfer(outline, glyph.gt_outline)
            if glyph.gt_outline is not None
            else None
        )
        l1 = (
            _bitmap_l1(outline, glyph.gt_outline)
            if glyph.gt_outline is not None
            else None
        )
        valid = _outline_path(outline) is not None
        results.append(
            _StepEvalResult(
                step=step,
                char=glyph.char,
                outline=outline,
                chamfer=cd,
                bitmap_l1=l1,
                valid=valid,
            )
        )
    return results


def _save_side_by_side_grid(
    eval_glyphs: Sequence[_EvalGlyph],
    steps: Sequence[int],
    results_by_step: dict[int, list[_StepEvalResult]],
    *,
    font_label: str,
    ref_labels: Sequence[str],
    output_dir: Path,
) -> None:
    nrows = len(eval_glyphs)
    ncols = 1 + len(steps)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(ncols * 2.4, nrows * 2.6), squeeze=False
    )
    for r, glyph in enumerate(eval_glyphs):
        ax0 = axes[r][0]
        _style_axis(ax0)
        gt_path = (
            _outline_path(glyph.gt_outline) if glyph.gt_outline is not None else None
        )
        if gt_path is not None:
            ax0.add_patch(PathPatch(gt_path, facecolor="#111111", edgecolor="none"))
        else:
            ax0.text(0.5, 0.4, "no GT", ha="center", va="center", color="#999999")
        if r == 0:
            ax0.set_title("Ground Truth", fontsize=9.5, fontweight="bold")
        ax0.set_ylabel(f"'{glyph.char}' (U+{glyph.codepoint:04X})", fontsize=9)

        for c, step in enumerate(steps, start=1):
            ax = axes[r][c]
            _style_axis(ax)
            res = results_by_step[step][r]
            pred_path = _outline_path(res.outline)
            if pred_path is not None:
                ax.add_patch(
                    PathPatch(pred_path, facecolor="#111111", edgecolor="none")
                )
            cd_str = f"CD={res.chamfer:.4f}" if res.chamfer is not None else ""
            if r == 0:
                header = "Zero-shot (0)" if step == 0 else f"LoRA step {step}"
                ax.set_title(f"{header}\n{cd_str}" if cd_str else header, fontsize=9)
            elif cd_str:
                ax.set_title(cd_str, fontsize=8.5)

    refs_txt = " ".join(ref_labels)
    fig.suptitle(
        f"STR-XL LoRA Progression: {font_label}  (refs: {refs_txt})",
        fontsize=11,
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(output_dir / "progress_grid.svg")
    fig.savefig(output_dir / "progress_grid.png", dpi=200)
    plt.close(fig)


def _save_overlay_grid(
    eval_glyphs: Sequence[_EvalGlyph],
    steps: Sequence[int],
    results_by_step: dict[int, list[_StepEvalResult]],
    *,
    font_label: str,
    output_dir: Path,
) -> None:
    nrows = len(eval_glyphs)
    fig, axes = plt.subplots(
        nrows, len(steps), figsize=(len(steps) * 2.6, nrows * 2.8), squeeze=False
    )
    for r, glyph in enumerate(eval_glyphs):
        gt_path = (
            _outline_path(glyph.gt_outline) if glyph.gt_outline is not None else None
        )
        for c, step in enumerate(steps):
            ax = axes[r][c]
            _style_axis(ax)
            res = results_by_step[step][r]
            pred_path = _outline_path(res.outline)
            if gt_path is not None:
                ax.add_patch(
                    PathPatch(
                        gt_path,
                        facecolor=mpl.colors.to_rgba("#1f77b4", 0.35),
                        edgecolor="#1f77b4",
                        linewidth=1.0,
                    )
                )
            if pred_path is not None:
                ax.add_patch(
                    PathPatch(
                        pred_path,
                        facecolor=mpl.colors.to_rgba("#ff7f0e", 0.35),
                        edgecolor="#ff7f0e",
                        linewidth=1.0,
                    )
                )
            cd_str = f"CD={res.chamfer:.4f}" if res.chamfer is not None else "no GT"
            ax.set_title(f"Step {step} | {cd_str}" if r == 0 else cd_str, fontsize=8.5)
            if c == 0:
                ax.set_ylabel(f"'{glyph.char}' (U+{glyph.codepoint:04X})", fontsize=9)

    fig.suptitle(
        f"STR-XL LoRA Overlay (GT blue vs pred orange): {font_label}",
        fontsize=11,
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(output_dir / "overlay_grid.svg")
    fig.savefig(output_dir / "overlay_grid.png", dpi=200)
    plt.close(fig)


def _save_progress_grids(
    eval_glyphs: Sequence[_EvalGlyph],
    steps: Sequence[int],
    results_by_step: dict[int, list[_StepEvalResult]],
    *,
    font_label: str,
    ref_labels: Sequence[str],
    output_dir: Path,
) -> None:
    _save_side_by_side_grid(
        eval_glyphs,
        steps,
        results_by_step,
        font_label=font_label,
        ref_labels=ref_labels,
        output_dir=output_dir,
    )
    _save_overlay_grid(
        eval_glyphs,
        steps,
        results_by_step,
        font_label=font_label,
        output_dir=output_dir,
    )


def _style_axis(ax: Axes) -> None:
    ax.set_xlim(-0.25, 1.25)
    ax.set_ylim(-0.35, 1.15)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#dddddd")
    ax.axhline(0.0, color="#e0e0e0", linewidth=0.7, zorder=0)
    ax.axvline(0.0, color="#eeeeee", linewidth=0.7, linestyle="--", zorder=0)


def _export_final_glyphs(
    eval_glyphs: Sequence[_EvalGlyph],
    results: Sequence[_StepEvalResult],
    *,
    upem: int,
    font_label: str,
    step: int,
    output_dir: Path,
) -> None:
    for sub in ("svg", "compare", "glif"):
        (output_dir / sub).mkdir(parents=True, exist_ok=True)
    for glyph, res in zip(eval_glyphs, results, strict=True):
        gname = default_glyph_name(glyph.codepoint)
        slug = f"{font_label}_{gname}"
        title = (
            f"{font_label} | '{glyph.char}' (U+{glyph.codepoint:04X}) | LoRA s{step}"
        )
        clean_svg, stats = render_clean_svg(res.outline, upem=upem, title=title)
        comp_svg = render_comparison_svg(
            res.outline, glyph.gt_outline, upem=upem, title=title
        )
        glif_xml = render_glif(
            res.outline,
            codepoint=glyph.codepoint,
            glyph_name=gname,
            upem=upem,
            stats=stats,
        )
        (output_dir / "svg" / f"{slug}.svg").write_text(clean_svg, encoding="utf-8")
        (output_dir / "compare" / f"{slug}.svg").write_text(comp_svg, encoding="utf-8")
        (output_dir / "glif" / f"{slug}.glif").write_text(glif_xml, encoding="utf-8")


def _prepare_font_splits(
    dataset: CodepointDataset,
    *,
    fidx: int,
    holdout_chars: str,
) -> tuple[list[int], list[_EvalGlyph]]:
    character_classes = dataset.character_classes
    char_to_idx = {ch: idx for idx, ch in enumerate(character_classes)}
    holdout_cps = _parse_char_list(holdout_chars)

    all_font_indices = (dataset.font_targets == fidx).nonzero().flatten().tolist()
    char_targets_list = dataset.character_targets.tolist()
    font_char_to_dsidx = {char_targets_list[i]: i for i in all_font_indices}
    eval_transform = get_vae_transform("eval", DEFAULT_MAX_LEN)

    holdout_cidx_set: set[int] = set()
    eval_glyphs: list[_EvalGlyph] = []
    for cp in holdout_cps:
        ch = chr(cp)
        if ch not in char_to_idx:
            LOGGER.warning("Skipping U+%04X (%r): not in dataset vocab", cp, ch)
            continue
        cidx = char_to_idx[ch]
        holdout_cidx_set.add(cidx)
        gt_outline: Outline | None = None
        if cidx in font_char_to_dsidx:
            gt_sample = cast(
                "CodepointData[Outline]",
                eval_transform(dataset[font_char_to_dsidx[cidx]]),
            )
            gt_outline = gt_sample.data
        eval_glyphs.append(
            _EvalGlyph(char=ch, codepoint=cp, char_idx=cidx, gt_outline=gt_outline)
        )

    train_indices = [
        i for i in all_font_indices if char_targets_list[i] not in holdout_cidx_set
    ]
    return train_indices, eval_glyphs


def _format_metric_rows(
    step: int, results: Sequence[_StepEvalResult], train_loss: float | None
) -> list[dict[str, object]]:
    loss_str = f"{train_loss:.6f}" if train_loss is not None else ""
    return [
        {
            "step": step,
            "char": r.char,
            "valid": r.valid,
            "chamfer_distance": f"{r.chamfer:.6f}" if r.chamfer is not None else "",
            "bitmap_l1": f"{r.bitmap_l1:.6f}" if r.bitmap_l1 is not None else "",
            "train_loss": loss_str,
        }
        for r in results
    ]


def _make_cosine_scheduler(
    optimizer: torch.optim.Optimizer, steps: int
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = min(20, max(1, steps // 10))

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        progress = (current_step - warmup_steps) / max(1, steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _update_ema(
    ema_params: list[Tensor], params: Sequence[nn.Parameter], decay: float, step: int
) -> None:
    effective_decay = min(decay, (1.0 + step) / (10.0 + step))
    with torch.no_grad():
        for ema_p, p in zip(ema_params, params, strict=True):
            ema_p.lerp_(p.detach(), 1.0 - effective_decay)


def _swap_params(params: Sequence[nn.Parameter], backup: list[Tensor]) -> None:
    with torch.no_grad():
        for p, b in zip(params, backup, strict=True):
            tmp = p.detach().clone()
            p.copy_(b)
            b.copy_(tmp)


def _run_train_step(
    model: StrLitFlow,
    pool: _EncodedFontPool,
    *,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    trainable: Sequence[nn.Parameter],
    flow_dtype: torch.dtype,
    device: torch.device,
    batch_size: int,
    uncond_prob: float,
    use_posterior_mean: bool,
    generator: torch.Generator,
) -> float:
    model.model.train()
    data, style_refs, char_ids, drop = _sample_training_batch(
        pool,
        batch_size=batch_size,
        num_references=model.num_references,
        uncond_prob=uncond_prob,
        use_posterior_mean=use_posterior_mean,
        generator=generator,
    )
    noise = torch.randn(
        data.shape, generator=generator, device=device, dtype=data.dtype
    )
    sigma = torch.rand(
        (batch_size, 1, 1), generator=generator, device=device, dtype=data.dtype
    )
    noisy_data = torch.lerp(data, noise, sigma)

    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda",
    ):
        pred_v = model.model(
            noisy_data.to(flow_dtype),
            sigma.flatten() * model.num_train_timesteps,
            style_refs.to(flow_dtype),
            char_ids,
            drop_condition=drop,
        )
        loss = torch.nn.functional.mse_loss(pred_v.float(), noise - data)

    loss.backward()
    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
    optimizer.step()
    scheduler.step()
    return float(loss.item())


def _train_lora_loop(
    model: StrLitFlow,
    pool: _EncodedFontPool,
    eval_glyphs: Sequence[_EvalGlyph],
    ref_latents: Tensor,
    *,
    trainable: list[nn.Parameter],
    flow_dtype: torch.dtype,
    device: torch.device,
    steps: int,
    eval_every: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    ema_decay: float,
    uncond_prob: float,
    use_posterior_mean: bool,
    guidance_scale: float,
    cfg_min_sigma: float,
    num_inference_steps: int,
    seed: int,
) -> tuple[list[int], dict[int, list[_StepEvalResult]], list[dict[str, object]]]:
    eval_steps: list[int] = []
    results_by_step: dict[int, list[_StepEvalResult]] = {}
    metric_rows: list[dict[str, object]] = []
    ema_params = (
        [p.detach().clone() for p in trainable] if ema_decay > 0.0 else None
    )

    def record_eval(step: int, train_loss: float | None) -> None:
        model.model.eval()
        use_ema = ema_params is not None and step > 0
        if use_ema and ema_params is not None:
            _swap_params(trainable, ema_params)
        try:
            res_list = _evaluate_step(
                model,
                eval_glyphs,
                ref_latents,
                step=step,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                cfg_min_sigma=cfg_min_sigma,
                seed=seed,
                device=device,
            )
        finally:
            if use_ema and ema_params is not None:
                _swap_params(trainable, ema_params)
        eval_steps.append(step)
        results_by_step[step] = res_list
        cds = [r.chamfer for r in res_list if r.chamfer is not None]
        l1s = [r.bitmap_l1 for r in res_list if r.bitmap_l1 is not None]
        mean_cd = sum(cds) / len(cds) if cds else float("nan")
        mean_l1 = sum(l1s) / len(l1s) if l1s else float("nan")
        loss_str = f"{train_loss:.4f}" if train_loss is not None else "-"
        per_char = " ".join(
            f"{r.char}:{r.chamfer:.4f}" if r.chamfer is not None else f"{r.char}:-"
            for r in res_list
        )
        LOGGER.info(
            "Step %4d | loss=%s | held-out mean CD=%.4f | mean L1=%.4f | %s",
            step,
            loss_str,
            mean_cd,
            mean_l1,
            per_char,
        )
        metric_rows.extend(_format_metric_rows(step, res_list, train_loss))

    set_lora_enabled(model.model, enabled=False)
    record_eval(0, None)
    set_lora_enabled(model.model, enabled=True)

    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    scheduler = _make_cosine_scheduler(optimizer, steps)
    train_gen = torch.Generator(device=device).manual_seed(seed + 1)
    t_train = time.perf_counter()
    running_loss = 0.0
    running_count = 0

    for step in range(1, steps + 1):
        step_loss = _run_train_step(
            model,
            pool,
            optimizer=optimizer,
            scheduler=scheduler,
            trainable=trainable,
            flow_dtype=flow_dtype,
            device=device,
            batch_size=batch_size,
            uncond_prob=uncond_prob,
            use_posterior_mean=use_posterior_mean,
            generator=train_gen,
        )
        if ema_params is not None:
            _update_ema(ema_params, trainable, ema_decay, step)

        running_loss += step_loss
        running_count += 1

        if step % eval_every == 0 or step == steps:
            avg_loss = running_loss / max(running_count, 1)
            running_loss = 0.0
            running_count = 0
            record_eval(step, avg_loss)

    if ema_params is not None:
        _swap_params(trainable, ema_params)

    elapsed = time.perf_counter() - t_train
    peak_gb = (
        torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
    )
    LOGGER.info(
        "Training done: %d steps in %.1fs (%.2f steps/s, peak VRAM=%.2f GB)",
        steps,
        elapsed,
        steps / max(elapsed, 1e-6),
        peak_gb,
    )
    return eval_steps, results_by_step, metric_rows


def run_str_lora(
    *,
    checkpoint_path: Path,
    font_spec: str,
    output_dir: Path,
    fonts_root: Path = Path("third_party/google/fonts"),
    holdout_chars: str = "₹REms",
    ref_chars: str = "HOan",
    rank: int = 16,
    alpha: float = 16.0,
    dropout: float = 0.0,
    target_modules: TargetModules = "attn",
    steps: int = 300,
    eval_every: int = 100,
    batch_size: int = 16,
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    ema_decay: float = 0.98,
    uncond_prob: float = 0.1,
    use_posterior_mean: bool = False,
    guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
    cfg_min_sigma: float = 0.0,
    num_inference_steps: int = DEFAULT_NUM_INFERENCE_STEPS,
    grad_checkpointing: bool = True,
    seed: int = DEFAULT_SEED,
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed)

    LOGGER.info("Loading CodepointDataset from %s...", fonts_root)
    dataset = CodepointDataset(
        root=str(fonts_root), max_length=DEFAULT_MAX_LEN, patterns=PATTERNS
    )
    fidx, font_abs, font_rel, face_index = _resolve_font_idx(
        dataset, fonts_root, font_spec
    )
    font_label = font_rel.stem
    upem = read_font_upem(font_abs, face_index)
    train_indices, eval_glyphs = _prepare_font_splits(
        dataset, fidx=fidx, holdout_chars=holdout_chars
    )
    LOGGER.info(
        "Font=%s (upem=%d) | train_glyphs=%d | held-out eval=%d (%s)",
        font_rel.as_posix(),
        upem,
        len(train_indices),
        len(eval_glyphs),
        "".join(g.char for g in eval_glyphs),
    )

    LOGGER.info("Loading STR checkpoint %s...", checkpoint_path)
    model = StrLitFlow.load_from_checkpoint(
        checkpoint_path, map_location="cpu", compile_model=False
    )
    model.eval()
    model.vae.to(device=device, dtype=torch.float32)

    t_enc = time.perf_counter()
    pool = _encode_font_glyphs(
        model.vae, dataset, train_indices, max_len=DEFAULT_MAX_LEN, device=device
    )
    LOGGER.info(
        "Encoded %d training glyphs in %.2fs",
        len(train_indices),
        time.perf_counter() - t_enc,
    )

    ref_latents, ref_labels = _select_eval_ref_latents(
        pool, num_references=model.num_references, ref_chars=ref_chars, seed=seed
    )
    LOGGER.info("Evaluation style refs: %s", ", ".join(ref_labels))

    flow_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model.model.to(device=device, dtype=flow_dtype)
    suffixes = (
        ATTN_TARGET_SUFFIXES
        if target_modules == "attn"
        else (*ATTN_TARGET_SUFFIXES, *FF_TARGET_SUFFIXES)
    )
    replaced = inject_lora(
        model.model, target_suffixes=suffixes, rank=rank, alpha=alpha, dropout=dropout
    )
    if grad_checkpointing:
        _enable_block_grad_checkpointing(model.model)

    trainable = lora_parameters(model.model)
    LOGGER.info(
        "Injected LoRA (rank=%d, alpha=%g, targets=%s): %d layers, %.2fM params",
        rank,
        alpha,
        target_modules,
        len(replaced),
        sum(p.numel() for p in trainable) / 1e6,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    eval_steps, results_by_step, metric_rows = _train_lora_loop(
        model,
        pool,
        eval_glyphs,
        ref_latents,
        trainable=trainable,
        flow_dtype=flow_dtype,
        device=device,
        steps=steps,
        eval_every=eval_every,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        ema_decay=ema_decay,
        uncond_prob=uncond_prob,
        use_posterior_mean=use_posterior_mean,
        guidance_scale=guidance_scale,
        cfg_min_sigma=cfg_min_sigma,
        num_inference_steps=num_inference_steps,
        seed=seed,
    )

    adapter_path = output_dir / "lora_adapter.pt"
    torch.save(
        {
            "font": font_rel.as_posix(),
            "rank": rank,
            "alpha": alpha,
            "target_modules": target_modules,
            "steps": steps,
            "ref_labels": ref_labels,
            "state_dict": lora_state_dict(model.model),
        },
        adapter_path,
    )
    _save_progress_grids(
        eval_glyphs,
        eval_steps,
        results_by_step,
        font_label=font_label,
        ref_labels=ref_labels,
        output_dir=output_dir,
    )
    _export_final_glyphs(
        eval_glyphs,
        results_by_step[steps],
        upem=upem,
        font_label=font_label,
        step=steps,
        output_dir=output_dir,
    )
    metrics_path = output_dir / "eval_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "step",
                "char",
                "valid",
                "chamfer_distance",
                "bitmap_l1",
                "train_loss",
            ),
        )
        writer.writeheader()
        writer.writerows(metric_rows)

    LOGGER.info("Saved adapter -> %s", adapter_path)
    LOGGER.info("Saved grids & metrics -> %s", output_dir)
    return output_dir


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Per-font many-shot LoRA fine-tuning for FlowVecFont STR.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("lightning_logs/flowvecfont-str-xl/model.ckpt"),
        help="Path to pretrained STR checkpoint.",
    )
    parser.add_argument(
        "--font",
        required=True,
        help="Font path relative to Google Fonts root (or filename/stem).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for LoRA adapter, progression grids, SVGs, GLIFs, and CSV.",
    )
    parser.add_argument(
        "--fonts-root",
        type=Path,
        default=Path("third_party/google/fonts"),
    )
    parser.add_argument(
        "--holdout-chars",
        default="₹REms",
        help="Characters held out from LoRA training and evaluated across steps.",
    )
    parser.add_argument(
        "--ref-chars",
        default="HOan",
        help="Preferred style reference characters (from non-held-out glyphs).",
    )
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--target-modules",
        choices=("attn", "attn+ff"),
        default="attn",
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=0.98,
        help="EMA decay for LoRA weights (0 to disable).",
    )
    parser.add_argument("--uncond-prob", type=float, default=0.1)
    parser.add_argument(
        "--use-posterior-mean",
        action="store_true",
        help="Train on deterministic VAE mean (mu) instead of sampling logvar.",
    )
    parser.add_argument("--guidance-scale", type=float, default=DEFAULT_GUIDANCE_SCALE)
    parser.add_argument(
        "--cfg-min-sigma",
        type=float,
        default=0.0,
        help=(
            "Disable classifier-free guidance once noise level sigma drops "
            "below this threshold in [0, 1] (e.g. 0.2 disables CFG on the "
            "final 20%% low-noise steps)."
        ),
    )
    parser.add_argument(
        "--num-inference-steps", type=int, default=DEFAULT_NUM_INFERENCE_STEPS
    )
    parser.add_argument(
        "--no-grad-checkpointing",
        action="store_true",
        help="Disable gradient checkpointing on DiT blocks.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = _build_parser()
    args = parser.parse_args(argv)
    run_str_lora(
        checkpoint_path=args.checkpoint,
        font_spec=args.font,
        output_dir=args.output_dir,
        fonts_root=args.fonts_root,
        holdout_chars=args.holdout_chars,
        ref_chars=args.ref_chars,
        rank=args.rank,
        alpha=args.alpha,
        dropout=args.dropout,
        target_modules=args.target_modules,
        steps=args.steps,
        eval_every=args.eval_every,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        ema_decay=args.ema_decay,
        uncond_prob=args.uncond_prob,
        use_posterior_mean=args.use_posterior_mean,
        guidance_scale=args.guidance_scale,
        cfg_min_sigma=args.cfg_min_sigma,
        num_inference_steps=args.num_inference_steps,
        grad_checkpointing=not args.no_grad_checkpointing,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
