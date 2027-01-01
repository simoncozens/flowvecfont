from __future__ import annotations

import itertools
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any, cast

import fontquant
import numpy as np
import torch
import yaml
from torchfont import FontRef
from torchfont.datasets import CodepointDataset

from flowvecfont.common.fontquant_data import (
    AxisSampledLoadGlyph,
    FontQuantCache,
    FontQuantEntry,
    build_family_mapping,
    font_rel_key,
    font_variation_axes,
    measure_font_grid,
    read_is_italic,
    split_indices_by_family,
)
from flowvecfont.common.geometry import contour_signed_areas
from flowvecfont.flow.cls.data import (
    FamilyMetricsSample,
    GoogleFontsDataModule,
)
from flowvecfont.flow.cls.lit_module import LitFlow as ClsLitFlow
from flowvecfont.flow.cls.model import MetricEmbedding

GF_ROOT = Path(__file__).resolve().parents[1] / "third_party" / "google" / "fonts"
HAS_GF = (GF_ROOT / "ofl" / "roboto" / "Roboto[wdth,wght].ttf").is_file()


def _outline_total_abs_area(outline: Any) -> float:  # noqa: ANN401
    return sum(abs(a) for a in contour_signed_areas(outline))


class TestFontQuantData(unittest.TestCase):
    def test_2d_dlinear_interpolation_nan_and_roundtrip(self) -> None:
        # f(wdth, wght) = 0.001 * wdth + 0.0005 * wght
        wdth_stops = (75.0, 100.0, 125.0)
        wght_stops = (100.0, 500.0, 900.0)
        grid = np.array(
            [
                [0.001 * wd + 0.0005 * wg for wg in wght_stops]
                for wd in wdth_stops
            ],
            dtype=np.float32,
        )
        grid_with_nan = grid.copy()
        grid_with_nan[0, 0] = np.nan

        entry = FontQuantEntry(
            axes=("wdth", "wght"),
            stops=(wdth_stops, wght_stops),
            metrics={
                "appearance/weight": grid,
                "parametric/XOPQ": grid_with_nan,
            },
        )

        # Exact interior point
        vals, mask = entry.lookup(
            {"wdth": 87.5, "wght": 300.0},
            ("appearance/weight", "parametric/XOPQ", "missing/metric"),
        )
        self.assertEqual(mask.tolist(), [True, True, False])
        expected = 0.001 * 87.5 + 0.0005 * 300.0
        self.assertAlmostEqual(float(vals[0]), expected, places=5)
        self.assertTrue(np.isfinite(vals[1]))
        self.assertEqual(float(vals[2]), 0.0)

        # Clamping outside range
        vals_lo, _ = entry.lookup({"wdth": 50.0, "wght": 50.0}, ("appearance/weight",))
        self.assertAlmostEqual(float(vals_lo[0]), float(grid[0, 0]), places=5)

        # Save / load round-trip and stats
        cache = FontQuantCache(
            entries={"ofl/demo/Demo[wdth,wght].ttf": entry},
            sample_axes=("wdth", "wght"),
            metric_names=("appearance/weight", "parametric/XOPQ"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "cache.json"
            cache.save(cache_path)
            loaded = FontQuantCache.load(cache_path)
            self.assertEqual(loaded.sample_axes, ("wdth", "wght"))
            vals2, mask2 = loaded.lookup(
                "ofl/demo/Demo[wdth,wght].ttf",
                {"wdth": 112.5, "wght": 700.0},
                ("appearance/weight",),
            )
            self.assertTrue(bool(mask2[0]))
            self.assertAlmostEqual(
                float(vals2[0]), 0.001 * 112.5 + 0.0005 * 700.0, places=5
            )
            stats = loaded.compute_metric_stats(("appearance/weight",))
            mean, std = stats["appearance/weight"]
            self.assertAlmostEqual(mean, float(grid.mean()), places=5)
            self.assertGreater(std, 0.0)

    @unittest.skipUnless(HAS_GF, "Google Fonts submodule not present")
    def test_static_family_grouping_and_weight_ordering(self) -> None:
        abhaya_dir = GF_ROOT / "ofl" / "abhayalibre"
        abeezee_dir = GF_ROOT / "ofl" / "abeezee"
        abhaya_files = sorted(abhaya_dir.glob("*.ttf"))
        abeezee_files = sorted(abeezee_dir.glob("*.ttf"))
        self.assertGreaterEqual(len(abhaya_files), 5)
        self.assertEqual(len(abeezee_files), 2)

        self.assertFalse(read_is_italic(abeezee_dir / "ABeeZee-Regular.ttf"))
        self.assertTrue(read_is_italic(abeezee_dir / "ABeeZee-Italic.ttf"))

        refs = [FontRef(str(p), 0) for p in (*abhaya_files, *abeezee_files)]

        # Default split_italic=True: all AbhayaLibre share 1 family;
        # ABeeZee Regular and Italic get separate families.
        mapping_split = build_family_mapping(refs, root=GF_ROOT, split_italic=True)
        abhaya_fams = {
            mapping_split.font_to_family[i] for i in range(len(abhaya_files))
        }
        self.assertEqual(len(abhaya_fams), 1)
        abeezee_fams = [
            mapping_split.font_to_family[len(abhaya_files) + j] for j in range(2)
        ]
        self.assertNotEqual(abeezee_fams[0], abeezee_fams[1])
        self.assertEqual(mapping_split.num_families, 3)

        # split_italic=False: ABeeZee Regular and Italic merge into 1 family.
        mapping_merged = build_family_mapping(refs, root=GF_ROOT, split_italic=False)
        self.assertEqual(mapping_merged.num_families, 2)

        # Measure AbhayaLibre static weights: same family ID, strictly rising weight
        ordered_names = [
            "AbhayaLibre-Regular.ttf",
            "AbhayaLibre-Medium.ttf",
            "AbhayaLibre-SemiBold.ttf",
            "AbhayaLibre-Bold.ttf",
            "AbhayaLibre-ExtraBold.ttf",
        ]
        weights: list[float] = []
        for fname in ordered_names:
            entry = measure_font_grid(
                abhaya_dir / fname,
                sample_axes=("wght",),
                metric_names=("appearance/weight",),
            )
            self.assertEqual(entry.axes, ())
            val, mask = entry.lookup(None, ("appearance/weight",))
            self.assertTrue(bool(mask[0]))
            weights.append(float(val[0]))
        for lo, hi in itertools.pairwise(weights):
            self.assertLess(lo, hi)

    @unittest.skipUnless(HAS_GF, "Google Fonts submodule not present")
    def test_family_split_prevents_static_sibling_leakage(self) -> None:
        ds = CodepointDataset(
            root=GF_ROOT,
            codepoints=[ord("A"), ord("H"), ord("O"), ord("a"), ord("n")],
            patterns=(
                "ofl/abhayalibre/*.ttf",
                "ofl/abeezee/*.ttf",
                "ofl/agdasima/*.ttf",
                "ofl/akatab/*.ttf",
                "ofl/almarai/*.ttf",
            ),
        )
        mapping = build_family_mapping(ds.font_classes, root=GF_ROOT, split_italic=True)
        splits = split_indices_by_family(
            ds,
            mapping,
            font_test_split=0.35,
            char_test_split=0.0,
            val_split=0.1,
            test_split=0.1,
            seed=42,
        )
        font_to_fam = torch.tensor(mapping.font_to_family, dtype=torch.long)
        all_fams = font_to_fam[ds.font_targets]
        seen_fams = set(all_fams[splits["train"]].tolist())
        unseen_fams = set(all_fams[splits["ufsc"]].tolist())
        self.assertTrue(seen_fams)
        self.assertTrue(unseen_fams)
        self.assertTrue(seen_fams.isdisjoint(unseen_fams))

    @unittest.skipUnless(HAS_GF, "Google Fonts submodule not present")
    def test_vf_axis_restricted_sampling_outline_and_fontquant_accuracy(self) -> None:
        roboto_path = GF_ROOT / "ofl" / "roboto" / "Roboto[wdth,wght].ttf"
        inter_path = GF_ROOT / "ofl" / "inter" / "Inter[opsz,wght].ttf"
        roboto_axes = {
            tag: (mn, df, mx) for tag, mn, df, mx in font_variation_axes(roboto_path)
        }
        inter_axes = {
            tag: (mn, df, mx) for tag, mn, df, mx in font_variation_axes(inter_path)
        }
        self.assertIn("wdth", roboto_axes)
        self.assertIn("wght", roboto_axes)
        self.assertIn("opsz", inter_axes)
        self.assertIn("wght", inter_axes)

        ds = CodepointDataset(
            root=GF_ROOT,
            codepoints=[ord("H")],
            patterns=(
                "ofl/roboto/Roboto\\[wdth,wght\\].ttf",
                "ofl/inter/Inter\\[opsz,wght\\].ttf",
            ),
        )
        self.assertEqual(len(ds), 2)
        samples_by_name = {
            Path(ds[i].ref.font.path).name: ds[i] for i in range(len(ds))
        }
        roboto_sample = samples_by_name["Roboto[wdth,wght].ttf"]
        inter_sample = samples_by_name["Inter[opsz,wght].ttf"]

        # 1) Weight-only sampling: wght varies, wdth and opsz MUST remain pinned
        loader_wght = AxisSampledLoadGlyph(sample_axes=("wght",), mode="random")
        gen = torch.Generator().manual_seed(123)
        roboto_wghts: list[float] = []
        inter_wghts: list[float] = []
        for _ in range(8):
            r_data = loader_wght(roboto_sample, generator=gen)
            i_data = loader_wght(inter_sample, generator=gen)
            self.assertAlmostEqual(
                r_data.location["wdth"], roboto_axes["wdth"][1], places=4
            )
            self.assertAlmostEqual(
                i_data.location["opsz"], inter_axes["opsz"][1], places=4
            )
            roboto_wghts.append(r_data.location["wght"])
            inter_wghts.append(i_data.location["wght"])
        self.assertGreater(max(roboto_wghts) - min(roboto_wghts), 100.0)
        self.assertGreater(max(inter_wghts) - min(inter_wghts), 100.0)

        # 2) Outline geometry actually changes across wght locations
        light_data = loader_wght(
            roboto_sample,
            location={"wght": 100.0, "wdth": roboto_axes["wdth"][1]},
        )
        bold_data = loader_wght(
            roboto_sample,
            location={"wght": 900.0, "wdth": roboto_axes["wdth"][1]},
        )
        self.assertGreater(
            _outline_total_abs_area(bold_data.data),
            _outline_total_abs_area(light_data.data) * 2.0,
        )

        # 3) Weight+width sampling: both wght and wdth vary on Roboto, opsz still pinned
        loader_ww = AxisSampledLoadGlyph(sample_axes=("wght", "wdth"), mode="random")
        roboto_wdths = [
            loader_ww(roboto_sample, generator=gen).location["wdth"] for _ in range(8)
        ]
        self.assertGreater(max(roboto_wdths) - min(roboto_wdths), 5.0)
        self.assertAlmostEqual(
            loader_ww(inter_sample, generator=gen).location["opsz"],
            inter_axes["opsz"][1],
            places=4,
        )

        # 4) Precomputed wght grid matches live fontquant at random wght location
        entry = measure_font_grid(
            roboto_path,
            sample_axes=("wght",),
            num_stops=9,
            metric_names=("appearance/weight", "appearance/width"),
        )
        self.assertEqual(entry.axes, ("wght",))
        sample_loc = {"wght": 635.0, "wdth": roboto_axes["wdth"][1]}
        interp_vals, mask = entry.lookup(
            sample_loc, ("appearance/weight", "appearance/width")
        )
        self.assertEqual(mask.tolist(), [True, True])
        live = fontquant.rust_run(str(roboto_path), location=sample_loc)
        self.assertAlmostEqual(
            float(interp_vals[0]), float(live["appearance/weight"]), delta=0.002
        )

    @unittest.skipUnless(HAS_GF, "Google Fonts submodule not present")
    def test_datamodule_family_metrics_end_to_end_and_dropout(self) -> None:
        abhaya_dir = GF_ROOT / "ofl" / "abhayalibre"
        roboto_vf = GF_ROOT / "ofl" / "roboto" / "Roboto[wdth,wght].ttf"
        ttf_paths = [*sorted(abhaya_dir.glob("*.ttf")), roboto_vf]

        entries = {
            font_rel_key(p, root=GF_ROOT): measure_font_grid(
                p,
                sample_axes=("wght",),
                num_stops=5,
                metric_names=("appearance/weight",),
            )
            for p in ttf_paths
        }
        cache = FontQuantCache(
            entries=entries,
            sample_axes=("wght",),
            metric_names=("appearance/weight",),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "subset_cache.json"
            cache.save(cache_path)

            # Missing sampled axis in cache must raise ValueError
            with self.assertRaises(ValueError):
                GoogleFontsDataModule(
                    root=str(GF_ROOT),
                    families="abhayalibre",
                    codepoints=[ord("H"), ord("O")],
                    conditioning_mode="family_metrics",
                    sample_axes=("wght", "wdth"),
                    metric_names=("appearance/weight",),
                    fontquant_cache=cache_path,
                    font_test_split=0.0,
                    char_test_split=0.0,
                    val_split=0.1,
                    test_split=0.1,
                    batch_size=4,
                    num_workers=0,
                )

            dm = GoogleFontsDataModule(
                root=str(GF_ROOT),
                max_len=128,
                batch_size=4,
                num_workers=0,
                val_split=0.2,
                test_split=0.1,
                font_test_split=0.0,
                char_test_split=0.0,
                uncond_prob=0.0,
                family_drop_prob=0.0,
                representation="node",
                families=[
                    "abhayalibre",
                    "ofl/roboto/Roboto\\[wdth,wght\\].ttf",
                ],
                codepoints=[ord("H"), ord("O"), ord("a"), ord("n")],
                conditioning_mode="family_metrics",
                sample_axes=("wght",),
                metric_names=("appearance/weight",),
                fontquant_cache=cache_path,
            )
            # 5 static AbhayaLibre TTFs -> 1 family; + 1 Roboto VF = 2 families
            self.assertEqual(dm.num_fonts, 6)
            self.assertEqual(dm.num_families, 2)
            self.assertEqual(dm.num_metrics, 1)

            # Verify DataLoader batch tuple structure & shapes
            batch = next(iter(dm.train_dataloader()))
            self.assertEqual(len(batch), 9)
            (
                types_b,
                coords_b,
                family_ids,
                char_ids,
                metrics,
                metrics_mask,
                xg,
                yg,
                tan,
            ) = batch
            self.assertEqual(tuple(types_b.shape), (4, 128))
            self.assertEqual(tuple(coords_b.shape), (4, 128, 6))
            self.assertEqual(tuple(family_ids.shape), (4,))
            self.assertEqual(tuple(char_ids.shape), (4,))
            self.assertEqual(tuple(metrics.shape), (4, 1))
            self.assertEqual(tuple(metrics_mask.shape), (4, 1))
            self.assertEqual(tuple(xg.shape), (4, 128))
            self.assertEqual(tuple(yg.shape), (4, 128))
            self.assertEqual(tuple(tan.shape), (4,))
            min_weight = 0.05
            self.assertTrue(bool(metrics_mask.all()))
            self.assertTrue(bool((metrics > min_weight).all()))
            self.assertTrue(bool((family_ids >= 0).all()))

            # Inspect raw dataset items for VF randomness & static family sharing
            train_ds = cast("Any", dm.train_dataset.dataset)
            roboto_indices = [
                idx
                for idx in range(len(train_ds))
                if Path(
                    train_ds.font_classes[int(train_ds.font_targets[idx])].path
                ).name
                == "Roboto[wdth,wght].ttf"
            ]
            self.assertTrue(roboto_indices)
            draws: list[FamilyMetricsSample] = [
                train_ds[roboto_indices[0]] for _ in range(6)
            ]
            draw_weights = [float(d.metrics[0]) for d in draws]
            self.assertGreater(max(draw_weights) - min(draw_weights), 0.05)
            # Roboto wdth must stay pinned to default 100.0 on every draw
            for d in draws:
                self.assertAlmostEqual(d.sample.location["wdth"], 100.0, places=4)

            # Verify family_drop_prob=1.0 drops ONLY family_id, keeping char & metrics
            dm_fdrop = GoogleFontsDataModule(
                root=str(GF_ROOT),
                max_len=128,
                batch_size=4,
                num_workers=0,
                val_split=0.2,
                test_split=0.1,
                font_test_split=0.0,
                char_test_split=0.0,
                uncond_prob=0.0,
                family_drop_prob=1.0,
                representation="node",
                families="abhayalibre",
                codepoints=[ord("H"), ord("O"), ord("a"), ord("n")],
                conditioning_mode="family_metrics",
                sample_axes=("wght",),
                metric_names=("appearance/weight",),
                fontquant_cache=cache_path,
            )
            fdrop_batch = next(iter(dm_fdrop.train_dataloader()))
            self.assertTrue(bool((fdrop_batch[2] == -1).all()))
            self.assertTrue(bool((fdrop_batch[3] >= 0).all()))
            self.assertTrue(bool(fdrop_batch[5].all()))
            self.assertTrue(bool((fdrop_batch[4] > min_weight).all()))

            # Verify uncond_prob=1.0 drops family_id, char_id, and metrics together
            dm_uncond = GoogleFontsDataModule(
                root=str(GF_ROOT),
                max_len=128,
                batch_size=4,
                num_workers=0,
                val_split=0.2,
                test_split=0.1,
                font_test_split=0.0,
                char_test_split=0.0,
                uncond_prob=1.0,
                family_drop_prob=0.0,
                representation="node",
                families="abhayalibre",
                codepoints=[ord("H"), ord("O"), ord("a"), ord("n")],
                conditioning_mode="family_metrics",
                sample_axes=("wght",),
                metric_names=("appearance/weight",),
                fontquant_cache=cache_path,
            )
            uncond_batch = next(iter(dm_uncond.train_dataloader()))
            self.assertTrue(bool((uncond_batch[2] == -1).all()))
            self.assertTrue(bool((uncond_batch[3] == -1).all()))
            self.assertFalse(bool(uncond_batch[5].any()))
            self.assertEqual(float(uncond_batch[4].abs().sum().item()), 0.0)

    def test_metric_embedding_masking_and_legacy_flow(self) -> None:
        emb = MetricEmbedding(
            2, 32, metric_means=[0.25, 0.55], metric_stds=[0.08, 0.10]
        )
        # Masked entries must ignore arbitrary/non-finite underlying values
        m1 = torch.tensor([[0.25, 0.55], [100.0, float("nan")]], dtype=torch.float32)
        m2 = torch.tensor([[0.25, 0.55], [-99.0, 42.0]], dtype=torch.float32)
        mask = torch.tensor([[True, True], [False, False]], dtype=torch.bool)
        out1 = emb(m1, mask, dtype=torch.float32)
        out2 = emb(m2, mask, dtype=torch.float32)
        self.assertTrue(torch.allclose(out1, out2))
        self.assertFalse(torch.allclose(out1[0], out1[1]))

        vae_cfg: dict[str, object] = {
            "d_model": 32,
            "nhead": 2,
            "dim_feedforward": 64,
            "num_layers": 2,
            "max_len": 16,
            "num_latent_tokens": 4,
            "latent_dim": 8,
            "representation": "node",
        }
        # Legacy num_metrics=0 has no metric_embedding
        legacy = ClsLitFlow(
            vae_checkpoint=vae_cfg,
            d_model=32,
            nhead=2,
            dim_feedforward=64,
            num_layers=2,
            num_fonts=5,
            num_characters=7,
            compile_model=False,
        )
        self.assertIsNone(legacy.model.metric_embedding)

    def test_litflow_family_metrics_train_val_and_cfg(self) -> None:
        vae_cfg: dict[str, object] = {
            "d_model": 32,
            "nhead": 2,
            "dim_feedforward": 64,
            "num_layers": 2,
            "max_len": 16,
            "num_latent_tokens": 4,
            "latent_dim": 8,
            "representation": "node",
        }
        model = ClsLitFlow(
            vae_checkpoint=vae_cfg,
            d_model=32,
            nhead=2,
            dim_feedforward=64,
            num_layers=2,
            num_fonts=4,
            num_characters=7,
            num_metrics=2,
            metric_names=["appearance/weight", "appearance/width"],
            metric_means=[0.25, 0.55],
            metric_stds=[0.08, 0.10],
            compile_model=False,
            align_loss_weight=0.5,
            align_min_t=0.0,
        )
        self.assertIsNotNone(model.model.metric_embedding)

        # Build a 9-tuple FamilyMetricsClsBatch with normal, family-dropped, and uncond
        bsz, seq_len = 3, 16
        types_b = torch.zeros((bsz, seq_len), dtype=torch.long)
        types_b[:, 0] = 1
        types_b[:, 1] = 1
        types_b[:, 2] = 1
        types_b[:, 3] = 5
        types_b[:, 4] = 6
        coords_b = torch.zeros((bsz, seq_len, 6), dtype=torch.float32)
        coords_b[:, 1, 0] = 0.5
        coords_b[:, 2, 0] = 0.5
        coords_b[:, 2, 1] = 0.6
        family_ids = torch.tensor([1, -1, -1], dtype=torch.long)
        char_ids = torch.tensor([2, 3, -1], dtype=torch.long)
        metrics_b = torch.tensor(
            [[0.30, 0.55], [0.18, 0.50], [0.0, 0.0]], dtype=torch.float32
        )
        mask_b = torch.tensor(
            [[True, True], [True, True], [False, False]], dtype=torch.bool
        )
        xg = torch.zeros((bsz, seq_len), dtype=torch.long)
        xg[0, 1:3] = 1
        yg = torch.zeros((bsz, seq_len), dtype=torch.long)
        tan = torch.zeros(bsz, dtype=torch.float32)
        batch = (
            types_b,
            coords_b,
            family_ids,
            char_ids,
            metrics_b,
            mask_b,
            xg,
            yg,
            tan,
        )

        # DiT uses AdaLN-Zero + zero-init projection, so step 0 has zero grad
        # into condition embeddings; break symmetry to verify metric grad flow.
        with torch.no_grad():
            model.model.projection.weight.fill_(0.1)
            model.model.norm_out.linear.weight.fill_(0.05)
            for block in model.model.blocks:
                cast("Any", block).norm1.linear.weight.fill_(0.05)

        loss = model.training_step(batch, 0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        assert model.model.metric_embedding is not None  # noqa: S101
        self.assertTrue(
            any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in model.model.metric_embedding.parameters()
            )
        )
        self.assertTrue(all(p.grad is None for p in model.vae.parameters()))

        # Sampling with different metrics produces different latents under CFG
        model.eval()
        with torch.no_grad():
            val_out = model.validation_step(batch, 0)
        self.assertIsNotNone(val_out)

        fids = torch.tensor([1, 1], dtype=torch.long)
        cids = torch.tensor([2, 2], dtype=torch.long)
        g1 = torch.Generator().manual_seed(7)
        g2 = torch.Generator().manual_seed(7)
        z_light = model.sample_latents(
            fids,
            cids,
            metrics=torch.tensor([[0.10, 0.50], [0.10, 0.50]]),
            num_inference_steps=4,
            guidance_scale=3.0,
            generator=g1,
        )
        z_bold = model.sample_latents(
            fids,
            cids,
            metrics=torch.tensor([[0.45, 0.50], [0.45, 0.50]]),
            num_inference_steps=4,
            guidance_scale=3.0,
            generator=g2,
        )
        self.assertFalse(torch.allclose(z_light, z_bold))

        # Metric count mismatch guard
        fake_trainer = types.SimpleNamespace(
            datamodule=types.SimpleNamespace(representation="node", num_metrics=1)
        )
        model._trainer = cast("Any", fake_trainer)  # noqa: SLF001
        with self.assertRaises(ValueError):
            model.on_fit_start()

    def test_family_large_config_valid(self) -> None:
        cfg_path = (
            Path(__file__).resolve().parents[1]
            / "configs"
            / "cls_node_lgc_large_family.yaml"
        )
        cfg = yaml.safe_load(cfg_path.read_text())
        self.assertEqual(cfg["data"]["conditioning_mode"], "family_metrics")
        self.assertEqual(cfg["data"]["sample_axes"], ["wght"])
        self.assertEqual(cfg["data"]["metric_names"], ["appearance/weight"])
        self.assertGreater(cfg["data"]["family_drop_prob"], 0.0)
        self.assertEqual(cfg["model"]["compile_mode"], "max-autotune-no-cudagraphs")


if __name__ == "__main__":
    unittest.main()
