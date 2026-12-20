from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from scripts.vae_interpolate import (
    build_alphas,
    interpolate_latents,
    resolve_font_path,
)


class TestVaeInterpolate(unittest.TestCase):
    def test_build_alphas_default_and_steps(self) -> None:
        self.assertEqual(build_alphas(alpha=0.5, steps=None), [0.0, 0.5, 1.0])
        self.assertEqual(build_alphas(alpha=0.3, steps=None), [0.0, 0.3, 1.0])
        self.assertEqual(build_alphas(alpha=0.5, steps=5), [0.0, 0.25, 0.5, 0.75, 1.0])
        with self.assertRaises(ValueError):
            build_alphas(alpha=0.5, steps=1)

    def test_interpolate_latents_linear(self) -> None:
        mu_a = torch.zeros(1, 32, 16)
        mu_b = torch.ones(1, 32, 16) * 2.0
        interp = interpolate_latents(mu_a, mu_b, [0.0, 0.25, 0.5, 1.0])
        self.assertEqual(interp.shape, (4, 32, 16))
        self.assertTrue(torch.allclose(interp[0], mu_a[0]))
        self.assertTrue(torch.allclose(interp[1], torch.full((32, 16), 0.5)))
        self.assertTrue(torch.allclose(interp[2], torch.full((32, 16), 1.0)))
        self.assertTrue(torch.allclose(interp[3], mu_b[0]))

    def test_resolve_font_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            font = root / "ofl" / "demo" / "Demo.ttf"
            font.parent.mkdir(parents=True)
            font.write_bytes(b"")

            self.assertEqual(resolve_font_path(font, root), font)
            self.assertEqual(
                resolve_font_path(Path("ofl/demo/Demo.ttf"), root), font
            )
            with self.assertRaises(FileNotFoundError):
                resolve_font_path(Path("ofl/missing/Nope.ttf"), root)


if __name__ == "__main__":
    unittest.main()
