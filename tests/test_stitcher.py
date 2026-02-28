from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from stitcher.core import StitchConfig, sort_image_paths, stitch


def _write_png(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"Failed to encode {path}")
    encoded.tofile(str(path))


class SortTests(unittest.TestCase):
    def test_numeric_sort_priority(self) -> None:
        paths = [
            Path("shot_10.png"),
            Path("shot_2.png"),
            Path("shot_1.png"),
        ]
        ordered = sort_image_paths(paths)
        self.assertEqual([path.name for path in ordered], ["shot_1.png", "shot_2.png", "shot_10.png"])


class StitchPipelineTests(unittest.TestCase):
    def test_stitch_synthetic_scroll_sequence(self) -> None:
        rng = np.random.default_rng(42)
        width = 260
        frame_h = 420
        total_h = 1600
        base = rng.integers(0, 255, size=(total_h, width, 3), dtype=np.uint8)
        for y in range(0, total_h, 32):
            cv2.line(base, (0, y), (width - 1, y), ((y * 3) % 255, (y * 7) % 255, (y * 11) % 255), 1)

        positions = [0, 250, 500, 750]
        names = ["shot_003.png", "shot_001.png", "shot_004.png", "shot_002.png"]
        with tempfile.TemporaryDirectory() as temp_dir_raw:
            temp_dir = Path(temp_dir_raw)
            for idx, pos in enumerate(positions):
                shot = base[pos : pos + frame_h, :, :].copy()
                shot[:40, :, :] = (16, 16, 16)  # sticky header simulation
                shot[:, -12:, :] = (245, 245, 245)  # scrollbar simulation
                _write_png(temp_dir / names[idx], shot)

            output = temp_dir / "stitched.png"
            offsets = temp_dir / "offsets.json"
            debug_dir = temp_dir / "debug"
            _write_png(output, base[0:frame_h, :, :])  # Ensure existing output is ignored as input.
            result = stitch(
                StitchConfig(
                    input_dir=temp_dir,
                    output_path=output,
                    offsets_path=offsets,
                    debug_dir=debug_dir,
                    crop_anchor="center",
                    downscale=0.5,
                    min_dy=100,
                    max_dy_ratio=0.95,
                )
            )

            self.assertTrue(output.exists())
            self.assertTrue(offsets.exists())
            self.assertEqual(len(result["pairs"]), 3)
            self.assertNotIn("stitched.png", result["input_files"])
            self.assertEqual(result["input_files"], ["shot_001.png", "shot_002.png", "shot_003.png", "shot_004.png"])

            with offsets.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            self.assertEqual(len(payload["pairs"]), 3)
            for pair in payload["pairs"]:
                self.assertGreater(pair["dy"], 0)
                self.assertEqual(pair["dx"], 0)

            stitched = cv2.imdecode(np.fromfile(str(output), dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertIsNotNone(stitched)
            expected_h = frame_h + (positions[-1] - positions[0])
            self.assertGreaterEqual(stitched.shape[0], expected_h - 150)
            self.assertLessEqual(stitched.shape[0], expected_h + 150)
            self.assertGreaterEqual(stitched.shape[1], width)
            self.assertLessEqual(stitched.shape[1], width + 80)


if __name__ == "__main__":
    unittest.main()
