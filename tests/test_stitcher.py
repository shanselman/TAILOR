from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from stitcher.cli import build_parser
from stitcher.core import StitchConfig, sort_image_paths, stitch


def _write_image(path: Path, image: np.ndarray) -> None:
    extension = path.suffix.lower() or ".png"
    ok, encoded = cv2.imencode(extension, image)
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

    def test_lexicographic_fallback_when_no_numeric_or_exif(self) -> None:
        paths = [Path("zeta.png"), Path("alpha.png"), Path("mike.png")]
        ordered = sort_image_paths(paths)
        self.assertEqual([path.name for path in ordered], ["alpha.png", "mike.png", "zeta.png"])


class CLITests(unittest.TestCase):
    def test_parser_defaults_lock_horizontal_shift(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["."])
        self.assertEqual(args.max_dx, 0)
        self.assertAlmostEqual(args.downscale, 0.5)


class InputValidationTests(unittest.TestCase):
    def test_missing_input_directory_raises(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir_raw:
            temp_dir = Path(temp_dir_raw)
            missing_dir = temp_dir / "missing"
            output = temp_dir / "stitched.png"
            offsets = temp_dir / "offsets.json"
            with self.assertRaisesRegex(ValueError, "Input directory does not exist"):
                stitch(StitchConfig(input_dir=missing_dir, output_path=output, offsets_path=offsets))

    def test_requires_at_least_two_images(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir_raw:
            temp_dir = Path(temp_dir_raw)
            image = np.full((120, 80, 3), 120, dtype=np.uint8)
            _write_image(temp_dir / "one.png", image)
            with self.assertRaisesRegex(ValueError, "Need at least 2"):
                stitch(
                    StitchConfig(
                        input_dir=temp_dir,
                        output_path=temp_dir / "stitched.png",
                        offsets_path=temp_dir / "offsets.json",
                    )
                )


class FormatSupportTests(unittest.TestCase):
    def test_bmp_inputs_are_supported(self) -> None:
        rng = np.random.default_rng(7)
        width = 180
        frame_h = 300
        total_h = 1000
        base = rng.integers(0, 255, size=(total_h, width, 3), dtype=np.uint8)
        positions = [0, 220, 440]
        names = ["grabbed_0003.bmp", "grabbed_0001.bmp", "grabbed_0002.bmp"]

        with tempfile.TemporaryDirectory() as temp_dir_raw:
            temp_dir = Path(temp_dir_raw)
            for idx, pos in enumerate(positions):
                shot = base[pos : pos + frame_h, :, :].copy()
                _write_image(temp_dir / names[idx], shot)

            result = stitch(
                StitchConfig(
                    input_dir=temp_dir,
                    output_path=temp_dir / "stitched.png",
                    offsets_path=temp_dir / "offsets.json",
                    min_dy=50,
                    max_dy_ratio=0.95,
                )
            )
            self.assertEqual(len(result["pairs"]), 2)
            self.assertEqual(result["input_files"], ["grabbed_0001.bmp", "grabbed_0002.bmp", "grabbed_0003.bmp"])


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
                _write_image(temp_dir / names[idx], shot)

            output = temp_dir / "stitched.png"
            offsets = temp_dir / "offsets.json"
            debug_dir = temp_dir / "debug"
            _write_image(output, base[0:frame_h, :, :])  # Ensure existing output is ignored as input.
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

    def test_footer_trim_metadata_is_emitted(self) -> None:
        rng = np.random.default_rng(99)
        width = 220
        frame_h = 360
        total_h = 1300
        base = rng.integers(0, 255, size=(total_h, width, 3), dtype=np.uint8)
        positions = [0, 220, 440, 660]

        with tempfile.TemporaryDirectory() as temp_dir_raw:
            temp_dir = Path(temp_dir_raw)
            for idx, pos in enumerate(positions):
                shot = base[pos : pos + frame_h, :, :].copy()
                shot[:60, :, :] = (20, 20, 20)
                shot[-70:, :, :] = (235, 235, 235)
                _write_image(temp_dir / f"shot_{idx+1:03d}.png", shot)

            output = temp_dir / "stitched.png"
            offsets = temp_dir / "offsets.json"
            result = stitch(
                StitchConfig(
                    input_dir=temp_dir,
                    output_path=output,
                    offsets_path=offsets,
                    sticky_similarity=0.85,
                    static_top_similarity=0.9,
                    min_dy=80,
                    max_dy_ratio=0.95,
                )
            )
            self.assertEqual(len(result["pairs"]), 3)
            self.assertGreaterEqual(result["mask"]["bottom_sticky_px"], 40)
            self.assertEqual(
                result["composition"]["footer_trim_px"],
                result["mask"]["bottom_sticky_px"],
            )


if __name__ == "__main__":
    unittest.main()
