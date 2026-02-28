from __future__ import annotations

import argparse
from pathlib import Path

from .core import StitchConfig, stitch


def _resolve_default_paths(
    input_dir: Path,
    output: Path | None,
    offsets: Path | None,
    debug_dir: Path | None,
) -> tuple[Path, Path, Path | None]:
    output_path = output if output is not None else input_dir / "stitched.png"
    offsets_path = offsets if offsets is not None else input_dir / "offsets.json"
    debug_path = debug_dir if debug_dir is not None else input_dir / "debug"
    return output_path, offsets_path, debug_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stitch vertically scrolled PNG/JPEG/BMP screenshots into one panorama."
    )
    parser.add_argument("input_dir", type=Path, help="Folder containing PNG/JPEG/BMP screenshots.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output panorama path (default: <input_dir>\\stitched.png).",
    )
    parser.add_argument(
        "--offsets",
        type=Path,
        default=None,
        help="Offset metadata JSON path (default: <input_dir>\\offsets.json).",
    )
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=None,
        help="Debug artifacts directory (default: <input_dir>\\debug).",
    )
    parser.add_argument(
        "--crop-anchor",
        choices=("center", "top"),
        default="center",
        help="Crop anchor when normalizing dimensions.",
    )
    parser.add_argument(
        "--downscale",
        type=float,
        default=0.5,
        help="Downscale factor for coarse alignment (0.2-1.0).",
    )
    parser.add_argument("--min-dy", type=int, default=20, help="Minimum plausible vertical shift in pixels.")
    parser.add_argument(
        "--max-dy-ratio",
        type=float,
        default=0.9,
        help="Maximum dy as ratio of frame height.",
    )
    parser.add_argument(
        "--max-dx",
        type=int,
        default=0,
        help="Maximum absolute horizontal shift in pixels (default: 0 locks horizontal movement).",
    )
    parser.add_argument("--ncc-threshold", type=float, default=0.5, help="Minimum NCC score for confidence.")
    parser.add_argument(
        "--min-sharpness",
        type=float,
        default=0.03,
        help="Minimum gap between best and second-best NCC score.",
    )
    parser.add_argument(
        "--sticky-similarity",
        type=float,
        default=0.9,
        help="Similarity threshold for sticky band detection.",
    )
    parser.add_argument(
        "--static-top-similarity",
        type=float,
        default=0.93,
        help="Similarity threshold for optional static top-band crop.",
    )
    parser.add_argument("--scrollbar-width", type=int, default=24, help="Right-edge scrollbar exclusion width.")
    parser.add_argument(
        "--high-confidence-crop",
        type=float,
        default=0.6,
        help="Confidence threshold to crop full overlap instead of feathering.",
    )
    parser.add_argument("--feather", type=int, default=8, help="Feather rows when blending uncertain seams.")
    parser.add_argument(
        "--dedupe-max-dy",
        type=int,
        default=40,
        help="Treat adjacent frames as duplicates when best dy is <= this value and similarity is high.",
    )
    parser.add_argument(
        "--dedupe-similarity",
        type=float,
        default=0.992,
        help="Similarity threshold for duplicate-frame collapsing.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    output_path, offsets_path, debug_dir = _resolve_default_paths(
        input_dir=args.input_dir,
        output=args.output,
        offsets=args.offsets,
        debug_dir=args.debug_dir,
    )
    config = StitchConfig(
        input_dir=args.input_dir,
        output_path=output_path,
        offsets_path=offsets_path,
        debug_dir=debug_dir,
        crop_anchor=args.crop_anchor,
        downscale=args.downscale,
        min_dy=args.min_dy,
        max_dy_ratio=args.max_dy_ratio,
        max_dx=args.max_dx,
        ncc_threshold=args.ncc_threshold,
        min_sharpness=args.min_sharpness,
        sticky_similarity=args.sticky_similarity,
        static_top_similarity=args.static_top_similarity,
        scrollbar_width=args.scrollbar_width,
        high_confidence_crop=args.high_confidence_crop,
        feather=args.feather,
        dedupe_max_dy=args.dedupe_max_dy,
        dedupe_similarity=args.dedupe_similarity,
    )
    try:
        result = stitch(config)
    except Exception as exc:
        parser.exit(1, f"error: {exc}\n")
    print(f"Stitched image: {config.output_path}")
    print(f"Offsets JSON:   {config.offsets_path}")
    if config.debug_dir is not None:
        print(f"Debug folder:   {config.debug_dir}")
    dedupe = result.get("dedupe", {})
    if dedupe:
        print(f"Frames kept:    {dedupe.get('kept_count', 0)}/{dedupe.get('source_count', 0)}")
    print(f"Pairs aligned:  {len(result.get('pairs', []))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
