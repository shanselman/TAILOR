"""Core stitching pipeline for vertical screenshot panoramas.

This module implements the full flow:
1) load/sort/normalize source images,
2) detect static UI regions and build masks,
3) collapse duplicate/near-duplicate captures,
4) align adjacent frames,
5) compose final panorama,
6) emit stitched output + alignment metadata/debug artifacts.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


# ---------------------------------------------------------------------------
# Public configuration/result records
# ---------------------------------------------------------------------------
@dataclass
class StitchConfig:
    """Runtime tuning knobs for ingestion, matching, dedupe, and composition."""

    input_dir: Path
    output_path: Path
    offsets_path: Path
    debug_dir: Path | None = None
    crop_anchor: str = "center"  # center | top
    downscale: float = 0.5
    min_dy: int = 20
    max_dy_ratio: float = 0.9
    max_dx: int = 0
    ncc_threshold: float = 0.5
    min_sharpness: float = 0.03
    sticky_similarity: float = 0.9
    static_top_similarity: float = 0.93
    scrollbar_width: int = 24
    high_confidence_crop: float = 0.6
    feather: int = 8
    stabilize_dx_confidence: float = 0.5
    stabilize_dx_reference_confidence: float = 0.65
    stabilize_dx_delta: int = 6
    dedupe_max_dy: int = 40
    dedupe_similarity: float = 0.992


@dataclass
class PairOffset:
    """Alignment result for one adjacent frame pair."""

    pair: int
    dx: int
    dy: int
    method: str
    confidence: float
    score: float

    def to_json(self) -> dict[str, Any]:
        """Convert offset record to a JSON-serializable mapping."""
        return asdict(self)


def _clamp(value: float, lower: float, upper: float) -> float:
    """Clamp a floating-point value into an inclusive range."""
    return max(lower, min(upper, value))


# ---------------------------------------------------------------------------
# Input loading and normalization helpers
# ---------------------------------------------------------------------------
def _read_image(path: Path) -> np.ndarray:
    """Read an image from disk using cv2 while preserving channel depth."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Failed to load image: {path}")
    return image


def _write_image(path: Path, image: np.ndarray) -> None:
    """Write an image to disk using extension-based cv2 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    extension = path.suffix.lower() or ".png"
    ok, encoded = cv2.imencode(extension, image)
    if not ok:
        raise ValueError(f"Could not encode image for {path}")
    encoded.tofile(str(path))


def _to_bgr(image: np.ndarray) -> np.ndarray:
    """Normalize source image into 3-channel BGR for consistent processing."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 3:
        return image
    if image.shape[2] == 4:
        alpha = image[:, :, 3].astype(np.float32) / 255.0
        color = image[:, :, :3].astype(np.float32)
        white = np.full_like(color, 255.0)
        blended = color * alpha[:, :, None] + white * (1.0 - alpha[:, :, None])
        return np.clip(blended, 0, 255).astype(np.uint8)
    raise ValueError(f"Unsupported channel count: {image.shape}")


def _extract_numeric_token(name: str) -> int | None:
    """Extract the last integer token from a filename stem."""
    matches = re.findall(r"\d+", name)
    if not matches:
        return None
    return int(matches[-1])


def _parse_exif_datetime(raw: Any) -> datetime | None:
    """Parse EXIF datetime strings used by common screenshot tools/cameras."""
    if raw is None:
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="ignore")
    if not isinstance(raw, str):
        return None
    raw = raw.strip()
    if not raw:
        return None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue
    return None


def _extract_exif_datetime(path: Path) -> datetime | None:
    """Read DateTimeOriginal/DateTime from EXIF, if available."""
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if not exif:
                return None
            # 36867: DateTimeOriginal, 306: DateTime
            return _parse_exif_datetime(exif.get(36867) or exif.get(306))
    except Exception:
        return None


def sort_image_paths(paths: Sequence[Path]) -> list[Path]:
    """Sort images deterministically: numeric token, then EXIF, then name."""
    records: list[tuple[tuple[Any, ...], Path]] = []
    for path in paths:
        number = _extract_numeric_token(path.stem)
        if number is not None:
            key = (0, number, path.name.lower())
        else:
            exif_dt = _extract_exif_datetime(path)
            if exif_dt is not None:
                key = (1, exif_dt, path.name.lower())
            else:
                key = (2, path.name.lower())
        records.append((key, path))
    records.sort(key=lambda item: item[0])
    return [path for _, path in records]


def _center_or_top_crop(image: np.ndarray, target_w: int, target_h: int, anchor: str) -> np.ndarray:
    """Crop to a shared size without scaling; anchor can be center or top."""
    h, w = image.shape[:2]
    if target_w > w or target_h > h:
        raise ValueError("Target crop cannot exceed source dimensions.")
    x0 = (w - target_w) // 2
    if anchor == "top":
        y0 = 0
    else:
        y0 = (h - target_h) // 2
    return image[y0 : y0 + target_h, x0 : x0 + target_w].copy()


def _band_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return simple normalized inverse-difference similarity in [0, 1]."""
    diff = np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32)))
    return float(1.0 - diff / 255.0)


def _detect_consistent_band(
    grays: Sequence[np.ndarray],
    *,
    location: str,
    max_band: int,
    similarity_threshold: float,
) -> int:
    """Detect top/bottom band height that stays mostly static across frames."""
    if len(grays) < 2:
        return 0
    h = grays[0].shape[0]
    cap = max(0, min(max_band, h // 3))
    if cap < 20:
        return 0
    for band in range(cap, 19, -10):
        scores: list[float] = []
        for i in range(len(grays) - 1):
            g1 = grays[i]
            g2 = grays[i + 1]
            if location == "top":
                b1 = g1[:band, :]
                b2 = g2[:band, :]
            else:
                b1 = g1[h - band :, :]
                b2 = g2[h - band :, :]
            scores.append(_band_similarity(b1, b2))
        if not scores:
            continue
        majority = sum(score >= similarity_threshold for score in scores) >= (len(scores) // 2 + 1)
        if majority and float(np.mean(scores)) >= similarity_threshold:
            return band
    return 0


def _prepare_images(config: StitchConfig) -> tuple[list[Path], list[np.ndarray], int]:
    """Load, sort, normalize, and optionally top-crop static status/header band."""
    if not config.input_dir.exists():
        raise ValueError(f"Input directory does not exist: {config.input_dir}")
    output_path = config.output_path.resolve()
    # Avoid ingesting the output image from a prior run when input/output share a folder.
    files = [
        p
        for p in config.input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and p.resolve() != output_path
    ]
    if len(files) < 2:
        raise ValueError("Need at least 2 PNG/JPEG/BMP files.")
    ordered = sort_image_paths(files)
    images = [_to_bgr(_read_image(path)) for path in ordered]
    # Normalize by cropping (not scaling) to preserve native pixel content for matching.
    target_w = min(img.shape[1] for img in images)
    target_h = min(img.shape[0] for img in images)
    normalized = [
        _center_or_top_crop(image, target_w=target_w, target_h=target_h, anchor=config.crop_anchor)
        for image in images
    ]
    grays = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in normalized]
    static_top = _detect_consistent_band(
        grays,
        location="top",
        max_band=min(120, target_h // 3),
        similarity_threshold=config.static_top_similarity,
    )
    if static_top > 0:
        # If a top region is highly static across the sequence, remove it globally.
        normalized = [image[static_top:, :, :].copy() for image in normalized]
    return ordered, normalized, static_top


def _build_match_mask(images: Sequence[np.ndarray], config: StitchConfig) -> tuple[np.ndarray, dict[str, int]]:
    """Create a binary mask that removes sticky bars and likely scrollbar region."""
    h, w = images[0].shape[:2]
    grays = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in images]
    top_sticky = _detect_consistent_band(
        grays,
        location="top",
        max_band=min(120, h // 3),
        similarity_threshold=config.sticky_similarity,
    )
    bottom_sticky = _detect_consistent_band(
        grays,
        location="bottom",
        max_band=min(120, h // 3),
        similarity_threshold=config.sticky_similarity,
    )
    # 255 means "usable for matching"; 0 means "excluded from matching."
    mask = np.full((h, w), 255, dtype=np.uint8)
    if top_sticky > 0:
        mask[:top_sticky, :] = 0
    if bottom_sticky > 0:
        mask[h - bottom_sticky :, :] = 0
    if config.scrollbar_width > 0:
        strip = min(config.scrollbar_width, max(1, w // 6))
        mask[:, w - strip :] = 0
    metadata = {
        "top_sticky_px": top_sticky,
        "bottom_sticky_px": bottom_sticky,
        "scrollbar_strip_px": min(config.scrollbar_width, max(1, w // 6)),
    }
    return mask, metadata


# ---------------------------------------------------------------------------
# Duplicate-frame detection helpers
# ---------------------------------------------------------------------------
def _best_small_shift_similarity(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    mask: np.ndarray,
    *,
    max_dy: int,
    max_dx: int,
) -> tuple[int, int, float] | None:
    """Estimate best tiny-shift similarity used for duplicate-frame detection."""
    h, w = gray_a.shape
    max_dy = int(max(0, min(max_dy, h - 2)))
    max_dx = int(max(0, min(max_dx, 8, w // 4)))
    min_pixels = max(2000, int(h * w * 0.12))

    best_diff: float | None = None
    best_dx = 0
    best_dy = 0
    for dy in range(0, max_dy + 1):
        # dy=0 checks literal duplicates; dy>0 allows tiny scroll jitter duplicates.
        overlap_h = h - dy
        if overlap_h <= 1:
            continue
        for dx in range(-max_dx, max_dx + 1):
            # Compute overlap bounds for A and B at this candidate translation.
            x0_a = max(0, dx)
            x1_a = min(w, w + dx)
            if x1_a <= x0_a:
                continue
            x0_b = max(0, -dx)
            x1_b = x0_b + (x1_a - x0_a)
            if dy == 0:
                patch_a = gray_a[:, x0_a:x1_a]
                patch_b = gray_b[:, x0_b:x1_b]
                valid = (mask[:, x0_a:x1_a] > 0) & (mask[:, x0_b:x1_b] > 0)
            else:
                patch_a = gray_a[dy:h, x0_a:x1_a]
                patch_b = gray_b[0:overlap_h, x0_b:x1_b]
                valid = (mask[dy:h, x0_a:x1_a] > 0) & (mask[0:overlap_h, x0_b:x1_b] > 0)

            count = int(np.count_nonzero(valid))
            if count < min_pixels:
                continue
            # Difference metric is intentionally simple/fast for many pair checks.
            diff = (
                float(np.mean(np.abs(patch_a[valid].astype(np.float32) - patch_b[valid].astype(np.float32)))) / 255.0
            )
            if best_diff is None or diff < best_diff:
                best_diff = diff
                best_dx = dx
                best_dy = dy

    if best_diff is None:
        return None
    return best_dx, best_dy, float(1.0 - best_diff)


def _collapse_duplicate_frames(
    files: Sequence[Path],
    images: Sequence[np.ndarray],
    mask: np.ndarray,
    config: StitchConfig,
) -> tuple[list[Path], list[np.ndarray], dict[str, Any]]:
    """Drop earlier frames in near-duplicate runs while keeping the latest sample.

    The goal is to avoid stitching several captures of essentially the same view
    (or tiny scroll jitter) and preserve the last frame before real progression.
    """
    if not files:
        return [], [], {"enabled": True, "source_count": 0, "kept_count": 0, "dropped_count": 0}

    grays = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in images]
    keep = [True] * len(images)
    dropped_indices: list[int] = []
    dedupe_max_dx = 2 if config.max_dx <= 0 else min(4, config.max_dx)

    for idx in range(len(images) - 1):
        estimate = _best_small_shift_similarity(
            grays[idx],
            grays[idx + 1],
            mask,
            max_dy=config.dedupe_max_dy,
            max_dx=dedupe_max_dx,
        )
        if estimate is None:
            continue
        _, dy, similarity = estimate
        # For tiny dy we allow a slightly lower threshold to account for
        # capture/compression jitter in rapid-fire screenshot tools.
        tiny_dy = max(2, config.dedupe_max_dy // 5)
        small_dy = max(4, config.dedupe_max_dy // 2)
        if dy <= tiny_dy:
            threshold = max(0.95, config.dedupe_similarity - 0.02)
        elif dy <= small_dy:
            threshold = max(0.96, config.dedupe_similarity - 0.01)
        else:
            threshold = config.dedupe_similarity
        if dy <= config.dedupe_max_dy and similarity >= threshold:
            keep[idx] = False
            dropped_indices.append(idx)

    kept_indices = [idx for idx, should_keep in enumerate(keep) if should_keep]
    if not kept_indices:
        kept_indices = [len(images) - 1]

    kept_files = [files[idx] for idx in kept_indices]
    kept_images = [images[idx] for idx in kept_indices]
    metadata: dict[str, Any] = {
        "enabled": True,
        "source_count": len(files),
        "kept_count": len(kept_files),
        "dropped_count": len(dropped_indices),
        "max_dy_px": int(config.dedupe_max_dy),
        "similarity_threshold": float(config.dedupe_similarity),
        "dropped_indices": dropped_indices,
        "dropped_files": [files[idx].name for idx in dropped_indices],
    }
    return kept_files, kept_images, metadata


# ---------------------------------------------------------------------------
# Alignment scoring and search primitives
# ---------------------------------------------------------------------------
def _gradient(gray: np.ndarray) -> np.ndarray:
    """Compute normalized gradient magnitude used by NCC/phase matching."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    normalized = np.zeros_like(mag, dtype=np.float32)
    cv2.normalize(mag, normalized, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
    return normalized


def _masked_ncc_score(
    grad_a: np.ndarray,
    grad_b: np.ndarray,
    mask: np.ndarray,
    *,
    dx: int,
    dy: int,
    min_pixels: int,
) -> float:
    """Score overlap similarity with masked normalized cross-correlation."""
    h, w = grad_a.shape
    if dy <= 0 or dy >= h or abs(dx) >= w:
        return -1.0
    x0_a = max(0, dx)
    x1_a = min(w, w + dx)
    if x1_a <= x0_a:
        return -1.0
    overlap_h = h - dy
    if overlap_h <= 1:
        return -1.0
    # Translate x-overlap windows for both images so compared patches are aligned.
    x0_b = max(0, -dx)
    x1_b = x0_b + (x1_a - x0_a)
    patch_a = grad_a[dy:h, x0_a:x1_a]
    patch_b = grad_b[0:overlap_h, x0_b:x1_b]
    valid_a = mask[dy:h, x0_a:x1_a] > 0
    valid_b = mask[0:overlap_h, x0_b:x1_b] > 0
    valid = valid_a & valid_b
    count = int(np.count_nonzero(valid))
    if count < min_pixels:
        return -1.0
    # NCC after de-meaning gives illumination-robust structural similarity.
    va = patch_a[valid].astype(np.float32)
    vb = patch_b[valid].astype(np.float32)
    va -= float(np.mean(va))
    vb -= float(np.mean(vb))
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-8:
        return -1.0
    return float(np.dot(va, vb) / denom)


def _search_ncc(
    grad_a: np.ndarray,
    grad_b: np.ndarray,
    mask: np.ndarray,
    *,
    dx_center: int,
    dy_center: int,
    dx_radius: int,
    dy_radius: int,
    min_dy: int,
    max_dy: int,
    max_dx: int,
    min_pixels: int,
    dy_step: int = 1,
) -> tuple[int, int, float, float] | None:
    """Search local dx/dy window and return best + second-best NCC results."""
    dy_start = max(min_dy, dy_center - dy_radius)
    dy_end = min(max_dy, dy_center + dy_radius)
    if dy_start > dy_end:
        return None
    dx_start = max(-max_dx, dx_center - dx_radius)
    dx_end = min(max_dx, dx_center + dx_radius)
    if dx_start > dx_end:
        return None
    best_score = -1.0
    second_best = -1.0
    best_dx = dx_center
    best_dy = dy_center
    # Keep both best and runner-up scores so caller can estimate peak sharpness.
    for dy in range(dy_start, dy_end + 1, max(1, dy_step)):
        for dx in range(dx_start, dx_end + 1):
            score = _masked_ncc_score(grad_a, grad_b, mask, dx=dx, dy=dy, min_pixels=min_pixels)
            if score > best_score:
                second_best = best_score
                best_score = score
                best_dx, best_dy = dx, dy
            elif score > second_best:
                second_best = score
    if best_score < -0.5:
        return None
    return best_dx, best_dy, best_score, second_best


def _global_ncc_search(
    grad_a: np.ndarray,
    grad_b: np.ndarray,
    mask: np.ndarray,
    *,
    min_dy: int,
    max_dy: int,
    max_dx: int,
    min_pixels: int,
    dy_step: int = 2,
) -> tuple[int, int, float, float] | None:
    """Run broad NCC scan across plausible dy range around center."""
    center_dy = (min_dy + max_dy) // 2
    radius = max(1, (max_dy - min_dy) // 2)
    return _search_ncc(
        grad_a,
        grad_b,
        mask,
        dx_center=0,
        dy_center=center_dy,
        dx_radius=max_dx,
        dy_radius=radius,
        min_dy=min_dy,
        max_dy=max_dy,
        max_dx=max_dx,
        min_pixels=min_pixels,
        dy_step=dy_step,
    )


def _phase_seed(
    grad_a: np.ndarray,
    grad_b: np.ndarray,
    mask: np.ndarray,
    *,
    min_dy: int,
    max_dy: int,
    max_dx: int,
) -> tuple[int, int, float]:
    """Get coarse dx/dy seed from phase correlation over overlap bands."""
    h, _ = grad_a.shape
    band = min(max(20, int(h * 0.3)), h - 1)
    a = grad_a[h - band :, :]
    b = grad_b[:band, :]
    valid = ((mask[h - band :, :] > 0) & (mask[:band, :] > 0)).astype(np.float32)
    if float(np.mean(valid)) < 0.05:
        # Fall back to a conservative seed if overlap mask is mostly excluded.
        return 0, max(min_dy, h - band), 0.0
    shift, response = cv2.phaseCorrelate((a * valid).astype(np.float32), (b * valid).astype(np.float32))
    dx = int(round(_clamp(float(shift[0]), -max_dx, max_dx)))
    dy_estimate = (h - band) + float(shift[1])
    dy = int(round(_clamp(dy_estimate, min_dy, max_dy)))
    return dx, dy, float(response)


def _orb_seed(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    *,
    min_dy: int,
    max_dy: int,
    max_dx: int,
) -> tuple[int, int, float] | None:
    """Estimate translation from ORB keypoints + RANSAC as robust fallback."""
    h, _ = gray_a.shape
    region_a = gray_a[h // 2 :, :]
    region_b = gray_b[: h // 2, :]
    orb = cv2.ORB_create(nfeatures=2500)
    kp1, des1 = orb.detectAndCompute(region_a, None)
    kp2, des2 = orb.detectAndCompute(region_b, None)
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    pairs = matcher.knnMatch(des1, des2, k=2)
    good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return None
    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts1[:, 1] += h // 2
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])
    transform, inliers = cv2.estimateAffinePartial2D(
        pts2,
        pts1,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=2000,
    )
    if transform is None or inliers is None:
        return None
    dx = int(round(float(transform[0, 2])))
    dy = int(round(float(transform[1, 2])))
    if not -2 * max_dx <= dx <= 2 * max_dx:
        return None
    if not min_dy <= dy <= max_dy:
        return None
    inlier_ratio = float(np.count_nonzero(inliers)) / float(len(good))
    return dx, dy, inlier_ratio


# ---------------------------------------------------------------------------
# Pair alignment orchestration + placement stabilization
# ---------------------------------------------------------------------------
def _align_pair(
    image_a: np.ndarray,
    image_b: np.ndarray,
    mask: np.ndarray,
    config: StitchConfig,
    pair_index: int,
) -> PairOffset:
    """Align two adjacent frames and return best dx/dy with confidence.

    Strategy:
    1) phase-correlation seed on downscaled gradients,
    2) local NCC refinement,
    3) ORB+RANSAC fallback,
    4) brute-force NCC fallback.
    """
    gray_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY)
    grad_a = _gradient(gray_a)
    grad_b = _gradient(gray_b)

    scale = float(_clamp(config.downscale, 0.2, 1.0))
    if scale < 1.0:
        grad_a_s = cv2.resize(grad_a, dsize=None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        grad_b_s = cv2.resize(grad_b, dsize=None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        mask_s = cv2.resize(mask, dsize=None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    else:
        grad_a_s = grad_a
        grad_b_s = grad_b
        mask_s = mask

    h_s, w_s = grad_a_s.shape
    min_dy_s = max(1, int(config.min_dy * scale))
    max_dy_s = min(h_s - 1, int(config.max_dy_ratio * h_s))
    max_dx_s = max(1, int(config.max_dx * scale))
    min_pixels_s = max(200, int(h_s * w_s * 0.002))

    # Coarse pass on downscaled tensors to cheaply constrain the search window.
    seed_dx_s, seed_dy_s, phase_response = _phase_seed(
        grad_a_s,
        grad_b_s,
        mask_s,
        min_dy=min_dy_s,
        max_dy=max_dy_s,
        max_dx=max_dx_s,
    )
    coarse_radius = 30 if phase_response >= 0.02 else max(60, int(0.2 * h_s))
    coarse = _search_ncc(
        grad_a_s,
        grad_b_s,
        mask_s,
        dx_center=seed_dx_s,
        dy_center=seed_dy_s,
        dx_radius=max_dx_s,
        dy_radius=coarse_radius,
        min_dy=min_dy_s,
        max_dy=max_dy_s,
        max_dx=max_dx_s,
        min_pixels=min_pixels_s,
    )
    if coarse is None:
        coarse = _global_ncc_search(
            grad_a_s,
            grad_b_s,
            mask_s,
            min_dy=min_dy_s,
            max_dy=max_dy_s,
            max_dx=max_dx_s,
            min_pixels=min_pixels_s,
            dy_step=2,
        )
    if coarse is None:
        coarse = (0, max(min_dy_s, 1), -1.0, -1.0)

    dx_seed = int(round(coarse[0] / scale))
    dy_seed = int(round(coarse[1] / scale))
    h_full = grad_a.shape[0]
    min_dy = max(1, config.min_dy)
    max_dy = min(h_full - 1, int(config.max_dy_ratio * h_full))
    min_pixels_full = max(2000, int(grad_a.size * 0.0025))

    # Fine local refinement around the coarse seed at full resolution.
    fine = _search_ncc(
        grad_a,
        grad_b,
        mask,
        dx_center=dx_seed,
        dy_center=dy_seed,
        dx_radius=3,
        dy_radius=14,
        min_dy=min_dy,
        max_dy=max_dy,
        max_dx=config.max_dx,
        min_pixels=min_pixels_full,
    )
    if fine is None:
        fine = (dx_seed, dy_seed, coarse[2], coarse[3])

    dx, dy, score, second_best = fine
    sharpness = score - second_best
    confidence = float(_clamp((score + max(0.0, sharpness) + max(0.0, phase_response)) / 2.0, 0.0, 1.0))
    method = "phase_ncc"

    low_conf = (
        dy <= 0
        or score < config.ncc_threshold
        or sharpness < config.min_sharpness
        or dy < min_dy
        or dy > max_dy
        or abs(dx) > config.max_dx
    )
    if low_conf:
        # First fallback: feature matching tends to survive difficult content.
        orb = _orb_seed(
            gray_a,
            gray_b,
            min_dy=min_dy,
            max_dy=max_dy,
            max_dx=config.max_dx,
        )
        if orb is not None:
            orb_dx, orb_dy, orb_ratio = orb
            orb_refined = _search_ncc(
                grad_a,
                grad_b,
                mask,
                dx_center=orb_dx,
                dy_center=orb_dy,
                dx_radius=4,
                dy_radius=18,
                min_dy=min_dy,
                max_dy=max_dy,
                max_dx=config.max_dx,
                min_pixels=min_pixels_full,
            )
            if orb_refined is None:
                orb_refined = (orb_dx, orb_dy, -1.0, -1.0)
            orb_dx, orb_dy, orb_score, orb_second = orb_refined
            orb_sharpness = orb_score - orb_second
            orb_conf = float(
                _clamp((max(0.0, orb_score) + max(0.0, orb_sharpness) + orb_ratio) / 2.0, 0.0, 1.0)
            )
            if orb_score >= score or score < config.ncc_threshold:
                dx, dy, score, second_best = orb_dx, orb_dy, orb_score, orb_second
                sharpness = orb_sharpness
                confidence = orb_conf
                method = "orb_ransac"

        still_low = (
            dy <= 0
            or score < config.ncc_threshold
            or sharpness < config.min_sharpness
            or dy < min_dy
            or dy > max_dy
            or abs(dx) > config.max_dx
        )
        if still_low:
            # Final fallback: brute-force NCC over a constrained horizontal window.
            brute_max_dx_s = max(1, min(max_dx_s, max(2, max_dx_s // 3)))
            brute = _global_ncc_search(
                grad_a_s,
                grad_b_s,
                mask_s,
                min_dy=min_dy_s,
                max_dy=max_dy_s,
                max_dx=brute_max_dx_s,
                min_pixels=min_pixels_s,
                dy_step=1,
            )
            if brute is not None:
                bdx, bdy, bscore, bsecond = brute
                dx = int(round(bdx / scale))
                dy = int(round(bdy / scale))
                score = float(bscore)
                second_best = float(bsecond)
                sharpness = score - second_best
                confidence = float(_clamp((max(0.0, score) + max(0.0, sharpness)) / 1.5, 0.0, 1.0))
                method = "bruteforce_ncc"

    return PairOffset(
        pair=pair_index,
        # When horizontal lock is enabled, intentionally force dx=0 regardless of solver estimate.
        dx=0 if config.max_dx <= 0 else int(dx),
        dy=int(dy),
        method=f"{method}_dx_locked" if config.max_dx <= 0 else method,
        confidence=float(round(confidence, 4)),
        score=float(round(score, 4)),
    )


def _placements_from_offsets(offsets: Sequence[PairOffset]) -> list[tuple[int, int]]:
    """Convert pairwise offsets into cumulative global placement coordinates."""
    placements: list[tuple[int, int]] = [(0, 0)]
    x = 0
    y = 0
    for offset in offsets:
        x += int(offset.dx)
        y += int(offset.dy)
        placements.append((x, y))
    # Normalize to non-negative coordinates so (0, 0) is canvas top-left.
    min_x = min(x for x, _ in placements)
    min_y = min(y for _, y in placements)
    return [(x - min_x, y - min_y) for x, y in placements]


def _stabilize_low_confidence_dx(offsets: Sequence[PairOffset], config: StitchConfig) -> None:
    """Nudge weak dx estimates toward robust consensus to avoid lateral jitter."""
    if not offsets:
        return
    reference_candidates = [
        offset.dx for offset in offsets if offset.confidence >= config.stabilize_dx_reference_confidence
    ]
    has_reference = bool(reference_candidates)
    reference_dx = int(round(float(np.median(reference_candidates)))) if reference_candidates else 0
    for offset in offsets:
        max_delta = 2 if has_reference else config.stabilize_dx_delta
        # Only alter low-confidence offsets when they materially disagree with reference.
        if offset.confidence < config.stabilize_dx_confidence and abs(offset.dx - reference_dx) >= max_delta:
            offset.dx = reference_dx
            offset.method = f"{offset.method}_dx_stabilized"


def _blend_rows(dst: np.ndarray, src: np.ndarray, mask: np.ndarray, alpha: float) -> None:
    """Blend one row into destination while honoring already-filled pixels."""
    if np.any(mask):
        dst[mask] = (
            dst[mask].astype(np.float32) * (1.0 - alpha) + src[mask].astype(np.float32) * alpha
        ).astype(np.uint8)
    dst[~mask] = src[~mask]


# ---------------------------------------------------------------------------
# Composition + debug artifact writing
# ---------------------------------------------------------------------------
def _compose_panorama(
    images: Sequence[np.ndarray],
    placements: Sequence[tuple[int, int]],
    offsets: Sequence[PairOffset],
    config: StitchConfig,
    footer_trim_px: int = 0,
) -> tuple[np.ndarray, list[int]]:
    """Compose full canvas from placements with overlap handling and footer trim."""
    h, w = images[0].shape[:2]
    canvas_w = max(x + w for x, _ in placements)
    canvas_h = max(y + h for _, y in placements)
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    filled = np.zeros((canvas_h, canvas_w), dtype=bool)
    seams: list[int] = []
    footer_trim_px = int(max(0, min(footer_trim_px, h - 1)))
    image_count = len(images)

    for idx, (image, (x, y)) in enumerate(zip(images, placements)):
        overlap = 0
        crop_top = 0
        blend_needed = False
        # Trim sticky footer from all but final frame to avoid repeated bottom bars.
        trim_bottom = footer_trim_px if idx < image_count - 1 else 0
        prev_trim_bottom = footer_trim_px if idx > 0 else 0
        if idx > 0:
            prev = offsets[idx - 1]
            overlap = max(0, h - int(prev.dy))
            if overlap > 0:
                # Confident seams favor hard crop; uncertain seams keep blend path.
                base_crop = overlap
                if prev.confidence >= config.high_confidence_crop:
                    base_crop = overlap
                else:
                    base_crop = overlap // 2
                    blend_needed = True
                crop_top = max(0, base_crop - prev_trim_bottom)

        max_crop = max(0, h - trim_bottom - 1)
        crop_top = min(crop_top, max_crop)
        src_bottom = h - trim_bottom
        src = image[crop_top:src_bottom, :, :]
        y0 = y + crop_top
        y1 = y0 + src.shape[0]
        x0 = x
        x1 = x0 + src.shape[1]
        roi = canvas[y0:y1, x0:x1]
        roi_filled = filled[y0:y1, x0:x1]

        if blend_needed and config.feather > 0:
            # Feather only a small leading band to suppress hard seam artifacts.
            blend_h = min(config.feather, src.shape[0])
            for row in range(blend_h):
                alpha = (row + 1) / float(blend_h)
                _blend_rows(roi[row], src[row], roi_filled[row], alpha)
            roi[blend_h:, :, :] = src[blend_h:, :, :]
        else:
            roi[:, :, :] = src
        roi_filled[:, :] = True
        seams.append(y0)

    return canvas, seams


def _write_pair_previews(
    debug_dir: Path,
    images: Sequence[np.ndarray],
    offsets: Sequence[PairOffset],
) -> None:
    """Write side-by-side pair diagnostics (A, B, and blended overlap)."""
    for idx, offset in enumerate(offsets):
        a = images[idx]
        b = images[idx + 1]
        h, w = a.shape[:2]
        overlap = max(0, h - offset.dy)
        if overlap > 10:
            # Show A-tail, B-head, and alpha blend to quickly inspect seam quality.
            x0_a = max(0, offset.dx)
            x0_b = max(0, -offset.dx)
            width = min(w - x0_a, w - x0_b)
            top_a = a[h - overlap :, x0_a : x0_a + width]
            top_b = b[:overlap, x0_b : x0_b + width]
            blend = cv2.addWeighted(top_a, 0.5, top_b, 0.5, 0.0)
            preview = np.concatenate([top_a, top_b, blend], axis=1)
        else:
            preview = np.concatenate([a, b], axis=1)
        text = f"pair={idx} dx={offset.dx} dy={offset.dy} {offset.method} conf={offset.confidence:.2f}"
        cv2.putText(preview, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 240, 20), 2)
        _write_image(debug_dir / f"pair_{idx:03d}.png", preview)


def _write_placement_preview(
    debug_dir: Path,
    placements: Sequence[tuple[int, int]],
    image_shape: tuple[int, int],
) -> None:
    """Render frame rectangles/indices on a canvas for placement debugging."""
    h, w = image_shape
    canvas_w = max(x + w for x, _ in placements)
    canvas_h = max(y + h for _, y in placements)
    preview = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    for idx, (x, y) in enumerate(placements):
        color = ((37 * idx) % 255, (97 * idx) % 255, (173 * idx) % 255)
        cv2.rectangle(preview, (x, y), (x + w - 1, y + h - 1), color, 2)
        cv2.putText(preview, f"{idx}", (x + 8, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    _write_image(debug_dir / "placement.png", preview)


def _write_seam_previews(debug_dir: Path, stitched: np.ndarray, seams: Sequence[int]) -> None:
    """Export narrow stitched bands around each seam position."""
    for idx, seam in enumerate(seams[1:], start=1):
        y0 = max(0, seam - 48)
        y1 = min(stitched.shape[0], seam + 48)
        if y1 - y0 < 10:
            continue
        band = stitched[y0:y1, :, :].copy()
        cv2.line(band, (0, seam - y0), (band.shape[1] - 1, seam - y0), (0, 255, 255), 2)
        _write_image(debug_dir / f"seam_{idx:03d}.png", band)


def _write_debug(
    debug_dir: Path,
    mask: np.ndarray,
    images: Sequence[np.ndarray],
    offsets: Sequence[PairOffset],
    placements: Sequence[tuple[int, int]],
    stitched: np.ndarray,
    seams: Sequence[int],
) -> None:
    """Write all debug assets in one place for triage and tuning."""
    debug_dir.mkdir(parents=True, exist_ok=True)
    _write_image(debug_dir / "mask.png", cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
    _write_pair_previews(debug_dir, images, offsets)
    _write_placement_preview(debug_dir, placements, images[0].shape[:2])
    _write_seam_previews(debug_dir, stitched, seams)


def _json_dump(path: Path, payload: dict[str, Any]) -> None:
    """Write pretty-printed JSON metadata payload."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------
def stitch(config: StitchConfig) -> dict[str, Any]:
    """Execute end-to-end stitching and return metadata payload.

    Output metadata includes source/kept frame lists, dedupe decisions,
    per-pair offsets, global placements, and composition decisions.
    """
    source_files, images, static_top_crop = _prepare_images(config)
    mask, mask_meta = _build_match_mask(images, config)
    # "source_files" are all normalized inputs; "input_files" are dedupe-kept inputs.
    files, images, dedupe_meta = _collapse_duplicate_frames(source_files, images, mask, config)
    offsets: list[PairOffset] = []
    for idx in range(len(images) - 1):
        offset = _align_pair(images[idx], images[idx + 1], mask, config, idx)
        offsets.append(offset)
    _stabilize_low_confidence_dx(offsets, config)
    placements = _placements_from_offsets(offsets)
    footer_trim_px = int(mask_meta.get("bottom_sticky_px", 0))
    stitched, seams = _compose_panorama(
        images,
        placements,
        offsets,
        config,
        footer_trim_px=footer_trim_px,
    )

    _write_image(config.output_path, stitched)
    payload: dict[str, Any] = {
        "source_files": [path.name for path in source_files],
        "input_files": [path.name for path in files],
        "normalized_width": int(images[0].shape[1]),
        "normalized_height": int(images[0].shape[0]),
        "static_top_crop_px": int(static_top_crop),
        "mask": mask_meta,
        "dedupe": dedupe_meta,
        "composition": {"footer_trim_px": footer_trim_px},
        "pairs": [offset.to_json() for offset in offsets],
        "placements": [{"index": i, "x": int(x), "y": int(y)} for i, (x, y) in enumerate(placements)],
        "output_file": str(config.output_path),
    }
    _json_dump(config.offsets_path, payload)
    if config.debug_dir is not None:
        _write_debug(config.debug_dir, mask, images, offsets, placements, stitched, seams)
    return payload
