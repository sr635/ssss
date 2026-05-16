"""Helper functions for main.py"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import nd2
import imageio.v2 as iio

from skimage.segmentation import find_boundaries
from skimage.io import imsave


def _mps_available() -> bool:
    try:
        return torch.backends.mps.is_available()
    except Exception:
        return False


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def iter_nd2_paths(input_path: str | Path) -> List[Path]:
    p = Path(input_path)
    if not p.is_dir():
        raise FileNotFoundError(f"INPUT_FOLDER must be a directory: {input_path}")
    return sorted([f for f in p.iterdir() if f.suffix.lower() == ".nd2"])


def norm_img(a: np.ndarray) -> np.ndarray:
    """
    Percentile-based normalization (used e.g. for DAPI QC PNGs).
    """
    a = np.asarray(a, dtype=np.float32)
    p1, p99 = np.percentile(a, [1, 99])
    if not np.isfinite(p1) or not np.isfinite(p99) or p99 <= p1:
        lo, hi = float(a.min()), float(a.max())
        if hi <= lo:
            hi = lo + 1.0
    else:
        lo, hi = p1, p99
    return np.clip((a - lo) / (hi - lo + 1e-8), 0, 1)


def save_raw_channel(img2d: np.ndarray, outpath: Path):
    """
    Save a raw projection with percentile-based contrast (similar to ImageJ auto).
    """
    u8 = (norm_img(img2d) * 255.0 + 0.5).astype(np.uint8)
    iio.imwrite(outpath, u8, compress_level=4)


def _save_png(path: Path, img: np.ndarray):
    img = img.astype(np.uint8, copy=False)
    imsave(str(path), img, check_contrast=False)


def project_from_czyx(arr_czyx: np.ndarray, mode: str) -> np.ndarray:
    """
    arr_czyx: (C, Z, Y, X) → (C, Y, X) projection.
    """
    mode = mode.lower()
    if mode == "max":
        proj = arr_czyx.max(axis=1)
        return proj.astype(arr_czyx.dtype, copy=False)
    elif mode == "mean":
        return arr_czyx.mean(axis=1, dtype=np.float32)
    elif mode == "median":
        return np.median(arr_czyx, axis=1).astype(np.float32, copy=False)
    else:
        raise ValueError(f"Unknown projection mode: {mode}")


def load_nd2_images_fullstack(nd2_path: Path) -> List[Tuple[str, np.ndarray]]:
    """
    Load ND2 and return [(name, CZYX array)] with axes forced to (C,Z,Y,X).
    """
    with nd2.ND2File(str(nd2_path)) as f:
        sizes = dict(f.sizes)
        axes = list(sizes.keys())  # e.g. ['T','Z','C','Y','X']

    data = nd2.imread(str(nd2_path))
    data = np.asarray(data)

    wanted_axes = {"C", "Z", "Y", "X"}
    for ax in list(axes):
        if ax not in wanted_axes:
            idx = axes.index(ax)
            data = np.take(data, indices=0, axis=idx)
            axes.pop(idx)

    if "Y" not in axes or "X" not in axes:
        raise ValueError(f"ND2 {nd2_path.name} missing Y/X axes after cleaning; axes={axes}")

    if "C" not in axes:
        data = np.expand_dims(data, axis=0)
        axes.insert(0, "C")

    if "Z" not in axes:
        y_idx = axes.index("Y")
        data = np.expand_dims(data, axis=y_idx)
        axes.insert(y_idx, "Z")

    order = [axes.index(a) for a in ["C", "Z", "Y", "X"]]
    arr_czyx = np.transpose(data, order)

    print(f"Loaded ND2 {nd2_path.name}. Shape CZYX={arr_czyx.shape}")
    return [(nd2_path.stem, arr_czyx)]


def save_positive_overlay(
    base_mip: np.ndarray,
    nuc_labels_2d: np.ndarray,
    pos_labels: np.ndarray,
    out_path: Path,
    color=(0.0, 1.0, 0.0),
):
    """
    (Legacy helper, not used with new Ki67/CC3 modules anymore.)
    Draw ONLY the perimeter of positive nuclei on top of the given channel (base_mip).
    """
    base = norm_img(base_mip)
    rgb = np.stack([base, base, base], axis=-1)

    bnd_all = find_boundaries(nuc_labels_2d, mode="outer")
    pos_mask = np.isin(nuc_labels_2d, pos_labels)
    bnd_pos = np.logical_and(bnd_all, pos_mask)

    rgb[bnd_pos] = color
    iio.imwrite(out_path, (rgb * 255.0 + 0.5).astype(np.uint8), compress_level=4)
