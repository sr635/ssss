# cc3.py

import numpy as np
import cv2
from typing import Optional, Dict, Tuple
from pathlib import Path

import pandas as pd

from skimage.morphology import remove_small_objects, white_tophat, disk
from skimage.segmentation import clear_border, find_boundaries
from skimage.measure import regionprops

import tifffile as tiff
import imageio.v2 as iio


# -------------------------------------------------------------------------
# Basic helpers
# -------------------------------------------------------------------------

def to_u8(a: np.ndarray) -> np.ndarray:
    """Normalize arbitrary array to uint8 (0-255) for visualization."""
    return cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def tophat(u8: np.ndarray, r: int) -> np.ndarray:
    """Small-scale white tophat to emphasize bright spots."""
    f = u8.astype(np.float32) / 255.0
    th = white_tophat(f, disk(max(1, int(r))))
    return to_u8(th)


def make_mip_uint8(stack_zyx: np.ndarray, clip_p=(1.0, 99.8)) -> np.ndarray:
    """
    Pure max-intensity projection from a 3D stack (Z,Y,X) to 2D uint8.

    This is meant for display / saving only:
    - NO deconvolution
    - NO Gaussian blur
    - NO resizing
    - Only percentile-based contrast stretching.
    """
    if stack_zyx.ndim != 3:
        raise ValueError(f"make_mip_uint8 expects (Z,Y,X), got {stack_zyx.shape}")

    mip = stack_zyx.max(axis=0).astype(np.float32)
    lo, hi = np.percentile(mip, clip_p)
    if hi <= lo:
        hi = lo + 1.0

    mip_norm = np.clip((mip - lo) / (hi - lo), 0.0, 1.0)
    return (mip_norm * 255.0).astype(np.uint8)

def save_raw_slice(
    stack_zyx: np.ndarray,
    out_dir: Path,
    img_name: str,
    channel_name: str = "CC3",
) -> None:
    """
    Save a true raw mid-Z slice (16-bit) for QC.
    This is as close as possible to what you see when scrolling in FIJI.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mid = stack_zyx.shape[0] // 2
    slice_raw = stack_zyx[mid].astype(np.uint16)

    tiff.imwrite(
        out_dir / f"{img_name}_{channel_name}_true_raw_midZ.tif",
        slice_raw,
        imagej=True,
    )

# -------------------------------------------------------------------------
# 1) 3D CC3 mask that keeps ONLY the brightest spots (slice-wise)
# -------------------------------------------------------------------------

def mask3d_brightest(
    stack_zyx: np.ndarray,
    params: dict,
    constrain_2d: Optional[np.ndarray] = None,
    debug_dirs: Optional[Dict[str, Path]] = None,
    img_name: Optional[str] = None,
    proj_label: str = "MIP",
) -> np.ndarray:
    """
    Build a 3D CC3 mask (Z,Y,X) that keeps only the *brightest* spots.
    This is a genuinely 3D mask, but we threshold / clean each Z-slice separately.

    Parameters in "params" (with defaults):

      norm_percentile : float, default 99.5
          Compute p = percentile of all nonzero voxels (global over stack),
          then normalize stack / p.

      rel_thresh      : float, default 0.6
          After normalization, voxels >= rel_thresh are kept.

      use_tophat      : bool, default True
          If True, apply white tophat (per slice) to emphasize small bright spots.
          This ONLY affects the debug views, not the threshold itself.

      tophat_r        : int, default 1
          Radius for the disk structuring element in the tophat.

      min_size        : int, default 5
          Minimum connected-component size per 2D slice.

    If "constrain_2d" is given (Y,X), the mask is restricted to that region
    (e.g. union of all DAPI nuclei).

    If "debug_dirs" + "img_name" are provided, we save:

      Raw/:
        <img>_<proj>_CC3_raw3D_u8.tif
        <img>_<proj>_CC3_raw3D_MIP.png

      Tophat/:
        <img>_<proj>_CC3_tophat3D_u8.tif
        <img>_<proj>_CC3_tophat3D_MIP.png

      Threshold/:
        <img>_<proj>_CC3_threshInit3D.tif
        <img>_<proj>_CC3_threshInit3D_MIP.png

      Mask/:
        <img>_<proj>_CC3_mask3D.tif
        <img>_<proj>_CC3_mask3D_MIP.png
    """
    if stack_zyx.ndim != 3:
        raise ValueError(f"mask3d_brightest expects (Z,Y,X), got {stack_zyx.shape}")

    Z, Y, X = stack_zyx.shape
    out = np.zeros((Z, Y, X), dtype=bool)

    # global normalization based on brightest voxels
    vals = stack_zyx[stack_zyx > 0].astype(np.float32)
    if vals.size > 0:
        p = np.percentile(vals, params.get("norm_percentile", 99.5))
        if p <= 0:
            p = float(vals.max())
    else:
        p = 1.0
    if p <= 0:
        p = 1.0

    norm_stack = np.clip(stack_zyx.astype(np.float32) / p, 0.0, 1.0)
    rel_thresh = float(params.get("rel_thresh", 0.6))
    min_size = int(params.get("min_size", 5))

    # Debug volumes (for visualization)
    save_debug = debug_dirs is not None and img_name is not None
    if save_debug:
        raw3d_u8 = np.zeros((Z, Y, X), dtype=np.uint8)
        tophat3d_u8 = np.zeros((Z, Y, X), dtype=np.uint8)
        thr_init3d = np.zeros((Z, Y, X), dtype=bool)
        thr_final3d = np.zeros((Z, Y, X), dtype=bool)

    for z in range(Z):
        sl = norm_stack[z]  # 0..1 float slice

        # 1) to uint8 for visualization
        u8 = (np.clip(sl, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        if save_debug:
            raw3d_u8[z] = u8

        # 2) optional tophat to boost puncta (for debug images only)
        if params.get("use_tophat", True):
            u8_th = tophat(u8, params.get("tophat_r", 1))
        else:
            u8_th = u8
        if save_debug:
            tophat3d_u8[z] = u8_th

        # 3) threshold using the normalized slice (brightest voxels only)
        thr = sl >= rel_thresh

        # 4) restrict to DAPI 2D union if provided
        if constrain_2d is not None:
            thr &= constrain_2d

        if save_debug:
            thr_init3d[z] = thr

        # 5) clean up
        thr = remove_small_objects(thr, min_size=min_size)
        thr = clear_border(thr)

        out[z] = thr
        if save_debug:
            thr_final3d[z] = thr

    # save debug stacks / MIPs
    if save_debug:
        raw_dir = debug_dirs["raw"]
        top_dir = debug_dirs["tophat"]
        thr_dir = debug_dirs["threshold"]
        mask_dir = debug_dirs["mask"]

        raw_dir.mkdir(parents=True, exist_ok=True)
        top_dir.mkdir(parents=True, exist_ok=True)
        thr_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        tiff.imwrite(
            raw_dir / f"{img_name}_{proj_label}_CC3_raw3D_u8.tif",
            raw3d_u8,
            imagej=True,
        )
        tiff.imwrite(
            top_dir / f"{img_name}_{proj_label}_CC3_tophat3D_u8.tif",
            tophat3d_u8,
            imagej=True,
        )
        tiff.imwrite(
            thr_dir / f"{img_name}_{proj_label}_CC3_threshInit3D.tif",
            (thr_init3d.astype(np.uint8) * 255),
            imagej=True,
        )
        tiff.imwrite(
            mask_dir / f"{img_name}_{proj_label}_CC3_mask3D.tif",
            (thr_final3d.astype(np.uint8) * 255),
            imagej=True,
        )

        mip_raw = raw3d_u8.max(axis=0)
        mip_top = tophat3d_u8.max(axis=0)
        mip_thr = (thr_init3d.astype(np.uint8) * 255).max(axis=0)
        mip_mask = (thr_final3d.astype(np.uint8) * 255).max(axis=0)

        iio.imwrite(
            raw_dir / f"{img_name}_{proj_label}_CC3_raw3D_MIP.png",
            mip_raw,
        )
        iio.imwrite(
            top_dir / f"{img_name}_{proj_label}_CC3_tophat3D_MIP.png",
            mip_top,
        )
        iio.imwrite(
            thr_dir / f"{img_name}_{proj_label}_CC3_threshInit3D_MIP.png",
            mip_thr,
        )
        iio.imwrite(
            mask_dir / f"{img_name}_{proj_label}_CC3_mask3D_MIP.png",
            mip_mask,
        )

    return out


# -------------------------------------------------------------------------
# 2) Generic bright-spots-inside-nuclei logic (FULL 3D)
# -------------------------------------------------------------------------

def _marker_brightspots_3d(
    marker_name: str,
    marker_zyx: np.ndarray,
    nuc_labels_zyx: np.ndarray,
    df_nuc3d: pd.DataFrame,
    px_um: float,
    z_um: float,
    global_percentile: float,
    min_bright_voxels: int,
    min_bright_fraction: float,
    top_fraction: float,
) -> Tuple[pd.DataFrame, Dict[str, float], np.ndarray]:
    """
    STRICT 3D bright-spot logic for CC3, but vectorised.

    Same logic as your original version, just replacing the
    per-voxel pandas groupby by np.bincount.
    """
    if marker_zyx.shape != nuc_labels_zyx.shape:
        raise ValueError(
            f"marker_zyx and nuc_labels_zyx must have same shape, "
            f"got {marker_zyx.shape} vs {nuc_labels_zyx.shape}"
        )

    marker = marker_zyx.astype(np.float32, copy=False)
    inside_nuc = nuc_labels_zyx > 0
    voxel_vol = (px_um ** 2) * z_um

    # --- intensity threshold based on inside-nucleus voxels ---
    vals = marker[inside_nuc]
    if vals.size > 0:
        thr_int = np.percentile(vals, global_percentile)
        if thr_int <= 0:
            thr_int = float(vals.max())
    else:
        thr_int = 0.0

    if thr_int <= 0:
        bright_mask = np.zeros_like(marker, dtype=bool)
    else:
        bright_mask = inside_nuc & (marker >= thr_int)

    # --- vectorised aggregation: bright voxels per nucleus ---
    labels_all = nuc_labels_zyx.ravel().astype(np.int32)
    bright_all = bright_mask.ravel().astype(np.uint8)
    valid = labels_all > 0

    labels_nuc = df_nuc3d["label"].to_numpy().astype(np.int32)
    nucleus_voxels = df_nuc3d["nucleus_voxels"].to_numpy().astype(np.int64)

    if np.any(valid):
        lab = labels_all[valid]
        br = bright_all[valid]
        max_label = int(lab.max())
        bright_counts = np.bincount(lab, weights=br, minlength=max_label + 1)
        bright_per_label = bright_counts[labels_nuc]
    else:
        bright_per_label = np.zeros_like(labels_nuc, dtype=np.int64)

    col_bright_vox = f"{marker_name}_bright_voxels_3D"
    col_bright_frac = f"{marker_name}_bright_fraction_3D"
    col_is_pos = f"{marker_name}_is_positive"
    col_pos_vox = f"{marker_name}_pos_voxels_3D"
    col_pos_vol = f"{marker_name}_pos_volume_um3"
    col_pos_frac = f"{marker_name}_pos_fraction_3D"

    df_marker = df_nuc3d[["label", "nucleus_voxels"]].copy()
    df_marker[col_bright_vox] = bright_per_label.astype(int)
    df_marker[col_bright_frac] = np.where(
        nucleus_voxels > 0,
        bright_per_label / nucleus_voxels,
        0.0,
    )

    # --- absolute filter ---
    abs_bool = (
        (df_marker[col_bright_vox] >= int(min_bright_voxels))
        & (df_marker[col_bright_frac] >= float(min_bright_fraction))
    )

    # --- relative filter: keep only top X% brightest nuclei ---
    frac_vals = df_marker[col_bright_frac].to_numpy()
    valid_frac = frac_vals > 0
    if np.any(valid_frac):
        rel_thr = np.quantile(frac_vals[valid_frac], top_fraction)
        rel_thr = max(float(min_bright_fraction), float(rel_thr))
    else:
        rel_thr = float(min_bright_fraction)
    rel_bool = df_marker[col_bright_frac] >= rel_thr

    pos_bool = abs_bool & rel_bool
    df_marker[col_is_pos] = pos_bool

    df_marker[col_pos_vox] = np.where(pos_bool, df_marker[col_bright_vox], 0).astype(int)
    df_marker[col_pos_vol] = df_marker[col_pos_vox] * voxel_vol
    df_marker[col_pos_frac] = np.where(
        nucleus_voxels > 0,
        df_marker[col_pos_vox] / nucleus_voxels,
        0.0,
    )

    df_marker["voxel_volume_um3"] = voxel_vol
    df_marker["nucleus_volume_um3"] = nucleus_voxels * voxel_vol

    n_total = int(df_marker.shape[0])
    n_pos = int(pos_bool.sum())
    frac_pos = float(n_pos / n_total) if n_total > 0 else 0.0
    total_vol = float(df_marker.loc[pos_bool, col_pos_vol].sum())

    summary = {
        "marker": marker_name,
        "n_total_nuclei": n_total,
        "n_positive_cells": n_pos,
        "fraction_positive_cells": frac_pos,
        "total_pos_volume_um3": total_vol,
        "voxel_volume_um3": voxel_vol,
        "global_percentile": float(global_percentile),
        "intensity_threshold": float(thr_int),
        "min_bright_voxels": int(min_bright_voxels),
        "min_bright_fraction": float(min_bright_fraction),
        "top_fraction": float(top_fraction),
        "pipeline_steps": (
            "1) take CC3 intensities inside nuclei; "
            "2) define bright voxels as above a high global percentile; "
            "3) count bright voxels/fraction per nucleus; "
            "4) apply absolute thresholds on bright_vox and fraction; "
            "5) keep only nuclei in the top {:.0f}% of bright_fraction."
        ).format((1.0 - top_fraction) * 100.0),
    }

    return df_marker, summary, bright_mask


def cc3_brightspots_3d(
    marker_zyx: np.ndarray,
    nuc_labels_zyx: np.ndarray,
    df_nuc3d: pd.DataFrame,
    px_um: float,
    z_um: float,
    global_percentile: float = 98.5, # ran as 99.0 but some spots were not counted
    min_bright_voxels: int = 20,
    min_bright_fraction: float = 0.05, 
    top_fraction: float = 0.90, # before 0.95 (to 10%)
) -> Tuple[pd.DataFrame, Dict[str, float], np.ndarray]:
    """
    Public CC3-specific wrapper to use in the main script.

    Parameters (good strict defaults):

      global_percentile : 99.9
          Only the top 0.1% brightest CC3 voxels (inside nuclei) are considered.

      min_bright_voxels : 8
          A nucleus needs at least 8 such voxels to be considered.

      min_bright_fraction : 0.02
          At least 2% of its nuclear voxels must be bright.

      top_fraction : 0.95
          Among nuclei that pass the above, only those in the top 5%
          of bright_fraction are called CC3-positive.

    Returns:
      df_cc3      - per-nucleus metrics + CC3_is_positive flag
      summary     - per-image summary dict
      bright_mask - 3D boolean mask of bright voxels inside nuclei
    """
    return _marker_brightspots_3d(
        "CC3",
        marker_zyx,
        nuc_labels_zyx,
        df_nuc3d,
        px_um,
        z_um,
        global_percentile,
        min_bright_voxels,
        min_bright_fraction,
        top_fraction,
    )

# -------------------------------------------------------------------------
# 3) Simple 2D overlays
# -------------------------------------------------------------------------

def dapi_plus_mask_overlay(
    dapi_mip_u8: np.ndarray,
    mask_mip_u8: np.ndarray,
    mask_color=(255, 255, 255),
) -> np.ndarray:
    """
    Create an RGB image like your Fiji merge:
      - DAPI MIP in blue channel
      - marker 3D mask MIP drawn in "mask_color" (default: white)

    dapi_mip_u8 : 2D uint8 (DAPI MIP)
    mask_mip_u8 : 2D uint8 (0 / 255 MIP of bright 3D mask)
    """
    if dapi_mip_u8.ndim != 2:
        raise ValueError("dapi_mip_u8 must be 2D uint8")

    h, w = dapi_mip_u8.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)

    # DAPI as blue
    rgb[..., 2] = dapi_mip_u8

    # marker mask as white (or whatever color you choose)
    mask_bool = mask_mip_u8 > 0
    rgb[mask_bool] = mask_color

    return rgb

def cc3_overlay(
    u8_cc3: np.ndarray,
    mask_2d: np.ndarray,
    color=(255, 0, 0),
    thick: int = 1,
) -> np.ndarray:
    """
    Overlay a 2D CC3 mask (e.g. union of bright spots) on a uint8 CC3 image.
    "mask_2d" is any boolean 2D mask (same shape as u8_cc3).
    """
    if u8_cc3.ndim == 2:
        rgb = cv2.cvtColor(u8_cc3, cv2.COLOR_GRAY2BGR)
    else:
        rgb = u8_cc3.copy()

    bnd = find_boundaries(mask_2d.astype(bool), mode="outer")
    if thick > 1:
        bnd = cv2.dilate(
            bnd.astype(np.uint8),
            np.ones((thick, thick), np.uint8),
            iterations=1,
        ).astype(bool)
    rgb[bnd] = color
    return rgb


def overlay_positive_boundaries(
    base_mip_u8: np.ndarray,
    labels_2d: np.ndarray,
    positive_labels: np.ndarray,
    color=(255, 0, 0),
    thick: int = 1,
) -> np.ndarray:
    """
    Draw watershed-style boundaries ONLY for CC3+ nuclei.

    - base_mip_u8 : 2D uint8 image (DAPI MIP, CC3 MIP, or any base)
    - labels_2d   : 2D nuclei label image (same label IDs as df_nuc3d['label'])
    - positive_labels : 1D array/list of integer labels that are CC3-positive

    The output is an RGB image: base image + red boundaries around positive nuclei.
    """
    if base_mip_u8.ndim == 2:
        rgb = cv2.cvtColor(base_mip_u8, cv2.COLOR_GRAY2BGR)
    else:
        rgb = base_mip_u8.copy()

    pos_labels = np.unique(positive_labels.astype(int))
    pos_mask = np.isin(labels_2d, pos_labels)
    bnd = find_boundaries(pos_mask, mode="outer")
    if thick > 1:
        bnd = cv2.dilate(
            bnd.astype(np.uint8),
            np.ones((thick, thick), np.uint8),
            iterations=1,
        ).astype(bool)
    rgb[bnd] = color
    return rgb


def overlay_positive_circles(
    base_mip_u8: np.ndarray,
    labels_2d: np.ndarray,
    positive_labels: np.ndarray,
    color=(255, 0, 0),
    thick: int = 1,
) -> np.ndarray:
    """
    Legacy name: "circles", but now we simply delineate the corresponding
    positive nuclei, same as overlay_positive_boundaries.

    - base_mip_u8 : 2D uint8 image (DAPI MIP, CC3 MIP, or any base)
    - labels_2d   : 2D nuclei label image
    - positive_labels : 1D array/list with integer labels that are CC3-positive
    """
    if base_mip_u8.ndim == 2:
        rgb = cv2.cvtColor(base_mip_u8, cv2.COLOR_GRAY2BGR)
    else:
        rgb = base_mip_u8.copy()

    pos_labels = np.unique(positive_labels.astype(int))
    pos_mask = np.isin(labels_2d, pos_labels)
    bnd = find_boundaries(pos_mask, mode="outer")
    if thick > 1:
        bnd = cv2.dilate(
            bnd.astype(np.uint8),
            np.ones((thick, thick), np.uint8),
            iterations=1,
        ).astype(bool)
    rgb[bnd] = color
    return rgb


# -------------------------------------------------------------------------
# 4) High-level convenience function:
#    run FULL CC3 pipeline + save CSV + overlays
# -------------------------------------------------------------------------

def run_cc3_pipeline(
    marker_zyx: np.ndarray,
    nuc_labels_zyx: np.ndarray,
    nuc_labels_2d: np.ndarray,
    df_nuc3d: pd.DataFrame,
    px_um: float,
    z_um: float,
    out_dir: Path,
    img_name: str,
    base_for_overlay: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Convenience wrapper that:
      1) runs cc3_brightspots_3d (full 3D bright-spot detection inside nuclei)
      2) saves per-nucleus CSV and image-level summary CSV
      3) saves 3D bright-mask as TIFF + MIP
      4) saves overlays with ONLY CC3+ nuclei:
            - watershed-style boundary overlay
            - circle overlay

    Expected shapes:
      - marker_zyx:    (Z,Y,X)   raw CC3 channel
      - nuc_labels_zyx:(Z,Y,X)   3D nuclei label image
      - nuc_labels_2d: (Y,X)     2D nuclei labels used for overlay (same IDs)

    Returns:
      df_cc3, summary
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    save_raw_slice(marker_zyx, out_dir, img_name, channel_name="CC3")

    # 1) run 3D bright-spot pipeline
    df_cc3, summary, bright_mask_zyx = cc3_brightspots_3d(
        marker_zyx=marker_zyx,
        nuc_labels_zyx=nuc_labels_zyx,
        df_nuc3d=df_nuc3d,
        px_um=px_um,
        z_um=z_um,
    )

    # 2) save per-nucleus CSV + summary CSV
    df_cc3.to_csv(out_dir / f"{img_name}_CC3_per_nucleus.csv", index=False)
    pd.DataFrame([summary]).to_csv(
        out_dir / f"{img_name}_CC3_summary.csv", index=False
    )

    # 3) save 3D bright-mask + MIP
    tiff.imwrite(
        out_dir / f"{img_name}_CC3_bright_mask_3D.tif",
        (bright_mask_zyx.astype(np.uint8) * 255),
        imagej=True,
    )

    cc3_mip_u8 = make_mip_uint8(marker_zyx)
    bright_mip_u8 = (bright_mask_zyx.astype(np.uint8) * 255).max(axis=0)

    iio.imwrite(out_dir / f"{img_name}_CC3_raw_MIP.png", cc3_mip_u8)
    iio.imwrite(out_dir / f"{img_name}_CC3_bright_mask_MIP.png", bright_mip_u8)

    if base_for_overlay is not None:
        if base_for_overlay.ndim == 3:
            base_gray = cv2.cvtColor(base_for_overlay, cv2.COLOR_BGR2GRAY)
        else:
            base_gray = base_for_overlay

        dapi_cc3_merge = dapi_plus_mask_overlay(
            dapi_mip_u8=base_gray,
            mask_mip_u8=bright_mip_u8,
            mask_color=(255, 255, 255),
        )

        tiff.imwrite(
            out_dir / f"{img_name}_CC3_DAPI_mask_merge.tif",
            dapi_cc3_merge,
        )

    # 4) overlays: only CC3+ nuclei
    pos_labels = df_cc3.loc[df_cc3["CC3_is_positive"], "label"].astype(int).values

    if base_for_overlay is None:
        base_for_overlay = cc3_mip_u8

    # watershed-style boundaries around positive nuclei
    boundary_overlay = overlay_positive_boundaries(
        base_mip_u8=base_for_overlay,
        labels_2d=nuc_labels_2d,
        positive_labels=pos_labels,
        color=(255, 0, 0),
        thick=1,
    )
    tiff.imwrite(
        out_dir / f"{img_name}_CC3_positive_boundaries.tif",
        boundary_overlay,
    )

    # circles around positive nuclei
    circle_overlay = overlay_positive_circles(
        base_mip_u8=base_for_overlay,
        labels_2d=nuc_labels_2d,
        positive_labels=pos_labels,
        color=(255, 0, 0),
        thick=1,
    )
    tiff.imwrite(
        out_dir / f"{img_name}_CC3_positive_circles.tif",
        circle_overlay,
    )

    return df_cc3, summary
