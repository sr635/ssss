# ki67.py

import numpy as np
import cv2
from typing import Optional, Dict, Tuple
from pathlib import Path

import pandas as pd

from skimage.morphology import remove_small_objects, white_tophat, disk
from skimage.segmentation import clear_border, find_boundaries
from skimage.measure import regionprops
from scipy.ndimage import gaussian_filter, median_filter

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
    channel_name: str = "KI67",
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
# 1) 3D Ki67 mask that keeps ONLY the brightest spots (slice-wise)
# -------------------------------------------------------------------------

def preprocess_ki67(marker_zyx: np.ndarray) -> np.ndarray:
    """
    Ki67-specific denoising:

    1) mild 3D Gaussian blur to suppress single-pixel noise
    2) subtract a coarse 3D background (median filter)
    3) clip negatives to 0

    Only used for detection (overlays/plots still use raw signal).
    """
    m = marker_zyx.astype(np.float32, copy=False)

    # Slight smoothing: kill speckle, keep bigger blobs
    m_blur = gaussian_filter(m, sigma=(0.5, 1.0, 1.0))

    # Coarse background estimate
    bg = median_filter(m_blur, size=(3, 9, 9))

    m_corr = m_blur - bg
    m_corr[m_corr < 0] = 0.0
    return m_corr

def mask3d_brightest(
    stack_zyx: np.ndarray,
    params: dict,
    constrain_2d: Optional[np.ndarray] = None,
    debug_dirs: Optional[Dict[str, Path]] = None,
    img_name: Optional[str] = None,
    proj_label: str = "MIP",
) -> np.ndarray:
    """
    Build a 3D Ki67 mask (Z,Y,X) that keeps only the *brightest* spots.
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
        <img>_<proj>_KI67_raw3D_u8.tif
        <img>_<proj>_KI67_raw3D_MIP.png

      Tophat/:
        <img>_<proj>_KI67_tophat3D_u8.tif
        <img>_<proj>_KI67_tophat3D_MIP.png

      Threshold/:
        <img>_<proj>_KI67_threshInit3D.tif
        <img>_<proj>_KI67_threshInit3D_MIP.png

      Mask/:
        <img>_<proj>_KI67_mask3D.tif
        <img>_<proj>_KI67_mask3D_MIP.png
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
            raw_dir / f"{img_name}_{proj_label}_KI67_raw3D_u8.tif",
            raw3d_u8,
            imagej=True,
        )
        tiff.imwrite(
            top_dir / f"{img_name}_{proj_label}_KI67_tophat3D_u8.tif",
            tophat3d_u8,
            imagej=True,
        )
        tiff.imwrite(
            thr_dir / f"{img_name}_{proj_label}_KI67_threshInit3D.tif",
            (thr_init3d.astype(np.uint8) * 255),
            imagej=True,
        )
        tiff.imwrite(
            mask_dir / f"{img_name}_{proj_label}_KI67_mask3D.tif",
            (thr_final3d.astype(np.uint8) * 255),
            imagej=True,
        )

        mip_raw = raw3d_u8.max(axis=0)
        mip_top = tophat3d_u8.max(axis=0)
        mip_thr = (thr_init3d.astype(np.uint8) * 255).max(axis=0)
        mip_mask = (thr_final3d.astype(np.uint8) * 255).max(axis=0)

        iio.imwrite(
            raw_dir / f"{img_name}_{proj_label}_KI67_raw3D_MIP.png",
            mip_raw,
        )
        iio.imwrite(
            top_dir / f"{img_name}_{proj_label}_KI67_tophat3D_MIP.png",
            mip_top,
        )
        iio.imwrite(
            thr_dir / f"{img_name}_{proj_label}_KI67_threshInit3D_MIP.png",
            mip_thr,
        )
        iio.imwrite(
            mask_dir / f"{img_name}_{proj_label}_KI67_mask3D_MIP.png",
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
    norm_percentile: float,
    bright_rel_thresh: float,
    min_bright_voxels: int,
    min_bright_fraction: float,
    top_fraction: float,
) -> Tuple[pd.DataFrame, Dict[str, float], np.ndarray]:
    """
    3D bright-spot logic.

    Positivity rule:
      -> A nucleus is POSITIVE as soon as it contains at least one bright voxel
         from the 3D mask (bright_voxels > 0).
    """

    if marker_zyx.shape != nuc_labels_zyx.shape:
        raise ValueError(
            f"marker_zyx and nuc_labels_zyx must have same shape, "
            f"got {marker_zyx.shape} vs {nuc_labels_zyx.shape}"
        )

    marker = marker_zyx.astype(np.float32, copy=False)
    voxel_vol = (px_um ** 2) * z_um

    # --- global intensity normalization ---
    vals = marker[marker > 0]
    if vals.size > 0:
        p = np.percentile(vals, norm_percentile)
        if p <= 0:
            p = float(vals.max())
    else:
        p = 1.0
    if p <= 0:
        p = 1.0

    marker_norm = np.clip(marker / p, 0.0, 1.0)

    # --- bright voxels, restricted to nuclei ---
    bright_mask = marker_norm >= float(bright_rel_thresh)
    inside_nuc = nuc_labels_zyx > 0
    bright_mask &= inside_nuc

    labels_1d = nuc_labels_zyx.ravel()
    bright_1d = bright_mask.ravel()
    valid = labels_1d > 0

    col_bright_vox = f"{marker_name}_bright_voxels_3D"
    col_bright_frac = f"{marker_name}_bright_fraction_3D"
    col_is_pos = f"{marker_name}_is_positive"
    col_pos_vox = f"{marker_name}_pos_voxels_3D"
    col_pos_vol = f"{marker_name}_pos_volume_um3"
    col_pos_frac = f"{marker_name}_pos_fraction_3D"

    # --- no nuclei / no signal case ---
    if not np.any(valid):
        df_marker = df_nuc3d[["label", "nucleus_voxels"]].copy()
        df_marker[col_bright_vox] = 0
        df_marker[col_bright_frac] = 0.0
        df_marker[col_is_pos] = False
        df_marker[col_pos_vox] = 0
        df_marker[col_pos_vol] = 0.0
        df_marker[col_pos_frac] = 0.0
        df_marker["voxel_volume_um3"] = voxel_vol
        df_marker["nucleus_volume_um3"] = df_marker["nucleus_voxels"] * voxel_vol

        summary = {
            "marker": marker_name,
            "n_total_nuclei": int(df_marker.shape[0]),
            "n_positive_cells": 0,
            "fraction_positive_cells": 0.0,
            "total_pos_volume_um3": 0.0,
            "voxel_volume_um3": voxel_vol,
            "norm_percentile": float(norm_percentile),
            "bright_rel_thresh": float(bright_rel_thresh),
            "min_bright_voxels": int(min_bright_voxels),
            "min_bright_fraction": float(min_bright_fraction),
            "norm_value": float(p),
            "pipeline_steps": (
                "1) normalize marker by global high percentile; "
                "2) threshold at rel_thresh; "
                "3) restrict to 3D nuclei; "
                "4) count bright voxels per nucleus; "
                "5) nucleus is positive if bright_voxels > 0."
            ),
        }
        return df_marker, summary, bright_mask

    # --- aggregate bright voxels per nucleus ---
    tmp = pd.DataFrame({
        "label": labels_1d[valid].astype(np.int32),
        "bright": bright_1d[valid].astype(np.int8),
    })

    agg = (
        tmp.groupby("label", sort=False)["bright"]
        .agg(bright_vox="sum")
        .reset_index()
    )

    df_marker = df_nuc3d[["label", "nucleus_voxels"]].copy()
    df_marker = df_marker.merge(agg, on="label", how="left")
    df_marker["bright_vox"] = df_marker["bright_vox"].fillna(0).astype(int)

    df_marker[col_bright_vox] = df_marker["bright_vox"]
    df_marker[col_bright_frac] = np.where(
        df_marker["nucleus_voxels"] > 0,
        df_marker["bright_vox"] / df_marker["nucleus_voxels"],
        0.0,
    )

    # *** NEW: positivity = any signal in the 3D mask ***
    pos_bool = df_marker["bright_vox"] > 0
    df_marker[col_is_pos] = pos_bool

    df_marker[col_pos_vox] = np.where(pos_bool, df_marker["bright_vox"], 0).astype(int)
    df_marker[col_pos_vol] = df_marker[col_pos_vox] * voxel_vol
    df_marker[col_pos_frac] = np.where(
        df_marker["nucleus_voxels"] > 0,
        df_marker[col_pos_vox] / df_marker["nucleus_voxels"],
        0.0,
    )

    df_marker["voxel_volume_um3"] = voxel_vol
    df_marker["nucleus_volume_um3"] = df_marker["nucleus_voxels"] * voxel_vol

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
        "norm_percentile": float(norm_percentile),
        "bright_rel_thresh": float(bright_rel_thresh),
        "min_bright_voxels": int(min_bright_voxels),
        "min_bright_fraction": float(min_bright_fraction),
        "norm_value": float(p),
        "pipeline_steps": (
            "1) normalize marker by global high percentile; "
            "2) threshold at rel_thresh to get a 3D mask; "
            "3) restrict mask to 3D nuclei; "
            "4) count mask voxels per nucleus; "
            "5) nucleus is positive if it has any mask voxels (>0)."
        ),
    }
    return df_marker, summary, bright_mask

def ki67_brightspots_3d(
    marker_zyx: np.ndarray,
    nuc_labels_zyx: np.ndarray,
    df_nuc3d: pd.DataFrame,
    px_um: float,
    z_um: float,
    norm_percentile: float = 99.8,
    bright_rel_thresh: float = 0.90,
    min_bright_voxels: int = 20,
    min_bright_fraction: float = 0.05,
    top_fraction: float = 0.90,
) -> Tuple[pd.DataFrame, Dict[str, float], np.ndarray]:
    marker_denoised = preprocess_ki67(marker_zyx)
    return _marker_brightspots_3d(
        "KI67",
        marker_denoised,      # <-- use denoised Ki67 for detection
        nuc_labels_zyx,
        df_nuc3d,
        px_um,
        z_um,
        norm_percentile,
        bright_rel_thresh,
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

def ki67_overlay(
    u8_ki67: np.ndarray,
    mask_2d: np.ndarray,
    color=(255, 0, 0),
    thick: int = 1,
) -> np.ndarray:
    """
    Overlay a 2D Ki67 mask (e.g. union of bright spots) on a uint8 Ki67 image.
    "mask_2d" is any boolean 2D mask (same shape as u8_ki67).
    """
    if u8_ki67.ndim == 2:
        rgb = cv2.cvtColor(u8_ki67, cv2.COLOR_GRAY2BGR)
    else:
        rgb = u8_ki67.copy()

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
    Draw watershed-style boundaries ONLY for Ki67+ nuclei.

    - base_mip_u8 : 2D uint8 image (DAPI MIP, Ki67 MIP, or any base)
    - labels_2d   : 2D nuclei label image (same label IDs as df_nuc3d['label'])
    - positive_labels : 1D array/list of integer labels that are Ki67-positive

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
    if base_mip_u8.ndim == 2:
        overlay = np.dstack([base_mip_u8] * 3)
    else:
        overlay = base_mip_u8.copy()

    pos_set = set(int(l) for l in np.unique(positive_labels) if l > 0)
    if not pos_set:
        return overlay

    for prop in regionprops(labels_2d):
        lab = int(prop.label)
        if lab not in pos_set:
            continue

        cy, cx = prop.centroid
        cy, cx = int(round(cy)), int(round(cx))

        # radius from area (circle with same area)
        radius = max(4, int(np.sqrt(prop.area / np.pi)))

        cv2.circle(overlay, (cx, cy), radius, color, thick)

    return overlay

# -------------------------------------------------------------------------
# 4) High-level convenience function:
#    run FULL Ki67 pipeline + save CSV + overlays
# -------------------------------------------------------------------------

def run_ki67_pipeline(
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
      1) runs ki67_brightspots_3d (full 3D bright-spot detection inside nuclei)
      2) saves per-nucleus CSV and image-level summary CSV
      3) saves 3D bright-mask as TIFF + MIP
      4) saves overlays with ONLY Ki67+ nuclei:
            - watershed-style boundary overlay
            - circle overlay

    Expected shapes:
      - marker_zyx:    (Z,Y,X)   raw Ki67 channel
      - nuc_labels_zyx:(Z,Y,X)   3D nuclei label image
      - nuc_labels_2d: (Y,X)     2D nuclei labels used for overlay (same IDs)

    Returns:
      df_ki67, summary
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    save_raw_slice(marker_zyx, out_dir, img_name, channel_name="KI67")

    # 1) run 3D bright-spot pipeline
    df_ki67, summary, bright_mask_zyx = ki67_brightspots_3d(
        marker_zyx=marker_zyx,
        nuc_labels_zyx=nuc_labels_zyx,
        df_nuc3d=df_nuc3d,
        px_um=px_um,
        z_um=z_um,
    )

    # 2) save per-nucleus CSV + summary CSV
    df_ki67.to_csv(out_dir / f"{img_name}_KI67_per_nucleus.csv", index=False)
    pd.DataFrame([summary]).to_csv(
        out_dir / f"{img_name}_KI67_summary.csv", index=False
    )

    # 3) save 3D bright-mask + MIP
    tiff.imwrite(
        out_dir / f"{img_name}_KI67_bright_mask_3D.tif",
        (bright_mask_zyx.astype(np.uint8) * 255),
        imagej=True,
    )

    ki67_mip_u8 = make_mip_uint8(marker_zyx)
    bright_mip_u8 = (bright_mask_zyx.astype(np.uint8) * 255).max(axis=0)

    iio.imwrite(out_dir / f"{img_name}_KI67_raw_MIP.png", ki67_mip_u8)
    iio.imwrite(out_dir / f"{img_name}_KI67_bright_mask_MIP.png", bright_mip_u8)

    # 3b) DAPI + KI67-mask merge like in Fiji, if DAPI MIP is provided
    if base_for_overlay is not None:
        # assume base_for_overlay is a 2D DAPI MIP (uint8)
        if base_for_overlay.ndim == 3:
            # if you accidentally pass an RGB image, convert to gray
            base_gray = cv2.cvtColor(base_for_overlay, cv2.COLOR_BGR2GRAY)
        else:
            base_gray = base_for_overlay

        dapi_ki67_merge = dapi_plus_mask_overlay(
            dapi_mip_u8=base_gray,
            mask_mip_u8=bright_mip_u8,
            mask_color=(255, 255, 255),  # or (0,255,0) for green
        )

        tiff.imwrite(
            out_dir / f"{img_name}_KI67_DAPI_mask_merge.tif",
            dapi_ki67_merge,
        )

    # 4) overlays: only Ki67+ nuclei
    pos_labels = df_ki67.loc[df_ki67["KI67_is_positive"], "label"].astype(int).values

    if base_for_overlay is None:
        base_for_overlay = ki67_mip_u8

    # watershed-style boundaries around positive nuclei
    boundary_overlay = overlay_positive_boundaries(
        base_mip_u8=base_for_overlay,
        labels_2d=nuc_labels_2d,
        positive_labels=pos_labels,
        color=(255, 0, 0),
        thick=1,
    )
    tiff.imwrite(
        out_dir / f"{img_name}_KI67_positive_boundaries.tif",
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
        out_dir / f"{img_name}_KI67_positive_circles.tif",
        circle_overlay,
    )

    return df_ki67, summary

