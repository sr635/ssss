"""
DAPI-specific analysis for Ki67 / CC3 / SOX2 ND2 stacks.

- 2D nuclei segmentation (Cellpose on a 2D projection)
- 3D DAPI mask (slice-wise thresholding)
- 2.5D nuclei labels: 2D labels extruded through Z and clipped by 3D DAPI mask
- 3D/2.5D per-nucleus DAPI intensity metrics for CSV
"""

from pathlib import Path
from typing import Optional, Dict, Tuple

import numpy as np
import pandas as pd
import cv2
import imageio.v2 as iio
from tifffile import imwrite as tiff_imwrite

from skimage.morphology import remove_small_objects, white_tophat, disk
from skimage.segmentation import clear_border, find_boundaries
from skimage.measure import label as sk_label, regionprops_table

from cellpose import models, core


# -------------------------------------------------------------------------
# Utility functions
# -------------------------------------------------------------------------
def to_u8(a: np.ndarray) -> np.uint8:
    """
    Normalize an array to uint8 [0, 255].
    """
    return cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def tophat(u8: np.ndarray, r: int) -> np.uint8:
    """
    White tophat filter for background suppression.
    """
    f = u8.astype(np.float32) / 255.0
    th = white_tophat(f, disk(max(1, int(r))))
    return to_u8(th)


# -------------------------------------------------------------------------
# 3D DAPI mask construction (slice-wise)
# -------------------------------------------------------------------------
def mask3d_slicewise(
    stack_zyx: np.ndarray,
    params: dict,
    constrain_2d: Optional[np.ndarray] = None,
    debug_dirs: Optional[Dict[str, Path]] = None,
    img_name: Optional[str] = None,
    proj_label: str = "MIP",
) -> np.ndarray:
    """
    Build a 3D DAPI mask slice-by-slice from a (Z, Y, X) stack.

    params keys (all optional):
      - "use_tophat": bool, default True
      - "tophat_r": int, default 1
      - "guide_pct": float, default 70
          percentile for intensity threshold per slice
      - "min_size": int, default 1
          2D min object area per slice (in pixels)
      - "min_size_3d": int, default 0
          3D min object volume (in voxels) over the Z-stack

    constrain_2d:
      Optional 2D boolean mask (Y, X) to restrict thresholded pixels
      (e.g. union of 2D nuclei).

    If debug_dirs is given (e.g. preview_dirs["dapi"]), we save:

      Raw/:
        <img>_<proj>_DAPI_raw3D_u8.tif
        <img>_<proj>_DAPI_raw3D_MIP.png

      Tophat/:
        <img>_<proj>_DAPI_tophat3D_u8.tif
        <img>_<proj>_DAPI_tophat3D_MIP.png

      Threshold/:
        <img>_<proj>_DAPI_threshInit3D.tif
        <img>_<proj>_DAPI_threshInit3D_MIP.png

      Mask/:
        <img>_<proj>_DAPI_mask3D.tif
        <img>_<proj>_DAPI_mask3D_MIP.png
    """
    Z, Y, X = stack_zyx.shape
    out = np.zeros((Z, Y, X), dtype=bool)

    use_tophat = params.get("use_tophat", True)
    tophat_r = params.get("tophat_r", 1)
    guide_pct = params.get("guide_pct", 70)
    min_size_2d = params.get("min_size", 1)  # per-slice 2D min area

    # Debug volumes
    save_debug = debug_dirs is not None and img_name is not None
    if save_debug:
        raw3d_u8 = np.zeros((Z, Y, X), dtype=np.uint8)
        tophat3d_u8 = np.zeros((Z, Y, X), dtype=np.uint8)
        thr_init3d = np.zeros((Z, Y, X), dtype=bool)
        thr_final3d = np.zeros((Z, Y, X), dtype=bool)

    # ---- per-slice threshold + 2D cleanup ----
    for z in range(Z):
        # 1) raw slice → u8
        u8 = to_u8(stack_zyx[z])
        if save_debug:
            raw3d_u8[z] = u8

        # 2) optional tophat for background suppression
        if use_tophat:
            u8_th = tophat(u8, tophat_r)
        else:
            u8_th = u8
        if save_debug:
            tophat3d_u8[z] = u8_th

        # 3) percentile-based threshold
        thr = u8_th > np.percentile(u8_th, guide_pct)

        # 4) restrict to 2D nuclei union if provided
        if constrain_2d is not None:
            thr &= constrain_2d

        if save_debug:
            thr_init3d[z] = thr

        # 5) per-slice clean up (2D)
        thr = remove_small_objects(thr, min_size=min_size_2d)
        thr = clear_border(thr)

        out[z] = thr
        if save_debug:
            thr_final3d[z] = thr

    # ---- optional 3D cleanup (remove tiny 3D blobs) ----
    min_size_3d = params.get("min_size_3d", 0)
    if min_size_3d > 0:
        lab3d = sk_label(out)  # 3D connected components
        lab3d = remove_small_objects(lab3d, min_size=min_size_3d)
        out = lab3d > 0

    # ---- save debug stacks / MIPs ----
    if save_debug:
        raw_dir = debug_dirs["raw"]
        top_dir = debug_dirs["tophat"]
        thr_dir = debug_dirs["threshold"]
        mask_dir = debug_dirs["mask"]

        raw_dir.mkdir(parents=True, exist_ok=True)
        top_dir.mkdir(parents=True, exist_ok=True)
        thr_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        # 3D stacks (before 3D cleanup, i.e. per-slice final mask)
        tiff_imwrite(
            raw_dir / f"{img_name}_{proj_label}_DAPI_raw3D_u8.tif",
            raw3d_u8,
            imagej=True,
        )
        tiff_imwrite(
            top_dir / f"{img_name}_{proj_label}_DAPI_tophat3D_u8.tif",
            tophat3d_u8,
            imagej=True,
        )
        tiff_imwrite(
            thr_dir / f"{img_name}_{proj_label}_DAPI_threshInit3D.tif",
            (thr_init3d.astype(np.uint8) * 255),
            imagej=True,
        )
        tiff_imwrite(
            mask_dir / f"{img_name}_{proj_label}_DAPI_mask3D.tif",
            (thr_final3d.astype(np.uint8) * 255),
            imagej=True,
        )

        # 2D MIPs
        mip_raw = raw3d_u8.max(axis=0)
        mip_top = tophat3d_u8.max(axis=0)
        mip_thr = (thr_init3d.astype(np.uint8) * 255).max(axis=0)
        mip_mask = (thr_final3d.astype(np.uint8) * 255).max(axis=0)

        iio.imwrite(
            raw_dir / f"{img_name}_{proj_label}_DAPI_raw3D_MIP.png",
            mip_raw,
        )
        iio.imwrite(
            top_dir / f"{img_name}_{proj_label}_DAPI_tophat3D_MIP.png",
            mip_top,
        )
        iio.imwrite(
            thr_dir / f"{img_name}_{proj_label}_DAPI_threshInit3D_MIP.png",
            mip_thr,
        )
        iio.imwrite(
            mask_dir / f"{img_name}_{proj_label}_DAPI_mask3D_MIP.png",
            mip_mask,
        )

    return out


# -------------------------------------------------------------------------
# Cellpose model + nuclei segmentation (2D)
# -------------------------------------------------------------------------
def make_cellpose_model(model_type: str = "cyto3", use_gpu: bool = False):
    """
    Create a CellposeModel instance.

    model_type:
        e.g. "cyto3", "nuclei", etc.
    use_gpu:
        whether to use GPU (if available)
    """
    core.use_gpu(use_gpu)
    return models.CellposeModel(gpu=use_gpu, model_type=model_type)


def segment_nuclei_2d(
    u8_dapi: np.ndarray,
    cp_model,
    flow_thr: float,
    cellprob_thr: float,
    min_area: int = 0,
    downsample_factor: float = 1.0,
) -> np.ndarray:
    """
    Run Cellpose 2D nuclei segmentation on a single DAPI projection (uint8),
    optionally on a downsampled version for speed.

    downsample_factor:
        1.0 = no downsampling (original behaviour)
        0.5 = half-res in X and Y (≈ 4x fewer pixels, much faster)
    """
    # original size
    H, W = u8_dapi.shape[:2]

    img_for_cp = u8_dapi
    use_down = downsample_factor < 0.999

    if use_down:
        new_W = max(1, int(round(W * downsample_factor)))
        new_H = max(1, int(round(H * downsample_factor)))
        img_for_cp = cv2.resize(
            u8_dapi,
            (new_W, new_H),
            interpolation=cv2.INTER_AREA,
        )

    # --- Cellpose eval on (possibly) smaller image ---
    masks, _, _ = cp_model.eval(
        img_for_cp,
        channels=[0, 0],           # single-channel nuclei
        batch_size=1,
        normalize=True,
        flow_threshold=flow_thr,
        cellprob_threshold=cellprob_thr,
        do_3D=False,
        resample=False,
        augment=False,
    )

    masks = masks.astype(np.int32)

    # optional: remove tiny nuclei on the *downsampled* grid
    if min_area > 0:
        from skimage.morphology import remove_small_objects
        masks = remove_small_objects(masks, min_size=min_area)

    # --- upscale labels back to original size if needed ---
    if use_down:
        masks = cv2.resize(
            masks.astype(np.int32),
            (W, H),
            interpolation=cv2.INTER_NEAREST,
        )

    return masks


# -------------------------------------------------------------------------
# 2.5D nuclei labels (2D → 3D upgrade)
# -------------------------------------------------------------------------
def build_nuclei_2p5d_labels(
    nuc_lab_2d: np.ndarray,
    dapi_mask_3d: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Upgrade 2D nuclei labels (Y, X) to a 2.5D label volume (Z, Y, X).

    Strategy:
      - Copy the same 2D labels to every Z slice.
      - If dapi_mask_3d is given, clip labels by that 3D mask:
         label_3d[z, :, :] = nuc_lab_2d where dapi_mask_3d[z] is True, else 0.

    This gives you per-nucleus 3D volumes that follow the DAPI signal
    in Z, while shape in XY comes from the 2D Cellpose segmentation.
    """
    Y, X = nuc_lab_2d.shape

    if dapi_mask_3d is None:
        # Simple extrusion: same labels on all slices
        # shape -> (Z, Y, X)
        raise ValueError("dapi_mask_3d cannot be None for 2.5D upgrade in this pipeline.")

    Z, Ym, Xm = dapi_mask_3d.shape
    assert Ym == Y and Xm == X, "DAPI mask shape does not match nuclei 2D shape."

    nuc_lab_3d = np.zeros((Z, Y, X), dtype=np.int32)

    for z in range(Z):
        sl = nuc_lab_2d.copy()
        sl[~dapi_mask_3d[z]] = 0
        nuc_lab_3d[z] = sl

    return nuc_lab_3d


# -------------------------------------------------------------------------
# 3D/2.5D DAPI stats for CSV
# -------------------------------------------------------------------------
def dapi_nuclei_table_2p5d(
    nuc_lab_2d: np.ndarray,
    dapi_stack_zyx: np.ndarray,
    dapi_mask_3d: np.ndarray,
    pixel_size_xy: Optional[float] = None,
    z_step: Optional[float] = None,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Build 2.5D nuclei labels and compute per-nucleus 3D/2.5D DAPI metrics.

    Returns:
      nuc_lab_3d: (Z, Y, X) int32 label volume
      df: DataFrame with:
          - label
          - volume_vox  (number of voxels in 3D)
          - dapi_mean_3d
          - dapi_max_3d
          - (optionally) volume_um3 if pixel sizes are provided
    """
    # upgrade labels to 2.5D
    nuc_lab_3d = build_nuclei_2p5d_labels(nuc_lab_2d, dapi_mask_3d)

    # 3D regionprops
    props = regionprops_table(
        nuc_lab_3d,
        intensity_image=dapi_stack_zyx,
        properties=("label", "area", "mean_intensity", "max_intensity"),
    )
    df = pd.DataFrame(props)
    df = df.rename(
        columns={
            "area": "volume_vox",
            "mean_intensity": "dapi_mean_3d",
            "max_intensity": "dapi_max_3d",
        }
    )

    # Optional: volume in µm^3
    if pixel_size_xy is not None and z_step is not None:
        voxel_vol = float(pixel_size_xy) * float(pixel_size_xy) * float(z_step)
        df["volume_um3"] = df["volume_vox"] * voxel_vol

    return nuc_lab_3d, df


# -------------------------------------------------------------------------
# Overlay helper (still 2D, just for QA)
# -------------------------------------------------------------------------
def dapi_overlay(
    u8_dapi: np.ndarray,
    nuc_lab: np.ndarray,
    color=(0, 0, 255),
    thick: int = 2,
) -> np.ndarray:
    """
    Create an RGB overlay of nuclei boundaries on top of the DAPI image (2D QA).

    u8_dapi:
        2D uint8 DAPI image.
    nuc_lab:
        2D label image of nuclei.
    color:
        (B, G, R) in OpenCV style.
    thick:
        boundary thickness in pixels.

    Returns:
        3-channel uint8 RGB image with boundaries drawn.
    """
    rgb = np.dstack([u8_dapi] * 3)
    bnd = find_boundaries(nuc_lab, mode="outer")

    if thick > 1:
        bnd = cv2.dilate(
            bnd.astype(np.uint8),
            np.ones((thick, thick), np.uint8),
            iterations=1,
        ).astype(bool)

    rgb[bnd] = color
    return rgb
