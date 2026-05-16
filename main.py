# main_ki67_cc3_sox2_nd2.py
# Python 3.9+
#
# ND2-only 2.5D/3D analysis for:
#   - DAPI nuclei (2D Cellpose → 2.5D labels repeated through Z)
#   - SOX2  (3D per-nucleus metrics via sox2.py)
#   - KI67  (3D nuclear bright-spots → positive / negative nuclei, overlays)
#   - CC3   (3D nuclear bright-spots → positive / negative nuclei, overlays)
#
# Requires modules (already used in your 53BP1 pipeline):
#   dapi.py : segment_nuclei_2d, dapi_overlay
#   sox2.py    : sox2_3d_metrics
#   ki67.py     : run_ki67_pipeline  (new 3D Ki67 script)
#   cc3.py       : run_cc3_pipeline   (new 3D CC3 script)
#
# Output per image (per-marker scripts also save their own CSVs & overlays):
#   - *_DAPI_raw.png, *_KI67_raw.png, *_CC3_raw.png, *_SOX2_raw.png
#   - *_DAPI_nuclei_overlay.png
#   - KI67/KI67+ overlays from ki67.run_ki67_pipeline
#   - CC3/CC3+ overlays from cc3.run_cc3_pipeline
#   - *_per_nucleus_all_markers_3D.csv
# and a global per-image summary:
#   - GLOBAL_summary_per_image_3D.csv
#
# INPUT: ND2 stacks with channels [DAPI, KI67, CC3, SOX2] (C index configurable).

# BASADO EN MAINNNNNN_copy

from __future__ import annotations

import os
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple

# Fix possible invalid CWD (e.g. unmounted volume) for torch / others
try:
    Path.cwd()
except FileNotFoundError:
    try:
        os.chdir(Path(__file__).resolve().parent)
    except Exception:
        os.chdir(Path.home())

import numpy as np
import pandas as pd
import torch
import csv
import traceback

from skimage.segmentation import find_boundaries
from skimage.measure import regionprops_table

from cellpose import models

# --- marker modules you already have ---
from dapi import (
    segment_nuclei_2d,
    dapi_overlay,
)


from ki67 import run_ki67_pipeline
from cc3 import run_cc3_pipeline

# --- Helpers (imported from helper.py) ---
from helper import (
    _mps_available,
    ensure_dir,
    iter_nd2_paths,
    norm_img,
    save_raw_channel,
    _save_png,
    project_from_czyx,
    load_nd2_images_fullstack,
)


# -------------------------------------------------------------------------
# 1) Settings
# -------------------------------------------------------------------------

# ND2 input folder
INPUT_FOLDER = "C:\\Users\\tobia\\Desktop\\nesc images M1"

# Base output directory
BASE_OUT_DIR = "C:\\Users\\tobia\\Desktop\\output"

# Channel order (C index) – adjust for your ND2
CHANNELS: Dict[str, int] = {
    "DAPI": 0,
    "KI67": 2,
    "CC3":  1,
}

# Physical pixel sizes (µm)
PIXEL_SIZE_UM = 0.7334963   # XY
Z_SIZE_UM     = 1    # Z

# Projection for 2D nuclei segmentation / previews
PROJECTION_MODE = "max"          # "max" | "mean" | "median"
PROJ_LABEL = {"max": "MIP", "mean": "AIP", "median": "MedIP"}

# Preview toggles
SAVE_PREVIEWS = True

# Cellpose settings (same style as 53BP1 script)
#MODEL_TYPE   = "cyto3"   # or "nuclei"
FLOW_THR     = -2
CELLPROB_THR = -2
# Minimum 2D nucleus area (in pixels) to keep after Cellpose
MIN_NUCLEUS_AREA_2D = 120   # try 100–150; increase if you still see tiny blobs



# KI67/CC3 analysis toggles
PROCESS_KI67_3D = True
PROCESS_CC3_3D  = True

# Device selection for Cellpose
USE_GPU = True
USE_MPS = True


# Initialize device for Cellpose
if USE_GPU and torch.cuda.is_available():
    device = torch.device("cuda")
    print("Using CUDA GPU for Cellpose.")
elif USE_MPS and _mps_available():
    device = torch.device("mps")
    print("Using Apple MPS (Metal) for Cellpose.")
else:
    device = torch.device("cpu")
    print("Using CPU for Cellpose.")

CELLPPOSE_MODEL = models.CellposeModel(device=device, model_type="nuclei")


# -------------------------------------------------------------------------
# 2) Main pipeline
# -------------------------------------------------------------------------

def main():
    run_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(BASE_OUT_DIR) / f"Analysis_KI67_CC3_ND2_{run_time}"
    ensure_dir(out_root)

    print(f"\nProjection mode: {PROJECTION_MODE}")
    print(f"Input folder: {INPUT_FOLDER}")
    print(f"Output root:  {out_root}")

    nd2_paths = iter_nd2_paths(INPUT_FOLDER)
    if not nd2_paths:
        print(f"No ND2 files found in {INPUT_FOLDER}")
        return
    print(f"\nFound {len(nd2_paths)} ND2 file(s).")

    # global per-image summary
    summary_rows: List[dict] = []

    # track ND2 files that fail to load (e.g. corrupted ChunkMap)
    corrupted_files: List[dict] = []

    for nd2_file in nd2_paths:
        print(f"\n===== Processing ND2 file: {nd2_file.name} =====")

        # --- try to load ND2, skip if corrupted ---
        try:
           print(">>> BEFORE ND2 LOAD")
           stacks = load_nd2_images_fullstack(nd2_file)
           print(">>> AFTER ND2 LOAD")
        except ValueError as e:
            # specifically catch corrupted ChunkMap error
            msg = str(e)
            if "Invalid ChunkMap signature" in msg:
                print(f"[WARN] Skipping corrupted ND2 file (Invalid ChunkMap): {nd2_file}")
                corrupted_files.append({
                    "file": str(nd2_file),
                    "error": msg,
                    "exception_type": type(e).__name__,
                    "traceback": traceback.format_exc(),
                })
                continue  # skip to next ND2 file
            else:
                # some other ValueError: re-raise so you still see real bugs
                raise
        except Exception as e:
            # optional: if ANY other loader issue happens, also skip+log
            print(f"[WARN] Skipping ND2 file due to unexpected error: {nd2_file}")
            corrupted_files.append({
                "file": str(nd2_file),
                "error": str(e),
                "exception_type": type(e).__name__,
                "traceback": traceback.format_exc(),
            })
            continue

        # if we are here, ND2 loaded successfully
        for idx, (img_name, arr_czyx) in enumerate(stacks, start=1):
            C, Z, Y, X = arr_czyx.shape
            print(f"--- Image [{idx}]: {img_name} | CZYX={arr_czyx.shape} ---")

            if max(CHANNELS.values()) >= C:
                print("  >> Skipping: channel indices out of range.")
                continue

            out_dir = out_root / nd2_file.stem 
            ensure_dir(out_dir)

            # 3D volumes per channel
            dapi_zyx = arr_czyx[CHANNELS["DAPI"]].astype(np.float32, copy=False)
            ki67_zyx = arr_czyx[CHANNELS["KI67"]].astype(np.float32, copy=False)
            cc3_zyx  = arr_czyx[CHANNELS["CC3"]].astype(np.float32, copy=False)

            # projection for 2D nuclei segmentation / marker overlays
            arr_cyx = project_from_czyx(arr_czyx, PROJECTION_MODE)
            proj_label = PROJ_LABEL[PROJECTION_MODE]

            dapi_2d = arr_cyx[CHANNELS["DAPI"]]
            ki67_2d = arr_cyx[CHANNELS["KI67"]]
            cc3_2d  = arr_cyx[CHANNELS["CC3"]]

            # --- Raw projections (QC) ---
            save_raw_channel(dapi_2d, out_dir / f"{img_name}_{proj_label}_DAPI_raw.png")
            save_raw_channel(ki67_2d, out_dir / f"{img_name}_{proj_label}_KI67_raw.png")
            save_raw_channel(cc3_2d,  out_dir / f"{img_name}_{proj_label}_CC3_raw.png")

            # --- DAPI nuclei (2D Cellpose) ---
            u8_dapi = (norm_img(dapi_2d) * 255.0 + 0.5).astype(np.uint8)
            print("STEP A: before Cellpose")

            nuc_lab_2d = segment_nuclei_2d(
                u8_dapi,
                cp_model=CELLPPOSE_MODEL,
                flow_thr=FLOW_THR,
                cellprob_thr=CELLPROB_THR,
                min_area=MIN_NUCLEUS_AREA_2D,  
            )
            print("STEP B: after Cellpose")

            nuc_lab_2d = nuc_lab_2d.astype(np.int32)

            # for sanity check: this count should now be 300, not 315
            unique_labels = np.unique(nuc_lab_2d)
            unique_labels = unique_labels[unique_labels > 0]
            print(f"DAPI nuclei (2D, after filtering, DAPI-only script): {unique_labels.size}")

            # real nucleus count: number of unique labels > 0
            unique_labels = np.unique(nuc_lab_2d)
            unique_labels = unique_labels[unique_labels > 0]  # ignore background
            n_cells = unique_labels.size

            print(f"  DAPI nuclei (2D, after filtering): {n_cells}")

            if n_cells == 0:
                print("  [WARN] No nuclei segmented, skipping image.")
                continue

            # 2.5D nuclei: repeat 2D labels across Z
            nuc_labels_zyx = np.repeat(nuc_lab_2d[None, ...], Z, axis=0)

            # DAPI nuclei overlay (for checking segmentation itself)
            if SAVE_PREVIEWS:
                dapi_ov = dapi_overlay(u8_dapi, nuc_lab_2d, color=(0, 0, 255), thick=2)
                _save_png(
                    out_dir / f"{img_name}_{proj_label}_DAPI_3D_nuclei_overlay.png",
                    dapi_ov,
                )

            # --- per-nucleus 3D geometry (2.5D) ---
            voxel_vol = (PIXEL_SIZE_UM ** 2) * Z_SIZE_UM
            props3d = regionprops_table(
                nuc_labels_zyx,
                properties=("label", "area", "bbox"),
            )
            df_nuc3d = pd.DataFrame(props3d)
            df_nuc3d.rename(columns={"area": "nucleus_voxels"}, inplace=True)
            df_nuc3d["volume_um3"] = df_nuc3d["nucleus_voxels"] * voxel_vol
            df_nuc3d["z_min"] = df_nuc3d.pop("bbox-0")
            df_nuc3d["y_min"] = df_nuc3d.pop("bbox-1")
            df_nuc3d["x_min"] = df_nuc3d.pop("bbox-2")
            df_nuc3d["z_max"] = df_nuc3d.pop("bbox-3")
            df_nuc3d["y_max"] = df_nuc3d.pop("bbox-4")
            df_nuc3d["x_max"] = df_nuc3d.pop("bbox-5")

            df_nuc3d["lif_file"] = nd2_file.name
            df_nuc3d["image_name"] = img_name
            df_nuc3d["projection"] = proj_label
            
            print(f"  N nuclei in df_nuc3d (3D table used by Ki67/CC3): {df_nuc3d.shape[0]}")
            print(f"  Max label in nuc_lab_2d: {nuc_lab_2d.max()}")

            # ---------------- 3D SOX2 metrics ----------------
            per_marker_dfs: List[pd.DataFrame] = []
            marker_summaries: Dict[str, dict] = {}

            

            # ---------------- 3D KI67 bright-spot metrics via new module ----------------
            if PROCESS_KI67_3D:
                print("  -> Computing KI67 3D bright-spot metrics (inside nuclei) + overlays...")
                ki67_out_dir = out_dir / "KI67"
                img_name_with_proj = f"{img_name}_{proj_label}"

                df_ki67_3d, ki67_summary = run_ki67_pipeline(
                    marker_zyx=ki67_zyx,
                    nuc_labels_zyx=nuc_labels_zyx,
                    nuc_labels_2d=nuc_lab_2d,
                    df_nuc3d=df_nuc3d,
                    px_um=PIXEL_SIZE_UM,
                    z_um=Z_SIZE_UM,
                    out_dir=ki67_out_dir,
                    img_name=img_name_with_proj,
                    base_for_overlay=u8_dapi,  # overlays on DAPI MIP: ONLY Ki67+ nuclei circled
                )

                # add image metadata and keep for merged CSV
                df_ki67_3d["lif_file"] = nd2_file.name
                df_ki67_3d["image_name"] = img_name
                df_ki67_3d["projection"] = proj_label
                per_marker_dfs.append(df_ki67_3d)
                marker_summaries["KI67"] = ki67_summary

            # ---------------- 3D CC3 bright-spot metrics via new module ----------------
            if PROCESS_CC3_3D:
                print("  -> Computing CC3 3D bright-spot metrics (inside nuclei) + overlays...")
                cc3_out_dir = out_dir / "CC3"
                img_name_with_proj = f"{img_name}_{proj_label}"

                df_cc3_3d, cc3_summary = run_cc3_pipeline(
                    marker_zyx=cc3_zyx,
                    nuc_labels_zyx=nuc_labels_zyx,
                    nuc_labels_2d=nuc_lab_2d,
                    df_nuc3d=df_nuc3d,
                    px_um=PIXEL_SIZE_UM,
                    z_um=Z_SIZE_UM,
                    out_dir=cc3_out_dir,
                    img_name=img_name_with_proj,
                    base_for_overlay=u8_dapi,  # overlays on DAPI MIP: ONLY CC3+ nuclei circled
                )

                df_cc3_3d["lif_file"] = nd2_file.name
                df_cc3_3d["image_name"] = img_name
                df_cc3_3d["projection"] = proj_label
                per_marker_dfs.append(df_cc3_3d)
                marker_summaries["CC3"] = cc3_summary

            # ---------------- Merge per-nucleus tables ----------------
            df_merged = df_nuc3d.copy()
            for df_m in per_marker_dfs:
                cols_to_drop = ["lif_file", "image_name", "projection", "nucleus_voxels"]
                cols_to_drop = [c for c in cols_to_drop if c in df_m.columns]
                df_merged = df_merged.merge(
                    df_m.drop(columns=cols_to_drop),
                    on="label",
                    how="left",
                )

            df_merged.to_csv(
                out_dir / f"{img_name}_{proj_label}_per_nucleus_all_markers_3D.csv",
                index=False,
            )

            # ---------------- Per-image summary row ----------------
            summary_row = {
                "lif_file": nd2_file.name,
                "image_name": img_name,
                "projection": proj_label,
                "n_nuclei_3D": int(df_nuc3d["label"].nunique()),
            }
            for mname, s in marker_summaries.items():
                summary_row[f"{mname}_n_positive_cells"] = s["n_positive_cells"]
                summary_row[f"{mname}_fraction_positive_cells"] = s[
                    "fraction_positive_cells"
                ]
                summary_row[f"{mname}_total_pos_volume_um3"] = s[
                    "total_pos_volume_um3"
                ]
            summary_rows.append(summary_row)

    # ---------------- Global summary CSV ----------------
    if summary_rows:
        df_summary = pd.DataFrame(summary_rows)
        df_summary.to_csv(
            out_root / "GLOBAL_summary_per_image_3D.csv",
            index=False,
        )

    # ---------------- Corrupted ND2 log ----------------
    if corrupted_files:
        log_path = out_root / "CORRUPTED_nd2_files.csv"
        with log_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["file", "error", "exception_type", "traceback"],
            )
            writer.writeheader()
            writer.writerows(corrupted_files)

        print(f"\n[INFO] Skipped {len(corrupted_files)} corrupted ND2 file(s).")
        print(f"[INFO] Details written to: {log_path}")
    else:
        print("\n[INFO] No corrupted ND2 files detected.")

    print("\nAll ND2 stacks processed (DAPI nuclei + KI67/CC3 3D metrics).")

if __name__ == "__main__":
    main()
