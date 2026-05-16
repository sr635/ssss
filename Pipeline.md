# DAPI + Ki67 + CC3 + SOX2 Analysis Pipeline

This workflow implements a combined image-analysis pipeline for microscopy stacks that contain these **four channels**:
- **DAPI** (nuclei segmentation + nucleus metrics + label map)
- **Ki67** (per-nucleus positivity from 3D bright-voxel mask + bright-voxel metrics + overlays)
- **CC3** (per-nucleus positivity from bright-voxel detection inside nuclei + bright-voxel metrics + overlays)
- **SOX2** (per-nucleus intensity + bright-voxel metrics)

## What this pipeline does

### High-level logic
The pipeline iterates over microscopy **stacks** and then over **images within each stack**, extracts the channels, creates a projection, and then runs four channel-specific workflows: **DAPI**, **Ki67**, **CC3**, **SOX2**.

### Outputs
At the end, the outputs produced are:
- **Per-nucleus table**  
  Nucleus ID, 2D morphology, (optional) 2.5D/volume proxy, DAPI intensity metrics, QC flags.
- **Ki67 per-nucleus metrics**  
  3D bright-voxel counts/fractions per nucleus, positivity flag (**Ki67_is_positive**), positive-volume proxies, QC flags.
- **CC3 per-nucleus metrics**  
  Bright-voxel counts/fractions per nucleus, positivity flag (**CC3_is_positive**), positive-volume proxies, QC flags.
- **SOX2 per-nucleus metrics**  
  Mean/Max/Sum intensity, bright voxel count, bright fraction, QC flags.
- **Preview images / QC overlays** per module  
  Nuclei overlays, masked intensity previews, bright-mask MIPs, positivity overlays (boundaries/circles), etc.

> **Important dependency:** DAPI runs first and produces the **nucleus label map / mask** used by Ki67/CC3/SOX2 for “per-nucleus” aggregation.

## Input data assumptions

### Required
1. A multichannel microscopy stack that contains at least:
   - DAPI channel
   - Ki67 channel
   - CC3 channel
   - SOX2 channel
2. Z-stacks are expected for steps that operate on full volumes.

### Expected format
- The overview diagram assumes stack handling in **CZYX** ordering.
- Each “image in stack” is processed independently (with shared configuration).

---

## Pipeline steps in detail

## 1) Stack loop and image loop (orchestration layer)
1. Check whether any stacks are available.
2. Load the next stack (**CZYX**).
3. Check whether the stack contains images to process.
4. Extract the **4 channels** (DAPI, Ki67, CC3, SOX2).
5. Create a projection (Max/Mean/Median) for 2D-based segmentation/metrics steps and previews/QC overlays.
6. Run per-channel workflows.
7. Repeat for the next image in the stack.
8. Repeat for the next stack until none remain.

![Pipeline overview](../Flowcharts/5_ki67_cc3_Analysis.jpg)

## 2) DAPI workflow (nuclei segmentation + 2D/2.5D metrics)
The DAPI branch is responsible for **nucleus detection/segmentation** and generating a **label image** that can be used to assign marker positivity and per-nucleus metrics.

It is noteworthy that this pipeline processes DAPI image stacks (Z, Y, X) but not in a true 3D segmentation. Instead, we generated a pseudo-3D (2.5D) DAPI mask by thresholding and cleaning each Z-slice independently and stacking the results into a 3D boolean volume. This produces a volume-shaped mask that is useful for restricting downstream analysis in 3D stacks, but it should be interpreted as slice-wise thresholding since it's not a true 3D instance segmentation (no cross-slice linking/3D object modeling).

Steps: 
1. Extract DAPI in ZYX order.
2. Normalize to uint8.
3. Max intensity projection.
4. Segment nuclei with **Cellpose** (model: `cyto3`).
5. Obtain nucleus label image.
6. If no nuclei found → stop DAPI branch for that image.
7. If nuclei found:
   - Count nuclei
   - Expand to 2.5D and repeat over Z-stack (construct a 3D DAPI mask)
   - Compute 2D metrics and 2.5D volume
8. Save previews:
   - DAPI overlay
   - Raw channel preview

**Key artifact produced by this module**
- A nucleus label map / mask used downstream for:
  - Assigning per-nucleus marker positivity (Ki67 / CC3)
  - Computing per-nucleus SOX2 metrics (and any other markers)
  - Restricting bright-voxel masks to nuclei

![DAPI](../Flowcharts/1_DAPI.jpg)

## 3) Ki67 Workflow (3D Bright-Spot Mask + Per-nucleus Positivity + Overlays)
This module analyzes **Ki67** signal in a **3D** fashion by constructing a bright-voxel mask (slice-wise thresholding, stacked into 3D) and aggregating signal **per nucleus** using the DAPI-derived nuclei labels.

It applies Ki67-specific preprocessing for detection (mild 3D Gaussian smoothing + coarse 3D background subtraction). Importantly, in the current implementation **a nucleus is called Ki67-positive as soon as it contains at least one bright voxel** from the 3D bright mask.

### Steps 
1. Extract Ki67 **3D stack**
2. Preprocess Ki67 for detection (3D blur + background subtraction + clip)
3. Normalize by high global percentile (stack-wise) and threshold at a **relative brightness** cutoff
4. Restrict bright voxels to inside nuclei (using DAPI 3D labels/mask)
5. Clean slice-wise (remove small objects, clear border) and build a 3D bright-voxel mask
6. Aggregate per-nucleus bright-voxel metrics:
   - Bright voxel count
   - Bright fraction (bright voxels / nucleus voxels)
   - Positive voxel count/volume proxies (for positive nuclei)
   - Positivity flag (**Ki67_is_positive** = bright_voxels > 0)
7. Save outputs:
   - Per-nucleus CSV + image-level summary CSV
   - Bright-mask 3D TIFF + bright-mask MIP
   - Overlays for **Ki67-positive nuclei only** (boundary overlay + circle overlay)
   - Optional DAPI + Ki67 mask merge (Fiji-like)

![Ki67](../Flowcharts/5_KI67.jpg)

#### The Outputs Produced for this specific module:
- **Per-nucleus Ki67 metrics**
  - `KI67_bright_voxels_3D`
  - `KI67_bright_fraction_3D`
  - `KI67_is_positive` (positivity = any bright voxel)
  - `KI67_pos_voxels_3D`, `KI67_pos_volume_um3`, `KI67_pos_fraction_3D`
  - QC flags (if used)
- **Image-level Ki67 summary**
  - Number of nuclei, number/fraction positive, total positive volume proxy, thresholds used
- **Preview/QC images**
  - True raw mid-Z slice TIFF
  - Ki67 raw MIP PNG
  - Bright-mask MIP PNG
  - Positive nuclei overlays (boundaries + circles)
  - Optional DAPI+mask merge TIFF

## 4) CC3 Workflow (Bright Voxels Inside Nuclei + Strict Positivity + Overlays)

This module computes **CC3 positivity** by detecting very bright CC3 voxels **inside nuclei** and then applying **strict per-nucleus filters** (absolute + relative/top-fraction) before calling a nucleus CC3-positive.

Unlike Ki67 (where positivity is “any bright voxel”), the CC3 implementation:
- defines bright voxels via a **high global percentile** of intensities inside nuclei, and
- calls nuclei positive only if they pass:
  - a minimum bright-voxel count and bright fraction (**absolute thresholds**), and
  - a “top fraction” rule that keeps only the brightest nuclei among those candidates (**relative filter**).

### Steps 
1. Extract CC3 **3D stack**
2. Restrict analysis to inside nuclei (DAPI-derived labels/mask)
3. Compute intensity threshold as a high **global percentile** of CC3 intensities inside nuclei
4. Build a 3D bright-voxel mask: inside_nuclei AND CC3 >= intensity_threshold
5. Aggregate per-nucleus bright-voxel metrics (vectorized):
   - Bright voxel count
   - Bright fraction
6. Apply positivity filters:
   - Absolute thresholds: `min_bright_voxels` AND `min_bright_fraction`
   - Relative threshold: keep only nuclei above a quantile determined by `top_fraction`
7. Save outputs:
   - Per-nucleus CSV + image-level summary CSV
   - Bright-mask 3D TIFF + bright-mask MIP
   - Overlays for **CC3-positive nuclei only** (boundary overlay + circle overlay)
   - Optional DAPI + CC3 mask merge (Fiji-like)

![CC3](../Flowcharts/5_CC3.jpg)

#### The Outputs Produced for this specific module:
- **Per-nucleus CC3 metrics**
  - `CC3_bright_voxels_3D`
  - `CC3_bright_fraction_3D`
  - `CC3_is_positive` (strict thresholding + top-fraction filter)
  - `CC3_pos_voxels_3D`, `CC3_pos_volume_um3`, `CC3_pos_fraction_3D`
  - QC flags (if used)
- **Image-level CC3 summary**
  - Number of nuclei, number/fraction positive, total positive volume proxy, thresholds used
- **Preview/QC images**
  - True raw mid-Z slice TIFF
  - CC3 raw MIP PNG
  - Bright-mask MIP PNG
  - Positive nuclei overlays (boundaries + circles)
  - Optional DAPI+mask merge TIFF

## 5) SOX2 Workflow (Per-nucleus Intensity + Bright-Voxel Metrics)
This module computes **per-nucleus SOX2 intensity** features by masking the SOX2 channel with the DAPI-derived nuclei mask/labels.
It follows the same logic pattern as other “per-nucleus” intensity modules, with an additional **aggregate statistics** step.

### Steps 
1. Extract SOX2 **3D stack**.
2. Normalize intensity.
3. Apply DAPI nucleus mask.
4. Compute per-nucleus metrics:
   - Max, Mean, Sum intensity
5. Count bright voxels.
6. Calculate bright fraction.
7. Aggregate per-image statistics.
8. Save SOX2 metrics.

![SOX2](../Flowcharts/2_SOX2.jpg)

#### The Outputs Produced for this specific module:
- **Per-nucleus SOX2 metrics**
  - Mean / Max / Sum intensity (within each nucleus)
  - Bright voxel count (per nucleus)
  - Bright fraction (bright voxels / total voxels in nucleus)
  - QC flags (if used)
- **Aggregate statistics** (image-level summary derived from per-nucleus data)
  - e.g., mean/median across nuclei, distributions, counts, etc. (as implemented)