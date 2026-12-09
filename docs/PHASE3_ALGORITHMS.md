# Phase 3 — Damage Region Identification: Algorithms & Architecture

## 1. Classical CV Heuristics vs. Actual Deep Learning AI

A core engineering principle in this phase is **never presenting deterministic image-processing heuristics as a trained neural network**.

| Aspect | Classical CV Heuristic (`ClassicalDamageDetector`) | Deep Learning Model (`DeepLearningDamageDetector`) |
| --- | --- | --- |
| **How it works** | Deterministic OpenCV rules: thresholding, Canny/Sobel edges, top-hat/black-hat morphology, median residuals | Learned pixel-wise multi-class segmentation (U-Net / SegFormer / Mask2Former exported to ONNX) |
| **API / UI flag** | `detector_kind = "classical_cv_heuristic"`, `is_ai_model = false` | `detector_kind = "deep_learning_model"`, `is_ai_model = true` |
| **Strengths** | Zero model download, fast CPU execution, explainable per-defect branches | Understands scene semantics (distinguishes real hairlines/tree branches from scratches) |
| **Limitations** | High-contrast textures (fences, eyelashes, text) can trigger false positives | Requires trained weights at `ai_engine/model_weights/damage_seg.onnx` |

Both classes implement `BaseDamageDetector` (`ai_engine/damage_detection/base.py`) and are orchestrated by `DamageDetectionPipeline` (`ai_engine/damage_detection/pipeline.py`).

---

## 2. Multi-Branch OpenCV Damage Detection Pipeline

### 2.1 Holes & Missing Sections (`_detect_holes_and_missing`)
1. **Alpha Channel Gap Detection**: If the uploaded PNG/TIFF/WEBP includes an alpha channel, pixels with `alpha < 245` are immediately marked as `missing_section` after morphological closing (`3x3` ellipse).
2. **Local Variance + Intensity Clipping Thresholding**:
   - Computes local mean and local standard deviation over a `9x9` box filter:
     $$\sigma_{\text{local}} = \sqrt{\max(0, E[I^2] - (E[I])^2)}$$
   - Flags clipped near-white patches ($R,G,B \ge 248 - 10s$), clipped near-black patches ($R,G,B \le 8 + 10s$), and ultra-flat solid cutout blocks ($\sigma_{\text{local}} \le 0.75$).
3. **Boundary Gradient Verification**: To prevent smooth skies or clean studio backgrounds from being misclassified as missing sections, each connected component is dilated and eroded by a `5x5` ellipse to inspect its perimeter ring. Only regions with a sharp Sobel gradient jump along the perimeter survive.
4. **Size & Border Heuristic**: Large cutouts ($\ge 1.5\%$ of image area) or border-touching torn corners are labeled `missing_section`; smaller interior punctures are labeled `hole`.

### 2.2 Scratches (`_detect_scratches`)
1. **Morphological Top-Hat & Black-Hat**:
   - $\text{TopHat}(I) = I - (I \circ K)$ isolates **bright** narrow scratches on darker backgrounds.
   - $\text{BlackHat}(I) = (I \bullet K) - I$ isolates **dark** narrow scratches on lighter backgrounds.
   - Combined ridge response $\max(\text{TopHat}, \text{BlackHat})$ is thresholded at a sensitivity-controlled percentile.
2. **Canny Edge Detection + Probabilistic Hough Transform**:
   - `cv2.Canny` extracts sharp edges; `cv2.HoughLinesP` proposes straight scratch segments validated against the ridge response so broad object boundaries are rejected.
3. **Thinness & Aspect-Ratio Filtering**: Connected components are kept only if the minimum-area rotated bounding box has aspect ratio $\ge 2.6$ or minor axis $\le 2.5\%$ of the shorter image dimension.

### 2.3 Tears (`_detect_tears`)
1. **Sobel Gradient Magnitude**: $G = \sqrt{G_x^2 + G_y^2}$ highlights ragged dual-walled tear edges.
2. **Morphological Closing + Contour Irregularity**: A `7x7` elliptical closing bridges tear walls. Connected components are filtered by **isoperimetric circularity**:
   $$C = \frac{4\pi A}{P^2} < 0.38$$
   combined with strong internal luminance span ($\text{P95} - \text{P5}$), capturing jagged fissures while excluding compact smooth regions.

### 2.4 Corruption Artifacts (`_detect_corruption_artifacts`)
1. **Median-Residual Impulse Detection**: $|I - \text{median}_5(I)| \ge T$ isolates salt-and-pepper noise bursts; a `11x11` density box filter groups dense corrupted bursts while ignoring isolated sensor grains.
2. **Scanline Dropout Analysis**: Computes row-wise intensity standard deviation and row-to-row mean jumps to flag horizontal scanline bands.
3. **Chroma Channel Desync**: Detects localized spikes in $\max(|R-G|, |G-B|)$ relative to a `5x5` median filter.

---

## 3. Mask Generation & Fabric.js Interactive Editing

- **Mask Standardization (`ai_engine/mask_generation/generator.py`)**: All masks are strict 8-bit single-channel binary images where `0` = intact and `255` = damaged.
- **Morphological Refinement**: Optional closing (`3x3` ellipse) fills 1–2 px pinholes inside detected regions, and optional safety dilation (`0–8 px`) expands boundaries slightly to cover anti-aliased damage fringes before future inpainting.
- **Fabric.js Interactive Canvas (`frontend/src/components/MaskCanvas.jsx`)**:
  - **Draw Brush** (`PencilBrush`), **Eraser** (`globalCompositeOperation = 'destination-out'`, capable of erasing both manual strokes and auto-detected pixels), **Box** (`Rect`), **Hole** (`Circle`), and **Modify** (select, move, resize, delete).
  - Undo/Redo stack via Fabric JSON state snapshots, opacity slider, and full-resolution binary PNG export.

---

## 4. Damage Severity Classification

Implemented in `ai_engine/severity_classification/classifier.py`:

- Computes four normalized factors from the final binary mask and typed regions:
  1. **Coverage percentage** ($42\%$ weight, saturating at $18\%$)
  2. **Largest contiguous region percentage** ($28\%$ weight, saturating at $10\%$)
  3. **Damage-type weighted impact** ($18\%$ weight: `missing_section: 1.65`, `hole: 1.40`, `tear: 1.25`, `corruption_artifact: 1.05`, `scratch: 0.75`)
  4. **Fragmentation count** ($12\%$ weight, saturating at $25$ components)
- Output labels:
  - **Minor damage**: localized scratches/spots ($< 2\%$ coverage, low weighted score)
  - **Moderate damage**: noticeable tears, holes, or $2\%$–$10\%$ coverage
  - **Severe damage**: extensive damage ($\ge 10\%$ coverage, large missing section $\ge 6\%$, or weighted score $\ge 0.56$)
