# AI Missing Piece Reconstruction

Modular full-stack platform for restoring damaged photographs, artwork scans, and corrupted images.

> **Current Milestone: Phase 3 — Damage Region Identification**  
> Phase 4 (Structural Analysis) and Phase 5+ (Generative Inpainting, Multi-Candidate Review, PDF Export) remain gated until Phase 3 is fully verified.

## Project Structure

```text
AI-Missing-Piece-Reconstruction/
├── frontend/                  # React.js + Material UI + Fabric.js interactive studio
├── backend/                   # Python + FastAPI REST API + SQLite metadata
├── ai_engine/                 # Modular CV & DL-ready damage detection, mask generation, severity
├── storage/                   # Uploaded originals, sample images, generated & saved masks
├── docs/                      # Algorithm & architecture documentation
├── deployment/                # Dockerfiles & NGINX reverse proxy config
└── docker-compose.yml
```

## Phase 3 Features Implemented

1. **Image Upload & Preview**: PNG, JPEG, WEBP, and TIFF validation (preserving RGBA alpha channels for transparent missing pieces), plus 1-click built-in sample damaged images.
2. **Automatic Multi-Defect Detection (`ai_engine/damage_detection`)**:
   - **Scratches** (morphological top-hat/black-hat + Canny/Hough line filtering)
   - **Tears** (Sobel gradient magnitude + jagged contour circularity)
   - **Holes & Missing Sections** (alpha gap + clipped/flat local-variance thresholding with sharp perimeter gradient checks)
   - **Corruption Artifacts** (median-residual impulse clusters, scanline dropouts, chroma desync)
   - **Clear CV vs. AI Distinction**: Explicitly flags outputs with `is_ai_model: false` (`classical_cv_heuristic`) vs. `is_ai_model: true` (`deep_learning_model` when an ONNX model is placed at `ai_engine/model_weights/damage_seg.onnx`).
3. **Interactive Fabric.js Mask Editor**:
   - Draw freehand brush strokes, erase both auto-detected & manual masks (`destination-out`), place/resize rectangular missing-section boxes and circular holes, undo/redo, adjust opacity, and export binary `0/255` PNG masks.
4. **Damage Severity Classification (`ai_engine/severity_classification`)**:
   - Classifies masks into **Minor damage**, **Moderate damage**, or **Severe damage** with live re-classification on canvas edits.
5. **Mask Persistence**: Saves binary masks and translucent overlays to `storage/masks/` with metadata in SQLite.

## Running Locally

### 1. Backend (FastAPI + OpenCV)

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
python -m uvicorn backend.app.main:app --reload --port 8000
```

API docs available at <http://127.0.0.1:8000/docs>.

### 2. Frontend (React + Material UI + Fabric.js)

```powershell
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173> in your browser (Vite proxies `/api` requests to port `8000`).

### 3. Automated Tests

```powershell
.\.venv\Scripts\python.exe -m unittest backend/tests/test_damage_api.py -v
```
