-- Phase 3: Damage Region Identification SQLite Schema

CREATE TABLE IF NOT EXISTS uploaded_images (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    original_name TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    channels INTEGER NOT NULL,
    has_alpha INTEGER NOT NULL DEFAULT 0,
    format TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS damage_detections (
    id TEXT PRIMARY KEY,
    image_id TEXT NOT NULL,
    detector_kind TEXT NOT NULL,
    is_ai_model INTEGER NOT NULL DEFAULT 0,
    sensitivity REAL NOT NULL,
    coverage_percent REAL NOT NULL,
    severity_label TEXT NOT NULL,
    severity_score REAL NOT NULL,
    regions_json TEXT NOT NULL,
    auto_mask_filename TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (image_id) REFERENCES uploaded_images(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS saved_masks (
    id TEXT PRIMARY KEY,
    image_id TEXT NOT NULL,
    detection_id TEXT,
    mask_filename TEXT NOT NULL,
    overlay_filename TEXT NOT NULL,
    source_mode TEXT NOT NULL,
    damaged_pixels INTEGER NOT NULL,
    coverage_percent REAL NOT NULL,
    severity_label TEXT NOT NULL,
    severity_score REAL NOT NULL,
    notes TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (image_id) REFERENCES uploaded_images(id) ON DELETE CASCADE
);
