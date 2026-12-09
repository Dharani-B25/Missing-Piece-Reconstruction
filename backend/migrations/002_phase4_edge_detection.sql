-- Phase 4 (Task 1): Structural Analysis Edge Detection Table

CREATE TABLE IF NOT EXISTS edge_detections (
    id TEXT PRIMARY KEY,
    image_id TEXT NOT NULL,
    edge_filename TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    min_threshold REAL NOT NULL,
    max_threshold REAL NOT NULL,
    blur_kernel_size INTEGER NOT NULL,
    edge_pixel_count INTEGER NOT NULL,
    edge_density_percent REAL NOT NULL,
    processing_ms REAL NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (image_id) REFERENCES uploaded_images(id) ON DELETE CASCADE
);
