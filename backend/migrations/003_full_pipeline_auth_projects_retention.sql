-- Full Pipeline Schema: Users, Projects, Reconstructions, Evaluations, and Retention Metadata

CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    username TEXT UNIQUE NOT NULL,
    salt TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('Admin', 'Restorer')),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT DEFAULT '',
    primary_image_id TEXT,
    preferred_reconstruction_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (owner_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS reconstructions (
    id TEXT PRIMARY KEY,
    image_id TEXT NOT NULL,
    project_id TEXT,
    owner_id TEXT,
    mask_filename TEXT NOT NULL,
    output_filename TEXT NOT NULL,
    method TEXT NOT NULL,
    explanation TEXT NOT NULL,
    parameters_json TEXT NOT NULL,
    heuristic_score REAL NOT NULL,
    boundary_continuity REAL NOT NULL,
    is_learned_confidence INTEGER NOT NULL DEFAULT 0,
    is_generative_ai INTEGER NOT NULL DEFAULT 0,
    is_preferred INTEGER NOT NULL DEFAULT 0,
    parent_reconstruction_id TEXT,
    prompt TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (image_id) REFERENCES uploaded_images(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS quality_evaluations (
    id TEXT PRIMARY KEY,
    reconstruction_id TEXT NOT NULL,
    ground_truth_available INTEGER NOT NULL DEFAULT 0,
    psnr_db REAL,
    ssim REAL,
    masked_psnr_db REAL,
    mask_coverage_percent REAL NOT NULL,
    largest_region_percent REAL NOT NULL,
    is_large_missing_region INTEGER NOT NULL DEFAULT 0,
    limitations_note TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (reconstruction_id) REFERENCES reconstructions(id) ON DELETE CASCADE
);
