# AI Missing Piece Reconstruction

## Project Overview

Damaged photos-ஐ restore செய்யும் local-first web app.

## Run in VS Code

Virtual environment உருவாக்கி, தேவையான dependencies நிறுவி, FastAPI server-ஐ start செய்து browser-ல் app-ஐ திறக்கவும்.

## Demo Login

- Username: `restorer`
- Password: `restorer123`

## Docker

```powershell
docker compose up --build
```

## Current Features

- Login மற்றும் project management
- Image upload
- Brush mask மற்றும் scratch scan
- பல restoration candidates
- Version history மற்றும் image comparison
- PNG export மற்றும் PDF report
- Admin summary

## Technologies

- FastAPI
- SQLite
- OpenCV
- Optional Stable Diffusion inpainting

## Optional AI Setup

AI dependencies மற்றும் compatible model-ஐ அமைத்து generative inpainting-ஐ இயக்கலாம்.

## Limitations

இது ஒரு prototype. Scene understanding, edge-guided generation, Celery/Redis, PostgreSQL, S3, மற்றும் automated quality evaluation இன்னும் சேர்க்கப்படவில்லை.
