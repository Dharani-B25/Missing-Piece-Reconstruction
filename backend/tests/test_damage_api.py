"""Comprehensive Phase 3 tests for AI Engine modules and FastAPI Damage Identification APIs."""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import anyio
import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _multipart(field: str, filename: str, content_type: str, data: bytes) -> tuple[bytes, str]:
    boundary = "----Phase3DamageTestBoundary9X8Y7Z"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode() + data + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def _encode_png(arr: np.ndarray, mode: str = "RGB") -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def _data_url(arr: np.ndarray, mode: str = "L") -> str:
    b64 = base64.b64encode(_encode_png(arr, mode=mode)).decode("ascii")
    return f"data:image/png;base64,{b64}"


class Phase3AIEngineTests(unittest.TestCase):
    def test_01_classical_vs_dl_distinction_and_mocked_dl(self) -> None:
        from ai_engine.damage_detection import DamageDetectionPipeline, DetectorKind

        pipeline = DamageDetectionPipeline(dl_model_path=PROJECT_ROOT / "ai_engine" / "model_weights" / "missing.onnx")
        status = pipeline.status()
        self.assertFalse(status["is_ai_model_loaded"])
        self.assertTrue(status["classical_available"])

        img = np.full((180, 240, 3), 120, dtype=np.uint8)
        cv2.line(img, (20, 90), (220, 90), (248, 248, 248), 2)

        classical_res = pipeline.run(img, mode="classical", sensitivity=0.6)
        self.assertFalse(classical_res.is_ai_model)
        self.assertEqual(classical_res.detector_kind, DetectorKind.CLASSICAL_CV_HEURISTIC)
        self.assertGreater(classical_res.total_damaged_pixels, 0)

        with self.assertRaises(RuntimeError):
            pipeline.run(img, mode="deep_learning")

        # Verify DL detector contract when ONNX model file & net are mocked
        with tempfile.TemporaryDirectory() as tmp:
            fake_onnx = Path(tmp) / "damage_seg.onnx"
            fake_onnx.write_bytes(b"fake-onnx")
            dl_pipeline = DamageDetectionPipeline(dl_model_path=fake_onnx)
            self.assertTrue(dl_pipeline.deep_learning.is_available())

            class FakeNet:
                def setInput(self, _blob):
                    pass

                def forward(self):
                    logits = np.zeros((1, 6, 64, 64), dtype=np.float32)
                    logits[0, 0, :, :] = 4.0  # background
                    logits[0, 1, 20:30, 10:50] = 8.0  # scratch class
                    return logits

            with mock.patch("cv2.dnn.readNetFromONNX", return_value=FakeNet()):
                dl_res = dl_pipeline.run(img, mode="auto", sensitivity=0.55)
                self.assertTrue(dl_res.is_ai_model)
                self.assertEqual(dl_res.detector_kind, DetectorKind.DEEP_LEARNING_MODEL)
                self.assertGreater(np.count_nonzero(dl_res.type_masks["scratch"]), 0)

    def test_02_mask_generation_strokes_eraser_and_severity(self) -> None:
        from ai_engine.mask_generation import MaskGenerator
        from ai_engine.severity_classification import DamageSeverityClassifier, SeverityLevel

        w, h = 200, 200
        # Minor stroke (<2% coverage)
        minor_mask = MaskGenerator.from_vector_strokes(
            width=w,
            height=h,
            add_strokes=[[[0.1, 0.1], [0.25, 0.1]]],
            add_widths=[0.02],
        )
        self.assertEqual(set(np.unique(minor_mask).tolist()), {0, 255})
        clf = DamageSeverityClassifier()
        minor_rep = clf.classify(minor_mask)
        self.assertEqual(minor_rep.severity_label, SeverityLevel.MINOR)

        # Erase part of the stroke
        erased = MaskGenerator.from_vector_strokes(
            width=w,
            height=h,
            erase_strokes=[[[0.1, 0.1], [0.25, 0.1]]],
            erase_widths=[0.05],
            base_mask=minor_mask,
        )
        self.assertEqual(int(np.count_nonzero(erased)), 0)

        # Moderate (~4% coverage)
        mod_mask = np.zeros((h, w), dtype=np.uint8)
        mod_mask[20:60, 20:60] = 255  # 1600 / 40000 = 4%
        mod_rep = clf.classify(mod_mask)
        self.assertEqual(mod_rep.severity_label, SeverityLevel.MODERATE)

        # Severe (>= 10% coverage)
        sev_mask = np.zeros((h, w), dtype=np.uint8)
        sev_mask[10:90, 10:90] = 255  # 6400 / 40000 = 16%
        sev_rep = clf.classify(sev_mask)
        self.assertEqual(sev_rep.severity_label, SeverityLevel.SEVERE)


class Phase3BackendAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir = tempfile.TemporaryDirectory()
        storage_dir = Path(cls.tmpdir.name) / "storage"
        samples_dir = storage_dir / "original_images" / "samples"
        samples_dir.mkdir(parents=True, exist_ok=True)

        # Copy/generate the 3 sample images inside temp storage
        from storage.original_images.samples.generate_samples import generate_all

        generate_all(samples_dir)

        os.environ["STORAGE_DIR"] = str(storage_dir)
        os.environ["DATABASE_URL"] = str(storage_dir / "test_phase3.sqlite3")

        import importlib
        import backend.app.main as main_mod

        cls.main_mod = importlib.reload(main_mod)
        from backend.app.database.db import init_db

        init_db(storage_dir / "test_phase3.sqlite3")
        cls.asgi_app = cls.main_mod.app

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmpdir.cleanup()

    @classmethod
    def _raw_req(
        cls,
        method: str,
        path: str,
        body: bytes | dict | None = None,
        content_type: str | None = None,
    ) -> tuple[int, bytes, dict[str, str]]:
        raw_path, _, query = path.partition("?")
        headers: list[tuple[bytes, bytes]] = [(b"host", b"testserver")]
        payload = b""
        if isinstance(body, dict):
            payload = json.dumps(body).encode()
            headers.append((b"content-type", b"application/json"))
        elif isinstance(body, (bytes, bytearray)):
            payload = bytes(body)
            if content_type:
                headers.append((b"content-type", content_type.encode()))
        if payload:
            headers.append((b"content-length", str(len(payload)).encode()))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method.upper(),
            "scheme": "http",
            "path": raw_path,
            "raw_path": raw_path.encode(),
            "query_string": query.encode(),
            "headers": headers,
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        async def _call():
            sent = False
            done = anyio.Event()
            status_code = 500
            resp_headers: dict[str, str] = {}
            chunks: list[bytes] = []

            async def receive():
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": payload, "more_body": False}
                await done.wait()
                return {"type": "http.disconnect"}

            async def send(message):
                nonlocal status_code
                if message["type"] == "http.response.start":
                    status_code = message["status"]
                    for k, v in message.get("headers", []):
                        resp_headers[k.decode("latin1").lower()] = v.decode("latin1")
                elif message["type"] == "http.response.body":
                    chunks.append(message.get("body", b""))
                    if not message.get("more_body", False):
                        done.set()

            await cls.asgi_app(scope, receive, send)
            return status_code, b"".join(chunks), resp_headers

        return anyio.run(_call)

    def _json(self, method: str, path: str, body=None) -> tuple[int, dict | list]:
        status, raw, _ = self._raw_req(method, path, body=body)
        return status, json.loads(raw.decode())

    def test_01_health_and_samples_catalog(self) -> None:
        status, health = self._json("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")
        self.assertFalse(health["pipeline"]["is_ai_model_loaded"])

        status, samples = self._json("GET", "/api/v1/images/samples/list")
        self.assertEqual(status, 200)
        self.assertEqual(len(samples), 3)

    def test_02_upload_validation_and_minor_scratch_detection(self) -> None:
        bad_body, bad_ct = _multipart("file", "bad.txt", "text/plain", b"not-an-image")
        status, _, _ = self._raw_req("POST", "/api/v1/images/upload", body=bad_body, content_type=bad_ct)
        self.assertEqual(status, 415)

        # Create clean image with a single fine scratch -> Minor damage
        arr = np.full((240, 320, 3), 110, dtype=np.uint8)
        cv2.line(arr, (40, 120), (200, 120), (245, 245, 245), 2)
        png_body, png_ct = _multipart("file", "minor_scratch.png", "image/png", _encode_png(arr))
        status, up_raw, _ = self._raw_req("POST", "/api/v1/images/upload", body=png_body, content_type=png_ct)
        self.assertEqual(status, 200)
        up = json.loads(up_raw.decode())
        self.assertEqual(up["width"], 320)
        self.assertEqual(up["height"], 240)

        status, det = self._json(
            "POST",
            "/api/v1/damage/detect",
            {"image_id": up["image_id"], "sensitivity": 0.55, "mode": "auto"},
        )
        self.assertEqual(status, 200)
        self.assertFalse(det["is_ai_model"])
        self.assertEqual(det["detector_kind"], "classical_cv_heuristic")
        self.assertEqual(det["severity"]["severity_label"], "Minor damage")
        self.assertGreater(det["breakdown_by_type"]["scratch"]["region_count"], 0)

    def test_03_samples_detect_manual_edit_classify_and_save_mask(self) -> None:
        # 1. Sample with Holes & Missing Corner
        status, loaded = self._json("POST", "/api/v1/images/samples/sample_holes_missing.png/load")
        self.assertEqual(status, 200)
        self.assertTrue(loaded["has_alpha"])
        image_id = loaded["image_id"]

        status, det = self._json(
            "POST",
            "/api/v1/damage/detect",
            {"image_id": image_id, "sensitivity": 0.55, "mode": "auto"},
        )
        self.assertEqual(status, 200)
        self.assertTrue(det["alpha_missing_detected"])
        self.assertGreater(det["breakdown_by_type"]["hole"]["region_count"], 0)
        self.assertGreater(det["breakdown_by_type"]["missing_section"]["region_count"], 0)
        self.assertEqual(det["severity"]["severity_label"], "Severe damage")

        # 2. Manual Fabric.js canvas mask merge + eraser test via /damage/mask
        manual_canvas_mask = np.zeros((loaded["height"], loaded["width"]), dtype=np.uint8)
        manual_canvas_mask[300:340, 40:120] = 255
        status, gen = self._json(
            "POST",
            "/api/v1/damage/mask",
            {
                "image_id": image_id,
                "detection_id": det["detection_id"],
                "canvas_mask_base64": _data_url(manual_canvas_mask, mode="L"),
                "operation": "union",
                "dilation_px": 0,
                "close_kernel_px": 3,
            },
        )
        self.assertEqual(status, 200)
        self.assertGreater(gen["mask_stats"]["damaged_pixels"], det["mask_stats"]["damaged_pixels"])

        # 3. Severity classification API on a small manual mask -> Minor damage
        small_mask = np.zeros((loaded["height"], loaded["width"]), dtype=np.uint8)
        small_mask[10:25, 10:25] = 255
        status, sev = self._json(
            "POST",
            "/api/v1/damage/severity",
            {"image_id": image_id, "mask_base64": _data_url(small_mask, mode="L")},
        )
        self.assertEqual(status, 200)
        self.assertEqual(sev["severity_label"], "Minor damage")

        # 4. Save final generated mask and download binary PNG + overlay
        status, saved = self._json(
            "POST",
            "/api/v1/damage/masks/save",
            {
                "image_id": image_id,
                "mask_base64": gen["mask_base64"],
                "source_mode": "hybrid",
                "detection_id": det["detection_id"],
                "notes": "Verified auto + manual Fabric.js edits",
            },
        )
        self.assertEqual(status, 201)
        mask_id = saved["mask_id"]

        status, mask_png, _ = self._raw_req("GET", f"/api/v1/damage/masks/{mask_id}/file")
        self.assertEqual(status, 200)
        im = Image.open(io.BytesIO(mask_png))
        arr = np.asarray(im)
        self.assertEqual(set(np.unique(arr).tolist()), {0, 255})

        status, overlay_png, _ = self._raw_req("GET", f"/api/v1/damage/masks/{mask_id}/overlay")
        self.assertEqual(status, 200)
        self.assertTrue(overlay_png.startswith(b"\x89PNG"))

        # 5. Severe corruption sample
        status, corr_loaded = self._json("POST", "/api/v1/images/samples/sample_corruption_severe.png/load")
        self.assertEqual(status, 200)
        status, corr_det = self._json(
            "POST",
            "/api/v1/damage/detect",
            {"image_id": corr_loaded["image_id"], "sensitivity": 0.55},
        )
        self.assertEqual(status, 200)
        self.assertEqual(corr_det["severity"]["severity_label"], "Severe damage")
        self.assertGreater(corr_det["breakdown_by_type"]["corruption_artifact"]["region_count"], 0)
        self.assertGreater(corr_det["breakdown_by_type"]["missing_section"]["region_count"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
