"""Phase 4 (Task 1) Tests: Edge Detection Engine & FastAPI Integration."""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import anyio
import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _multipart(field: str, filename: str, content_type: str, data: bytes) -> tuple[bytes, str]:
    boundary = "----Phase4EdgeTestBoundary7A8B9C"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode() + data + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


class EdgeDetectionUnitTests(unittest.TestCase):
    def test_01_canny_thresholds_and_validation(self) -> None:
        from ai_engine.structural_analysis.edge_detection import EdgeDetector

        detector = EdgeDetector()

        # Invalid parameters rejected
        with self.assertRaises(ValueError):
            detector.validate_params(min_threshold=150, max_threshold=50, blur_kernel_size=5)
        with self.assertRaises(ValueError):
            detector.validate_params(min_threshold=50, max_threshold=150, blur_kernel_size=4)

        img = np.full((200, 300, 3), 80, dtype=np.uint8)
        cv2.rectangle(img, (40, 40), (240, 160), (220, 220, 220), 3)
        cv2.line(img, (20, 100), (280, 100), (135, 135, 135), 2)

        low_res = detector.detect(img, min_threshold=20, max_threshold=70, blur_kernel_size=3)
        high_res = detector.detect(img, min_threshold=120, max_threshold=260, blur_kernel_size=5)

        self.assertEqual((low_res.width, low_res.height), (300, 200))
        self.assertEqual(low_res.edge_map.shape, (200, 300))
        self.assertEqual(set(np.unique(low_res.edge_map).tolist()), {0, 255})
        self.assertGreater(low_res.edge_pixel_count, 0)
        self.assertGreaterEqual(low_res.edge_pixel_count, high_res.edge_pixel_count)

    def test_02_existing_damaged_image_edges_and_immutability(self) -> None:
        from ai_engine.structural_analysis.edge_detection import EdgeDetector

        existing_img = PROJECT_ROOT / "storage" / "original_images" / "86091728-32a4-4d1d-b10c-5676933c2e88.png"
        if not existing_img.exists():
            self.skipTest("Existing uploaded image not present in storage/original_images")

        before_sha256 = hashlib.sha256(existing_img.read_bytes()).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "existing_edges.png"
            res = EdgeDetector().detect_from_file(
                existing_img,
                min_threshold=50,
                max_threshold=150,
                blur_kernel_size=5,
                output_path=out_path,
            )
            self.assertTrue(out_path.exists())
            self.assertEqual((res.width, res.height), (1448, 1086))
            self.assertGreater(res.edge_pixel_count, 0)

            with Image.open(out_path) as saved_im:
                self.assertEqual(saved_im.size, (1448, 1086))

        after_sha256 = hashlib.sha256(existing_img.read_bytes()).hexdigest()
        self.assertEqual(before_sha256, after_sha256)


class EdgeDetectionAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir = tempfile.TemporaryDirectory()
        storage_dir = Path(cls.tmpdir.name) / "storage"
        (storage_dir / "original_images" / "samples").mkdir(parents=True, exist_ok=True)
        os.environ["STORAGE_DIR"] = str(storage_dir)
        os.environ["DATABASE_URL"] = str(storage_dir / "test_phase4.sqlite3")

        import importlib
        import backend.app.main as main_mod

        cls.main_mod = importlib.reload(main_mod)
        from backend.app.database.db import init_db

        init_db(storage_dir / "test_phase4.sqlite3")
        cls.asgi_app = cls.main_mod.app
        cls.storage_dir = storage_dir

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

    def test_01_upload_detect_edges_and_preserve_original(self) -> None:
        arr = np.full((180, 260, 3), 50, dtype=np.uint8)
        cv2.rectangle(arr, (30, 30), (220, 140), (235, 235, 235), 2)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
        png_bytes = buf.getvalue()

        body, ct = _multipart("file", "structure_test.png", "image/png", png_bytes)
        status, raw_up, _ = self._raw_req("POST", "/api/v1/images/upload", body=body, content_type=ct)
        self.assertEqual(status, 200)
        up = json.loads(raw_up.decode())
        image_id = up["image_id"]

        orig_path = self.storage_dir / "original_images" / up["filename"]
        orig_sha_before = hashlib.sha256(orig_path.read_bytes()).hexdigest()

        # Invalid thresholds rejected cleanly (422)
        status, _, _ = self._raw_req(
            "POST",
            "/api/v1/structural/edges/detect",
            body={"image_id": image_id, "min_threshold": 200, "max_threshold": 100, "blur_kernel_size": 5},
        )
        self.assertEqual(status, 422)

        # Valid edge detection
        status, raw_edge, _ = self._raw_req(
            "POST",
            "/api/v1/structural/edges/detect",
            body={"image_id": image_id, "min_threshold": 40, "max_threshold": 140, "blur_kernel_size": 5},
        )
        self.assertEqual(status, 200)
        edge = json.loads(raw_edge.decode())
        self.assertEqual((edge["width"], edge["height"]), (260, 180))
        self.assertGreater(edge["edge_pixel_count"], 0)
        self.assertTrue(edge["edge_base64"].startswith("data:image/png;base64,"))

        # Saved edge file exists and downloads as valid PNG
        saved_edge_path = self.storage_dir / "exports" / "edges" / edge["edge_filename"]
        self.assertTrue(saved_edge_path.exists())

        status, dl_bytes, _ = self._raw_req("GET", edge["edge_url"])
        self.assertEqual(status, 200)
        self.assertTrue(dl_bytes.startswith(b"\x89PNG"))
        self.assertEqual(Image.open(io.BytesIO(dl_bytes)).size, (260, 180))

        # Original uploaded image untouched
        orig_sha_after = hashlib.sha256(orig_path.read_bytes()).hexdigest()
        self.assertEqual(orig_sha_before, orig_sha_after)

        # Direct upload-and-detect endpoint works
        status, raw_uad, _ = self._raw_req(
            "POST",
            "/api/v1/structural/edges/upload-and-detect",
            body=body,
            content_type=ct,
        )
        self.assertEqual(status, 200)
        uad = json.loads(raw_uad.decode())
        self.assertEqual((uad["width"], uad["height"]), (260, 180))
        self.assertGreater(uad["edge_pixel_count"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
