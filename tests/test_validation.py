import asyncio
import io
import struct
import sys
import unittest
import zlib
from pathlib import Path

from fastapi import HTTPException
from PIL import Image
from starlette.datastructures import UploadFile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import app as web_app  # noqa: E402


def jpeg_with_orientation(width=80, height=40, orientation=6):
    image = Image.new("RGB", (width, height), (200, 30, 30))
    exif = image.getexif()
    exif[274] = orientation  # Orientation EXIF
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    return buffer.getvalue()


class UploadValidationTests(unittest.TestCase):
    def test_valid_image_is_decoded(self):
        path = PROJECT_ROOT / "exemples" / "exemple_personnes.png"
        image = web_app.decoder_image(path.read_bytes())
        self.assertEqual(image.shape[:2], (480, 640))

    def test_empty_payload_is_rejected(self):
        with self.assertRaises(HTTPException) as context:
            web_app.decoder_image(b"")
        self.assertEqual(context.exception.status_code, 400)

    def test_corrupted_payload_is_rejected(self):
        with self.assertRaises(HTTPException) as context:
            web_app.decoder_image(b"not an image")
        self.assertEqual(context.exception.status_code, 400)

    def test_exif_orientation_is_applied(self):
        image = web_app.decoder_image(jpeg_with_orientation())
        self.assertEqual(image.shape[:2], (80, 40))

    def test_mime_type_is_checked(self):
        upload = UploadFile(filename="test.txt", file=io.BytesIO(b"hello"))
        with self.assertRaises(HTTPException) as context:
            web_app.verifier_type_image(upload)
        self.assertEqual(context.exception.status_code, 400)

    def test_upload_size_is_limited_without_full_read(self):
        payload = b"x" * (web_app.MAX_IMAGE_BYTES + 1)
        upload = UploadFile(filename="big.png", file=io.BytesIO(payload))

        with self.assertRaises(HTTPException) as context:
            asyncio.run(web_app.lire_upload(upload))
        self.assertEqual(context.exception.status_code, 413)

    def test_oversized_dimensions_are_rejected_before_decode(self):
        # PNG valide dont l'en-tête annonce 30 000 x 30 000 pixels : refus
        # sans allouer les 2,7 Go d'une image RGB décompressée.
        def chunk(kind, data):
            return (
                struct.pack(">I", len(data))
                + kind
                + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
            )

        png = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 30000, 30000, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b""))
            + chunk(b"IEND", b"")
        )
        with self.assertRaises(HTTPException) as context:
            web_app.decoder_image(png)
        self.assertEqual(context.exception.status_code, 413)

    def test_invalid_mode_is_rejected(self):
        with self.assertRaises(HTTPException) as context:
            web_app.normaliser_mode("yolo")
        self.assertEqual(context.exception.status_code, 400)

    def test_modes_are_normalized(self):
        self.assertEqual(web_app.normaliser_mode("DNN"), "dnn")
        self.assertEqual(web_app.normaliser_mode(""), "auto")


if __name__ == "__main__":
    unittest.main()
