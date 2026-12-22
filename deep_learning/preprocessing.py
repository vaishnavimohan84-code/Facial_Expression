"""
deep_learning/preprocessing.py - Upload validation, OpenCV face detection and
the tensor transform.

The tensor transform is the SAME `eval_transform` used for training and
testing in the notebook: Grayscale(1) -> Resize(48x48) -> ToTensor ->
Normalize(0.5, 0.5).  Keeping it identical guarantees train/inference parity.
"""
from __future__ import annotations

import io
import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

ALLOWED_FORMATS = {"JPEG", "PNG"}


class ImageValidationError(ValueError):
    """Raised for missing / invalid / oversized uploads. `.status` is the HTTP status."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


@dataclass
class PreprocessResult:
    original: Image.Image                 # RGB, orientation-corrected
    model_input: Image.Image              # image actually fed to the models (face crop or full image)
    face_detected: bool
    face_box: Optional[Tuple[int, int, int, int]]  # x, y, w, h on `original`
    warning: Optional[str]
    tensor: "torch.Tensor"                # 1 x 1 x 48 x 48


def build_eval_transform(image_size=48, mean=0.5, std=0.5):
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize((mean,), (std,)),
    ])


# ----------------------------------------------------------------- validation
def validate_upload(file_storage, allowed_extensions, max_bytes, max_pixels=25_000_000):
    """Validate a werkzeug FileStorage. Returns (bytes, extension, safe-ish original name)."""
    if file_storage is None or not getattr(file_storage, "filename", ""):
        raise ImageValidationError("No image was uploaded. Please choose a JPG, JPEG or PNG file.")
    filename = file_storage.filename
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in allowed_extensions:
        raise ImageValidationError(
            f"Unsupported file type '.{ext}'. Allowed types: " + ", ".join(sorted(allowed_extensions)).upper() + ".", 415)
    data = file_storage.read(max_bytes + 1)
    if len(data) == 0:
        raise ImageValidationError("The uploaded file is empty.")
    if len(data) > max_bytes:
        raise ImageValidationError(f"File is too large. Maximum size is {max_bytes // (1024 * 1024)} MB.", 413)
    try:  # verify the CONTENT really is an image (extension alone is not trusted)
        with Image.open(io.BytesIO(data)) as probe:
            fmt = probe.format
            w, h = probe.size
            probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
        raise ImageValidationError("The file is not a valid image or is corrupted.", 422)
    if fmt not in ALLOWED_FORMATS:
        raise ImageValidationError("Only JPEG and PNG image content is accepted.", 415)
    if w * h > max_pixels:
        raise ImageValidationError("Image dimensions are too large.", 413)
    if w < 16 or h < 16:
        raise ImageValidationError("Image is too small to contain a face (minimum 16x16 pixels).", 422)
    ext = "png" if fmt == "PNG" else "jpg"
    return data, ext


def load_image(data: bytes) -> Image.Image:
    """Decode bytes -> RGB PIL image (EXIF-rotated, transparency flattened onto white)."""
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        bg.alpha_composite(img)
        img = bg
    return img.convert("RGB")


# ------------------------------------------------------------- face detection
_CASCADES = None
_CASCADE_NAMES = ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml")
log = logging.getLogger(__name__)


def _cascades():
    """Load OpenCV Haar face cascades. Looks in the project's bundled copy first (newer OpenCV
    wheels no longer ship the XML files), then in OpenCV's own data folder.  If none can be loaded,
    detection is disabled and the app falls back to full-image prediction instead of crashing."""
    global _CASCADES
    if _CASCADES is None:
        folders = [Path(__file__).resolve().parent / "cascades"]
        cv_data = getattr(getattr(cv2, "data", None), "haarcascades", None)
        if cv_data:
            folders.append(Path(cv_data))
        loaded = []
        for name in _CASCADE_NAMES:
            for folder in folders:
                path = folder / name
                if path.is_file():
                    c = cv2.CascadeClassifier(str(path))
                    if not c.empty():
                        loaded.append(c)
                        break
        if not loaded:
            log.warning("No Haar cascade files could be loaded; face detection is disabled.")
        _CASCADES = loaded
    return _CASCADES


def detect_face(rgb: Image.Image, margin=0.15):
    """Return (x, y, w, h) of the largest detected face (with margin) or None."""
    gray = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    h, w = gray.shape
    scale = 1.0
    if max(h, w) > 1000:                       # speed: detect on a downscaled copy
        scale = 1000.0 / max(h, w)
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)))
    pad = int(0.3 * max(gray.shape))           # padded retry helps tightly-cropped faces
    attempts = [(gray, 0), (cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REPLICATE), pad)]
    for img, off in attempts:
        min_side = max(24, int(min(img.shape) * 0.12))
        for cascade in _cascades():
            faces = cascade.detectMultiScale(img, scaleFactor=1.1, minNeighbors=5,
                                             minSize=(min_side, min_side))
            if len(faces):
                x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
                x, y = (x - off) / scale, (y - off) / scale
                fw, fh = fw / scale, fh / scale
                mx, my = fw * margin, fh * margin
                x0, y0 = max(0, int(x - mx)), max(0, int(y - my))
                x1, y1 = min(w, int(x + fw + mx)), min(h, int(y + fh + my))
                if x1 - x0 >= 16 and y1 - y0 >= 16:
                    return x0, y0, x1 - x0, y1 - y0
    return None


def preprocess_image(data: bytes, image_size=48, mean=0.5, std=0.5, allow_full_image=True) -> PreprocessResult:
    """Decode, detect + crop the face, and build the model input tensor."""
    original = load_image(data)
    box = detect_face(original)
    warning = None
    if box is not None:
        x, y, w, h = box
        model_input = original.crop((x, y, x + w, y + h))
    else:
        if not allow_full_image:
            raise ImageValidationError(
                "No face was detected in this image. Upload a clear, front-facing photo, or enable "
                "'predict on the full image' to analyse the whole picture.", 422)
        model_input = original
        warning = ("No face was detected, so the full image was used for prediction. "
                   "Results are most reliable on a cropped, front-facing face.")
    tensor = build_eval_transform(image_size, mean, std)(model_input).unsqueeze(0)
    return PreprocessResult(original, model_input, box is not None, box, warning, tensor)
