"""
services/prediction_service.py - Orchestrates validation -> face detection ->
real model inference -> database persistence.
"""
from __future__ import annotations

import io
import logging
import os
import uuid
from pathlib import Path

from flask import current_app
from werkzeug.utils import secure_filename

from config import ALGORITHMS
from database.database import db
from database.models import Prediction, PredictionProbability
from deep_learning.preprocessing import ImageValidationError, preprocess_image, validate_upload
from deep_learning.prediction import ModelNotAvailableError

log = logging.getLogger(__name__)


def _upload_root() -> Path:
    root = Path(current_app.config["UPLOAD_FOLDER"])
    root.mkdir(parents=True, exist_ok=True)
    return root


def resolve_media(relative_path: str) -> Path:
    """Resolve a stored relative path safely inside the upload folder (blocks traversal)."""
    root = _upload_root().resolve()
    full = (root / relative_path).resolve()
    if root not in full.parents:
        raise ValueError("Invalid media path")
    return full


def _save_files(user_id, data, ext, prep):
    """Persist the original upload and the face crop under a random, unguessable name."""
    folder = _upload_root() / str(user_id)
    folder.mkdir(parents=True, exist_ok=True)
    stem = uuid.uuid4().hex
    original_name = f"{stem}.{ext}"
    (folder / original_name).write_bytes(data)
    if prep.face_detected:
        prep.model_input.save(folder / f"{stem}_face.png", format="PNG")
    return f"{user_id}/{original_name}"


def delete_image_files(image_path: str):
    """Delete original + face files for a stored image path."""
    try:
        original = resolve_media(image_path)
        for p in (original, original.with_name(original.stem + "_face.png")):
            if p.exists():
                p.unlink()
    except (ValueError, OSError) as exc:
        log.warning("Could not delete image files for %s: %s", image_path, exc)


def delete_predictions(predictions):
    """Delete prediction rows and any image files no other row still references."""
    paths = {p.image_path for p in predictions}
    for p in predictions:
        db.session.delete(p)
    db.session.commit()
    for path in paths:
        if not Prediction.query.filter_by(image_path=path).first():
            delete_image_files(path)


def _persist(user_id, image_path, original_filename, face_detected, algo_name, result):
    pred = Prediction(
        user_id=user_id, image_path=image_path, original_filename=original_filename,
        predicted_emotion=result["predicted_emotion"], algorithm_name=algo_name,
        confidence=result["confidence"], processing_time=result["processing_time"],
        face_detected=face_detected)
    pred.probabilities = [PredictionProbability(emotion_class=c, probability=p)
                          for c, p in result["probabilities"].items()]
    db.session.add(pred)
    return pred


def run_predictions(user, file_storage, slugs, allow_full_image=True):
    """
    Validate the upload and run the requested algorithms.
    Returns (predictions, errors, warning).  `errors` maps algorithm name -> message for
    models that are missing/unloadable; other models still return results.
    Raises ImageValidationError for bad images, ModelNotAvailableError if NO model could run.
    """
    cfg = current_app.config
    registry = current_app.extensions["model_registry"]
    max_bytes = cfg["MAX_UPLOAD_MB"] * 1024 * 1024
    data, ext = validate_upload(file_storage, cfg["ALLOWED_EXTENSIONS"], max_bytes, cfg["MAX_IMAGE_PIXELS"])

    # Fail fast (before touching the disk) if none of the requested models exist.
    missing = {ALGORITHMS[s]["name"]: None for s in slugs if not registry.is_available(s)}
    if len(missing) == len(slugs):
        registry.get(slugs[0])  # raises ModelNotAvailableError with a helpful message

    try:
        prep = preprocess_image(data, cfg["IMAGE_SIZE"], cfg["NORMALIZE_MEAN"], cfg["NORMALIZE_STD"],
                                allow_full_image)
    except ImageValidationError:
        raise
    except Exception as exc:
        log.exception("Image preprocessing failed")
        raise ImageValidationError("The image could not be processed. Please try a different file.", 422) from exc

    results, errors = [], {}
    for slug in slugs:
        name = ALGORITHMS[slug]["name"]
        try:
            results.append((name, registry.predict(slug, prep.tensor)))
        except ModelNotAvailableError as exc:
            errors[name] = str(exc)
    if not results:
        raise ModelNotAvailableError(next(iter(errors.values())))

    original_filename = secure_filename(file_storage.filename or "") or "upload"
    image_path = _save_files(user.id, data, ext, prep)
    try:
        preds = [_persist(user.id, image_path, original_filename, prep.face_detected, n, r)
                 for n, r in results]
        db.session.commit()
    except Exception:
        db.session.rollback()
        delete_image_files(image_path)
        log.exception("Saving prediction failed")
        raise
    return preds, errors, prep.warning
