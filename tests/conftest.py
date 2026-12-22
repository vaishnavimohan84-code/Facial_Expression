"""Shared fixtures. Checkpoints created here are untrained, randomly-initialised models saved in the
SAME format as the real ones - they exist only to exercise the pipeline in tests."""
import io
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

os.environ["FLASK_ENV"] = "testing"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import create_app  # noqa: E402
from config import ALGORITHMS, EMOTION_CLASSES  # noqa: E402
from database.database import db  # noqa: E402
from database.models import User  # noqa: E402
from deep_learning.cncl_ir_model import CNCLIR  # noqa: E402
from deep_learning.cnn_model import CNN  # noqa: E402
from deep_learning.dann_model import DANN  # noqa: E402


def make_checkpoints(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for slug, cls in (("cnn", CNN), ("dann", DANN), ("cncl-ir", CNCLIR)):
        torch.manual_seed(0)
        p = folder / ALGORITHMS[slug]["file"]
        torch.save({"model_state_dict": cls().state_dict(), "class_names": EMOTION_CLASSES,
                    "history": {"train_loss": [1.0, .8], "val_loss": [1.1, .9], "train_acc": [.3, .4], "val_acc": [.25, .35]},
                    "best_epoch": 2, "best_val_loss": 0.9}, p)
        paths[slug] = p
    return paths


def build_app(tmp_path, with_models=True, csrf=False):
    models_dir = tmp_path / "saved_models"
    if with_models:
        paths = make_checkpoints(models_dir)
        paths["vit"] = models_dir / ALGORITHMS["vit"]["file"]
    else:
        paths = {slug: models_dir / info["file"] for slug, info in ALGORITHMS.items()}
    return create_app({
        "TESTING": True, "WTF_CSRF_ENABLED": csrf, "SECRET_KEY": "test-secret",
        "SQLALCHEMY_DATABASE_URI": "sqlite:///:memory:", "UPLOAD_FOLDER": tmp_path / "uploads",
        "MODEL_PATHS": paths, "LOG_DIR": tmp_path / "logs",
        "RESULTS_DIR": tmp_path / "results", "METRICS_DIR": tmp_path / "results" / "metrics",
        "GRAPHS_DIR": tmp_path / "results" / "graphs", "CONFUSION_DIR": tmp_path / "results" / "confusion_matrices",
        "DATASET_DIR": tmp_path / "no_dataset",
    })


# NOTE: no app context is held open across requests - otherwise Flask's `g` would cache the
# logged-in user between different test clients. Tests that touch the DB use `with app.app_context()`.
@pytest.fixture
def app(tmp_path):
    return build_app(tmp_path)


@pytest.fixture
def app_no_models(tmp_path):
    return build_app(tmp_path, with_models=False)


def register_and_login(client, email="user@example.com", password="Passw0rd!", name="Test User"):
    r = client.post("/api/register", json={"name": name, "email": email, "password": password, "confirm_password": password})
    assert r.status_code == 201, r.get_json()
    r = client.post("/api/login", json={"email": email, "password": password})
    assert r.status_code == 200
    return r.get_json()["user"]


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def logged_in(client):
    register_and_login(client)
    return client


def png_bytes(size=(96, 96), seed=1, fmt="PNG"):
    arr = np.random.default_rng(seed).integers(0, 255, (*size, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    buf.seek(0)
    return buf


def face_bytes():
    """A photograph containing a real face (skimage astronaut) if available."""
    try:
        from skimage import data
    except ImportError:
        return None
    buf = io.BytesIO()
    Image.fromarray(data.astronaut()).save(buf, format="JPEG")
    buf.seek(0)
    return buf


def make_admin(app, email="admin@example.com", password="Adminpass1"):
    with app.app_context():
        u = User(name="Admin", email=email, role="admin")
        u.set_password(password)
        db.session.add(u)
        db.session.commit()
    return email, password
