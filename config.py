"""
config.py - Central application configuration.

All deployment-specific values (database, model paths, secrets, dataset
location) come from environment variables (optionally loaded from a `.env`
file).  Nothing machine-specific is hardcoded here.
"""
import os
import secrets
from pathlib import Path

try:  # optional: load variables from .env during development
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:  # pragma: no cover
    pass

BASE_DIR = Path(__file__).resolve().parent


def _path(env_name: str, default: Path) -> Path:
    """Read a directory/file path from the environment (relative -> BASE_DIR)."""
    value = os.environ.get(env_name)
    if not value:
        return default
    p = Path(value).expanduser()
    return p if p.is_absolute() else (BASE_DIR / p)


def _bool(env_name: str, default: bool) -> bool:
    return os.environ.get(env_name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _secret_key() -> str:
    """SECRET_KEY from env; in development generate one once and persist it."""
    key = os.environ.get("SECRET_KEY")
    if key:
        return key
    instance = BASE_DIR / "instance"
    instance.mkdir(exist_ok=True)
    key_file = instance / "secret_key"
    if key_file.exists():
        return key_file.read_text().strip()
    key = secrets.token_hex(32)
    key_file.write_text(key)
    return key


# Class order MUST match the order used during training (alphabetical folders).
EMOTION_CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# Public algorithm identifiers (URL slug -> display name / file key)
ALGORITHMS = {
    "vit": {"name": "Vision Transformer", "key": "VIT", "file": "VIT_model.pth",
            "description": "Pretrained Vision Transformer facial-expression classifier with reliable seven-class "
                           "emotion output."},
    "cnn": {"name": "CNN", "key": "CNN", "file": "CNN_model.pth",
            "description": "Convolutional Neural Network baseline: three Conv-BN-ReLU-MaxPool blocks, "
                           "global average pooling and a dense classifier."},
    "dann": {"name": "DANN", "key": "DANN", "file": "DANN_model.pth",
             "description": "Domain-Adversarial Neural Network: shared feature extractor, emotion classifier and "
                            "domain classifier connected through a Gradient Reversal Layer."},
    "cncl-ir": {"name": "CNCL-IR", "key": "CNCL_IR", "file": "CNCL_IR_model.pth",
                "description": "Proposed Counterfactual Nuisance-Cycle Learning: separate emotion and nuisance "
                               "encoders, counterfactual intervention, reconstruction and cycle consistency."},
}


# Small servers (e.g. 512 MB free hosting) cannot hold the Vision Transformer.
if os.environ.get("DISABLE_VIT", "").strip().lower() in {"1", "true", "yes"}:
    ALGORITHMS.pop("vit")


def _model_paths(models_dir: Path) -> dict:
    return {slug: _path(f"{info['key']}_MODEL_PATH", models_dir / info["file"])
            for slug, info in ALGORITHMS.items()}


class Config:
    BASE_DIR = BASE_DIR
    EMOTION_CLASSES = EMOTION_CLASSES
    SECRET_KEY = _secret_key()

    # ---- Database (SQLite for development, MySQL for deployment) -------------
    # MySQL example: mysql+pymysql://user:password@localhost:3306/fer_db
    SQLALCHEMY_DATABASE_URI = os.environ.get(
        "DATABASE_URL", "sqlite:///" + str(BASE_DIR / "instance" / "fer_app.db"))
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ENGINE_OPTIONS = {"pool_pre_ping": True}

    # ---- Sessions / cookies -------------------------------------------------
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = _bool("SESSION_COOKIE_SECURE", False)  # True behind HTTPS
    PERMANENT_SESSION_LIFETIME_HOURS = int(os.environ.get("SESSION_HOURS", "8"))
    REMEMBER_COOKIE_HTTPONLY = True
    WTF_CSRF_TIME_LIMIT = None  # CSRF token valid for the whole session

    # ---- Uploads ------------------------------------------------------------
    # Uploaded images are stored OUTSIDE static/ and served only through an
    # authorised route, so they are never publicly accessible.
    UPLOAD_FOLDER = _path("UPLOAD_FOLDER", BASE_DIR / "instance" / "uploads")
    ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
    MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "5"))
    MAX_CONTENT_LENGTH = MAX_UPLOAD_MB * 1024 * 1024 + 4096
    MAX_IMAGE_PIXELS = 25_000_000  # decompression-bomb guard

    # ---- Deep learning ------------------------------------------------------
    SAVED_MODELS_DIR = _path("SAVED_MODELS_DIR", BASE_DIR / "saved_models")
    # Each model path can be overridden individually, e.g. CNN_MODEL_PATH=D:\\models\\CNN_model.pth
    MODEL_PATHS = _model_paths(SAVED_MODELS_DIR)
    # "cpu" (default, works everywhere), "cuda" or "auto" (use GPU if present)
    INFERENCE_DEVICE = os.environ.get("INFERENCE_DEVICE", "cpu").lower()
    VIT_MODEL_ID = os.environ.get("VIT_MODEL_ID", "dima806/facial_emotions_image_detection")
    IMAGE_SIZE = 48
    NORMALIZE_MEAN = 0.5
    NORMALIZE_STD = 0.5
    # torch.load(weights_only=True) is tried first. If a checkpoint contains
    # non-tensor python objects, allow a trusted fallback to weights_only=False.
    ALLOW_UNSAFE_CHECKPOINT_FALLBACK = _bool("ALLOW_UNSAFE_CHECKPOINT_FALLBACK", True)
    TORCH_NUM_THREADS = int(os.environ.get("TORCH_NUM_THREADS", "0"))  # 0 = torch default

    # ---- Evaluation results (written by train_models.py / the notebook) ------
    RESULTS_DIR = _path("RESULTS_DIR", BASE_DIR / "results")
    METRICS_DIR = RESULTS_DIR / "metrics"
    GRAPHS_DIR = RESULTS_DIR / "graphs"
    CONFUSION_DIR = RESULTS_DIR / "confusion_matrices"

    # ---- Dataset (used only for training and the admin "dataset info" panel) --
    DATASET_DIR = _path("FER_DATASET_DIR", BASE_DIR / "datasets" / "fer_1000")
    RAF_DB_DIR = os.environ.get("RAF_DB_DIR") or None

    # ---- Misc ---------------------------------------------------------------
    PROJECT_TITLE = "Enhancing Facial Expression Recognition Through Domain Adaptation and Counterfactual Learning"
    LOG_DIR = _path("LOG_DIR", BASE_DIR / "logs")
    ADMIN_EMAIL = os.environ.get("ADMIN_EMAIL")        # optional bootstrap admin
    ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD")
    ADMIN_NAME = os.environ.get("ADMIN_NAME", "Administrator")


class ProductionConfig(Config):
    SESSION_COOKIE_SECURE = _bool("SESSION_COOKIE_SECURE", True)

    @classmethod
    def validate(cls):
        if not os.environ.get("SECRET_KEY"):
            raise RuntimeError("SECRET_KEY environment variable is required in production.")


class TestingConfig(Config):
    TESTING = True
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    SQLALCHEMY_ENGINE_OPTIONS = {}
    WTF_CSRF_ENABLED = True
    VIT_MODEL_ID = None


def get_config():
    env = os.environ.get("FLASK_ENV", os.environ.get("APP_ENV", "development")).lower()
    if env == "production":
        ProductionConfig.validate()
        return ProductionConfig
    if env == "testing":
        return TestingConfig
    return Config
