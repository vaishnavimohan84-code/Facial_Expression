"""
services/metrics_service.py - Reads REAL evaluation results from disk.

Sources (all produced by train_models.py or the notebook; nothing is invented):
  results/metrics/<KEY>_metrics.json      per-algorithm metrics, confusion matrix, history
  results/metrics/algorithm_comparison.csv notebook output (Accuracy, Macro Precision, ...)
  saved_models/<model>.pth                 `history` stored inside the checkpoint
  results/confusion_matrices/*.png, results/graphs/*.png   notebook figures

If nothing exists the functions return empty structures - never placeholder numbers.
"""
from __future__ import annotations

import csv
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from config import ALGORITHMS

log = logging.getLogger(__name__)

ORDER = [(slug, info["name"], info["key"]) for slug, info in ALGORITHMS.items()]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CSV_COLUMNS = {
    "accuracy": ["Accuracy"],
    "precision": ["Macro Precision", "Precision"],
    "recall": ["Macro Recall", "Recall"],
    "f1_score": ["Macro F1", "F1", "F1-score", "F1 Score"],
    "training_time": ["Training Time (s)", "Training Time"],
    "testing_time": ["Testing Time (s)", "Testing Time"],
}


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("Could not read %s: %s", path, exc)
        return None


def _num(value):
    try:
        v = float(value)
        return v if v == v else None  # NaN -> None
    except (TypeError, ValueError):
        return None


def _csv_rows(cfg):
    """Rows of the notebook's algorithm_comparison.csv keyed by algorithm name."""
    path = Path(cfg["METRICS_DIR"]) / "algorithm_comparison.csv"
    rows = {}
    if not path.is_file():
        return rows, None
    try:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                name = (row.get("Algorithm") or row.get("algorithm") or "").strip()
                if name:
                    rows[name.upper().replace("_", "-")] = row
    except OSError as exc:
        log.warning("Could not read %s: %s", path, exc)
    return rows, datetime.fromtimestamp(path.stat().st_mtime)


def load_metrics(cfg):
    """List of metric dicts (fractions 0-1) for the algorithms with real results."""
    mdir = Path(cfg["METRICS_DIR"])
    csv_rows, csv_time = _csv_rows(cfg)
    out = []
    for slug, name, key in ORDER:
        record = None
        jpath = mdir / f"{key}_metrics.json"
        if jpath.is_file() and (data := _read_json(jpath)):
            record = {f: _num(data.get(f)) for f in CSV_COLUMNS}
            record["evaluation_date"] = data.get("evaluation_date") or \
                datetime.fromtimestamp(jpath.stat().st_mtime).isoformat()
            record["source"] = jpath.name
            record["test_samples"] = data.get("test_samples")
            record["target_domain"] = data.get("target_domain")
        elif name.upper() in csv_rows:
            row = csv_rows[name.upper()]
            record = {}
            for field, names in CSV_COLUMNS.items():
                record[field] = next((_num(row[n]) for n in names if n in row and _num(row[n]) is not None), None)
            record["evaluation_date"] = csv_time.isoformat()
            record["source"] = "algorithm_comparison.csv"
            record["test_samples"] = None
        if record:
            record.update({"algorithm": name, "slug": slug})
            out.append(record)
    return out


_hist_cache = {}


def _checkpoint_history(cfg, slug):
    path = Path(cfg["MODEL_PATHS"][slug])
    if not path.is_file():
        return None
    key = (str(path), path.stat().st_mtime)
    if key in _hist_cache:
        return _hist_cache[key]
    try:
        from deep_learning.prediction import read_checkpoint
        ckpt = read_checkpoint(path, cfg.get("ALLOW_UNSAFE_CHECKPOINT_FALLBACK", True))
        hist = ckpt.get("history") if isinstance(ckpt, dict) else None
    except Exception as exc:  # pragma: no cover
        log.warning("Could not read history from %s: %s", path, exc)
        hist = None
    _hist_cache[key] = hist
    return hist


def load_histories(cfg):
    """{algorithm: {train_loss, val_loss, train_acc, val_acc, ...}} from JSON or the checkpoint."""
    mdir = Path(cfg["METRICS_DIR"])
    result = {}
    for slug, name, key in ORDER:
        hist = None
        jpath = mdir / f"{key}_metrics.json"
        if jpath.is_file():
            data = _read_json(jpath)
            hist = (data or {}).get("history")
        if not hist:
            hist = _checkpoint_history(cfg, slug)
        if hist and hist.get("train_loss"):
            result[name] = {k: [float(x) for x in v] for k, v in hist.items()
                            if isinstance(v, (list, tuple)) and v}
    return result


def _find_image(directory: Path, patterns):
    for pat in patterns:
        p = directory / pat
        if p.is_file():
            return p.name
    return None


def load_images(cfg):
    """Notebook figures that exist on disk, grouped per algorithm."""
    out = {}
    for slug, name, key in ORDER:
        imgs = {}
        c = _find_image(Path(cfg["CONFUSION_DIR"]), [f"{name}_confusion.png", f"{key}_confusion.png"])
        cn = _find_image(Path(cfg["CONFUSION_DIR"]),
                         [f"{name}_confusion_normalized.png", f"{key}_confusion_normalized.png"])
        if c:
            imgs["confusion"] = f"/results/confusion_matrices/{c}"
        if cn:
            imgs["confusion_normalized"] = f"/results/confusion_matrices/{cn}"
        for label, suffix in (("history", "training_history"), ("roc", "roc"), ("pr", "pr"),
                              ("architecture", "architecture")):
            g = _find_image(Path(cfg["GRAPHS_DIR"]), [f"{name}_{suffix}.png", f"{key}_{suffix}.png"])
            if g:
                imgs[label] = f"/results/graphs/{g}"
        if imgs:
            out[name] = imgs
    return out


def load_confusion_matrices(cfg):
    """{algorithm: {labels, matrix}} from the per-algorithm JSON files (if present)."""
    mdir = Path(cfg["METRICS_DIR"])
    out = {}
    for slug, name, key in ORDER:
        jpath = mdir / f"{key}_metrics.json"
        data = _read_json(jpath) if jpath.is_file() else None
        if data and data.get("confusion_matrix"):
            out[name] = {"labels": data.get("class_names") or list(cfg["EMOTION_CLASSES"]),
                         "matrix": data["confusion_matrix"]}
    return out


def load_class_reports(cfg):
    mdir = Path(cfg["METRICS_DIR"])
    out = {}
    for slug, name, key in ORDER:
        jpath = mdir / f"{key}_metrics.json"
        data = _read_json(jpath) if jpath.is_file() else None
        if data and data.get("classification_report"):
            out[name] = data["classification_report"]
    return out


def performance_payload(cfg):
    metrics = load_metrics(cfg)
    return {
        "available": bool(metrics),
        "message": None if metrics else (
            "No evaluation results found yet. Run `python train_models.py` (or the notebook) and place the "
            "generated files in results/metrics/ - see the README."),
        "metrics": metrics,
        "histories": load_histories(cfg),
        "confusion_matrices": load_confusion_matrices(cfg),
        "class_reports": load_class_reports(cfg),
        "images": load_images(cfg),
    }


def comparison_payload(cfg):
    metrics = load_metrics(cfg)
    labels = [m["algorithm"] for m in metrics]
    series = {f: [m[f] for m in metrics] for f in CSV_COLUMNS}
    best = {}
    for f in ("accuracy", "precision", "recall", "f1_score"):
        vals = [(m[f], m["algorithm"]) for m in metrics if m[f] is not None]
        if vals:
            best[f] = max(vals)[1]
    return {"available": bool(metrics), "algorithms": labels, "series": series,
            "best": best, "table": metrics}


def sync_metrics_to_db(app):
    """Mirror evaluation files into the ModelMetrics table (only real values; skips duplicates)."""
    from database.database import db
    from database.models import ModelMetric
    count = 0
    for m in load_metrics(app.config):
        last = ModelMetric.query.filter_by(algorithm_name=m["algorithm"]) \
            .order_by(ModelMetric.id.desc()).first()
        same = last and all(abs((getattr(last, f) or 0) - (m[f] or 0)) < 1e-12 for f in CSV_COLUMNS)
        if same:
            continue
        try:
            when = datetime.fromisoformat(str(m["evaluation_date"]).replace("Z", ""))
        except ValueError:
            when = datetime.now(timezone.utc).replace(tzinfo=None)
        db.session.add(ModelMetric(algorithm_name=m["algorithm"], accuracy=m["accuracy"],
                                   precision=m["precision"], recall=m["recall"], f1_score=m["f1_score"],
                                   training_time=m["training_time"], testing_time=m["testing_time"],
                                   evaluation_date=when))
        count += 1
    if count:
        db.session.commit()
    return count


def dataset_info(cfg):
    """Dataset summary: prefers results/metrics/dataset_info.json, else scans the configured folder."""
    jpath = Path(cfg["METRICS_DIR"]) / "dataset_info.json"
    if jpath.is_file() and (data := _read_json(jpath)):
        return {"available": True, **data}
    root = Path(cfg["DATASET_DIR"])
    classes = list(cfg["EMOTION_CLASSES"])
    if not root.is_dir():
        return {"available": False, "message": "Dataset folder not found on this server. Set FER_DATASET_DIR "
                                               "if you want dataset statistics here (it is not needed for inference)."}
    info = {"available": True, "name": root.name, "classes": classes, "splits": {}}
    for split in ("train", "test"):
        counts = {}
        for c in classes:
            d = root / split / c
            counts[c] = sum(1 for f in d.iterdir() if f.suffix.lower() in IMAGE_EXTS) if d.is_dir() else 0
        info["splits"][split] = counts
    info["image_size"] = cfg.get("IMAGE_SIZE", 48)
    return info
