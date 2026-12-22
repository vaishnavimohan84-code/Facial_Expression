"""routes/dashboard.py - user dashboard, model information and performance endpoints."""
from flask import Blueprint, abort, current_app, jsonify, render_template, send_from_directory
from flask_login import current_user, login_required
from sqlalchemy import func

from config import ALGORITHMS
from database.database import db
from database.models import ModelInformation, Prediction
from services import metrics_service as ms

dashboard_bp = Blueprint("dashboard", __name__)


def dashboard_stats(user_id=None):
    """Aggregates used by the user dashboard (user_id=None -> whole system)."""
    base = db.session.query(Prediction)
    if user_id is not None:
        base = base.filter(Prediction.user_id == user_id)
    total = base.count()
    images = base.with_entities(func.count(func.distinct(Prediction.image_path))).scalar() or 0
    emo = dict(base.with_entities(Prediction.predicted_emotion, func.count()).group_by(Prediction.predicted_emotion).all())
    algo = dict(base.with_entities(Prediction.algorithm_name, func.count()).group_by(Prediction.algorithm_name).all())
    top = max(emo.items(), key=lambda kv: kv[1])[0] if emo else None
    emotions = current_app.config["EMOTION_CLASSES"]
    return {
        "total_predictions": total, "images_analysed": images, "top_emotion": top,
        "emotion_distribution": {e: emo.get(e, 0) for e in emotions},
        "algorithm_usage": {a["name"]: algo.get(a["name"], 0) for a in ALGORITHMS.values()},
        "recent": [p.to_dict() for p in base.order_by(Prediction.created_at.desc(), Prediction.id.desc()).limit(6)],
    }


@dashboard_bp.route("/dashboard")
@login_required
def dashboard_page():
    return render_template("dashboard.html")


@dashboard_bp.route("/performance")
@login_required
def performance_page():
    return render_template("performance.html")


@dashboard_bp.get("/api/dashboard")
@login_required
def api_dashboard():
    return jsonify(success=True, **dashboard_stats(current_user.id))


@dashboard_bp.get("/api/models")
@login_required
def api_models():
    registry = current_app.extensions["model_registry"]
    rows = {m.algorithm_name: m for m in ModelInformation.query.all()}
    out = []
    for slug, info in ALGORITHMS.items():
        row = rows.get(info["name"])
        item = {"slug": slug, "algorithm": info["name"], "version": row.model_version if row else "1.0",
                "description": info["description"], **registry.info(slug)}
        if not current_user.is_admin:
            item.pop("path", None)  # do not reveal server paths to normal users
        out.append(item)
    return jsonify(success=True, device=str(registry.device), models=out)


@dashboard_bp.get("/api/models/metrics")
@login_required
def api_model_metrics():
    return jsonify(success=True, **ms.performance_payload(current_app.config))


@dashboard_bp.get("/api/models/comparison")
@login_required
def api_model_comparison():
    return jsonify(success=True, **ms.comparison_payload(current_app.config))


@dashboard_bp.get("/results/<kind>/<path:filename>")
@login_required
def results_file(kind, filename):
    """Serve evaluation figures (confusion matrices / graphs) - images only."""
    folders = {"confusion_matrices": current_app.config["CONFUSION_DIR"], "graphs": current_app.config["GRAPHS_DIR"]}
    if kind not in folders or not filename.lower().endswith((".png", ".jpg", ".jpeg")):
        abort(404)
    return send_from_directory(folders[kind], filename)
