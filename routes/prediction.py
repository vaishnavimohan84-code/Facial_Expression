"""routes/prediction.py - upload / predict / compare / history pages and REST API."""
import logging

from flask import (Blueprint, abort, current_app, jsonify, render_template, request, send_file)
from flask_login import current_user, login_required
from sqlalchemy import or_

from config import ALGORITHMS
from database.database import db
from database.models import Prediction
from deep_learning.prediction import ModelNotAvailableError
from deep_learning.preprocessing import ImageValidationError
from routes.helpers import api_error
from services.prediction_service import delete_predictions, resolve_media, run_predictions

log = logging.getLogger(__name__)
prediction_bp = Blueprint("prediction", __name__)


def _owned_or_404(pred_id):
    """User-specific access control: only the owner (or an admin) may touch a prediction."""
    pred = db.session.get(Prediction, pred_id)
    if pred is None or (pred.user_id != current_user.id and not current_user.is_admin):
        abort(404)
    return pred


# ------------------------------------------------------------------ pages
@prediction_bp.route("/upload")
@login_required
def upload_page():
    return render_template("upload.html")


@prediction_bp.route("/prediction")
@login_required
def prediction_page():
    return render_template("prediction.html", prediction=None)


@prediction_bp.route("/prediction/<int:pred_id>")
@login_required
def prediction_detail(pred_id):
    return render_template("prediction.html", prediction=_owned_or_404(pred_id).to_dict(True))


@prediction_bp.route("/comparison")
@login_required
def comparison_page():
    ids = [int(i) for i in request.args.get("ids", "").split(",") if i.strip().isdigit()][:3]
    preds = []
    for i in ids:
        p = db.session.get(Prediction, i)
        if p and (p.user_id == current_user.id or current_user.is_admin):
            preds.append(p.to_dict(True))
    return render_template("comparison.html", preloaded=preds)


@prediction_bp.route("/history")
@login_required
def history_page():
    return render_template("history.html")


# ----------------------------------------------------------------- media
@prediction_bp.route("/media/<int:pred_id>/<kind>")
@login_required
def media(pred_id, kind):
    """Serve private uploaded images only to their owner (or an admin)."""
    pred = _owned_or_404(pred_id)
    if kind not in ("original", "face"):
        abort(404)
    rel = pred.image_path if kind == "original" else pred.face_path
    try:
        path = resolve_media(rel)
    except ValueError:
        abort(404)
    if not path.is_file():
        abort(404)  # image removed from disk -> UI shows a placeholder
    resp = send_file(path, conditional=True)
    resp.headers["Cache-Control"] = "private, max-age=3600"
    return resp


# ------------------------------------------------------------ prediction API
def _handle(slugs, compare=False):
    allow_full = request.form.get("allow_full_image", "true").lower() != "false"
    try:
        preds, errors, warning = run_predictions(current_user, request.files.get("image"), slugs, allow_full)
    except ImageValidationError as exc:
        return api_error(str(exc), exc.status)
    except ModelNotAvailableError as exc:
        log.error("Model unavailable: %s", exc)
        return api_error(str(exc), 503, code="model_unavailable")
    except Exception:
        log.exception("Prediction failed")
        return api_error("Prediction failed because of an internal error. It has been logged.", 500)
    items = [p.to_dict(True) for p in preds]
    body = {"success": True, "warning": warning, "errors": errors}
    if compare:
        body["predictions"] = items
        body["agreement"] = len({i["predicted_emotion"] for i in items}) == 1
    else:
        body["prediction"] = items[0]
    return jsonify(body), 201


@prediction_bp.post("/api/predict/compare")
@login_required
def api_predict_compare():
    available = current_app.extensions["model_registry"].availability()
    slugs = [slug for slug in ALGORITHMS if available.get(slug)]
    return _handle(slugs, compare=True)


@prediction_bp.post("/api/predict/<slug>")
@login_required
def api_predict(slug):
    if slug not in ALGORITHMS:
        return api_error("Unknown algorithm. Use cnn, dann, cncl-ir or compare.", 404)
    return _handle([slug])


# ------------------------------------------------------------- history API
@prediction_bp.get("/api/predictions")
@login_required
def api_predictions():
    q = Prediction.query.filter_by(user_id=current_user.id)
    algo, emotion, term = request.args.get("algorithm"), request.args.get("emotion"), request.args.get("q", "").strip()
    if algo:
        q = q.filter(Prediction.algorithm_name == algo)
    if emotion:
        q = q.filter(Prediction.predicted_emotion == emotion.lower())
    if term:
        like = f"%{term}%"
        q = q.filter(or_(Prediction.predicted_emotion.ilike(like), Prediction.algorithm_name.ilike(like),
                         Prediction.original_filename.ilike(like)))
    page = max(request.args.get("page", 1, type=int), 1)
    per_page = min(max(request.args.get("per_page", 10, type=int), 1), 100)
    page_obj = q.order_by(Prediction.created_at.desc(), Prediction.id.desc()) \
        .paginate(page=page, per_page=per_page, error_out=False)
    return jsonify(success=True, predictions=[p.to_dict() for p in page_obj.items],
                   page=page_obj.page, pages=page_obj.pages, total=page_obj.total)


@prediction_bp.get("/api/predictions/<int:pred_id>")
@login_required
def api_prediction(pred_id):
    return jsonify(success=True, prediction=_owned_or_404(pred_id).to_dict(True))


@prediction_bp.delete("/api/predictions/<int:pred_id>")
@login_required
def api_delete_prediction(pred_id):
    delete_predictions([_owned_or_404(pred_id)])
    return jsonify(success=True)


@prediction_bp.delete("/api/predictions")
@login_required
def api_clear_predictions():
    """Delete ALL of the current user's history (the UI asks for confirmation first)."""
    preds = Prediction.query.filter_by(user_id=current_user.id).all()
    delete_predictions(preds)
    return jsonify(success=True, deleted=len(preds))
