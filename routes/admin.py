"""routes/admin.py - administrator dashboard (role-based access control)."""
from flask import Blueprint, current_app, jsonify, render_template, request
from flask_login import current_user

from config import ALGORITHMS
from database.database import db
from database.models import Prediction, User
from routes.dashboard import api_models, dashboard_stats
from routes.helpers import admin_required, api_error
from services import metrics_service as ms
from services.prediction_service import delete_predictions

admin_bp = Blueprint("admin", __name__)


@admin_bp.route("/admin")
@admin_required
def admin_page():
    return render_template("admin.html")


@admin_bp.get("/api/admin/overview")
@admin_required
def overview():
    stats = dashboard_stats(None)
    activity = []
    for u in User.query.order_by(User.created_at.desc()).limit(8):
        activity.append({"time": u.created_at.isoformat() + "Z", "type": "registration",
                         "text": f"{u.name} registered"})
    for p in Prediction.query.order_by(Prediction.created_at.desc()).limit(12):
        activity.append({"time": p.created_at.isoformat() + "Z", "type": "prediction",
                         "text": f"{p.user.name} ran {p.algorithm_name}: {p.predicted_emotion} "
                                 f"({p.confidence:.1f}%)"})
    activity.sort(key=lambda a: a["time"], reverse=True)
    return jsonify(success=True, total_users=User.query.count(),
                   total_admins=User.query.filter_by(role="admin").count(),
                   total_predictions=stats["total_predictions"], images_analysed=stats["images_analysed"],
                   algorithm_usage=stats["algorithm_usage"], emotion_distribution=stats["emotion_distribution"],
                   activity=activity[:15])


@admin_bp.get("/api/admin/users")
@admin_required
def users():
    term = request.args.get("q", "").strip()
    q = User.query
    if term:
        q = q.filter(User.name.ilike(f"%{term}%") | User.email.ilike(f"%{term}%"))
    return jsonify(success=True, users=[u.to_dict() for u in q.order_by(User.created_at.desc()).limit(500)])


@admin_bp.patch("/api/admin/users/<int:user_id>")
@admin_required
def update_user(user_id):
    user = db.get_or_404(User, user_id)
    role = (request.get_json(silent=True) or {}).get("role")
    if role not in ("user", "admin"):
        return api_error("Role must be 'user' or 'admin'.", 400)
    if user.id == current_user.id and role != "admin":
        return api_error("You cannot remove your own administrator role.", 400)
    user.role = role
    db.session.commit()
    return jsonify(success=True, user=user.to_dict())


@admin_bp.delete("/api/admin/users/<int:user_id>")
@admin_required
def delete_user(user_id):
    user = db.get_or_404(User, user_id)
    if user.id == current_user.id:
        return api_error("You cannot delete your own account here.", 400)
    delete_predictions(user.predictions.all())   # removes image files too
    db.session.delete(user)
    db.session.commit()
    return jsonify(success=True)


@admin_bp.get("/api/admin/predictions")
@admin_required
def predictions():
    q = Prediction.query
    if request.args.get("algorithm"):
        q = q.filter_by(algorithm_name=request.args["algorithm"])
    if request.args.get("emotion"):
        q = q.filter_by(predicted_emotion=request.args["emotion"].lower())
    page = max(request.args.get("page", 1, type=int), 1)
    pg = q.order_by(Prediction.created_at.desc(), Prediction.id.desc()).paginate(page=page, per_page=15, error_out=False)
    items = []
    for p in pg.items:
        d = p.to_dict()
        d["user"] = p.user.name
        d["user_email"] = p.user.email
        items.append(d)
    return jsonify(success=True, predictions=items, page=pg.page, pages=pg.pages, total=pg.total)


@admin_bp.delete("/api/admin/predictions/<int:pred_id>")
@admin_required
def delete_prediction(pred_id):
    delete_predictions([db.get_or_404(Prediction, pred_id)])
    return jsonify(success=True)


@admin_bp.get("/api/admin/dataset")
@admin_required
def dataset():
    return jsonify(success=True, dataset=ms.dataset_info(current_app.config))


@admin_bp.get("/api/admin/models")
@admin_required
def models():
    return api_models()
