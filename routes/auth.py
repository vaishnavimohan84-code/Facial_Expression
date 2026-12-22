"""routes/auth.py - registration, login, logout, profile (pages + REST API)."""
import re
import time
from collections import defaultdict
from urllib.parse import urlparse

from flask import Blueprint, current_app, flash, jsonify, redirect, render_template, request, session, url_for
from flask_login import current_user, login_required, login_user, logout_user

from database.database import db
from database.models import Prediction, User
from routes.helpers import api_error

auth_bp = Blueprint("auth", __name__)

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MAX_FAILS, WINDOW = 5, 600


# ------------------------------------------------------------- validation
def validate_registration(name, email, password, confirm=None):
    errors = {}
    if not (2 <= len(name) <= 100):
        errors["name"] = "Name must be between 2 and 100 characters."
    if not EMAIL_RE.match(email) or len(email) > 150:
        errors["email"] = "Enter a valid email address."
    elif User.query.filter_by(email=email).first():
        errors["email"] = "An account with this email already exists."
    errors.update(validate_password(password))
    if confirm is not None and password != confirm:
        errors["confirm_password"] = "Passwords do not match."
    return errors


def validate_password(password, field="password"):
    if len(password) < 8 or len(password) > 128:
        return {field: "Password must be 8-128 characters."}
    if not (re.search(r"[A-Za-z]", password) and re.search(r"\d", password)):
        return {field: "Password must contain at least one letter and one number."}
    return {}


def _failures():
    """Per-app, per-process failed-login log: (email, ip) -> [timestamps] (simple brute-force throttle)."""
    return current_app.extensions.setdefault("login_failures", defaultdict(list))


def _throttled(email):
    _f = _failures()
    key = (email, request.remote_addr)
    now = time.time()
    _f[key] = [t for t in _f[key] if now - t < WINDOW]
    return len(_f[key]) >= MAX_FAILS


def _safe_next(target):
    if not target:
        return None
    p = urlparse(target)
    return target if not p.netloc and not p.scheme and target.startswith("/") and not target.startswith("//") else None


def _do_login(email, password):
    """Returns (user, error_message, status)."""
    email = (email or "").strip().lower()
    if _throttled(email):
        return None, "Too many failed attempts. Please wait 10 minutes and try again.", 429
    user = User.query.filter_by(email=email).first()
    if user is None or not user.check_password(password or ""):
        _failures()[(email, request.remote_addr)].append(time.time())
        return None, "Invalid email or password.", 401
    _failures().pop((email, request.remote_addr), None)
    session.clear()                       # prevent session fixation
    login_user(user)
    session.permanent = True
    return user, None, 200


def _payload():
    return request.get_json(silent=True) if request.is_json else request.form


# ------------------------------------------------------------------ pages
@auth_bp.route("/")
def home():
    return render_template("index.html")


@auth_bp.route("/login", methods=["GET", "POST"])
def login_page():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.dashboard_page"))
    if request.method == "POST":
        user, error, status = _do_login(request.form.get("email"), request.form.get("password"))
        if user:
            return redirect(_safe_next(request.args.get("next")) or url_for("dashboard.dashboard_page"))
        flash(error, "danger")
        return render_template("login.html", email=request.form.get("email", "")), status
    return render_template("login.html", email="")


@auth_bp.route("/register", methods=["GET", "POST"])
def register_page():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.dashboard_page"))
    if request.method == "POST":
        f = request.form
        name, email = f.get("name", "").strip(), f.get("email", "").strip().lower()
        errors = validate_registration(name, email, f.get("password", ""), f.get("confirm_password", ""))
        if errors:
            return render_template("register.html", errors=errors, name=name, email=email), 400
        user = User(name=name, email=email, role="user")
        user.set_password(f["password"])
        db.session.add(user)
        db.session.commit()
        flash("Account created. Please sign in.", "success")
        return redirect(url_for("auth.login_page"))
    return render_template("register.html", errors={}, name="", email="")


@auth_bp.route("/logout", methods=["POST"])
@login_required
def logout_page():
    logout_user()
    session.clear()
    flash("You have been signed out.", "info")
    return redirect(url_for("auth.home"))


@auth_bp.route("/profile", methods=["GET", "POST"])
@login_required
def profile_page():
    errors = {}
    if request.method == "POST":
        f = request.form
        action = f.get("action")
        if action == "details":
            name = f.get("name", "").strip()
            if 2 <= len(name) <= 100:
                current_user.name = name
                db.session.commit()
                flash("Profile updated.", "success")
                return redirect(url_for("auth.profile_page"))
            errors["name"] = "Name must be between 2 and 100 characters."
        elif action == "password":
            if not current_user.check_password(f.get("current_password", "")):
                errors["current_password"] = "Current password is incorrect."
            errors.update(validate_password(f.get("new_password", ""), "new_password"))
            if f.get("new_password") != f.get("confirm_password"):
                errors["confirm_password"] = "Passwords do not match."
            if not errors:
                current_user.set_password(f["new_password"])
                db.session.commit()
                flash("Password changed.", "success")
                return redirect(url_for("auth.profile_page"))
    preds = current_user.predictions
    stats = {"total": preds.count(),
             "images": db.session.query(db.func.count(db.distinct(Prediction.image_path)))
             .filter(Prediction.user_id == current_user.id).scalar()}
    return render_template("profile.html", errors=errors, stats=stats), (400 if errors else 200)


# -------------------------------------------------------------------- API
@auth_bp.post("/api/register")
def api_register():
    data = _payload() or {}
    name, email = str(data.get("name", "")).strip(), str(data.get("email", "")).strip().lower()
    errors = validate_registration(name, email, str(data.get("password", "")), data.get("confirm_password"))
    if errors:
        return api_error("Validation failed.", 400, errors=errors)
    user = User(name=name, email=email, role="user")
    user.set_password(data["password"])
    db.session.add(user)
    db.session.commit()
    return jsonify(success=True, user=user.to_dict()), 201


@auth_bp.post("/api/login")
def api_login():
    data = _payload() or {}
    user, error, status = _do_login(data.get("email"), data.get("password"))
    if not user:
        return api_error(error, status)
    return jsonify(success=True, user=user.to_dict())


@auth_bp.post("/api/logout")
@login_required
def api_logout():
    logout_user()
    session.clear()
    return jsonify(success=True)


@auth_bp.route("/api/profile", methods=["GET", "PUT"])
@login_required
def api_profile():
    if request.method == "PUT":
        name = str((request.get_json(silent=True) or {}).get("name", "")).strip()
        if not (2 <= len(name) <= 100):
            return api_error("Name must be between 2 and 100 characters.", 400)
        current_user.name = name
        db.session.commit()
    return jsonify(success=True, user=current_user.to_dict())
