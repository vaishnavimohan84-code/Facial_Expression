"""
app.py - Flask application factory and entry point.

Run (development):   python app.py            or   flask --app app run --debug
Run (production):    gunicorn -w 2 -b 0.0.0.0:8000 "app:create_app()"      (Linux)
                     waitress-serve --port=8000 --call app:create_app      (Windows)
"""
import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

import click
from flask import Flask, jsonify, render_template, request
from flask_wtf.csrf import CSRFError
from werkzeug.exceptions import HTTPException

from config import ALGORITHMS, get_config
from database.database import db, init_db
from database.models import User
from deep_learning.prediction import ModelRegistry


def create_app(overrides: dict | None = None):
    app = Flask(__name__, instance_relative_config=True)
    app.config.from_object(get_config())
    if overrides:
        app.config.update(overrides)

    from datetime import timedelta
    app.permanent_session_lifetime = timedelta(hours=app.config["PERMANENT_SESSION_LIFETIME_HOURS"])

    _configure_logging(app)
    Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)
    Image_limit(app)

    init_db(app)
    app.extensions["model_registry"] = ModelRegistry(app.config)

    from routes.auth import auth_bp
    from routes.prediction import prediction_bp
    from routes.dashboard import dashboard_bp
    from routes.reports import reports_bp
    from routes.admin import admin_bp
    for bp in (auth_bp, prediction_bp, dashboard_bp, reports_bp, admin_bp):
        app.register_blueprint(bp)

    _register_error_handlers(app)
    _register_hooks(app)
    _register_cli(app)

    with app.app_context():
        from services.metrics_service import sync_metrics_to_db
        try:
            sync_metrics_to_db(app)
        except Exception:  # never block start-up because of metric files
            app.logger.exception("Could not sync evaluation metrics to the database")
    return app


def Image_limit(app):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = app.config["MAX_IMAGE_PIXELS"]


def _configure_logging(app):
    log_dir = Path(app.config["LOG_DIR"])
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    handler = RotatingFileHandler(log_dir / "app.log", maxBytes=1_000_000, backupCount=5, encoding="utf-8")
    handler.setFormatter(fmt)
    handler.setLevel(logging.INFO)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not any(isinstance(h, RotatingFileHandler) and h.baseFilename == handler.baseFilename for h in root.handlers):
        root.addHandler(handler)
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, RotatingFileHandler) for h in root.handlers):
        console = logging.StreamHandler()
        console.setFormatter(fmt)
        root.addHandler(console)


def _wants_json():
    return request.path.startswith("/api/") or request.accept_mimetypes.best == "application/json"


def _register_error_handlers(app):
    messages = {
        400: "Bad request.", 401: "Please sign in to continue.", 403: "You do not have permission to do that.",
        404: "The requested resource was not found.", 405: "Method not allowed.",
        413: f"The uploaded file is too large (maximum {app.config['MAX_UPLOAD_MB']} MB).",
        429: "Too many attempts. Please wait a few minutes and try again.",
    }

    def respond(code, message=None):
        message = message or messages.get(code, "Something went wrong.")
        if _wants_json():
            return jsonify(success=False, error=message), code
        return render_template("error.html", code=code, message=message), code

    @app.errorhandler(CSRFError)
    def csrf_error(e):
        return respond(400, "Your security token is missing or expired. Please refresh the page and try again.")

    @app.errorhandler(HTTPException)
    def http_error(e):
        return respond(e.code, messages.get(e.code, e.description))

    @app.errorhandler(Exception)
    def unhandled(e):
        app.logger.exception("Unhandled exception on %s %s", request.method, request.path)
        db.session.rollback()
        return respond(500, "An unexpected server error occurred. It has been logged.")


def _register_hooks(app):
    @app.context_processor
    def inject_globals():
        return {"ALGORITHMS": ALGORITHMS, "EMOTIONS": app.config["EMOTION_CLASSES"],
                "PROJECT_TITLE": app.config["PROJECT_TITLE"], "MAX_UPLOAD_MB": app.config["MAX_UPLOAD_MB"]}

    @app.after_request
    def security_headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        resp.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
            "script-src 'self' 'unsafe-inline'; font-src 'self'; frame-ancestors 'none'")
        if request.path.startswith(("/api/", "/media/")):
            resp.headers["Cache-Control"] = "no-store"
        return resp


def _register_cli(app):
    @app.cli.command("create-admin")
    @click.option("--name", prompt=True)
    @click.option("--email", prompt=True)
    @click.password_option()
    def create_admin(name, email, password):
        """Create (or promote) an administrator account."""
        email = email.strip().lower()
        user = User.query.filter_by(email=email).first()
        if user:
            user.role = "admin"
            click.echo(f"Existing user {email} promoted to admin.")
        else:
            user = User(name=name.strip(), email=email, role="admin")
            user.set_password(password)
            db.session.add(user)
            click.echo(f"Admin {email} created.")
        db.session.commit()

    @app.cli.command("init-db")
    def init_db_cmd():
        """Create any missing database tables."""
        db.create_all()
        click.echo("Database tables are ready.")

    @app.cli.command("sync-metrics")
    def sync_metrics():
        """Copy evaluation files from results/metrics into the ModelMetrics table."""
        from services.metrics_service import sync_metrics_to_db
        click.echo(f"{sync_metrics_to_db(app)} metric row(s) added.")


if __name__ == "__main__":
    application = create_app()
    application.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "5000")),
                    debug=os.environ.get("FLASK_DEBUG", "0") == "1")
