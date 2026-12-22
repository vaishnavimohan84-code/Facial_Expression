"""database/database.py - SQLAlchemy / Flask-Login extension objects and DB helpers."""
from flask_login import LoginManager
from flask_sqlalchemy import SQLAlchemy
from flask_wtf.csrf import CSRFProtect
from sqlalchemy import event
from sqlalchemy.engine import Engine

db = SQLAlchemy()
login_manager = LoginManager()
csrf = CSRFProtect()


@event.listens_for(Engine, "connect")
def _enable_sqlite_foreign_keys(dbapi_connection, _record):
    """SQLite ignores foreign keys unless this pragma is set on every connection."""
    module = type(dbapi_connection).__module__
    if module.startswith("sqlite3"):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def init_db(app):
    """Bind extensions to the app and create tables that do not yet exist."""
    db.init_app(app)
    login_manager.init_app(app)
    csrf.init_app(app)
    login_manager.login_view = "auth.login_page"
    login_manager.login_message = "Please sign in to continue."
    login_manager.login_message_category = "warning"
    login_manager.session_protection = "strong"

    @login_manager.unauthorized_handler
    def _unauthorized():
        from flask import jsonify, redirect, request, url_for, flash
        if request.path.startswith("/api/") or request.path.startswith("/media/"):
            return jsonify(success=False, error="Authentication required."), 401
        flash(login_manager.login_message, login_manager.login_message_category)
        return redirect(url_for("auth.login_page", next=request.full_path.rstrip("?")))
    with app.app_context():
        from database import models  # noqa: F401  (register tables)
        db.create_all()
        models.seed_model_information(app)
        models.bootstrap_admin(app)
