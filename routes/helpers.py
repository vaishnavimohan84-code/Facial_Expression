"""routes/helpers.py - shared decorators and response helpers."""
from functools import wraps

from flask import jsonify, request
from flask_login import current_user


def api_error(message, status=400, **extra):
    return jsonify(success=False, error=message, **extra), status


def admin_required(view):
    """Allow only authenticated administrators (role-based access control)."""
    @wraps(view)
    def wrapper(*args, **kwargs):
        if not current_user.is_authenticated:
            return _unauthorized()
        if not current_user.is_admin:
            return api_error("Administrator access required.", 403) if request.path.startswith("/api/") \
                else (_forbidden_page())
        return view(*args, **kwargs)
    return wrapper


def _unauthorized():
    from database.database import login_manager
    return login_manager.unauthorized()


def _forbidden_page():
    from flask import render_template
    return render_template("error.html", code=403, message="You do not have permission to view this page."), 403
