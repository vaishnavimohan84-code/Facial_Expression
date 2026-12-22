"""database/models.py - ORM models: Users, Predictions, PredictionProbabilities,
ModelMetrics and ModelInformation."""
from datetime import datetime, timezone

from flask_login import UserMixin
from werkzeug.security import check_password_hash, generate_password_hash

from database.database import db, login_manager


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(UserMixin, db.Model):
    __tablename__ = "users"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), nullable=False, default="user")  # "user" | "admin"
    created_at = db.Column(db.DateTime, nullable=False, default=utcnow)

    predictions = db.relationship("Prediction", backref="user", lazy="dynamic",
                                  cascade="all, delete-orphan", passive_deletes=True)

    def set_password(self, password: str):
        self.password_hash = generate_password_hash(password, method="pbkdf2:sha256", salt_length=16)

    def check_password(self, password: str) -> bool:
        return check_password_hash(self.password_hash, password)

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    def to_dict(self):
        return {"id": self.id, "name": self.name, "email": self.email, "role": self.role,
                "created_at": self.created_at.isoformat() + "Z",
                "total_predictions": self.predictions.count()}


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


class Prediction(db.Model):
    __tablename__ = "predictions"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"),
                        nullable=False, index=True)
    image_path = db.Column(db.String(255), nullable=False)       # relative to UPLOAD_FOLDER
    original_filename = db.Column(db.String(255))
    predicted_emotion = db.Column(db.String(20), nullable=False, index=True)
    algorithm_name = db.Column(db.String(30), nullable=False, index=True)
    confidence = db.Column(db.Float, nullable=False)              # percentage 0-100
    processing_time = db.Column(db.Float, nullable=False)         # seconds (model inference)
    face_detected = db.Column(db.Boolean, nullable=False, default=True)
    created_at = db.Column(db.DateTime, nullable=False, default=utcnow, index=True)

    probabilities = db.relationship("PredictionProbability", backref="prediction",
                                    cascade="all, delete-orphan", passive_deletes=True,
                                    order_by="PredictionProbability.id")

    @property
    def face_path(self):
        """Relative path of the cropped face image (may not exist if no face was found)."""
        stem = self.image_path.rsplit(".", 1)[0]
        return f"{stem}_face.png"

    def to_dict(self, with_probabilities=False):
        data = {
            "id": self.id,
            "image": self.original_filename or self.image_path.split("/")[-1],
            "predicted_emotion": self.predicted_emotion,
            "algorithm": self.algorithm_name,
            "confidence": round(self.confidence, 2),
            "processing_time": self.processing_time,
            "processing_time_ms": round(self.processing_time * 1000, 2),
            "face_detected": bool(self.face_detected),
            "created_at": self.created_at.isoformat() + "Z",
            "original_url": f"/media/{self.id}/original",
            "face_url": f"/media/{self.id}/face" if self.face_detected else None,
        }
        if with_probabilities:
            data["probabilities"] = {p.emotion_class: round(p.probability, 4)
                                     for p in self.probabilities}
        return data


class PredictionProbability(db.Model):
    __tablename__ = "prediction_probabilities"
    id = db.Column(db.Integer, primary_key=True)
    prediction_id = db.Column(db.Integer, db.ForeignKey("predictions.id", ondelete="CASCADE"),
                              nullable=False, index=True)
    emotion_class = db.Column(db.String(20), nullable=False)
    probability = db.Column(db.Float, nullable=False)             # percentage 0-100


class ModelMetric(db.Model):
    """Evaluation metrics copied from the real evaluation files (never invented)."""
    __tablename__ = "model_metrics"
    id = db.Column(db.Integer, primary_key=True)
    algorithm_name = db.Column(db.String(30), nullable=False, index=True)
    accuracy = db.Column(db.Float)       # fractions 0-1
    precision = db.Column(db.Float)      # macro average
    recall = db.Column(db.Float)         # macro average
    f1_score = db.Column(db.Float)       # macro average
    training_time = db.Column(db.Float)  # seconds
    testing_time = db.Column(db.Float)   # seconds
    evaluation_date = db.Column(db.DateTime, default=utcnow)


class ModelInformation(db.Model):
    __tablename__ = "model_information"
    id = db.Column(db.Integer, primary_key=True)
    algorithm_name = db.Column(db.String(30), unique=True, nullable=False)
    model_version = db.Column(db.String(20), nullable=False, default="1.0")
    model_path = db.Column(db.String(500), nullable=False)
    description = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=utcnow)


# ---------------------------------------------------------------- bootstrap
def seed_model_information(app):
    """Register the three algorithms (configuration data, not fabricated results)."""
    from config import ALGORITHMS
    for slug, info in ALGORITHMS.items():
        row = ModelInformation.query.filter_by(algorithm_name=info["name"]).first()
        path = str(app.config["MODEL_PATHS"][slug])
        if row is None:
            db.session.add(ModelInformation(algorithm_name=info["name"], model_version="1.0",
                                            model_path=path, description=info["description"]))
        else:
            row.model_path = path
            row.description = info["description"]
    db.session.commit()


def bootstrap_admin(app):
    """Create an administrator from ADMIN_EMAIL / ADMIN_PASSWORD if configured and absent."""
    email, password = app.config.get("ADMIN_EMAIL"), app.config.get("ADMIN_PASSWORD")
    if not email or not password:
        return
    email = email.strip().lower()
    if User.query.filter_by(email=email).first():
        return
    admin = User(name=app.config.get("ADMIN_NAME", "Administrator"), email=email, role="admin")
    admin.set_password(password)
    db.session.add(admin)
    db.session.commit()
    app.logger.info("Bootstrap administrator created: %s", email)
