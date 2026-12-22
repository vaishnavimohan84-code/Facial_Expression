import io
import json

import pytest

from tests.conftest import build_app, face_bytes, make_admin, png_bytes, register_and_login
from database.models import Prediction, User


# ----------------------------------------------------------------- auth
def test_public_pages_render(client):
    for url in ("/", "/login", "/register"):
        assert client.get(url).status_code == 200


def test_protected_routes_require_login(client):
    for url in ("/dashboard", "/upload", "/history", "/performance", "/reports", "/profile"):
        r = client.get(url)
        assert r.status_code == 302 and "/login" in r.headers["Location"]
    for url in ("/api/dashboard", "/api/predictions", "/api/models", "/api/reports/csv", "/api/profile"):
        assert client.get(url).status_code == 401


def test_registration_validation_and_duplicates(client):
    bad = client.post("/api/register", json={"name": "A", "email": "nope", "password": "short"})
    assert bad.status_code == 400 and {"name", "email", "password"} <= set(bad.get_json()["errors"])
    register_and_login(client)
    dup = client.post("/api/register", json={"name": "Dup", "email": "USER@example.com", "password": "Passw0rd!"})
    assert dup.status_code == 400 and "email" in dup.get_json()["errors"]


def test_password_is_hashed(app, client):
    register_and_login(client)
    with app.app_context():
        user = User.query.filter_by(email="user@example.com").one()
        assert user.password_hash != "Passw0rd!" and user.password_hash.startswith("pbkdf2:")


def test_login_failure_and_throttle(client):
    register_and_login(client)
    client.post("/api/logout")
    for _ in range(5):
        assert client.post("/api/login", json={"email": "user@example.com", "password": "wrong"}).status_code == 401
    assert client.post("/api/login", json={"email": "user@example.com", "password": "Passw0rd!"}).status_code == 429


def test_logout_ends_session(logged_in):
    assert logged_in.get("/api/profile").status_code == 200
    assert logged_in.post("/api/logout").status_code == 200
    assert logged_in.get("/api/profile").status_code == 401


def test_open_redirect_blocked(client):
    register_and_login(client)
    client.post("/api/logout")
    r = client.post("/login?next=https://evil.example", data={"email": "user@example.com", "password": "Passw0rd!"})
    assert r.status_code == 302 and "evil.example" not in r.headers["Location"]


def test_csrf_enforced(tmp_path):
    app = build_app(tmp_path, csrf=True)
    c = app.test_client()
    r = c.post("/api/register", json={"name": "Test", "email": "a@b.co", "password": "Passw0rd!"})
    assert r.status_code == 400 and "security token" in r.get_json()["error"].lower()


def test_all_pages_render_when_logged_in(logged_in):
    for url in ("/dashboard", "/upload", "/prediction", "/comparison", "/performance", "/history", "/reports", "/profile"):
        assert logged_in.get(url).status_code == 200, url


# ------------------------------------------------------------ uploads
def post_img(client, slug, data, name="x.png", **extra):
    return client.post(f"/api/predict/{slug}", data={"image": (data, name), **extra}, content_type="multipart/form-data")


def test_upload_validation(logged_in):
    r = logged_in.post("/api/predict/cnn", data={}, content_type="multipart/form-data")
    assert r.status_code == 400
    assert post_img(logged_in, "cnn", io.BytesIO(b"GIF89a"), "x.gif").status_code == 415
    assert post_img(logged_in, "cnn", io.BytesIO(b"not an image at all"), "x.png").status_code == 422
    assert post_img(logged_in, "cnn", io.BytesIO(b""), "x.png").status_code == 400
    assert logged_in.post("/api/predict/unknown", data={}).status_code == 404


def test_oversize_upload_rejected(app, logged_in):
    big = io.BytesIO(b"\x89PNG" + b"0" * (6 * 1024 * 1024))
    assert post_img(logged_in, "cnn", big, "big.png").status_code == 413


def test_missing_model_gives_helpful_error(app_no_models):
    c = app_no_models.test_client()
    register_and_login(c)
    r = post_img(c, "cnn", png_bytes())
    body = r.get_json()
    assert r.status_code == 503 and "CNN_model.pth" in body["error"] and body["code"] == "model_unavailable"
    models = c.get("/api/models").get_json()["models"]
    assert all(not m["available"] for m in models)


# --------------------------------------------------------- predictions
@pytest.mark.parametrize("slug,name", [("cnn", "CNN"), ("dann", "DANN"), ("cncl-ir", "CNCL-IR")])
def test_single_prediction_uses_real_model(logged_in, slug, name):
    r = post_img(logged_in, slug, png_bytes())
    assert r.status_code == 201, r.get_json()
    p = r.get_json()["prediction"]
    assert p["algorithm"] == name
    assert set(p["probabilities"]) == {"angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"}
    assert abs(sum(p["probabilities"].values()) - 100) < 0.05
    assert p["predicted_emotion"] == max(p["probabilities"], key=p["probabilities"].get)
    assert abs(p["confidence"] - max(p["probabilities"].values())) < 0.01
    assert p["processing_time_ms"] > 0
    assert r.get_json()["warning"]        # random noise has no face -> full-image warning


def test_prediction_is_deterministic(logged_in):
    img = png_bytes(seed=5).getvalue()
    a = post_img(logged_in, "cnn", io.BytesIO(img)).get_json()["prediction"]
    b = post_img(logged_in, "cnn", io.BytesIO(img)).get_json()["prediction"]
    assert a["probabilities"] == b["probabilities"]


def test_no_face_can_be_refused(logged_in):
    r = post_img(logged_in, "cnn", png_bytes(), allow_full_image="false")
    assert r.status_code == 422 and "No face" in r.get_json()["error"]


def test_face_detection_crops_face(logged_in):
    img = face_bytes()
    if img is None:
        pytest.skip("scikit-image not installed")
    r = post_img(logged_in, "cnn", img, "face.jpg", allow_full_image="false")
    assert r.status_code == 201, r.get_json()
    p = r.get_json()["prediction"]
    assert p["face_detected"] and r.get_json()["warning"] is None
    assert logged_in.get(p["face_url"]).status_code == 200


def test_compare_runs_all_three_and_stores_each(logged_in):
    r = post_img(logged_in, "compare", png_bytes())
    assert r.status_code == 201
    preds = r.get_json()["predictions"]
    assert [p["algorithm"] for p in preds] == ["CNN", "DANN", "CNCL-IR"]
    assert logged_in.get("/api/predictions").get_json()["total"] == 3
    assert logged_in.get("/api/dashboard").get_json()["images_analysed"] == 1


def test_compare_page_preloads_results(logged_in):
    ids = ",".join(str(p["id"]) for p in post_img(logged_in, "compare", png_bytes()).get_json()["predictions"])
    assert logged_in.get(f"/comparison?ids={ids}").status_code == 200


def test_history_filters_search_and_delete(logged_in):
    for slug in ("cnn", "dann"):
        post_img(logged_in, slug, png_bytes(seed=7), "mypic.png")
    assert logged_in.get("/api/predictions?algorithm=DANN").get_json()["total"] == 1
    assert logged_in.get("/api/predictions?q=mypic").get_json()["total"] == 2
    assert logged_in.get("/api/predictions?q=zzzz").get_json()["total"] == 0
    first = logged_in.get("/api/predictions").get_json()["predictions"][0]
    assert logged_in.delete(f"/api/predictions/{first['id']}").status_code == 200
    assert logged_in.get(f"/api/predictions/{first['id']}").status_code == 404
    assert logged_in.get("/api/predictions").get_json()["total"] == 1


def test_users_cannot_access_each_others_predictions(app, logged_in):
    pid = post_img(logged_in, "cnn", png_bytes()).get_json()["prediction"]["id"]
    other = app.test_client()
    register_and_login(other, email="other@example.com")
    assert other.get(f"/api/predictions/{pid}").status_code == 404
    assert other.delete(f"/api/predictions/{pid}").status_code == 404
    assert other.get(f"/media/{pid}/original").status_code == 404
    assert other.get(f"/prediction/{pid}").status_code == 404
    assert other.get("/api/predictions").get_json()["total"] == 0
    assert logged_in.get(f"/media/{pid}/original").status_code == 200


def test_media_requires_login_and_blocks_bad_kind(app, logged_in):
    pid = post_img(logged_in, "cnn", png_bytes()).get_json()["prediction"]["id"]
    assert logged_in.get(f"/media/{pid}/../../etc/passwd").status_code == 404
    assert logged_in.get(f"/media/{pid}/secret").status_code == 404
    anon = app.test_client()
    assert anon.get(f"/media/{pid}/original").status_code == 401


def test_deleting_history_removes_files(app, logged_in, tmp_path):
    post_img(logged_in, "compare", png_bytes())
    files = list((tmp_path / "uploads").rglob("*.*"))
    assert files
    assert logged_in.delete("/api/predictions").get_json()["deleted"] == 3
    assert not list((tmp_path / "uploads").rglob("*.*"))


# ------------------------------------------------------------- metrics
def test_metrics_empty_without_files_not_fabricated(logged_in):
    body = logged_in.get("/api/models/metrics").get_json()
    assert body["available"] is False and body["metrics"] == []
    assert logged_in.get("/api/models/comparison").get_json()["available"] is False


def write_metrics(tmp_path):
    mdir = tmp_path / "results" / "metrics"
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "CNN_metrics.json").write_text(json.dumps({
        "accuracy": 0.61, "precision": 0.55, "recall": 0.5, "f1_score": 0.52, "training_time": 12.5, "testing_time": 1.25,
        "class_names": ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"],
        "confusion_matrix": [[1] * 7] * 7, "history": {"train_loss": [1, .5], "val_loss": [1, .6], "train_acc": [.3, .6], "val_acc": [.3, .5]}}))
    (mdir / "algorithm_comparison.csv").write_text(
        "Algorithm,Accuracy,Macro Precision,Macro Recall,Macro F1,Testing Time (s),Training Time (s)\n"
        "DANN,0.7,0.65,0.6,0.62,2.0,30.0\nCNCL-IR,0.8,0.75,0.7,0.72,3.0,50.0\n")


def test_metrics_read_from_json_and_notebook_csv(app, logged_in, tmp_path):
    write_metrics(tmp_path)
    body = logged_in.get("/api/models/metrics").get_json()
    by = {m["algorithm"]: m for m in body["metrics"]}
    assert set(by) == {"CNN", "DANN", "CNCL-IR"}
    assert by["CNN"]["accuracy"] == 0.61 and by["DANN"]["f1_score"] == 0.62 and by["CNCL-IR"]["training_time"] == 50.0
    assert body["confusion_matrices"]["CNN"]["matrix"][0][0] == 1
    assert "CNN" in body["histories"] and "DANN" in body["histories"]   # DANN history from checkpoint
    cmp_ = logged_in.get("/api/models/comparison").get_json()
    assert cmp_["best"]["accuracy"] == "CNCL-IR"


def test_metrics_synced_to_database(app, tmp_path):
    from services.metrics_service import sync_metrics_to_db
    from database.models import ModelMetric
    write_metrics(tmp_path)
    with app.app_context():
        assert sync_metrics_to_db(app) == 3
        assert sync_metrics_to_db(app) == 0                        # idempotent
        assert ModelMetric.query.filter_by(algorithm_name="CNN").one().accuracy == 0.61


# ------------------------------------------------------------- reports
def test_reports_formats(app, logged_in, tmp_path):
    write_metrics(tmp_path)
    post_img(logged_in, "compare", png_bytes(), "pic.png")
    pdf = logged_in.get("/api/reports/pdf")
    assert pdf.status_code == 200 and pdf.data.startswith(b"%PDF") and "pdf" in pdf.mimetype
    csv_ = logged_in.get("/api/reports/csv")
    text = csv_.data.decode("utf-8-sig")
    assert "pic.png" in text and "CNCL-IR" in text and "Model performance comparison" in text and "80.0" in text
    xl = logged_in.get("/api/reports/excel")
    assert xl.status_code == 200 and xl.data[:2] == b"PK"
    from openpyxl import load_workbook
    wb = load_workbook(io.BytesIO(xl.data))
    assert wb.sheetnames == ["Summary", "Predictions", "Model Performance"]
    assert wb["Predictions"].max_row == 4


def test_reports_only_contain_own_rows(app, logged_in):
    post_img(logged_in, "cnn", png_bytes(), "mine.png")
    other = app.test_client()
    register_and_login(other, email="o@example.com")
    assert "mine.png" not in other.get("/api/reports/csv").data.decode("utf-8-sig")


# --------------------------------------------------------------- admin
def test_admin_rbac(app, logged_in):
    assert logged_in.get("/admin").status_code == 403
    assert logged_in.get("/api/admin/users").status_code == 403
    assert app.test_client().get("/admin").status_code == 302
    email, pw = make_admin(app)
    admin = app.test_client()
    assert admin.post("/api/login", json={"email": email, "password": pw}).status_code == 200
    assert admin.get("/admin").status_code == 200
    ov = admin.get("/api/admin/overview").get_json()
    assert ov["total_users"] == 2 and ov["total_admins"] == 1
    assert admin.get("/api/admin/dataset").get_json()["dataset"]["available"] is False


def test_admin_manage_users_and_predictions(app, logged_in):
    pid = post_img(logged_in, "cnn", png_bytes()).get_json()["prediction"]["id"]
    email, pw = make_admin(app)
    admin = app.test_client()
    admin.post("/api/login", json={"email": email, "password": pw})
    users = admin.get("/api/admin/users").get_json()["users"]
    uid = next(u["id"] for u in users if u["email"] == "user@example.com")
    assert admin.get("/api/admin/predictions").get_json()["total"] == 1
    assert admin.patch(f"/api/admin/users/{uid}", json={"role": "bogus"}).status_code == 400
    admin_id = next(u["id"] for u in users if u["email"] == email)
    assert admin.patch(f"/api/admin/users/{admin_id}", json={"role": "user"}).status_code == 400
    assert admin.delete(f"/api/admin/users/{admin_id}").status_code == 400
    assert admin.delete(f"/api/admin/users/{uid}").status_code == 200
    with app.app_context():
        assert Prediction.query.count() == 0 and User.query.filter_by(email="user@example.com").first() is None
    assert logged_in.get("/api/profile").status_code == 401   # deleted user's session is dead


def test_security_headers_and_error_format(client):
    r = client.get("/")
    assert r.headers["X-Content-Type-Options"] == "nosniff" and "frame-ancestors" in r.headers["Content-Security-Policy"]
    j = client.get("/api/nothing")
    assert j.status_code == 404 and j.get_json()["success"] is False
