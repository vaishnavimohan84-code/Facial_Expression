# Facial Expression Recognition – Full-Stack System
**Enhancing Facial Expression Recognition Through Domain Adaptation and Counterfactual Learning**

Flask + PyTorch + OpenCV + SQLAlchemy web application that serves three **real trained models** –
**CNN**, **DANN** and the proposed **CNCL-IR**, plus a pretrained **Vision Transformer** reference
classifier – with authentication, image upload, prediction,
3-algorithm comparison, performance dashboards, history, PDF/CSV/Excel reports and an admin console.

> **Pretrained assets included.** This repository includes CNN, DANN and CNCL-IR checkpoints and their
> evaluation reports from a 200-image `fer_1000` test split. The recorded accuracies are 26.5%, 26.0%
> and 27.0%, respectively. These are reference results from a small dataset, not accuracy guarantees.
> Use **Step 2** to reproduce or replace the models with your own training run.

---
## 1. Local setup (Windows)
```powershell
cd Facial_Expression_FullStack
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env          # then edit .env (SECRET_KEY, ADMIN_EMAIL / ADMIN_PASSWORD, FER_DATASET_DIR)
```
(Or just double-click `run_windows.bat`.) Python 3.10–3.13 works.

## 2. Reproduce or replace the included models
The included checkpoints are in `saved_models/`, and their test metrics are in `results/metrics/`.
Choose one of the following options to replace or regenerate them:
### Option A – train with the included script (recommended)
```powershell
python train_models.py --data-root "C:\path\to\fer_1000" --epochs 20
```
This uses the **same architectures, preprocessing (48×48 grayscale, mean/std 0.5) and recipe as your notebook**, then writes:
* `saved_models/CNN_model.pth`, `DANN_model.pth`, `CNCL_IR_model.pth`
* `results/metrics/<ALG>_metrics.json` (accuracy, macro precision/recall/F1, training & testing time, confusion matrix, per-class report, training history), `algorithm_comparison.csv/.xlsx`, `dataset_info.json`
* `results/confusion_matrices/*.png`, `results/graphs/*_training_history.png`

Options: `--models cnn dann` · `--epochs N` · `--evaluate-only` (re-evaluate existing checkpoints) ·
`--raf-root <RAF-DB folder>` (uses RAF-DB as the DANN target domain **and** reports independent target-domain metrics; without it DANN uses the notebook's synthetic domain shift).
Dataset must be `train/<emotion>/…` and `test/<emotion>/…` with the seven folders `angry, disgust, fear, happy, neutral, sad, surprise`.

### Option B – reuse output from a separate notebook
If you maintain a training notebook separately, copy its output files into this project's matching paths:
| From notebook output | To this project |
|---|---|
| `Deep_Learning_FER/saved_models/*.pth` | `saved_models/` |
| `Deep_Learning_FER/results/metrics/algorithm_comparison.csv` | `results/metrics/` |
| `Deep_Learning_FER/results/confusion_matrices/*.png` | `results/confusion_matrices/` |
| `Deep_Learning_FER/results/graphs/*.png` | `results/graphs/` |

The app reads the notebook's CSV and PNGs directly, and pulls loss/accuracy curves from the history stored inside each checkpoint.
(For clickable confusion-matrix tables, run `python train_models.py --evaluate-only` once.)

## 3. Run
```powershell
python app.py            # http://127.0.0.1:5000
```
Sign in with the `ADMIN_EMAIL` / `ADMIN_PASSWORD` from `.env` (created automatically on first start), or register a normal user.
Extra admins: `flask --app app create-admin`.

## 4. Features ↔ pages
| Page | URL |
|---|---|
| Home / Login / Register | `/`, `/login`, `/register` |
| Dashboard | `/dashboard` |
| Image Upload (preview/validate/replace/remove, then CNN/DANN/CNCL-IR/Vision Transformer or all four) | `/upload` |
| Emotion Prediction | `/prediction`, `/prediction/<id>` |
| Algorithm Comparison | `/comparison` |
| Model Performance | `/performance` |
| Prediction History (search, filters, details, delete with confirmation) | `/history` |
| Reports (PDF / CSV / Excel) | `/reports` |
| Profile | `/profile` |
| Admin Dashboard (users, predictions, models, dataset, metrics) | `/admin` |

### REST API
`POST /api/register|login|logout` · `GET|PUT /api/profile` ·
`POST /api/predict/cnn|dann|cncl-ir|vit|compare` (multipart field `image`, optional `allow_full_image=false`) ·
`GET /api/dashboard` · `GET /api/predictions?q=&algorithm=&emotion=&page=` · `GET|DELETE /api/predictions/<id>` ·
`GET /api/models` · `/api/models/metrics` · `/api/models/comparison` · `GET /api/reports/pdf|csv|excel` ·
admin: `/api/admin/overview|users|predictions|dataset|models`.
State-changing requests need the `X-CSRFToken` header (see `static/js/app.js`).

## 5. Project structure
```
app.py  config.py  train_models.py  requirements.txt  .env.example
database/        models.py (Users, Predictions, PredictionProbabilities, ModelMetrics, ModelInformation), database.py
deep_learning/   cnn_model.py dann_model.py cncl_ir_model.py preprocessing.py prediction.py cascades/
routes/          auth.py prediction.py dashboard.py reports.py admin.py helpers.py
services/        prediction_service.py metrics_service.py
templates/  static/{css,js,vendor}  saved_models/  results/{metrics,graphs,confusion_matrices,predictions}
tests/ (training notebook is maintained separately)
```
Bootstrap, Bootstrap-Icons and Chart.js are bundled in `static/vendor`, so the UI works offline.

## 6. How it guarantees real results
* `deep_learning/prediction.py` loads your `.pth` checkpoint (strict `load_state_dict`) and runs softmax inference; the optional Vision Transformer is loaded from `VIT_MODEL_ID`.
* Class order comes from the checkpoint's `class_names`; preprocessing is the notebook's `eval_transform`.
* Metrics are read only from `results/metrics/*.json|csv` (and mirrored into the `ModelMetrics` table). Missing files ⇒ "no results" – never invented numbers.
* "Processing time" = model forward pass + softmax for the already-preprocessed 48×48 tensor (fair across algorithms).

## 7. Security
Password hashing (PBKDF2-SHA256) · session cookies HttpOnly/SameSite (+Secure in production) · session reset on login · CSRF on all state-changing requests · login throttling (5 failures/10 min; per process) · upload checks on extension, real image content, size (default 5 MB) and pixel count · random server-side filenames · uploads stored **outside** `static/` and served only via `/media/<id>/…` to the owner or an admin · parameterised ORM queries · role-based admin routes · security headers/CSP · rotating log file `logs/app.log` · friendly errors for missing models, missing images and invalid images.

## 8. Deployment
Vercel builds are intentionally skipped; this app requires persistent storage and is deployed with Docker Compose.

### Docker on a Linux VPS
The repository includes a Docker Compose setup with persistent SQLite, upload and log storage:
```bash
git clone https://github.com/vaishnavimohan84-code/Facial_Expression.git
cd Facial_Expression
cp .env.example .env
# Edit .env: set FLASK_ENV=production, a unique SECRET_KEY,
# ADMIN_EMAIL, ADMIN_PASSWORD, and SESSION_COOKIE_SECURE=true.
docker compose up --build -d
docker compose logs -f app
```
The app listens on port `8000`. Put it behind an HTTPS reverse proxy (Caddy or Nginx) and allow
only the required firewall ports before exposing it publicly. The `instance/` and `logs/` folders
persist across container replacements; model checkpoints and evaluation reports are included in
the image.

### Environment variables
See `.env.example`. Required in production: `FLASK_ENV=production`, `SECRET_KEY`. Model paths: `SAVED_MODELS_DIR` or per-model `CNN_MODEL_PATH`, `DANN_MODEL_PATH`, `CNCL_IR_MODEL_PATH`.

### MySQL
```sql
CREATE DATABASE fer_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE USER 'fer_user'@'localhost' IDENTIFIED BY 'StrongPassword';
GRANT ALL ON fer_db.* TO 'fer_user'@'localhost';
```
`.env`: `DATABASE_URL=mysql+pymysql://fer_user:StrongPassword@localhost:3306/fer_db?charset=utf8mb4`
Tables are created automatically on first start (`flask --app app init-db` to do it explicitly).

### Production server
* Linux: `gunicorn -w 2 -b 0.0.0.0:8000 --timeout 120 "app:create_app()"` behind Nginx (TLS) – set `SESSION_COOKIE_SECURE=true`, and `client_max_body_size 6m;` in Nginx.
* Windows: `waitress-serve --port=8000 --call app:create_app`
* Each worker loads its own copy of the three small models (~6 MB total). The login throttle is per worker; use a reverse-proxy rate limit for stronger protection.
* Back up `instance/` (SQLite DB, secret key) and the uploads folder; set `UPLOAD_FOLDER` to a persistent volume.

### CPU / GPU
Inference needs **no GPU**. The models take 48×48 inputs and have <1.5 M parameters; a forward pass takes milliseconds on a normal CPU (face detection + image decoding dominate). Default `INFERENCE_DEVICE=cpu`; set `cuda`/`auto` only if the server has a CUDA build of PyTorch. Training (`train_models.py`) is far faster on a GPU but also runs on CPU for this dataset size. 1 GB RAM per worker is plenty. Models trained on GPU load fine on CPU (`map_location="cpu"`).

## 9. Tests
`python -m pytest tests -q` – 32 tests covering auth, CSRF, upload validation, real inference through all three models (using untrained, randomly-initialised test checkpoints created only inside the test run), face detection, history isolation between users, reports, admin RBAC and metrics loading.

## 10. Notes / honest limitations
* Face detection uses OpenCV Haar cascades (bundled in `deep_learning/cascades/`); it can miss tilted/occluded faces – the app then offers full-image prediction.
* FER-style models trained on 48×48 grayscale faces are sensitive to image quality; accuracy on `fer_1000` (a small subset) will be well below full-FER2013 numbers. Report your measured results as-is.
* The default DANN target domain is a synthetic shift (exactly as in your notebook). Use `--raf-root` for genuine cross-dataset adaptation.
