# KingDerm — AI-Powered Skin Disease Detection Platform

**Python · PyTorch · FastAPI · SQLAlchemy · Supabase · JWT Auth · Grad-CAM · LLM Reports**

A full-stack diagnostic support platform that classifies dermoscopic skin lesion images using a hybrid **EfficientNet-B4 + CBAM + MobileViT** model, explains its predictions with **Grad-CAM heatmaps**, and generates **AI-written clinical narrative reports** — all behind a JWT-secured, per-user dashboard backed by Supabase Postgres.

---

## 📑 Table of Contents

- [Key Highlights](#-key-highlights)
- [System Architecture](#️-system-architecture)
- [Tech Stack](#-tech-stack)
- [Dataset](#-dataset)
- [Model Architecture](#-model-architecture)
- [Training & Inference Pipeline](#-training--inference-pipeline)
- [Evaluation & Known Limitations](#-evaluation--known-limitations)
- [Project Structure](#-project-structure)
- [Environment Variables](#-environment-variables)
- [Getting Started](#-getting-started)
- [API Endpoints](#-api-endpoints-overview)
- [Example Request / Response](#-example-request--response)
- [Reproducibility](#-reproducibility)
- [Security Notes](#-security-notes)
- [Roadmap](#-roadmap)
- [Disclaimer](#️-medical--legal-disclaimer)

---

## 🌟 Key Highlights

- **7-Class Skin Lesion Classification** — Actinic Keratoses, Basal Cell Carcinoma, Benign Keratosis, Dermatofibroma, Melanocytic Nevi, Vascular Lesions, Melanoma (HAM10000 taxonomy)
- **Hybrid CNN + Attention + Transformer Backbone** — EfficientNet-B4 feature extractor with a CBAM attention block and a MobileViT stage for global context
- **Grad-CAM Visual Explainability** — every prediction returns a heatmap overlay showing which region of the lesion drove the decision
- **Confidence Threshold Guardrail** — predictions below 60% confidence are flagged `Uncertain` rather than forced into one of the 7 classes
- **Severity Mapping** — each class is mapped to a High/Medium/Low clinical severity band for quick triage
- **JWT Authentication** — register/login/me flow with bcrypt password hashing and per-user prediction history
- **AI-Generated Clinical Narratives** — explanation + precaution text generated once per prediction (via Gemini or a Hugging Face-hosted LLM) and cached to the database, so repeat report downloads never re-hit the LLM API
- **Downloadable PDF Reports** — one-click clinical report per prediction, including the Grad-CAM overlay and AI narrative, built with ReportLab
- **Persistent History** — every prediction stored in Supabase Postgres via SQLAlchemy
- **Ownership-Scoped Access** — reports and history are always filtered by `user_id`

---

## 🏗️ System Architecture

```
                        ┌───────────────────────────────┐
                        │   User Uploads Skin Image      │
                        │   (JPEG / PNG, via dashboard)  │
                        └───────────────┬────────────────┘
                                        │
                        ┌───────────────▼────────────────┐
                        │      JWT Auth Verification      │
                        └───────────────┬────────────────┘
                                        │
                        ┌───────────────▼────────────────┐
                        │  EfficientNet-B4 + CBAM + MViT  │
                        │        Inference (7-class)      │
                        └───────────────┬────────────────┘
                                        │
                 ┌──────────────────────┴──────────────────────┐
                 │                                              │
     [ Confidence ≥ 60% ]                              [ Confidence < 60% ]
                 │                                              │
   ┌─────────────▼─────────────┐                  ┌─────────────▼─────────────┐
   │ Grad-CAM Heatmap +        │                  │   Flag as "Uncertain" +   │
   │ LLM Narrative Generation  │                  │   Recommend Consultation  │
   └─────────────┬─────────────┘                  └─────────────┬─────────────┘
                 │                                              │
                 └──────────────────────┬───────────────────────┘
                                        │
                        ┌───────────────▼────────────────┐
                        │  Save to Supabase (Postgres)    │
                        │  + Return JSON / PDF Report     │
                        └─────────────────────────────────┘
```

---

## 🧰 Tech Stack

| Layer            | Technology                                              |
|-------------------|----------------------------------------------------------|
| Model             | PyTorch, timm (EfficientNet-B4), CBAM, MobileViT block   |
| Explainability    | pytorch-grad-cam                                          |
| API Framework     | FastAPI + Uvicorn                                          |
| Database          | Supabase Postgres via SQLAlchemy                            |
| Auth              | JWT (python-jose) + bcrypt (passlib)                          |
| Validation        | Pydantic v2 / pydantic-settings                                 |
| LLM Narrative     | Gemini API or Hugging Face Inference API (Together provider)     |
| PDF Generation    | ReportLab                                                          |
| Frontend          | Server-rendered HTML templates                                     |

---

## 🗂 Dataset

- **Source taxonomy:** HAM10000-style 7-class dermoscopic lesion labels (`akiec`, `bcc`, `bkl`, `df`, `nv`, `vasc`, `mel`)
- **Input resolution:** 224×224 RGB
- **Normalization:** dataset-specific per-channel mean/std (not ImageNet defaults) —
  `mean = [0.7630, 0.5456, 0.5700]`, `std = [0.1409, 0.1526, 0.1700]`
- **Known class imbalance risk:** HAM10000-derived datasets are heavily skewed toward `nv` (benign nevi); if training used this distribution as-is, minority classes like `df` and `vasc` are likely under-represented — worth documenting your actual train/val split and any class-weighting/oversampling strategy used, since that materially affects how much to trust per-class recall.
- **TODO:** add dataset size, train/val/test split ratios, and any augmentation policy used at training time — an ML reviewer will look for this before trusting the reported confidence scores.

---

## 🧬 Model Architecture

**Backbone:** `efficientnet_cbam_mvit` — a hybrid combining:
1. **EfficientNet-B4** (via `timm`) as the convolutional feature extractor
2. **CBAM (Convolutional Block Attention Module)** — channel + spatial attention applied to intermediate feature maps to sharpen focus on lesion-relevant regions before classification
3. **MobileViT block** (`mvit_block2`) — a lightweight transformer stage layered on top of the CNN features to capture longer-range spatial context that pure convolution misses

| Property               | Value                                    |
|-------------------------|--------------------------------------------|
| Output classes           | 7                                             |
| Pretrained weights        | Loaded from `best_model.pth` checkpoint (`use_pretrained=False` at `initialize_model` — backbone is not re-initialized from ImageNet at serve time, it loads your fine-tuned weights directly) |
| Grad-CAM target layer      | `model.mvit_block2.proj[0]`                     |
| Device handling              | Auto-detects CUDA, falls back to CPU              |

| Class Code | Full Name              | Severity |
|------------|--------------------------|----------|
| `akiec`    | Actinic Keratoses         | High     |
| `bcc`      | Basal Cell Carcinoma       | High     |
| `bkl`      | Benign Keratosis            | Low      |
| `df`       | Dermatofibroma                | Low      |
| `nv`       | Melanocytic Nevi                | Low      |
| `vasc`     | Vascular Lesions                  | Medium   |
| `mel`      | Melanoma                            | High     |

> **Note for reviewers:** severity here is a fixed clinical-priority label mapped to the class, not a model output — it does not reflect per-image malignancy probability or staging.

---

## ⚙️ Training & Inference Pipeline

**Inference-time pipeline** (as implemented in `app.py`):

1. Image decoded via PIL, converted to RGB
2. Resized to 224×224, normalized with the dataset mean/std above
3. Single forward pass → softmax over 7 logits (no test-time augmentation / ensembling currently applied — single-crop, single-pass inference)
4. `argmax` class + confidence taken directly from the softmax output
5. If `confidence < 60%`, the result is overridden to `Uncertain` regardless of the raw argmax — this is a **hard-coded post-hoc threshold**, not a calibrated rejection model (e.g. no temperature scaling, no OOD/anomaly detector on the embedding space)
6. Grad-CAM computed against the predicted class using the single target layer above

**Things an ML engineer should sanity-check / potential improvement areas:**
- Softmax confidence is **not a calibrated probability** — consider temperature scaling or a proper calibration curve (ECE) before trusting the 60% cutoff clinically
- No test-time augmentation (TTA) currently — averaging predictions over flips/rotations is a cheap way to reduce variance if latency budget allows
- No explicit out-of-distribution / non-skin-image rejection model — the confidence threshold is the only guard against non-lesion uploads
- Single Grad-CAM target layer (`mvit_block2.proj[0]`) — worth confirming this is the best layer empirically (e.g. compare against earlier CBAM stage) rather than a default choice

---

## 📈 Evaluation & Known Limitations

*(Fill in with your actual validation results — placeholders below so reviewers know what's expected here.)*

| Metric                  | Value   |
|---------------------------|---------|
| Overall accuracy            | TODO    |
| Macro F1                     | TODO    |
| Per-class precision/recall     | TODO — especially `mel` recall, since false negatives on melanoma are the highest-cost error type |
| Confusion matrix                | TODO    |

**Known limitations:**
- 7-class scope only — anything outside this taxonomy (e.g. psoriasis, eczema) falls back to `Uncertain` via the confidence threshold, not a true open-set rejection
- No demographic/skin-tone fairness evaluation documented — HAM10000-derived datasets are known to skew toward lighter Fitzpatrick skin types, which is a material limitation to disclose
- Single fixed checkpoint (`best_model.pth`) — no versioning/rollback mechanism visible in the current code

---

## 📁 Project Structure

```
project-root/
├── frontend/
│   └── templates/         # index.html, login.html, register.html, dashboard.html
├── backend/
│   ├── app.py              # FastAPI entrypoint — routes, inference, Grad-CAM
│   ├── model.py             # EfficientNet-B4 + CBAM + MobileViT definition
│   ├── auth.py               # Password hashing + JWT create/decode
│   ├── config.py              # Typed settings loaded from .env
│   ├── database.py             # SQLAlchemy engine/session
│   ├── models.py                 # User & Prediction ORM tables
│   ├── crud.py                    # DB read/write operations
│   ├── schemas.py                  # Pydantic request/response shapes
│   ├── routers/auth.py              # /auth/register, /auth/login, /auth/me
│   ├── init_db.py, migrate_*.py      # One-time DB setup/migration scripts
│   └── tests/                         # Connectivity & isolated router tests
├── llm/
│   ├── llm_report/
│   │   ├── llm.py            # LLM narrative generation
│   │   └── report_generator.py  # PDF report builder (ReportLab)
│   ├── check_gemini_models.py # Lists Gemini models available to your API key
│   └── test_hf.py              # Hugging Face inference smoke test
├── .env / env.example
├── requirements.txt
└── requirements-db-auth.txt
```

---

## 🔑 Environment Variables

| Variable                      | Required | Description                                         |
|--------------------------------|----------|-------------------------------------------------------|
| `DATABASE_URL`                  | Yes      | Supabase Postgres connection string                    |
| `SECRET_KEY`                     | Yes      | Signing key for JWT tokens                               |
| `ALGORITHM`                       | No       | JWT signing algorithm (default `HS256`)                    |
| `ACCESS_TOKEN_EXPIRE_MINUTES`      | No       | Token lifetime in minutes (default `60`)                     |
| `GEMINI_API_KEY`                    | No*      | Required if using Gemini for narrative generation               |
| `HUGGINGFACE_API_KEY`                 | No*      | Required if using Hugging Face for narrative generation           |

\* One of `GEMINI_API_KEY` / `HUGGINGFACE_API_KEY` is required depending on which LLM provider `llm_report/llm.py` is configured to call.

---

## ⚡ Getting Started

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment
cp env.example .env
# fill in DATABASE_URL, SECRET_KEY, GEMINI_API_KEY / HUGGINGFACE_API_KEY

# 3. Create database tables
python backend/init_db.py

# 4. Run pending migrations (safe to re-run)
python backend/migrate_add_gradcam_column.py
python backend/migrate_add_narrative_columns.py

# 5. (Optional) verify DB connectivity and LLM access
python backend/tests/test_connection.py
python llm/check_gemini_models.py

# 6. Run the app
cd backend && uvicorn app:app --reload --port 5000
```

- App: http://127.0.0.1:5000
- Swagger Docs: http://127.0.0.1:5000/docs

---

## 📊 API Endpoints Overview

| Method | Endpoint             | Auth Required | Description                                              |
|--------|----------------------|:--------------:|--------------------------------------------------------------|
| GET    | `/health`             | No             | Model status, device, and readiness check                    |
| POST   | `/auth/register`      | No             | Create a new user account                                     |
| POST   | `/auth/login`         | No             | Authenticate and receive a JWT                                  |
| GET    | `/auth/me`            | Yes            | Return the current authenticated user                            |
| POST   | `/predict`            | Yes            | Run inference on an uploaded image, return class + Grad-CAM         |
| GET    | `/dashboard`          | Yes            | Logged-in user's info + full prediction history                       |
| GET    | `/report/{id}`        | Yes            | Generate and download a PDF report for one prediction                   |

---

## 📦 Example Request / Response

**POST `/predict`** (multipart form, field name `image`, header `Authorization: Bearer <token>`)

```json
{
  "disease": "mel",
  "full_name": "Melanoma",
  "confidence": 87.42,
  "severity": "High",
  "gradcam": "<base64 PNG>",
  "all_probs": {
    "akiec": 1.2, "bcc": 3.4, "bkl": 2.1, "df": 0.5,
    "nv": 4.1, "vasc": 1.2, "mel": 87.42
  },
  "prediction_id": 128
}
```

If confidence falls below 60%, the response instead includes `"disease": "Uncertain"` and a `warning` field recommending the image be reviewed by a doctor.

---

## 🔁 Reproducibility

- Pin exact versions of `torch`, `torchvision`, and `timm` in `requirements.txt` — architecture-defining libraries like `timm` can change block internals between minor versions, which can silently break `state_dict` loading for a custom hybrid model like this one
- Record the exact `best_model.pth` training run (seed, epochs, optimizer, LR schedule) alongside the checkpoint — currently there's no metadata file tracking what produced the shipped weights
- Consider hashing/version-tagging `best_model.pth` (e.g. in a `MODEL_VERSION` env var surfaced on `/health`) so a report generated today can be traced back to the exact model that produced it

---

## 🔒 Security Notes

- Passwords are hashed with **bcrypt** (never stored in plain text)
- All prediction and report access is scoped to `user_id` — one user cannot view or download another's data, even by guessing a numeric ID
- JWTs expire after `ACCESS_TOKEN_EXPIRE_MINUTES` (default 60 minutes)
- LLM narrative text is generated **once** per prediction and cached in the database, minimizing exposure of prediction data to third-party LLM APIs on repeat report downloads

---

## 🗺️ Roadmap

- [ ] Move `llm_report/` under `backend/` (or add `llm/` to `PYTHONPATH`) so imports resolve cleanly in the new folder layout
- [ ] Replace raw `FileResponse` template serving with FastAPI `StaticFiles` / `Jinja2Templates`
- [ ] Add automated pytest coverage for `/predict`, `/auth/*`, and `/report/{id}`
- [ ] Calibrate confidence scores (temperature scaling) instead of relying on raw softmax for the uncertainty threshold
- [ ] Add TTA (flip/rotate averaging) to reduce prediction variance
- [ ] Document per-class evaluation metrics and any fairness/skin-tone analysis
- [ ] Rate-limit `/predict` to protect the free-tier LLM quota
- [ ] Add refresh tokens / token revocation

---

## ⚠️ Medical & Legal Disclaimer

KingDerm is built for research and educational purposes as an AI-assisted decision-support tool. It is **not** a diagnostic device. Predictions, heatmaps, and generated report text must be reviewed and confirmed by a licensed dermatologist or physician before any clinical decision is made.
