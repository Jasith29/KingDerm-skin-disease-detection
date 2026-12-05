from fastapi import FastAPI, File, UploadFile, Depends, HTTPException
from fastapi.responses import JSONResponse, FileResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms
from pathlib import Path
from backend.model import initialize_model
import io
import base64
import numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import matplotlib
matplotlib.use('Agg')
from io import BytesIO
import uvicorn

# ── New imports for DB + Auth + LLM ──
from backend.database import get_db
from backend.routers.auth import router as auth_router, get_current_user
from backend.schemas import DashboardOut
from backend import crud
from llm.llm_report.report_generator import build_pdf_report
from llm.llm_report.llm import generate_report_narrative

# ── Path resolution ──
BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend" / "templates"
MODEL_PATH = Path(__file__).resolve().parent / "best_model.pth"

# ── App setup ──
app = FastAPI(title="KingDerm API", version="1.0.0", description="AI-powered skin disease detection")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Register auth routes: /auth/register, /auth/login, /auth/me ──
app.include_router(auth_router)


# ── Class info ──
CLASS_LABELS = ['akiec', 'bcc', 'bkl', 'df', 'nv', 'vasc', 'mel']
CLASS_FULL_NAMES = [
    'Actinic Keratoses', 'Basal Cell Carcinoma', 'Benign Keratosis',
    'Dermatofibroma', 'Melanocytic Nevi', 'Vascular Lesions', 'Melanoma'
]
SEVERITY = {
    0: 'High', 1: 'High', 2: 'Low',
    3: 'Low',  4: 'Low',  5: 'Medium', 6: 'High'
}

# ── Load model ──
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model_ft, input_size = initialize_model(
    'efficientnet_cbam_mvit', 7, False, use_pretrained=False)
model = model_ft.to(device)
checkpoint = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print("[OK] Model loaded successfully!")
print(f"[INFO] Running on: {'GPU (CUDA)' if torch.cuda.is_available() else 'CPU'}")

# ── Transform ──
norm_mean = [0.7630392, 0.5456477, 0.57004845]
norm_std  = [0.1409286, 0.15261266, 0.16997056]
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(norm_mean, norm_std)
])

# ── Routes ──
@app.get("/")
def home():
    return FileResponse(FRONTEND_DIR / "index.html")

@app.get("/login.html")
def login_page():
    return FileResponse(FRONTEND_DIR / "login.html")

@app.get("/register.html")
def register_page():
    return FileResponse(FRONTEND_DIR / "register.html")

@app.get("/dashboard.html")
def dashboard_page():
    return FileResponse(FRONTEND_DIR / "dashboard.html")

@app.get("/favicon.ico")
async def favicon():
    return JSONResponse(status_code=204, content=None)  # No Content

@app.get("/health")
async def health():
    return {"status": "ok", "model": "EfficientNet-B4 + CBAM + MobileViT", "device": str(device)}

@app.get("/dashboard", response_model=DashboardOut)
async def dashboard(current_user=Depends(get_current_user), db: Session = Depends(get_db)):
    """Returns the logged-in user's info + their full prediction history, newest first."""
    history = crud.get_predictions_for_user(db, current_user.id)
    return DashboardOut(
        username=current_user.username,
        email=current_user.email,
        total_predictions=len(history),
        predictions=history,
    )

@app.get("/report/{prediction_id}")
async def download_report(
    prediction_id: int,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Generates and returns a PDF report for one specific prediction.
    Only works for predictions belonging to the logged-in user.
    """
    prediction = crud.get_prediction_by_id(db, prediction_id, current_user.id)
    if prediction is None:
        raise HTTPException(status_code=404, detail="Prediction not found")

    pdf_bytes = build_pdf_report(
        username=current_user.username,
        email=current_user.email,
        image_name=prediction.image_name,
        disease_code=prediction.disease,
        full_name=prediction.full_name,
        confidence=prediction.confidence,
        severity=prediction.severity,
        prediction_time=prediction.prediction_time,
        gradcam_base64=prediction.gradcam_base64,
        ai_explanation=prediction.ai_explanation,
        ai_precautions=prediction.ai_precautions,
    )

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="KingDerm_Report_{prediction_id}.pdf"'
        },
    )

@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
    current_user=Depends(get_current_user),   # ← requires a valid JWT now
    db: Session = Depends(get_db),             # ← DB session for saving the result
):
    # Read and convert image
    contents  = await image.read()
    img_pil   = Image.open(io.BytesIO(contents)).convert('RGB')
    rgb_np    = np.array(img_pil.resize((224, 224))).astype(np.float32) / 255.0
    tensor    = val_transform(img_pil).unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        logits = model(tensor)
        probs  = F.softmax(logits, dim=1)[0]
        pred   = probs.argmax().item()
        conf   = probs[pred].item() * 100

    # ── GradCAM ──
    cam         = GradCAM(model=model, target_layers=[model.mvit_block2.proj[0]])
    heatmap     = cam(input_tensor=tensor, targets=[ClassifierOutputTarget(pred)])[0]
    overlay     = show_cam_on_image(rgb_np, heatmap, use_rgb=True)
    overlay_pil = Image.fromarray(overlay)

    buffer = BytesIO()
    overlay_pil.save(buffer, format='PNG')
    gradcam_b64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

    # ── Confidence threshold check ──
    THRESHOLD = 60.0
    if conf < THRESHOLD:
        result = {
            'disease'   : 'Uncertain',
            'full_name' : 'Could not identify disease',
            'confidence': round(conf, 2),
            'severity'  : 'Unknown',
            'warning'   : 'Image may not be a skin lesion or disease is outside the 7 known classes. Please consult a doctor.',
            'gradcam'   : gradcam_b64,
            'all_probs' : {CLASS_LABELS[i]: round(probs[i].item() * 100, 2) for i in range(7)}
        }
    else:
        result = {
            'disease'   : CLASS_LABELS[pred],
            'full_name' : CLASS_FULL_NAMES[pred],
            'confidence': round(conf, 2),
            'severity'  : SEVERITY[pred],
            'gradcam'   : gradcam_b64,
            'all_probs' : {CLASS_LABELS[i]: round(probs[i].item() * 100, 2) for i in range(7)}
        }

    # ── Generate the AI explanation/precautions ONCE here ──
    # This is the only place the LLM gets called for this prediction —
    # every future PDF download reuses this saved text instead of
    # re-calling the (rate-limited, free-tier) LLM API again.
    narrative = generate_report_narrative(
        full_name=result['full_name'],
        disease_code=result['disease'],
        confidence=result['confidence'],
        severity=result['severity'],
        is_uncertain=(result['severity'] == 'Unknown'),
    )

    # ── Save this prediction to the database, tied to the logged-in user ──
    # This happens AFTER the result dict above is fully built, so whatever
    # gets saved is exactly what gets returned — the response shape below
    # is completely unchanged from before, except for one new additive
    # field ('prediction_id') used by the "Download Report" button.
    saved = crud.create_prediction(
        db=db,
        user_id=current_user.id,
        image_name=image.filename or "unknown.jpg",
        disease=result['disease'],
        full_name=result['full_name'],
        confidence=result['confidence'],
        severity=result['severity'],
        gradcam_base64=gradcam_b64,
        ai_explanation=narrative['explanation'],
        ai_precautions=narrative['precautions'],
    )
    result['prediction_id'] = saved.id

    return JSONResponse(content=result)

if __name__ == '__main__':
    print("\n[START] KingDerm API - FastAPI + Uvicorn")
    print("[DOCS]  API Docs: http://127.0.0.1:5000/docs")
    print("[APP]   KingDerm: http://127.0.0.1:5000\n")
    uvicorn.run("backend.app:app", host="0.0.0.0", port=5000, reload=True)