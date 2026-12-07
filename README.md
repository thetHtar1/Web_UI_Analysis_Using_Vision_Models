# Web_UI_Analysis_Using_Vision_Models
This Repo is about the Website UI to classify good or bad in Psychometric Dimension base using vision models

## Test simulation app (React + FastAPI)

Upload a website screenshot → scanning screen → Good/Bad result for AE, TRU, US and PROTO,
predicted by the four models in `Models/`.

```
backend/   FastAPI: ResNet-50 + ViT feature extraction, runs the 4 joblib models
frontend/  React (Vite): Upload → Scan → Result screens
```

### Run

```bash
cd backend
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app:app --port 8000
```

```bash
cd frontend
npm install && npm run dev      # open http://localhost:5173
```

### Model inputs (read from the joblib files)

| Dimension | Model | Features |
|---|---|---|
| AE | MLP (scaler → PCA → MLP) | ViT 768 (`vit_0..767`) + 4 domain one-hot |
| TRU | Random Forest | ResNet-50 2048 (`resnet_0..2047`) + 4 domain one-hot |
| US | Random Forest | ResNet-50 2048 + 4 domain one-hot |
| PROTO | XGBoost | ResNet-50 2048 + 4 domain one-hot |

Domains: Banks, Fashion, Homeware, Universities. Class `1` is shown as Good.

Feature extractors are assumptions and must match training to give meaningful results:
`VIT_MODEL` (default `google/vit-base-patch16-224-in21k`, CLS token) and
`RESNET_WEIGHTS` (default `IMAGENET1K_V2`, global average pool). Override with env vars.

Notes: classifiers run in a separate process because torch and xgboost's OpenMP runtimes
deadlock in one process on macOS; torch runs on CPU (`TORCH_DEVICE=mps` to try the GPU).
