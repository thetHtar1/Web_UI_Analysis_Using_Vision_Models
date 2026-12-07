# Web_UI_Analysis_Using_Vision_Models
This Repo is about the Website UI to classify good or bad in Psychometric Dimension base using vision models

## Test simulation app (React + FastAPI)

Upload a website screenshot, pick its industry, watch the scanning screen, then get
Good/Bad for AE, TRU, US and PROTO from **that industry's own models** in `Models/<Domain>/`.

```
backend/   FastAPI: ViT / ResNet-50 / EfficientNet-B0 features, runs the joblib models
frontend/  React (Vite): Upload -> Scan -> Result screens
Models/    one folder per industry, plus General (cross-industry)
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

### Models per industry

| Domain | AE | TRU | US | PROTO |
|---|---|---|---|---|
| Banks | Logistic Regression · ViT | XGBoost · ViT | XGBoost · ViT | Logistic Regression · ViT |
| Ecommerce | Random Forest · ResNet-50 | XGBoost · ResNet-50 | XGBoost · ResNet-50 | XGBoost · ViT |
| Fashion | Random Forest · EfficientNet-B0 | MLP · ResNet-50 | MLP · ResNet-50 | Random Forest · EfficientNet-B0 |
| Homeware | Random Forest · ResNet-50 | Random Forest · ResNet-50 | Random Forest · ViT | MLP · ResNet-50 |
| Universities | MLP · ViT | XGBoost · ResNet-50 | XGBoost · EfficientNet-B0 | MLP · ResNet-50 |
| General | MLP · ViT | Random Forest · ResNet-50 | Random Forest · ResNet-50 | XGBoost · ResNet-50 |

The backend discovers models automatically: drop `<Algo>_<Backbone>_<AE|TRU|US|PROTO>_<variant>.joblib`
into `Models/<Domain>/` and restart. The backbone is read from the model's feature names
(`vit_*` 768, `resnet_*` 2048, `efficientnet_*` 1280). General models also take a domain
one-hot (`domain_Banks`, `domain_Fashion`, `domain_Homeware`, `domain_Universities`); the UI asks
for the closest industry, or "Other" (all zeros). The Ecommerce models contain two stray
`Unnamed: …` columns from the training CSV; they are unused by the trees and filled with 0.
Class `1` is shown as Good.

Feature extractors are assumptions and must match training:
`VIT_MODEL` (default `google/vit-base-patch16-224-in21k`, CLS token),
`RESNET_WEIGHTS` (default `IMAGENET1K_V2`) and `EFFICIENTNET_WEIGHTS` (default `IMAGENET1K_V1`),
both global average pool. Override with env vars.

Notes: classifiers run in a separate process because torch and xgboost's OpenMP runtimes
deadlock in one process on macOS; torch runs on CPU (`TORCH_DEVICE=mps` to try the GPU).
