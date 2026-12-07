"""
Web UI psychometric analysis API.

Runs the four trained models in ../Models on an uploaded website screenshot:
  AE    -> MLP_ViT_AE_baseline.joblib            (ViT CLS 768 + 4 domain one-hot)
  TRU   -> RandomForest_ResNet-50_TRU_baseline   (ResNet-50 2048 + 4 domain one-hot)
  US    -> RandomForest_ResNet-50_US_optimized   (ResNet-50 2048 + 4 domain one-hot)
  PROTO -> XGBoost_ResNet-50_PROTO_optimized     (ResNet-50 2048 + 4 domain one-hot)

This process does feature extraction (torch). The classifiers run in a separate
worker process (see classifiers.py) because torch and xgboost clash on macOS.

Assumptions (change via env vars if your training used something else):
  VIT_MODEL      HuggingFace ViT used for features (default google/vit-base-patch16-224-in21k),
                 feature = CLS token of last_hidden_state.
  RESNET_WEIGHTS torchvision ResNet-50 weights (default IMAGENET1K_V2), feature = global avg-pool (2048).
  Class 1 = Good, class 0 = Bad.
"""

import asyncio
import io
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torchvision
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image
from transformers import ViTImageProcessor, ViTModel

import classifiers

VIT_MODEL = os.environ.get("VIT_MODEL", "google/vit-base-patch16-224-in21k")
RESNET_WEIGHTS = os.environ.get("RESNET_WEIGHTS", "IMAGENET1K_V2")

torch.set_grad_enabled(False)
# CPU by default: recent torch MPS kernels crash on older macOS (e.g. 14.4).
# Set TORCH_DEVICE=mps to try the Apple GPU.
device = torch.device(os.environ.get("TORCH_DEVICE", "cpu"))

print(f"Loading ResNet-50 ({RESNET_WEIGHTS}) ...", flush=True)
_weights = torchvision.models.ResNet50_Weights[RESNET_WEIGHTS]
resnet = torchvision.models.resnet50(weights=_weights)
resnet.fc = torch.nn.Identity()
resnet.eval().to(device)
resnet_tf = _weights.transforms()

print(f"Loading ViT ({VIT_MODEL}) ...", flush=True)
vit_proc = ViTImageProcessor.from_pretrained(VIT_MODEL)
vit = ViTModel.from_pretrained(VIT_MODEL, add_pooling_layer=False).eval().to(device)

print("Starting classifier worker ...", flush=True)
pool = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"),
                           initializer=classifiers.load)
pool.submit(int).result()  # wait until the worker has loaded the models
print(f"Ready on {device}.", flush=True)


def extract_features(img: Image.Image) -> dict:
    x = resnet_tf(img).unsqueeze(0).to(device)
    r = resnet(x).squeeze(0).cpu().tolist()
    x = vit_proc(images=img, return_tensors="pt")["pixel_values"].to(device)
    v = vit(pixel_values=x).last_hidden_state[0, 0, :].cpu().tolist()
    return {"resnet": r, "vit": v}


app = FastAPI(title="Web UI Psychometric Analysis")


@app.get("/api/health")
def health():
    return {"ok": True, "device": str(device), "vit": VIT_MODEL, "resnet": RESNET_WEIGHTS,
            "domains": classifiers.DOMAINS,
            "models": [{k: d[k] for k in ("key", "name", "file", "algo")}
                       for d in classifiers.DIMENSIONS]}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...), domain: str = Form(...)):
    if domain not in classifiers.DOMAINS:
        raise HTTPException(400, f"domain must be one of {classifiers.DOMAINS}")
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "Could not read the uploaded file as an image.")

    t0 = time.perf_counter()
    feats = await asyncio.to_thread(extract_features, img)
    t_feat = time.perf_counter() - t0
    results = await asyncio.wrap_future(pool.submit(classifiers.predict, feats, domain))

    return {"domain": domain, "image": {"width": img.width, "height": img.height},
            "timing_ms": {"features": round(t_feat * 1000),
                          "total": round((time.perf_counter() - t0) * 1000)},
            "results": results}
