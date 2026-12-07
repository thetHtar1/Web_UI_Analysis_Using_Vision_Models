"""
Web UI psychometric analysis API.

The user picks an industry domain; the screenshot is classified with that
domain's own models in ../Models/<Domain>/ (one per dimension: AE, TRU, US,
PROTO). ../Models/General/ holds the cross-industry models, which also take a
domain one-hot ("domain_hint").

This process does feature extraction (torch). The classifiers run in a separate
worker process (see classifiers.py) because torch and xgboost clash on macOS.

Feature extractors (assumed; change via env vars if training used something else):
  VIT_MODEL            HuggingFace ViT (default google/vit-base-patch16-224-in21k), CLS token, 768-d
  RESNET_WEIGHTS       torchvision ResNet-50 weights (default IMAGENET1K_V2), global avg-pool, 2048-d
  EFFICIENTNET_WEIGHTS torchvision EfficientNet-B0 weights (default IMAGENET1K_V1), global avg-pool, 1280-d
  Class 1 = Good, class 0 = Bad.
"""

import asyncio
import io
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor

import torch
import torchvision
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image
from transformers import ViTImageProcessor, ViTModel

import classifiers

VIT_MODEL = os.environ.get("VIT_MODEL", "google/vit-base-patch16-224-in21k")
RESNET_WEIGHTS = os.environ.get("RESNET_WEIGHTS", "IMAGENET1K_V2")
EFFICIENTNET_WEIGHTS = os.environ.get("EFFICIENTNET_WEIGHTS", "IMAGENET1K_V1")

torch.set_grad_enabled(False)
# CPU by default: recent torch MPS kernels crash on older macOS (e.g. 14.4).
# Set TORCH_DEVICE=mps to try the Apple GPU.
device = torch.device(os.environ.get("TORCH_DEVICE", "cpu"))

print(f"Loading ResNet-50 ({RESNET_WEIGHTS}) ...", flush=True)
_rw = torchvision.models.ResNet50_Weights[RESNET_WEIGHTS]
resnet = torchvision.models.resnet50(weights=_rw)
resnet.fc = torch.nn.Identity()
resnet.eval().to(device)
resnet_tf = _rw.transforms()

print(f"Loading EfficientNet-B0 ({EFFICIENTNET_WEIGHTS}) ...", flush=True)
_ew = torchvision.models.EfficientNet_B0_Weights[EFFICIENTNET_WEIGHTS]
effnet = torchvision.models.efficientnet_b0(weights=_ew)
effnet.classifier = torch.nn.Identity()
effnet.eval().to(device)
effnet_tf = _ew.transforms()

print(f"Loading ViT ({VIT_MODEL}) ...", flush=True)
vit_proc = ViTImageProcessor.from_pretrained(VIT_MODEL)
vit = ViTModel.from_pretrained(VIT_MODEL, add_pooling_layer=False).eval().to(device)

print("Starting classifier worker ...", flush=True)
pool = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"),
                           initializer=classifiers.load)
CATALOG = pool.submit(classifiers.catalog).result()
DOMAINS = {d["key"]: d for d in CATALOG}
for d in CATALOG:
    print(f"  {d['label']:<14} " + ", ".join(f"{m['key']}={m['algo']}/{m['backbone_name']}"
                                           for m in d["models"]), flush=True)
print(f"Ready on {device}.", flush=True)


def _cnn(model, tf, img):
    return model(tf(img).unsqueeze(0).to(device)).squeeze(0).cpu().tolist()


def extract_features(img: Image.Image, backbones: list[str]) -> dict:
    out = {}
    if "resnet" in backbones:
        out["resnet"] = _cnn(resnet, resnet_tf, img)
    if "efficientnet" in backbones:
        out["efficientnet"] = _cnn(effnet, effnet_tf, img)
    if "vit" in backbones:
        x = vit_proc(images=img, return_tensors="pt")["pixel_values"].to(device)
        out["vit"] = vit(pixel_values=x).last_hidden_state[0, 0, :].cpu().tolist()
    return out


app = FastAPI(title="Web UI Psychometric Analysis")


@app.get("/api/health")
def health():
    return {"ok": True, "device": str(device), "vit": VIT_MODEL, "resnet": RESNET_WEIGHTS,
            "efficientnet": EFFICIENTNET_WEIGHTS, "domains": list(DOMAINS)}


@app.get("/api/domains")
def domains():
    return CATALOG


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...), domain: str = Form(...),
                  domain_hint: str = Form("")):
    d = DOMAINS.get(domain)
    if d is None:
        raise HTTPException(400, f"domain must be one of {list(DOMAINS)}")
    hint = domain_hint or None
    if hint and hint not in {h["key"] for h in d["domain_hints"]}:
        raise HTTPException(400, f"domain_hint must be one of {[h['key'] for h in d['domain_hints']]}")
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "Could not read the uploaded file as an image.")

    t0 = time.perf_counter()
    feats = await asyncio.to_thread(extract_features, img, d["backbones"])
    t_feat = time.perf_counter() - t0
    results = await asyncio.wrap_future(pool.submit(classifiers.predict, domain, feats, hint))

    return {"domain": domain, "domain_label": d["label"], "general": d["general"],
            "domain_hint": hint,
            "image": {"width": img.width, "height": img.height},
            "timing_ms": {"features": round(t_feat * 1000),
                          "total": round((time.perf_counter() - t0) * 1000)},
            "results": results}
