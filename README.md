# OraLens — Oral Cancer Screening (research prototype)

A full-stack inference app from the first project on my CV: a React client sends an
image to a FastAPI backend, which validates and preprocesses it, runs an
EfficientNet-B1/B2 soft-voting ensemble, produces a research risk band, and returns
Grad-CAM overlays showing which pixels pushed the score up.

> **Not a medical device.** No clinical images or trained weights are included in this
> repository. Demo mode shows image properties only; it never fabricates a probability.
> The 99% accuracy / 0.9986 ROC-AUC in my CV came from a separate clinical dataset and
> is **not** reproduced here. Do not use for diagnosis.

## Run

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt          # API + UI only (demo mode)
cd web && npm install && npm run build && cd ..
.venv/bin/uvicorn app:app --port 8000              # http://localhost:8000
```

`GET /api/status` reports `{"models_loaded": false}` until both checkpoints exist
(`weights/b1.pt`, `weights/b2.pt`), at which point research mode turns on
automatically. `/docs` exposes the OpenAPI docs for `POST /api/analyze`.

### API

- `POST /api/analyze` — multipart `file` (JPEG/PNG, ≤ 10 MB, 64 px min side, 16 MP max).
  Returns `dimensions`, `brightness`, and a resized `preview` data URL. In research mode
  it also returns `scores` per model, mean `score`, `band`, and a Grad-CAM `heatmap`.
  Pass `?sample=true` to exercise the UI with the bundled illustration without scoring.
- Every `/api/*` response sets `Cache-Control: no-store`. Images are processed in memory
  and never persisted or written to disk.

## Train your own weights

```bash
.venv/bin/pip install -r requirements-ml.txt
# data/{train,val,test}/{negative,positive}/*.jpg  — split by patient, not by image
.venv/bin/python train.py data --out weights --epochs 5 --batch 8
```

`train.py` fine-tunes ImageNet-pretrained B1 and B2 with transfer learning and keeps the
best validation ROC-AUC checkpoint per model. `.venv/bin/python train.py data --out weights --evaluate-only`
loads saved checkpoints and writes `weights/test_metrics.json` (accuracy, ROC-AUC,
confusion matrix, sensitivity, specificity) for the 0.5-threshold ensemble.

## Layout

```
app.py              FastAPI app, validation, HTTP errors, static hosting
ml.py               Model definitions, deterministic checkpoint loading, Grad-CAM
train.py            Training and held-out evaluation
test_app.py         pytest suite (preview, validation, random-weight B1+B2 + Grad-CAM)
web/                React + Vite client, self-contained illustration (no external assets)
```

## Notes

- EfficientNet weights download through `torchvision` the first time training runs
  (`ml.py` uses `weights="DEFAULT"` only when `pretrained=True`).
- Thresholds (0.35 / 0.65) are illustrative UI band cuts, not calibrated clinical values.
- Run tests: `.venv/bin/python -m pytest -q`.
