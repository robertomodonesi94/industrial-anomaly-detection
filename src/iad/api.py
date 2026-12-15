"""HTTP API: upload an image, get the decision; /heatmap returns where the model looks.

uvicorn iad.api:app --port 8000
"""
from __future__ import annotations

import os

import cv2
from fastapi import FastAPI, File, HTTPException, Response, UploadFile

from .images import overlay
from .serve import Inspector

app = FastAPI(title="industrial-anomaly-detection", version="0.1.0")
inspector = Inspector(os.environ.get("IAD_MODEL_DIR", "models"), threads=int(os.environ.get("IAD_THREADS", "0")))
MAX_BYTES = 10 * 1024 * 1024


async def _read(file: UploadFile) -> bytes:
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "image larger than 10 MB")
    return data


def _inspect(category: str, data: bytes):
    try:
        return inspector.inspect(category, data)
    except KeyError:
        raise HTTPException(404, f"unknown category {category}; known: {inspector.categories}") from None
    except ValueError:
        raise HTTPException(400, "the file is not an image") from None


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "categories": inspector.categories}


@app.post("/inspect/{category}")
async def inspect(category: str, file: UploadFile = File(...)) -> dict:
    result, _, _ = _inspect(category, await _read(file))
    return result


@app.post("/heatmap/{category}", response_class=Response)
async def heatmap(category: str, file: UploadFile = File(...)) -> Response:
    result, rgb, amap = _inspect(category, await _read(file))
    ok, png = cv2.imencode(".png", cv2.cvtColor(overlay(rgb, amap, result["threshold"]), cv2.COLOR_RGB2BGR))
    return Response(png.tobytes(), media_type="image/png",
                    headers={"X-Score": str(result["score"]), "X-Defective": str(result["defective"]).lower()})
