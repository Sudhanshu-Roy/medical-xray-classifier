import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from inference import load_model, predict_bytes

MAX_IMAGE_BYTES = 8 * 1024 * 1024
DEFAULT_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"


def allowed_origins() -> list[str]:
    raw = os.getenv("ALLOWED_ORIGINS", DEFAULT_ORIGINS)
    origins = [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]
    if not origins:
        raise RuntimeError("ALLOWED_ORIGINS must list at least one origin.")
    if "*" in origins:
        raise RuntimeError("ALLOWED_ORIGINS cannot contain '*'. List each origin explicitly.")
    return origins


ALLOWED_ORIGINS = allowed_origins()
ALLOWED_ORIGIN_SET = set(ALLOWED_ORIGINS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model, app.state.device = load_model()
    yield


app = FastAPI(title="Medical X-Ray Classifier", lifespan=lifespan)


def require_allowed_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    if origin:
        origin = origin.rstrip("/")
    if origin not in ALLOWED_ORIGIN_SET:
        raise HTTPException(status_code=403, detail="Origin not allowed.")


app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
    max_age=600,
)


@app.get("/health")
def health():
    return {"status": "ok"}


async def read_limited(upload: UploadFile) -> bytes:
    chunks = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="Image must be 8 MB or smaller.")
        chunks.append(chunk)
    return b"".join(chunks)


@app.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    require_allowed_origin(request)
    image_bytes = await read_limited(file)
    if not image_bytes:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    try:
        return predict_bytes(app.state.model, app.state.device, image_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
