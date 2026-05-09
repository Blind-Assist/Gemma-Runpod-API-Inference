"""
RunPod Inference Server for blind-assist/google-gemma-3n-2b-e3
Run this on your RunPod pod. It exposes a REST API for video inference.

Start with:
    uvicorn server:app --host 0.0.0.0 --port 8000
"""

import os
import time
import tempfile
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from transformers import AutoProcessor, AutoModelForImageTextToText

# ── Config ──────────────────────────────────────────────────────────────────
HF_TOKEN   = os.environ.get("HF_TOKEN", "")          # set via env var on RunPod
MODEL_ID   = os.environ.get("MODEL_ID", "blind-assist/google-gemma-3n-2b-e3")
NUM_FRAMES = int(os.environ.get("NUM_FRAMES", "2"))   # frames to sample per video

DEFAULT_INSTRUCTION = (
    "Given the visual input from the user's forward perspective, "
    "generate exactly one short sentence to guide a visually impaired user "
    "by identifying critical obstacles or landmarks, describing their locations "
    "using clock directions relative to the user (12 o'clock is straight ahead), "
    "including relevant details such as size, material, or distance, and giving "
    "one clear action, while prioritizing immediate safety and avoiding any extra explanation."
)

# ── App & model globals ──────────────────────────────────────────────────────
app = FastAPI(title="Gemma-3N Inference Server", version="1.0.0")
processor = None
model = None


@app.on_event("startup")
async def load_model():
    global processor, model
    print(f"Loading model: {MODEL_ID} …")

    from huggingface_hub import login
    if HF_TOKEN:
        login(token=HF_TOKEN)

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    print(f"Model loaded on: {model.device}")

    gpu = torch.cuda.get_device_properties(0)
    reserved_gb = round(torch.cuda.max_memory_reserved() / 1024**3, 2)
    total_gb    = round(gpu.total_memory / 1024**3, 2)
    print(f"GPU: {gpu.name} | Total: {total_gb} GB | Reserved: {reserved_gb} GB")


# ── Helpers ──────────────────────────────────────────────────────────────────
def downsample_video(video_path: str, num_frames: int = NUM_FRAMES) -> list[Image.Image]:
    """Extract evenly-spaced frames from a video file."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []

    indices = np.linspace(0, total - 1, num_frames, dtype=int)
    frames = []
    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, img = cap.read()
        if ok:
            frames.append(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    cap.release()
    return frames


def run_inference(frames: list[Image.Image], instruction: str, max_new_tokens: int = 128) -> tuple[str, float]:
    """Run model inference on extracted frames."""
    content = [{"type": "image", "image": f} for f in frames]
    content.append({"type": "text", "text": instruction})
    messages = [{"role": "user", "content": content}]

    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    t0 = time.time()
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    elapsed = round(time.time() - t0, 3)

    generated = processor.decode(
        output[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True,
    )
    return " ".join(generated.strip().split()), elapsed


# ── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    """Liveness check — also returns GPU info."""
    info = {"status": "ok", "model": MODEL_ID}
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_properties(0)
        info["gpu"] = gpu.name
        info["gpu_memory_total_gb"]    = round(gpu.total_memory / 1024**3, 2)
        info["gpu_memory_reserved_gb"] = round(torch.cuda.memory_reserved() / 1024**3, 2)
    return info


@app.post("/infer/video")
async def infer_video(
    file: UploadFile = File(..., description="Video file (.mp4 / .avi / .mov / .mkv)"),
    instruction: str = Form(default=DEFAULT_INSTRUCTION, description="Prompt for the model"),
    num_frames: int  = Form(default=NUM_FRAMES, description="Number of frames to sample"),
    max_new_tokens: int = Form(default=128),
):
    """
    Upload a video → get a guidance sentence back.

    Returns JSON:
        {
            "guidance": "...",
            "inference_time_s": 1.23,
            "num_frames_used": 2,
            "filename": "clip.mp4"
        }
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not yet loaded")

    suffix = Path(file.filename).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        frames = downsample_video(tmp_path, num_frames)
        if not frames:
            raise ValueError("Could not extract any frames from the uploaded video.")

        guidance, elapsed = run_inference(frames, instruction, max_new_tokens)
        return JSONResponse({
            "guidance": guidance,
            "inference_time_s": elapsed,
            "num_frames_used": len(frames),
            "filename": file.filename,
        })
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)


@app.post("/infer/batch")
async def infer_batch(
    files: list[UploadFile] = File(..., description="Multiple video files"),
    instruction: str = Form(default=DEFAULT_INSTRUCTION),
    num_frames: int  = Form(default=NUM_FRAMES),
    max_new_tokens: int = Form(default=128),
):
    """
    Upload multiple videos at once → list of guidance results.
    Videos are processed sequentially to avoid OOM.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not yet loaded")

    results = []
    for idx, file in enumerate(files, 1):
        suffix = Path(file.filename).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        try:
            frames = downsample_video(tmp_path, num_frames)
            if not frames:
                raise ValueError("No frames extracted")
            guidance, elapsed = run_inference(frames, instruction, max_new_tokens)
            results.append({
                "index": idx,
                "filename": file.filename,
                "guidance": guidance,
                "inference_time_s": elapsed,
                "num_frames_used": len(frames),
                "error": None,
            })
        except Exception as e:
            traceback.print_exc()
            results.append({
                "index": idx,
                "filename": file.filename,
                "guidance": None,
                "inference_time_s": 0.0,
                "num_frames_used": 0,
                "error": str(e),
            })
        finally:
            os.unlink(tmp_path)

    return JSONResponse({"results": results, "total": len(results)})
