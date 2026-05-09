# Gemma-3N Blind Assist — RunPod Inference Server

Run the fine-tuned [`blind-assist/google-gemma-3n-2b-e3`](https://huggingface.co/blind-assist/google-gemma-3n-2b-e3) model on a RunPod GPU pod and call it from your local machine to get real-time guidance for visually impaired users.

---

## Repository structure

```
├── server.py       # FastAPI inference server — runs on RunPod
├── client.py       # CLI client — runs on your local machine
└── README.md
```

---

## Part 1 — RunPod Server Setup

### Step 1 · Create the pod

On [runpod.io](https://runpod.io), deploy a new pod with these settings:

| Setting | Value |
|---|---|
| Container image | `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` |
| Container disk | 30 GB |
| Volume disk | 30 GB (mounted at `/workspace`) |
| Expose HTTP ports | `8888` |
| Expose TCP ports | `22, 8000` |

> Any GPU with ≥ 16 GB VRAM works (RTX 4090, A40, A100, etc.)

---

### Step 2 · Upload server.py to the pod

**Option A — via Jupyter (easiest)**

RunPod gives you a Jupyter link on HTTP port 8888. Open it, click **Upload**, and upload `server.py`.

**Option B — via SCP**

Find your SSH TCP mapping under **RunPod → My Pods → Connect → TCP Port Mappings** (the port mapped to `:22`).

```bash
scp -P <SSH_PORT> server.py root@<POD_IP>:/workspace/
```

---

### Step 3 · Install dependencies

Open a terminal in Jupyter (or SSH in) and run these **in order**:

```bash
pip install -U transformers
pip install accelerate -q
pip install --no-deps --upgrade timm
pip install opencv-python
pip uninstall torchcodec -y
pip install fastapi "uvicorn[standard]" python-multipart
```

> The install order matters — `timm` must be installed with `--no-deps` to avoid overwriting torch dependencies.

---

### Step 4 · Start the server

```bash
export HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxx"   # from huggingface.co/settings/tokens

cd /workspace
uvicorn server:app --host 0.0.0.0 --port 8000
```

You should see:

```
Loading model: blind-assist/google-gemma-3n-2b-e3 …
Model loaded on: cuda:0
GPU: NVIDIA A40 | Total: 44.43 GB | Reserved: 10.22 GB
INFO:     Uvicorn running on http://0.0.0.0:8000
```

> To keep it running after closing the terminal, use tmux:
> ```bash
> tmux new -s server
> # run the uvicorn command, then press Ctrl+B then D to detach
> ```

---

### Step 5 · Find your public URL

Go to **RunPod → My Pods → Connect → TCP Port Mappings**.
You'll see two entries — find the one mapped to port `8000`:

```
69.30.85.39:22168  →  :8000
```

Your server URL is `http://69.30.85.39:22168`. Use this in the client below.

---

## Part 2 — Local Client Setup

### Step 1 · Install the only dependency

```bash
pip install requests
```

---

### Step 2 · Health check

Verify the server is up before sending any videos:

```bash
python client.py --url http://<POD_IP>:<PORT> --health
```

Expected output:
```
✅ Server is healthy
   status: ok
   model: blind-assist/google-gemma-3n-2b-e3
   gpu: NVIDIA A40
   gpu_memory_total_gb: 44.43
   gpu_memory_reserved_gb: 10.22
```

---

### Step 3 · Run inference

**Single video:**
```bash
python client.py --url http://<POD_IP>:<PORT> --video clip.mp4
```

**Folder of videos → saves results to CSV:**
```bash
python client.py --url http://<POD_IP>:<PORT> --folder videos/ --output results.csv
```

**Batch mode** (sends all videos in one request — faster but uses more memory):
```bash
python client.py --url http://<POD_IP>:<PORT> --folder videos/ --batch
```

---

### All client options

| Flag | Default | Description |
|---|---|---|
| `--url` | required | RunPod server URL |
| `--video` | — | Path to a single video file |
| `--folder` | — | Folder of video files to process |
| `--output` | `results.csv` | Output CSV path |
| `--instruction` | built-in prompt | Custom model prompt |
| `--num_frames` | `2` | Frames to sample per video |
| `--max_tokens` | `128` | Max tokens to generate |
| `--batch` | off | Send all videos in one request |
| `--timeout` | `120` | Per-request timeout in seconds |
| `--health` | — | Health check only |

---

## API reference

The server exposes three endpoints.

### `GET /health`
Returns GPU and model status.

### `POST /infer/video`
Single video inference.
```bash
curl -X POST http://<POD_IP>:<PORT>/infer/video \
  -F "file=@clip.mp4" \
  -F "num_frames=2" \
  -F "max_new_tokens=128"
```

Response:
```json
{
  "guidance": "A parked car is at 2 o'clock; step left onto the clear sidewalk.",
  "inference_time_s": 1.84,
  "num_frames_used": 2,
  "filename": "clip.mp4"
}
```

### `POST /infer/batch`
Multiple videos in one request.
```bash
curl -X POST http://<POD_IP>:<PORT>/infer/batch \
  -F "files=@clip1.mp4" \
  -F "files=@clip2.mp4"
```

---

## Troubleshooting

| Error | Fix |
|---|---|
| `Connection refused` | Make sure TCP port 8000 is exposed and uvicorn is running |
| `SSH-2.0-OpenSSH` response | You're hitting the SSH port, not 8000 — check your port mapping |
| `503 Model not yet loaded` | Wait 30–60 s after startup for the model to finish loading |
| `gemma3n` not recognized | Wrong transformers version — re-run `pip install -U transformers` |
| `numpy` / torch crash | Run `pip install "numpy<2"` then restart the server |
| `CUDA out of memory` | Lower `--num_frames` or use a pod with more VRAM |
| Slow first inference | Normal — CUDA JIT compiles on the first run; subsequent calls are faster |

