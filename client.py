"""
Local Client for RunPod Gemma-3N Inference Server
===================================================
Run this on your LOCAL machine to send videos to RunPod and collect results.

Usage examples:
  # Single video
  python client.py --url http://<RUNPOD_IP>:8000 --video myclip.mp4

  # Folder of videos → CSV output
  python client.py --url http://<RUNPOD_IP>:8000 --folder videos/ --output results.csv

  # Custom instruction
  python client.py --url http://<RUNPOD_IP>:8000 --video myclip.mp4 \
      --instruction "Describe what you see in one sentence."

  # Health check
  python client.py --url http://<RUNPOD_IP>:8000 --health
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

try:
    import requests
except ImportError:
    sys.exit("Missing dependency: pip install requests")

# ── Defaults ─────────────────────────────────────────────────────────────────
DEFAULT_INSTRUCTION = (
    "Given the visual input from the user's forward perspective, "
    "generate exactly one short sentence to guide a visually impaired user "
    "by identifying critical obstacles or landmarks, describing their locations "
    "using clock directions relative to the user (12 o'clock is straight ahead), "
    "including relevant details such as size, material, or distance, and giving "
    "one clear action, while prioritizing immediate safety and avoiding any extra explanation."
)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

# ── Helpers ───────────────────────────────────────────────────────────────────
def check_health(base_url: str) -> None:
    try:
        r = requests.get(f"{base_url}/health", timeout=10)
        r.raise_for_status()
        data = r.json()
        print("✅ Server is healthy")
        for k, v in data.items():
            print(f"   {k}: {v}")
    except Exception as e:
        print(f"❌ Health check failed: {e}")
        sys.exit(1)


def infer_single(
    base_url: str,
    video_path: str,
    instruction: str,
    num_frames: int,
    max_new_tokens: int,
    timeout: int = 120,
) -> dict:
    """Send one video file to the server and return the result dict."""
    url = f"{base_url}/infer/video"
    with open(video_path, "rb") as f:
        files = {"file": (Path(video_path).name, f, "video/mp4")}
        data = {
            "instruction":    instruction,
            "num_frames":     str(num_frames),
            "max_new_tokens": str(max_new_tokens),
        }
        r = requests.post(url, files=files, data=data, timeout=timeout)

    if r.status_code != 200:
        raise RuntimeError(f"Server error {r.status_code}: {r.text}")
    return r.json()


def infer_batch(
    base_url: str,
    video_paths: list[str],
    instruction: str,
    num_frames: int,
    max_new_tokens: int,
    timeout: int = 600,
) -> list[dict]:
    """Send multiple videos in one request (efficient for small batches)."""
    url = f"{base_url}/infer/batch"
    file_handles = []
    try:
        files = []
        for vp in video_paths:
            fh = open(vp, "rb")
            file_handles.append(fh)
            files.append(("files", (Path(vp).name, fh, "video/mp4")))

        data = {
            "instruction":    instruction,
            "num_frames":     str(num_frames),
            "max_new_tokens": str(max_new_tokens),
        }
        r = requests.post(url, files=files, data=data, timeout=timeout)
    finally:
        for fh in file_handles:
            fh.close()

    if r.status_code != 200:
        raise RuntimeError(f"Server error {r.status_code}: {r.text}")
    return r.json()["results"]


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="RunPod Gemma-3N client")
    parser.add_argument("--url",          required=True,  help="RunPod server URL, e.g. http://1.2.3.4:8000")
    parser.add_argument("--video",        default=None,   help="Path to a single video file")
    parser.add_argument("--folder",       default=None,   help="Folder of video files to process")
    parser.add_argument("--output",       default="results.csv", help="Output CSV path (used with --folder)")
    parser.add_argument("--instruction",  default=DEFAULT_INSTRUCTION, help="Model instruction/prompt")
    parser.add_argument("--num_frames",   type=int, default=2,   help="Frames to sample per video")
    parser.add_argument("--max_tokens",   type=int, default=128, help="Max new tokens to generate")
    parser.add_argument("--batch",        action="store_true",   help="Use batch endpoint (sends all at once)")
    parser.add_argument("--health",       action="store_true",   help="Only run health check")
    parser.add_argument("--timeout",      type=int, default=120, help="Per-request timeout in seconds")
    args = parser.parse_args()

    base_url = args.url.rstrip("/")

    # ── Health check ──────────────────────────────────────────────────────────
    if args.health:
        check_health(base_url)
        return

    # ── Single video ──────────────────────────────────────────────────────────
    if args.video:
        if not os.path.isfile(args.video):
            sys.exit(f"File not found: {args.video}")
        print(f"Sending {args.video} to {base_url} …")
        result = infer_single(
            base_url, args.video, args.instruction,
            args.num_frames, args.max_tokens, args.timeout,
        )
        print(f"\n✅ Guidance  : {result['guidance']}")
        print(f"   Inference : {result['inference_time_s']} s")
        print(f"   Frames    : {result['num_frames_used']}")
        return

    # ── Folder of videos ──────────────────────────────────────────────────────
    if args.folder:
        if not os.path.isdir(args.folder):
            sys.exit(f"Folder not found: {args.folder}")

        video_files = sorted([
            os.path.join(args.folder, f)
            for f in os.listdir(args.folder)
            if Path(f).suffix.lower() in VIDEO_EXTENSIONS
        ])

        if not video_files:
            sys.exit(f"No video files found in {args.folder}")

        print(f"Found {len(video_files)} video(s) in {args.folder}")
        results = []

        if args.batch:
            # ── Send all videos in one HTTP request ──────────────────────────
            print(f"Sending batch of {len(video_files)} video(s) …")
            t0 = time.time()
            raw = infer_batch(
                base_url, video_files, args.instruction,
                args.num_frames, args.max_tokens,
                timeout=args.timeout * len(video_files),
            )
            print(f"Batch done in {round(time.time() - t0, 2)} s")
            for r in raw:
                status = "✅" if r["error"] is None else "❌"
                print(f"  {status} {r['filename']}: {r['guidance'] or r['error']}")
                results.append({
                    "video_id":       r["index"],
                    "video_filename": r["filename"],
                    "guidance":       r["guidance"] or f"ERROR: {r['error']}",
                    "inference_time_s": r["inference_time_s"],
                })
        else:
            # ── Send one video at a time (more resilient) ─────────────────────
            for idx, vp in enumerate(video_files, 1):
                name = os.path.basename(vp)
                print(f"\n[{idx}/{len(video_files)}] {name} …", end=" ", flush=True)
                try:
                    r = infer_single(
                        base_url, vp, args.instruction,
                        args.num_frames, args.max_tokens, args.timeout,
                    )
                    print(f"✅  ({r['inference_time_s']} s)")
                    print(f"    → {r['guidance']}")
                    results.append({
                        "video_id":       idx,
                        "video_filename": name,
                        "guidance":       r["guidance"],
                        "inference_time_s": r["inference_time_s"],
                    })
                except Exception as e:
                    print(f"❌  {e}")
                    results.append({
                        "video_id":       idx,
                        "video_filename": name,
                        "guidance":       f"ERROR: {e}",
                        "inference_time_s": 0.0,
                    })

        # ── Save CSV ──────────────────────────────────────────────────────────
        with open(args.output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=["video_id", "video_filename", "guidance", "inference_time_s"]
            )
            writer.writeheader()
            writer.writerows(results)

        ok = sum(1 for r in results if not r["guidance"].startswith("ERROR"))
        print(f"\n✅ Done. {ok}/{len(video_files)} succeeded. Results → {args.output}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
