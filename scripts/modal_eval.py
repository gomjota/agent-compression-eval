"""Modal GPU runner and model downloader for the compression evaluation.

Usage examples:
  modal run scripts/modal_eval.py::download_models
  modal run scripts/modal_eval.py::run_evaluate -- --run-id test --only q4-f16kv

Requires Modal credentials configured locally (modal token set / modal setup).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = "/models"
RESULTS_DIR = "/results"

model_volume = modal.Volume.from_name(
    "agent-compression-eval-models", create_if_missing=True
)
results_volume = modal.Volume.from_name(
    "agent-compression-eval-results", create_if_missing=True
)

MODELS = {
    "Inkling-2-Mini-UD-Q4_K_XL.gguf": (
        "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/"
        "Inkling-2-Mini-UD-Q4_K_XL.gguf"
    ),
    "Inkling-2-Mini-UD-Q8_K_XL.gguf": (
        "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/"
        "Inkling-2-Mini-UD-Q8_K_XL.gguf"
    ),
}

download_image = modal.Image.debian_slim().apt_install("curl", "ca-certificates")

llama_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-runtime-ubuntu24.04", add_python="3.12"
    )
    .apt_install("curl", "ca-certificates", "libgomp1")
    .run_commands(
        "mkdir -p /opt/llama /opt/cudart",
        "curl -fsSL https://github.com/ggml-org/llama.cpp/releases/download/b13368/llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz | tar -xz -C /opt/llama --strip-components=1",
        "curl -fsSL https://github.com/ggml-org/llama.cpp/releases/download/b13368/cudart-llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz | tar -xz -C /opt/cudart --strip-components=1",
    )
    .env(
        {
            "LD_LIBRARY_PATH": "/opt/llama:/opt/cudart:/usr/local/cuda/lib64",
            "PATH": "/opt/llama:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "PYTHONPATH": "/root",
        }
    )
    .add_local_dir(
        str(ROOT / "agent_compression_eval"), "/root/agent_compression_eval", copy=True
    )
    .add_local_file(str(ROOT / "cases_v2.json"), "/root/cases_v2.json", copy=True)
    .add_local_file(str(ROOT / "configs_v2.json"), "/root/configs_v2.json", copy=True)
    .add_local_file(str(ROOT / "rubric_v2.json"), "/root/rubric_v2.json", copy=True)
)

app = modal.App("agent-compression-eval")


@app.function(
    image=download_image, volumes={MODEL_DIR: model_volume}, timeout=3600, cpu=4
)
def download_models() -> None:
    """Download both GGUF model files into the Modal model volume."""
    root = Path(MODEL_DIR)
    root.mkdir(parents=True, exist_ok=True)
    for name, url in MODELS.items():
        target = root / name
        if target.exists() and target.stat().st_size > 1_000_000_000:
            print("already present:", target, target.stat().st_size, flush=True)
            continue
        tmp = target.with_suffix(".tmp")
        print("downloading", name, flush=True)
        subprocess.run(
            ["curl", "-fsSL", "--retry", "5", "-o", str(tmp), url], check=True
        )
        tmp.rename(target)
        print("downloaded", target, target.stat().st_size, flush=True)
    model_volume.commit()


@app.function(
    image=llama_image,
    gpu="L40S",
    volumes={MODEL_DIR: model_volume, RESULTS_DIR: results_volume},
    timeout=8 * 3600,
    cpu=4,
)
def run_evaluate(extra_args_json: str = "[]") -> str:
    """Run one evaluation CLI invocation on a Modal GPU and persist results."""
    import json

    import shutil

    from agent_compression_eval.evaluate import main as evaluate_main

    extra_args = json.loads(extra_args_json)
    if "--run-id" in extra_args:
        run_id = extra_args[extra_args.index("--run-id") + 1]
        target = Path("/results/runs") / run_id
        if target.exists():
            shutil.rmtree(target)
    argv = [
        "--configs",
        "/root/configs_v2.json",
        "--cases",
        "/root/cases_v2.json",
        "--models-dir",
        "/models",
        "--out",
        "/results/runs",
        "--llama-server",
        "/opt/llama/llama-server",
    ] + list(extra_args)
    print("running evaluation argv:", argv, flush=True)
    print(
        "GPU:",
        subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        ).stdout,
        flush=True,
    )
    rc = evaluate_main(argv)
    results_volume.commit()
    if rc != 0:
        raise RuntimeError(f"evaluation exited with status {rc}")
    return "ok"


@app.function(
    image=llama_image,
    gpu="L40S",
    volumes={MODEL_DIR: model_volume},
    timeout=1200,
)
def probe_gpu() -> dict:
    """Small GPU sanity check and throughput probe."""
    import json
    import time
    import urllib.request

    from agent_compression_eval.server import (
        build_payload,
        build_server_command,
        llama_version,
        start_server,
        stop_server,
    )
    from agent_compression_eval.config import EvaluationSettings, ModelConfiguration

    settings = EvaluationSettings(
        run_id="probe",
        models_dir=MODEL_DIR,
        llama_server="/opt/llama/llama-server",
        reasoning_effort="low",
        temperature=0.0,
        top_k=1,
        seed=42,
        max_tokens=512,
        ctx_size=8192,
        ngl=99,
        parallel=1,
        port=8000,
        server_start_timeout_s=240.0,
        request_timeout_s=300.0,
    )
    config = ModelConfiguration(
        name="q4-f16kv",
        description="probe",
        model="Inkling-2-Mini-UD-Q4_K_XL.gguf",
        kv_type="f16",
    )
    print("llama version:", llama_version(settings.llama_server), flush=True)
    print(
        "llama version command:",
        subprocess.run(
            [settings.llama_server, "--version"], capture_output=True, text=True
        ),
        flush=True,
    )
    print(
        "ldd:",
        subprocess.run(
            ["ldd", settings.llama_server], capture_output=True, text=True
        ).stdout[-3000:],
        flush=True,
    )
    command = build_server_command(
        settings.llama_server, Path(MODEL_DIR) / config.model, config, settings
    )
    try:
        process, log_file = start_server(
            command,
            Path("/tmp/probe-server.log"),
            settings.port,
            settings.server_start_timeout_s,
        )
    except Exception:
        print(
            "SERVER LOG:\n",
            Path("/tmp/probe-server.log").read_text(errors="replace")[-6000:],
            flush=True,
        )
        raise
    try:
        case = {
            "id": "probe",
            "user": "Create an event titled 'GPU probe' on 2027-09-14 at 16:00.",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "create_event",
                        "description": "Creates an event on the calendar.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string"},
                                "date": {"type": "string"},
                                "time": {"type": "string"},
                            },
                            "required": ["title", "date", "time"],
                        },
                    },
                }
            ],
            "expected": None,
        }
        payload = build_payload(case, settings)
        request = urllib.request.Request(
            "http://127.0.0.1:8000/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        started = time.time()
        with urllib.request.urlopen(request, timeout=300) as response:
            data = json.load(response)
        elapsed = time.time() - started
        message = data["choices"][0]["message"]
        result = {
            "llama_version": llama_version(settings.llama_server),
            "elapsed_s": round(elapsed, 2),
            "usage": data.get("usage"),
            "calls": [c["function"]["name"] for c in (message.get("tool_calls") or [])],
            "nvidia_smi": subprocess.run(
                ["nvidia-smi"], capture_output=True, text=True
            ).stdout,
        }
        print("PROBE_RESULT:", json.dumps(result), flush=True)
        return result
    finally:
        stop_server(process, log_file)
        log_file.close()


@app.function(
    image=llama_image,
    gpu="L40S",
    volumes={MODEL_DIR: model_volume, RESULTS_DIR: results_volume},
    timeout=1800,
)
def run_memory_bench() -> dict:
    """Measure GPU memory allocations across context sizes and persist results."""
    from agent_compression_eval.memory_bench import run_memory_bench as bench

    output = bench(
        Path("/root/configs_v2.json"),
        Path("/results/memory-scaling.json"),
        models_dir="/models",
        llama_server="/opt/llama/llama-server",
        out_root=Path("/results/memory-logs"),
    )
    results_volume.commit()
    return {"ok": all(item["status"] == "ok" for item in output["results"])}


@app.function(
    image=llama_image,
    gpu="L40S",
    volumes={MODEL_DIR: model_volume, RESULTS_DIR: results_volume},
    timeout=600,
)
def capture_gpu_environment() -> dict:
    """Record sanitized GPU, CUDA and runtime metadata into the results volume."""
    import json as _json
    import platform as _platform
    import sys as _sys
    import time as _time

    from agent_compression_eval.file_io import write_json
    from agent_compression_eval.server import llama_version

    gpu_info = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version,compute_cap",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
    ).stdout.strip()
    nvidia_lines = subprocess.run(
        ["nvidia-smi"], capture_output=True, text=True
    ).stdout.splitlines()
    cuda_version = next((line.strip() for line in nvidia_lines if "CUDA" in line), "")
    data = {
        "generated_at": _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime()),
        "gpu": gpu_info,
        "cuda": cuda_version,
        "llama_server_version": llama_version("/opt/llama/llama-server"),
        "python": _sys.version,
        "platform": _platform.platform(),
    }
    write_json(Path("/results/gpu-environment.json"), data)
    results_volume.commit()
    print("GPU_ENVIRONMENT:", _json.dumps(data), flush=True)
    return data


@app.local_entrypoint()
def launch_plan(plan_json: str) -> None:
    """Spawn a JSON list of evaluation argument lists concurrently.

    Example:
      modal run scripts/modal_eval.py --plan-json '[["--run-id", ...]]'
    """
    import json as _json

    plan = _json.loads(plan_json)
    calls = []
    for extra_args in plan:
        handle = run_evaluate.spawn(_json.dumps(extra_args))
        calls.append((extra_args, handle))
        print("spawned:", extra_args, flush=True)
    failures = []
    for extra_args, handle in calls:
        try:
            result = handle.get()
            print("finished:", extra_args, result, flush=True)
        except Exception as exc:
            failures.append((extra_args, str(exc)))
            print("FAILED:", extra_args, exc, flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} job(s) failed: {failures}")
