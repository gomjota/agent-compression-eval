"""llama-server process management, HTTP calls and memory parsing."""

from __future__ import annotations

import json
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .config import EvaluationSettings, ModelConfiguration

_ROW_RE = re.compile(
    r"\|\s*-\s*([A-Za-z0-9_]+(?:\s*\([^|]*\))?)\s*\|\s*(\d+)\s*=\s*(\d+)\s*\+\s*\(\s*(\d+)\s*=\s*(\d+)\s*\+\s*(\d+)\s*\+\s*(\d+)\s*\)"
)
_KV_RE = re.compile(
    r"(llama_kv_cache|llama_memory_recurrent):\s+size\s*=\s*([\d.]+)\s*(MiB|GiB)"
)


def llama_version(server_bin: str) -> str:
    """Return the first line of ``llama-server --version`` output."""
    try:
        result = subprocess.run(
            [server_bin, "--version"], capture_output=True, text=True, timeout=15
        )
    except Exception:
        return "unknown"
    output = result.stdout.strip() or result.stderr.strip()
    return output.splitlines()[0] if output else "unknown"


def rss_mib(pid: int) -> float | None:
    """Sample the resident set size of a process in MiB."""
    try:
        result = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return None
    text = result.stdout.strip()
    if not text:
        return None
    try:
        return round(int(text) / 1024.0, 1)
    except ValueError:
        return None


class RssSampler(threading.Thread):
    """Background sampler for a process's peak RSS."""

    def __init__(self, pid: int, interval: float = 0.25):
        super().__init__(daemon=True)
        self.pid = pid
        self.interval = interval
        self.stop_event = threading.Event()
        self.samples: list[float] = []

    def run(self) -> None:
        while not self.stop_event.is_set():
            value = rss_mib(self.pid)
            if value is not None:
                self.samples.append(value)
            self.stop_event.wait(self.interval)

    def stop(self) -> None:
        self.stop_event.set()
        self.join(timeout=5)


def build_server_command(
    server_bin: str,
    model_path: Path,
    config: ModelConfiguration,
    settings: EvaluationSettings,
) -> list[str]:
    """Construct the llama-server command for one configuration."""
    kv_type = config.kv_type
    return [
        server_bin,
        "-m",
        str(model_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(settings.port),
        "-c",
        str(settings.ctx_size),
        "-ngl",
        str(settings.ngl),
        "-np",
        str(settings.parallel),
        "--jinja",
        "-fa",
        "on",
        "--cache-type-k",
        kv_type,
        "--cache-type-v",
        kv_type,
        "--reasoning-effort",
        settings.reasoning_effort,
        "--no-reasoning-preserve",
        "--temp",
        str(settings.temperature),
        "--top-k",
        str(settings.top_k),
        "--top-p",
        "1",
        "--min-p",
        "0",
        "--seed",
        str(settings.seed),
        "-lv",
        "4",
    ]


def stop_server(process: subprocess.Popen, log_file) -> None:
    """Terminate llama-server and close its log file."""
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
    try:
        log_file.close()
    except Exception:
        pass


def start_server(
    command: list[str], log_path: Path, port: int, timeout: float
) -> tuple[subprocess.Popen, Any]:
    """Start llama-server and wait until its health endpoint responds."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "w", encoding="utf-8")
    process = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT)
    deadline = time.time() + timeout
    health_url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if process.poll() is not None:
            log_file.flush()
            raise RuntimeError(
                f"llama-server exited with code {process.returncode} during startup; see {log_path}"
            )
        try:
            with urllib.request.urlopen(health_url, timeout=2) as response:
                if response.status == 200:
                    return process, log_file
        except Exception:
            pass
        time.sleep(0.5)
    stop_server(process, log_file)
    raise RuntimeError(
        f"llama-server did not become healthy within {timeout}s; see {log_path}"
    )


def parse_llama_memory(log_text: str) -> dict[str, Any]:
    """Parse model, context, compute and KV allocation lines from a llama log."""
    rows: dict[str, dict[str, int]] = {}
    for match in _ROW_RE.finditer(log_text):
        label = match.group(1).strip().split()[0]
        rows[label] = {
            "total_mib": int(match.group(2)),
            "free_mib": int(match.group(3)),
            "self_mib": int(match.group(4)),
            "model_mib": int(match.group(5)),
            "context_mib": int(match.group(6)),
            "compute_mib": int(match.group(7)),
        }

    kv_components = []
    kv_total = 0.0
    recurrent_total = 0.0
    for match in _KV_RE.finditer(log_text):
        kind = match.group(1)
        size = float(match.group(2))
        if match.group(3) == "GiB":
            size *= 1024.0
        size = round(size, 2)
        kv_components.append({"kind": kind, "size_mib": size})
        if kind == "llama_kv_cache":
            kv_total += size
        else:
            recurrent_total += size

    device = rows.get("MTL0") or rows.get("CUDA0") or next(iter(rows.values()), None)
    return {
        "model_mib": device["model_mib"] if device else None,
        "context_mib": device["context_mib"] if device else None,
        "compute_mib": device["compute_mib"] if device else None,
        "device_rows": rows,
        "kv_cache_mib": round(kv_total, 2),
        "recurrent_state_mib": round(recurrent_total, 2),
        "total_state_mib": round(kv_total + recurrent_total, 2),
        "kv_components": kv_components,
    }


def build_payload(case: dict[str, Any], settings: EvaluationSettings) -> dict[str, Any]:
    """Build the OpenAI-compatible chat-completions request for a case."""
    if "messages" in case:
        messages = case["messages"]
    else:
        messages = []
        if case.get("system"):
            messages.append({"role": "system", "content": case["system"]})
        messages.append({"role": "user", "content": case["user"]})
    return {
        "model": "local",
        "messages": messages,
        "tools": case.get("tools", []),
        "tool_choice": "auto",
        "temperature": settings.temperature,
        "top_p": 1.0,
        "top_k": settings.top_k,
        "min_p": 0.0,
        "seed": settings.seed,
        "max_tokens": settings.max_tokens,
        "cache_prompt": False,
        "chat_template_kwargs": {"reasoning_effort": settings.reasoning_effort},
    }


def post_chat(
    url: str, payload: dict[str, Any], timeout: float
) -> tuple[dict[str, Any] | None, str | None]:
    """Post one chat completion request and return parsed JSON or an error."""
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:1000]
        return None, f"HTTP {exc.code}: {body}"
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    try:
        return json.loads(body), None
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON response: {exc}: {body[:500]}"
