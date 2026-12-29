#!/usr/bin/env python3
"""Assemble per-config Modal run directories into study run directories.

Each Modal job evaluates one configuration (one run ID such as
``v2-greedy-q4-f16kv``), while the analysis code expects one directory per
experiment stage/seed with one subdirectory per configuration. This script
copies the per-case traces into that layout and normalizes trace run IDs.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def copy_config_traces(source_dir: Path, dest_dir: Path, run_id: str) -> int:
    dest_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for path in sorted(source_dir.glob("*.json")):
        trace = json.loads(path.read_text())
        trace["run_id"] = run_id
        (dest_dir / path.name).write_text(
            json.dumps(trace, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        count += 1
    log = source_dir / "server.log"
    if log.exists():
        shutil.copy2(log, dest_dir / "server.log")
    return count


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    args = parser.parse_args()

    source = args.source.resolve()
    target = args.target.resolve()
    configs = [
        "ref-f16kv",
        "q4-f16kv",
        "ref-q8kv",
        "q4-q8kv",
        "ref-q4kv",
        "q4-q4kv",
    ]
    seeds = [101, 202, 303, 404, 505]

    assembled = 0
    for config in configs:
        job_dir = source / f"v2-greedy-{config}" / config
        if job_dir.exists():
            count = copy_config_traces(
                job_dir, target / "v2-greedy" / config, "v2-greedy"
            )
            print(f"v2-greedy/{config}: {count} cases")
            assembled += count

    for seed in seeds:
        for config in ["ref-f16kv", "q4-f16kv", "ref-q8kv", "q4-q8kv"]:
            job_dir = source / f"v2-sampling-{seed}-{config}" / config
            if job_dir.exists():
                count = copy_config_traces(
                    job_dir,
                    target / f"v2-sampling-{seed}" / config,
                    f"v2-sampling-{seed}",
                )
                print(f"v2-sampling-{seed}/{config}: {count} cases")
                assembled += count

    repeat_dir = source / "v2-greedy-repeat-ref-f16kv" / "ref-f16kv"
    if repeat_dir.exists():
        count = copy_config_traces(
            repeat_dir,
            target / "v2-greedy-repeat" / "ref-f16kv",
            "v2-greedy-repeat",
        )
        print(f"v2-greedy-repeat/ref-f16kv: {count} cases")
        assembled += count

    print(f"assembled {assembled} traces into {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
