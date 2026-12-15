"""Run `python -m iad ...` commands on a free Kaggle GPU (T4) and collect the results.

    python tools/kaggle_job.py push --name grid1 --category pcb1 --category capsules \\
        --cmd "run --category pcb1 --method knn --backbone dinov2_b --long-side 672 --coreset-ratio 0.1"
    python tools/kaggle_job.py status --name grid1
    python tools/kaggle_job.py output --name grid1 --dest results     # copies results/*.json back

The job clones this repository at a given commit (default: the local HEAD, which must be pushed), streams only the
needed VisA categories (checksum checked), runs the commands and leaves results/ and models/ as the kernel output.
Needs the Kaggle CLI, authenticated (KAGGLE_API_TOKEN or ~/.kaggle/access_token); the account must be phone-verified.
`--kaggle` lets you pass another command for the CLI (for example a wrapper).
"""
from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO = "https://github.com/robertomodonesi94/industrial-anomaly-detection"

JOB = '''\
import os, shlex, subprocess, sys
COMMIT, CATEGORIES, COMMANDS, PIP = {commit!r}, {categories!r}, {commands!r}, {pip!r}
W, ROOT = "/kaggle/working", "/tmp/visa"
def sh(cmd, **kw):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, **kw)
sh(f"git clone -q {repo} /tmp/iad && cd /tmp/iad && git checkout -q {{COMMIT}}")
sh("pip install -q --no-deps -e /tmp/iad")       # torch, timm, opencv, sklearn come with the Kaggle image
if PIP:
    sh("pip install -q " + " ".join(PIP))
os.environ["IAD_IMAGENETTE"] = "/tmp/imagenette"
os.chdir(W)
sh(f"python -m iad --root {{ROOT}} fetch " + " ".join(f"--category {{c}}" for c in CATEGORIES))
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
failed = []
for c in COMMANDS:
    r = subprocess.run(f"python -m iad --root {{ROOT}} {{c}}", shell=True, cwd=W)
    print("exit", r.returncode, c, flush=True)
    if r.returncode:
        failed.append(c)
open(f"{{W}}/job-status.txt", "w").write("failed:\\n" + "\\n".join(failed) if failed else "ok\\n")
'''


def kaggle(args: argparse.Namespace) -> list[str]:
    return shlex.split(args.kaggle)


def slug(args) -> str:
    return f"{args.user}/iad-{args.name}"


def push(args) -> None:
    commit = args.commit or subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                           check=True).stdout.strip()
    with tempfile.TemporaryDirectory() as d:
        Path(d, "job.py").write_text(JOB.format(commit=commit, categories=args.category, commands=args.cmd,
                                                pip=args.pip, repo=REPO), encoding="utf-8")
        meta = {"id": slug(args), "title": f"iad-{args.name}", "code_file": "job.py", "language": "python",
                "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
                "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [],
                "kernel_sources": []}
        Path(d, "kernel-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        out = subprocess.run(kaggle(args) + ["kernels", "push", "-p", d], capture_output=True, text=True)
    print(out.stdout + out.stderr, end="")
    if out.returncode or "error" in (out.stdout + out.stderr).lower():     # the CLI can exit 0 on a refused push
        raise SystemExit(f"push of {slug(args)} failed")
    print(f"pushed {slug(args)} at {commit[:7]}")


def status(args) -> None:
    subprocess.run(kaggle(args) + ["kernels", "status", slug(args)], check=True)


def output(args) -> None:
    with tempfile.TemporaryDirectory() as d:
        pattern = r".*" if args.models else r"(results/.*|job-status\.txt|.*\.log)$"   # models can be GBs
        subprocess.run(kaggle(args) + ["kernels", "output", slug(args), "-p", d, "--file-pattern", pattern],
                       check=True)
        src = Path(d)
        log = next(src.glob("*.log"), None)
        if log:
            shutil.copy(log, Path(args.dest) / f".kaggle-{args.name}.log")
        status_file = src / "job-status.txt"
        print(status_file.read_text() if status_file.exists() else "no job-status.txt (job crashed?)")
        dest = Path(args.dest)
        dest.mkdir(parents=True, exist_ok=True)
        for f in list((src / "results").glob("*.json")) + list((src / "results").glob(".*.npz")):
            shutil.copy(f, dest / f.name)
            print("copied", f.name)
        if args.models:
            Path(args.models).mkdir(parents=True, exist_ok=True)
            for f in (src / "models").glob("*.pt"):
                shutil.copy(f, Path(args.models) / f.name)
                print("copied", f.name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["push", "status", "output"])
    ap.add_argument("--name", required=True, help="job name; the kernel is <user>/iad-<name>")
    ap.add_argument("--user", default="robertomodonesi")
    ap.add_argument("--kaggle", default="kaggle", help="command that runs the Kaggle CLI")
    ap.add_argument("--category", action="append", default=[], help="push: VisA categories to download")
    ap.add_argument("--cmd", action="append", default=[], help="push: arguments of one `python -m iad` call")
    ap.add_argument("--pip", action="append", default=[], help="push: extra pip requirements (e.g. anomalib==2.9.1)")
    ap.add_argument("--commit", default="", help="push: commit to run (default: local HEAD, must be pushed)")
    ap.add_argument("--dest", default="results", help="output: where the result JSON files go")
    ap.add_argument("--models", default="", help="output: also copy models/*.pt here")
    args = ap.parse_args()
    {"push": push, "status": status, "output": output}[args.action](args)


if __name__ == "__main__":
    main()
