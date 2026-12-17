"""Reproduce the four encoder comparisons with python -m agents.member3.ablation."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from common import get_settings

ENCODER_REV = "b5e85a41bac127eb65a14dd507d7b7f797ec44de"
ENCODER_PATH = "outputs/mae/encoder.pt"
SETTINGS = ("H", "W", "T", "C", "D", "LAND_USE", "EUROSAT_CLASSES", "METERS_PER_PIXEL")


def git(*args):
    return subprocess.check_output(["git", *args])


def archived_encoder():
    """Read the original bytes, including on Windows where shell redirection can corrupt them."""
    spec = f"{ENCODER_REV}:{ENCODER_PATH}"
    try:
        oid = git("rev-parse", "--verify", spec).decode().strip()
        blob = git("cat-file", "blob", spec)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError("The original encoder requires the full Git history.") from exc
    obj = b"blob " + str(len(blob)).encode() + b"\0" + blob
    if hashlib.sha1(obj).hexdigest() != oid or not blob.startswith(b"PK"):
        raise ValueError("Malformed archived encoder. Check the Git object.")
    return blob


def prepare(work, rev, settings):
    blob = archived_encoder()
    context = {
        "commit": rev,
        "settings": settings,
        "encoder": hashlib.sha256(blob).hexdigest(),
    }
    work.mkdir(parents=True, exist_ok=True)
    signature = work / "experiment.json"
    if signature.exists():
        if json.loads(signature.read_text(encoding="utf8")) != context:
            raise ValueError("Inputs or code changed. Choose a new --work-dir.")
    else:
        if any(work.iterdir()):
            raise ValueError("Use an empty --work-dir or a previously initialized study.")
        with signature.open("x", encoding="utf8") as f:
            json.dump(context, f, indent=2)
    dest = work / "encoder.pt"
    if not dest.exists():
        with dest.open("xb") as f:
            f.write(blob)
    elif dest.read_bytes() != blob:
        raise ValueError("Checkpoint differs from Git. Choose a clean --work-dir.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", type=Path, default=Path("outputs/member3/encoder_study"))
    args = p.parse_args()
    project = Path.cwd().resolve()
    if (project / "agents/member3/ablation.py").resolve() != Path(__file__).resolve():
        p.error("Run from the project root.")
    work = args.work_dir.resolve()
    cfg = get_settings()
    settings = {k: getattr(cfg, k) for k in SETTINGS}
    rev = git("rev-parse", "HEAD").decode().strip()
    if git(
        "status",
        "--porcelain",
        "--",
        "agents/member3",
        "encoders",
        "common",
        "agents/zoning_env.py",
        "agents/pricing_env.py",
        "agents/maintenance_env.py",
        "agents/stage34_sim.py",
    ):
        p.error("Modified experiment sources. Use a clean checkout to record an exact revision.")
    prepare(work, rev, settings)
    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)
    env.pop("TORCH_FORCE_WEIGHTS_ONLY_LOAD", None)
    env.update({k: json.dumps(x) for k, x in settings.items()})
    env.update(
        PYTHONPATH=str(project),
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
        MPLBACKEND="Agg",
    )
    print("Experiment folder:", work, flush=True)
    cmd = [
        sys.executable,
        "-P",
        "-m",
        "agents.member3.compare_encoders",
        str(project),
        rev,
        ENCODER_REV,
    ]
    subprocess.run(cmd, cwd=work, env=env, check=True)


if __name__ == "__main__":
    main()
