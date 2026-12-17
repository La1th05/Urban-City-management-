"""Create the team's EuroSAT cache using Pillow and the pinned torchvision RGB archive."""

import hashlib
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
from PIL import Image

URL = "https://huggingface.co/datasets/torchgeo/eurosat/resolve/c877bcd43f099cd0196738f714544e355477f3fd/EuroSAT.zip"
MD5 = "c8fa014336c82ac7804f0398fcb19387"
N = 27000


def archive_path(project):
    for path in (
        project / "data/EuroSAT.zip",
        Path.home() / "Downloads/EuroSAT.zip",
        Path("EuroSAT.zip"),
        Path("EuroSAT-" + MD5[:8] + ".zip"),
    ):
        if path.is_file():
            with path.open("rb") as f:
                if hashlib.file_digest(f, "md5").hexdigest() == MD5:
                    return path
            print("Skipping archive with a different checksum:", path)
    temp = Path("EuroSAT-" + uuid4().hex[:8] + ".part")
    print("Downloading EuroSAT RGB. This happens once.")
    try:
        digest = hashlib.md5()
        with (
            urlopen(Request(URL, headers={"User-Agent": "UrbanCity-EuroSAT/1"}), timeout=100) as resp,
            temp.open("xb") as dest,
        ):
            count = 0
            while block := resp.read(1024 * 1024):
                count += 1
                if count > 250:
                    raise ValueError("Archive exceeded expected size.")
                digest.update(block)
                dest.write(block)
                if count % 20 == 0:
                    print(count, "MiB received")
        if digest.hexdigest() != MD5:
            raise ValueError("Unexpected EuroSAT checksum.")
        target = (
            Path("EuroSAT-" + MD5[:8] + ".zip") if Path("EuroSAT.zip").exists() else Path("EuroSAT.zip")
        )
        if target.exists():
            raise ValueError("Unexpected file at cache destination: " + str(target))
        temp.rename(target)
        return target
    except Exception:
        print("If the dataset download failed, save the original file as data/EuroSAT.zip and retry:", URL)
        raise
    finally:
        temp.unlink(missing_ok=True)


def cache(project, cfg):
    folder = Path("data")
    folder.mkdir(exist_ok=True)
    file = folder / "eurosat_cache.npz"
    if file.exists():
        with np.load(file, allow_pickle=False) as z:
            if z["labels"].shape != (N,) or list(z["classes"]) != list(cfg.EUROSAT_CLASSES):
                raise ValueError("Cache class order or length does not match the project.")
        return
    names = list(cfg.EUROSAT_CLASSES)
    if names != sorted(names):
        raise ValueError("Class order must match torchvision ImageFolder.")
    path = archive_path(project)
    print("Reading images in ImageFolder order:", path)
    with ZipFile(path) as z:
        rows = []
        for member in z.namelist():
            p = PurePosixPath(member)
            if p.suffix.lower() == ".jpg" and p.parent.name in names and not p.name.startswith("."):
                rows.append((names.index(p.parent.name), p.name, member))
        rows.sort()
        if len(rows) != N or len({(a, b) for a, b, _ in rows}) != N:
            raise ValueError("Expected all 27,000 distinct RGB image names.")
        images = np.empty((N, cfg.C, cfg.T, cfg.T), np.uint8)
        labels = np.empty(N, np.int64)
        for j, (label, _, member) in enumerate(rows):
            with z.open(member) as src, Image.open(src) as im:
                if im.size != (cfg.T, cfg.T):
                    raise ValueError("Unexpected tile size.")
                images[j] = np.asarray(im.convert("RGB")).transpose(2, 0, 1)
            labels[j] = label
            if (j + 1) % 4500 == 0:
                print("Decoded", j + 1, "/", N)
    tmp = folder / ("cache-" + uuid4().hex[:8] + ".npz")
    try:
        np.savez(tmp, images=images, labels=labels, classes=np.asarray(names))
        if not file.exists():
            tmp.rename(file)
    finally:
        tmp.unlink(missing_ok=True)
    print("EuroSAT cache ready.")
