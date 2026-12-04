"""Load the official DeepPCB split and its XYXY box annotations."""

from dataclasses import dataclass
from pathlib import Path
import shutil
import urllib.request
import zipfile

import cv2
import numpy as np


CLASS_NAMES = ("open", "short", "mousebite", "spur", "spurious copper", "pinhole")
SOURCE = "https://codeload.github.com/tangsanli5201/DeepPCB/zip/refs/heads/master"


@dataclass(frozen=True)
class Pair:
    key: str
    template: Path
    test: Path
    labels: Path


def download(parent):
    parent = Path(parent)
    existing = parent / "DeepPCB-master" / "PCBData"
    if existing.is_dir():
        return existing
    parent.mkdir(parents=True, exist_ok=True)
    archive = parent / "deeppcb.zip"
    if not archive.exists():
        partial = parent / "deeppcb.zip.part"
        with urllib.request.urlopen(SOURCE, timeout=60) as response, partial.open("wb") as target:
            shutil.copyfileobj(response, target)
        partial.replace(archive)
    with zipfile.ZipFile(archive) as source:
        for entry in source.infolist():
            if not (parent / entry.filename).resolve().is_relative_to(parent.resolve()):
                raise ValueError(f"Unsafe archive path: {entry.filename}")
        source.extractall(parent)
    if not existing.is_dir():
        raise FileNotFoundError(f"Missing PCBData in {archive}")
    return existing


def load_split(root, split):
    root = Path(root)
    if (root / "PCBData").is_dir():
        root = root / "PCBData"
    manifest = root / f"{split}.txt"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing {manifest}. See the dataset setup in README.md.")
    pairs = []
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        fields = line.split()
        if not fields:
            continue
        label_path = root / fields[-1].replace(chr(92), "/")
        image_dir = root / Path(fields[0].replace(chr(92), "/")).parent
        key = label_path.stem
        if len(fields) == 1:
            image_dir = label_path.parent
        test_path = image_dir / f"{key}_test.jpg"
        template_path = image_dir / f"{key}_temp.jpg"
        if not all(path.is_file() for path in (template_path, test_path, label_path)):
            # In the official dataset the annotations and pair JPEGs have separate directories.
            candidates = list(label_path.parent.parent.rglob(f"{key}_test.jpg"))
            if len(candidates) != 1:
                raise FileNotFoundError(f"Could not resolve image pair for {line!r} in {manifest}")
            test_path = candidates[0]
            template_path = test_path.with_name(f"{key}_temp.jpg")
        for path in (template_path, test_path, label_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        pairs.append(Pair(key, template_path, test_path, label_path))
    if not pairs or len({p.key for p in pairs}) != len(pairs):
        raise ValueError(f"Empty split or duplicate pair IDs in {manifest}")
    return pairs


def read_gray(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def read_pair(pair):
    template = read_gray(pair.template)
    test = read_gray(pair.test)
    if template.shape != test.shape:
        raise ValueError(f"Image sizes differ for {pair.key}")
    height, width = template.shape
    labels = []
    for line in pair.labels.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        label = tuple(map(int, line.replace(",", " ").split()))
        if len(label) != 5:
            raise ValueError(f"Expected x1 y1 x2 y2 class in {pair.labels}: {line}")
        x1, y1, x2, y2, class_id = label
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height and 1 <= class_id <= 6):
            raise ValueError(f"Invalid annotation in {pair.labels}: {line}")
        labels.append(label)
    return template, test, np.asarray(labels, dtype=int).reshape(-1, 5)
