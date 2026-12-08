"""Load one inspection case (real photo + CAD render + mask + JSON)."""
import glob, json, os
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class Case:
    name: str
    real: np.ndarray        # BGR uint8, real photograph
    cad: np.ndarray         # BGR uint8, CAD render
    mask: np.ndarray        # uint8 label map (stencil values)
    id2name: dict           # {stencil value: part name}
    real_path: str


def _first(folder, pattern):
    hits = sorted(glob.glob(os.path.join(folder, pattern)))
    if not hits:
        raise FileNotFoundError(f"No file matching {pattern} in {folder}")
    return hits[0]


def _read_bgr(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    return im[..., :3] if im.ndim == 3 and im.shape[2] == 4 else im   # drop alpha


def load_case(folder, real_file=None):
    """real_file: optional filename inside folder to use as the real image
    (e.g. 'BG_00_TestImage.png'); default is BG_00.png."""
    real_path = os.path.join(folder, real_file) if real_file else _first(folder, "BG_*.png")
    cad_path = _first(folder, "FG_*.png")
    mask_path = _first(folder, "Mask_*.bmp")
    json_path = _first(folder, "*.json")
    with open(json_path) as f:
        parts = next(iter(json.load(f).values()))     # first key = mask filename
    id2name = {p["StencilValue"]: p["Name"] for p in parts}
    mask = cv2.imread(mask_path, cv2.IMREAD_COLOR)[..., 2]   # stencil value = red channel
    return Case(os.path.basename(os.path.normpath(folder)), _read_bgr(real_path),
                _read_bgr(cad_path), mask, id2name, real_path)