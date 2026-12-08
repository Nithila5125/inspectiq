"""Mask-based component extraction: turn the label mask into clean, usable components."""
from dataclasses import dataclass
import cv2
import numpy as np

MIN_AREA_FRAC = 2.5e-5      # region must cover >= 0.0025% of the image
THIN_FRAC = 0.01            # min(bbox w,h) < 1% of image width => thin sliver (low reliability)


@dataclass
class Component:
    id: int
    name: str
    kind: str               # 'body' | 'washer' | 'fastener'
    bbox: tuple             # (x, y, w, h) in full-image pixels
    area: int
    centroid: tuple
    mask: np.ndarray        # uint8 0/1, cropped to bbox
    reliability: str        # 'normal' | 'low'
    note: str


def classify_kind(name):
    n = name.lower()
    if "washer" in n:
        return "washer"
    if n in ("box",) or "cover" in n or "plate" in n:
        return "body"
    return "fastener"       # bolts, nuts, hex heads


def extract_components(mask, id2name, min_area_frac=MIN_AREA_FRAC):
    H, W = mask.shape
    min_area = int(min_area_frac * H * W)
    comps, hidden = [], []
    for sid, name in sorted(id2name.items()):
        binary = (mask == sid).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
        if not keep:                                    # fully occluded or edge noise
            hidden.append((sid, name))
            continue
        clean = np.isin(lab, keep).astype(np.uint8)     # drop specks, keep real regions
        clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        ys, xs = np.where(clean)
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        w, h = int(x1 - x0), int(y1 - y0)
        thin = min(w, h) < THIN_FRAC * W
        comps.append(Component(
            id=sid, name=name, kind=classify_kind(name),
            bbox=(int(x0), int(y0), w, h), area=int(clean.sum()),
            centroid=(int(xs.mean()), int(ys.mean())),
            mask=clean[y0:y1, x0:x1].copy(),
            reliability="low" if thin else "normal",
            note="thin sliver, small visible area" if thin else ""))
    return comps, hidden


def draw_components(img, comps, thickness=None):
    """Coloured contours + id labels on a copy of img (skips big body parts)."""
    out = img.copy()
    W = img.shape[1]
    t = thickness or max(3, W // 600)
    rng = np.random.default_rng(3)
    for c in comps:
        if c.kind == "body":
            continue
        color = tuple(int(v) for v in rng.integers(90, 255, 3))
        x, y, w, h = c.bbox
        cnts, _ = cv2.findContours(c.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, color, t, offset=(x, y))
        cv2.putText(out, str(c.id), (x, max(y - 8, 30)), cv2.FONT_HERSHEY_SIMPLEX,
                    W / 1800, color, max(2, W // 1200))
    return out