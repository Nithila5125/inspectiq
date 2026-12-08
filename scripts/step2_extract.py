"""Step 2 - extract components and save a visual check.
Usage: python scripts/step2_extract.py data/case1
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import numpy as np
import pandas as pd
from src.loader import load_case
from src.components import extract_components, draw_components


def crop_sheet(cad, real, comps, pad=0.35, cell=170):
    """For each part: CAD crop (top) and the SAME box in the real image (bottom)."""
    H, W = cad.shape[:2]
    cols = []
    for c in comps:
        if c.kind == "body":
            continue
        x, y, w, h = c.bbox
        px, py = int(w * pad) + 10, int(h * pad) + 10
        x0, y0, x1, y1 = max(x - px, 0), max(y - py, 0), min(x + w + px, W), min(y + h + py, H)
        tiles = []
        for im in (cad, real):
            t = cv2.resize(im[y0:y1, x0:x1], (cell, cell), interpolation=cv2.INTER_AREA)
            tiles.append(t)
        tile = np.vstack(tiles)
        cv2.putText(tile, f"{c.id}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cols.append(tile)
    return np.hstack(cols) if cols else None


def main(folder):
    case = load_case(folder)
    comps, hidden = extract_components(case.mask, case.id2name)
    rows = [dict(id=c.id, name=c.name, kind=c.kind, x=c.bbox[0], y=c.bbox[1],
                 w=c.bbox[2], h=c.bbox[3], area_px=c.area, reliability=c.reliability)
            for c in comps]
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print(f"\n{len(comps)} inspectable components | {len(hidden)} not visible in this view (excluded)")
    low = df[df.reliability == "low"]
    if len(low):
        print("Low-reliability (thin/small):", low.id.tolist())
    os.makedirs("outputs", exist_ok=True)
    s = 1400 / case.cad.shape[1]
    ov = draw_components(case.cad, comps)
    cv2.imwrite(f"outputs/step2_overlay_{case.name}.jpg",
                cv2.resize(ov, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
    sheet = crop_sheet(case.cad, case.real, comps)
    if sheet is not None:
        cv2.imwrite(f"outputs/step2_crops_{case.name}.jpg", sheet)
    print(f"Saved outputs/step2_overlay_{case.name}.jpg and outputs/step2_crops_{case.name}.jpg")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python scripts/step2_extract.py <case_folder>")
    main(sys.argv[1])