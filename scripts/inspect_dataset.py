"""Step 1 - Dataset inspector for InspectIQ.
Usage:  python scripts/inspect_dataset.py data/case1
Finds the 4 inputs in a folder, prints a per-component table, saves a preview image.
"""
import sys, json, glob, os
import cv2
import numpy as np
import pandas as pd

MIN_AREA_FRAC = 2.5e-5   # a component must cover >= 0.0025% of the image to count as "visible"


def find_files(folder):
    """Locate real photo, CAD render, mask and JSON by filename pattern."""
    def one(pattern):
        hits = sorted(glob.glob(os.path.join(folder, pattern)))
        return hits[0] if hits else None
    return dict(
        real=one("BG_*.png"),      # real photograph
        cad=one("FG_*.png"),       # CAD render
        mask=one("Mask_*.bmp"),    # label mask
        json=one("*.json"),        # name <-> stencil value map
    )


def load_parts(json_path):
    """JSON has one key (the mask filename); its value is the list of parts."""
    with open(json_path) as f:
        data = json.load(f)
    parts = next(iter(data.values()))          # robust to key-name differences between cases
    return {p["StencilValue"]: p["Name"] for p in parts}


def load_mask(mask_path):
    """Stencil value is stored in the RED channel (OpenCV loads BGR, so index 2)."""
    return cv2.imread(mask_path, cv2.IMREAD_COLOR)[..., 2]


def analyse(mask, id2name):
    min_area = int(MIN_AREA_FRAC * mask.shape[0] * mask.shape[1])
    rows = []
    for sid, name in sorted(id2name.items()):
        binary = (mask == sid).astype(np.uint8)
        total = int(binary.sum())
        n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([0])
        largest = int(areas.max())
        rows.append(dict(id=sid, name=name, total_px=total,
                         largest_region_px=largest,
                         n_fragments=int(n - 1),
                         status="VISIBLE" if largest >= min_area else "not visible / noise"))
    return pd.DataFrame(rows), min_area


def save_preview(real, cad, mask, df, out_path):
    """Side-by-side: real | CAD | CAD with visible parts outlined and labelled."""
    h, w = mask.shape
    overlay = cad.copy()
    rng = np.random.default_rng(3)
    for _, r in df[df.status == "VISIBLE"].iterrows():
        if r["name"].lower() == "box" or r["name"].lower().startswith("side cover"):
            continue                                   # big body: skip, would hide everything
        m = (mask == r["id"]).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        color = tuple(int(x) for x in rng.integers(80, 255, 3))
        cv2.drawContours(overlay, cnts, -1, color, max(3, w // 600))
        if cnts:
            x, y, bw, bh = cv2.boundingRect(max(cnts, key=cv2.contourArea))
            cv2.putText(overlay, str(r["id"]), (x, max(y - 8, 30)),
                        cv2.FONT_HERSHEY_SIMPLEX, w / 1800, color, max(2, w // 1200))
    def small(im):
        s = 700 / im.shape[1]
        return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    real_bgr = real[..., :3]; cad_bgr = cad[..., :3]
    panels = [small(real_bgr), small(cad_bgr), small(overlay[..., :3])]
    cv2.imwrite(out_path, np.hstack(panels))


def main(folder):
    f = find_files(folder)
    print("Files found:"); [print(f"  {k:5s}: {v}") for k, v in f.items()]
    if not all(f.values()):
        sys.exit("ERROR: one of the 4 inputs is missing - check the folder name / filenames.")
    real = cv2.imread(f["real"], cv2.IMREAD_UNCHANGED)
    cad = cv2.imread(f["cad"], cv2.IMREAD_UNCHANGED)
    mask = load_mask(f["mask"])
    id2name = load_parts(f["json"])
    print(f"\nReal image : {real.shape}   CAD image: {cad.shape}   Mask: {mask.shape}")
    print("Same size  :", real.shape[:2] == cad.shape[:2] == mask.shape)
    print("Mask values:", np.unique(mask).tolist())
    ids_not_in_json = [v for v in np.unique(mask) if v != 0 and v not in id2name]
    print("Mask values missing from JSON:", ids_not_in_json or "none")

    df, min_area = analyse(mask, id2name)
    print(f"\nMinimum area to count as visible: {min_area} px\n")
    print(df.to_string(index=False))
    vis = (df.status == "VISIBLE").sum()
    print(f"\nSUMMARY: {len(df)} parts in JSON | {vis} visible in this view | {len(df) - vis} hidden/noise")

    os.makedirs("outputs", exist_ok=True)
    tag = os.path.basename(os.path.normpath(folder))
    out = f"outputs/step1_preview_{tag}.jpg"
    save_preview(real, cad, mask, df, out)
    df.to_csv(f"outputs/step1_parts_{tag}.csv", index=False)
    print(f"Saved: {out} and outputs/step1_parts_{tag}.csv")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python scripts/inspect_dataset.py <case_folder>")
    main(sys.argv[1])