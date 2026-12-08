"""Step 3 - align CAD to the real photo and save a visual check.
Usage: python scripts/step3_align.py data/case1 [real_image_filename]
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import numpy as np
from src.loader import load_case
from src.align import align_case
from src.components import extract_components, draw_components


def main(folder, real_file=None):
    case = load_case(folder, real_file)
    res = align_case(case)
    print(f"Case: {case.name}   real image: {os.path.basename(case.real_path)}")
    print(f"Edge correlation inside object  before: {res.zncc_before:.3f}   after: {res.zncc_after:.3f}")
    print(f"Result: {res.note}")
    print("Matrix (full-res):\n", np.round(res.M, 4))

    comps, _ = extract_components(res.mask, case.id2name)
    contours = draw_components(case.real, comps)                # CAD outlines drawn on REAL photo
    blend = cv2.addWeighted(case.real, 0.5, res.cad, 0.5, 0)    # 50/50 blend
    ys, xs = np.where(res.mask > 0)
    pad = 60
    x0, x1 = max(xs.min() - pad, 0), xs.max() + pad
    y0, y1 = max(ys.min() - pad, 0), ys.max() + pad
    f = 700 / (x1 - x0)
    row = np.hstack([cv2.resize(im[y0:y1, x0:x1], None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
                     for im in (blend, contours)])
    os.makedirs("outputs", exist_ok=True)
    tag = case.name + ("" if real_file is None else "_" + os.path.splitext(real_file)[0])
    out = f"outputs/step3_alignment_{tag}.jpg"
    cv2.imwrite(out, row)
    print("Saved", out)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("Usage: python scripts/step3_align.py <case_folder> [real_image_filename]")
    main(*sys.argv[1:])