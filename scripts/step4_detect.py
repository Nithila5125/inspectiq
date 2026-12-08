"""Step 4 - run the full inspection and save annotated images + CSV report.
Usage: python scripts/step4_detect.py data/case1 [real_image_filename]
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import pandas as pd
from src.loader import load_case
from src.pipeline import run_inspection


def main(folder, real_file=None):
    case = load_case(folder, real_file)
    r = run_inspection(case)
    tag = case.name + ("" if real_file is None else "_" + os.path.splitext(real_file)[0])
    show = r.table[["id", "display_name", "kind", "match_score", "status"]]
    pd.set_option("display.width", 200)
    print(f"\n=== {tag} ===")
    print(show.to_string(index=False))
    k = r.kpis
    print(f"\nVERDICT: {r.verdict} | expected {k['total']} | present {k['present']} | "
          f"missing {k['missing']} | review {k['review']} | completeness {k['completeness']}% "
          f"| {k['hidden']} parts hidden in this view (excluded)")
    for row in r.table[r.table.status != "PRESENT"].itertuples():
        print(f"  - {row.id} {row.display_name}: {row.status} ({row.match_score:.2f}) {row.reason}")
    os.makedirs("outputs", exist_ok=True)
    cv2.imwrite(f"outputs/annotated_real_{tag}.png", r.ann_real)
    cv2.imwrite(f"outputs/annotated_cad_{tag}.png", r.ann_cad)
    cols = ["id", "display_name", "name", "kind", "match_score", "status", "contour", "detail",
            "energy", "offset_dev_px", "reliability", "reason"]
    r.table[cols].round(3).to_csv(f"outputs/report_{tag}.csv", index=False)
    print(f"Saved outputs/annotated_real_{tag}.png, annotated_cad_{tag}.png, report_{tag}.csv")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("Usage: python scripts/step4_detect.py <case_folder> [real_image_filename]")
    main(*sys.argv[1:])