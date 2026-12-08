"""End-to-end inspection: load -> extract -> align -> detect -> annotate -> verdict."""
import re
from dataclasses import dataclass
import cv2
import numpy as np
import pandas as pd
from .components import extract_components
from .align import align_case
from .detect import detect, PRESENT_T, MISSING_T

GREEN, RED, AMBER = (70, 200, 70), (60, 60, 235), (0, 175, 255)     # BGR
STATUS_COLOR = {"PRESENT": GREEN, "MISSING": RED, "REVIEW": AMBER}


@dataclass
class InspectionResult:
    case: object
    align: object
    table: pd.DataFrame
    comps_real: list         # components in the real-image frame (after alignment)
    comps_cad: list          # components in the original CAD frame
    hidden: list             # parts not visible in this view (excluded)
    kpis: dict
    verdict: str
    ann_real: np.ndarray
    ann_cad: np.ndarray


def display_name(name):
    m = re.search(r"BRep_1\.(\d+)", name)
    if name.lower().startswith("hex nut style") and m:
        return f"hex_head_{m.group(1)}"
    return name


def verdict_from(table):
    if (table.status == "MISSING").any():
        return "FAIL"
    if (table.status == "REVIEW").any():
        return "REVIEW"
    return "PASS"


def kpis_from(table, hidden):
    n = len(table)
    c = table.status.value_counts()
    present, missing, review = int(c.get("PRESENT", 0)), int(c.get("MISSING", 0)), int(c.get("REVIEW", 0))
    return dict(total=n, present=present, missing=missing, review=review,
                hidden=len(hidden), completeness=round(100.0 * present / n, 1) if n else 0.0)


def annotate(img, comps, status_by_id, label_by_id, alpha=0.35):
    """Translucent colour fill + outline + label for every non-body component."""
    out = img.copy()
    W = img.shape[1]
    t = max(3, W // 700)
    fs, ft = W / 2200, max(2, W // 1100)
    overlay = out.copy()
    items = []
    for c in comps:
        if c.kind == "body" or c.id not in status_by_id:
            continue
        col = STATUS_COLOR[status_by_id[c.id]]
        x, y, w, h = c.bbox
        cnts, _ = cv2.findContours(c.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, cnts, -1, col, -1, offset=(x, y))
        items.append((c, col, cnts))
    out = cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0)
    for c, col, cnts in items:
        x, y, w, h = c.bbox
        cv2.drawContours(out, cnts, -1, col, t, offset=(x, y))
        txt = label_by_id[c.id]
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, ft)
        if c.kind == "washer":                         # washers: label below, heads: label above
            tx, ty = x, min(y + h + th + 14, img.shape[0] - 8)
        else:
            tx, ty = x, max(y - 10, th + 6)
        tx = max(4, min(tx, W - tw - 8))               # keep label inside the image
        cv2.rectangle(out, (tx - 4, ty - th - 6), (tx + tw + 4, ty + 6), (20, 20, 20), -1)
        cv2.putText(out, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, col, ft, cv2.LINE_AA)
    return out


def run_inspection(case, present_t=PRESENT_T, missing_t=MISSING_T):
    al = align_case(case)
    comps_real, hidden = extract_components(al.mask, case.id2name)
    comps_cad, _ = extract_components(case.mask, case.id2name)
    table, floor = detect(case, al, comps_real, present_t, missing_t)
    table["display_name"] = table.name.map(display_name)
    status = dict(zip(table.id, table.status))
    labels = {r.id: f"{r.id} {r.display_name} {r.status}" for r in table.itertuples()}
    ann_real = annotate(case.real, comps_real, status, labels)
    ann_cad = annotate(case.cad, comps_cad, status, {k: f"{k} {display_name(case.id2name[k])}" for k in status})
    return InspectionResult(case, al, table, comps_real, comps_cad, hidden,
                            kpis_from(table, hidden), verdict_from(table), ann_real, ann_cad)