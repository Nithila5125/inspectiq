"""Presence detection: three complementary, explainable signals fused into a match score.

Signals (computed per component, in the real-image frame, after alignment):
  contour : fraction of the CAD part's mask OUTLINE that lands on a real-image edge
            (shape evidence; searched over a small shift window to absorb residual misalignment)
  detail  : fraction of the CAD RENDER's internal edges (hex facets, washer rim) that match
            real edges (structure evidence)
  energy  : edge energy inside the part, relative to the flat-panel noise floor
            (a removed part looks like plain panel -> low energy)

Each signal is divided by the median of the same signal over same-kind peers in the same
image (capped at 1). This makes the score robust to lighting / CAD-render style differences.
The match score is a SIMILARITY in [0,1]. It is NOT a probability or statistical confidence.
"""
import cv2
import numpy as np
import pandas as pd

SC = 0.5                                  # working scale (half resolution)
W_CONTOUR, W_DETAIL, W_ENERGY = 0.35, 0.40, 0.25   # heuristic fusion weights (not learned)
# Thresholds sit in the empty gap observed on the provided samples:
#   lowest score among visually-present parts = 0.77, highest among visually-absent parts = 0.63.
# Small sample -> a documented calibration, NOT a measured accuracy.
PRESENT_T, MISSING_T = 0.75, 0.65         # >= PRESENT_T PRESENT | < MISSING_T MISSING | else REVIEW


def _gray(im):
    return cv2.cvtColor(cv2.resize(im, None, fx=SC, fy=SC, interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY)


def _gradmag(g, sigma=1.5):
    g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), sigma)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def _canny(g):
    g = cv2.GaussianBlur(g, (0, 0), 1.2)
    v = np.median(g)
    return cv2.Canny(g, int(max(10, 0.33 * v)), int(min(255, 1.06 * v)))


def _full_mask(comp, full_shape, W, H):
    """Component mask at working scale, pasted into a working-size canvas."""
    x, y, w, h = comp.bbox
    sw, sh = max(1, int(round(w * SC))), max(1, int(round(h * SC)))
    small = cv2.resize(comp.mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((H, W), np.uint8)
    x0, y0 = int(round(x * SC)), int(round(y * SC))
    canvas[y0:y0 + sh, x0:x0 + sw] = small[:max(0, min(sh, H - y0)), :max(0, min(sw, W - x0))]
    return canvas


def _best_shift(points_yx, edge_dilated, r, H, W):
    """Search shifts in [-r, r]; return (best coverage, dx, dy)."""
    ys, xs = points_yx
    if len(ys) > 1200:                          # subsample long outlines: same answer, much faster
        idx = np.linspace(0, len(ys) - 1, 1200).astype(int)
        ys, xs = ys[idx], xs[idx]
    best = (0.0, 0, 0)
    for dy in range(-r, r + 1, 2):
        for dx in range(-r, r + 1, 2):
            yy, xx = ys + dy, xs + dx
            ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
            if ok.sum() < 0.8 * len(xs):
                continue
            cov = float(edge_dilated[yy[ok], xx[ok]].mean())
            if cov > best[0]:
                best = (cov, dx, dy)
    return best


def compute_signals(case, align, comps):
    real_g, cad_g = _gray(case.real), _gray(align.cad)
    H, W = real_g.shape
    full_shape = case.cad.shape[:2]
    mag_real = _gradmag(real_g)
    cad_edges = _canny(cad_g)

    # flat-panel noise floor: 95th percentile of gradient over the body, away from parts
    body = cv2.resize((align.mask > 0).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    parts = np.zeros((H, W), np.uint8)
    for c in comps:
        if c.kind != "body":
            x, y, w, h = [int(v * SC) for v in c.bbox]
            parts[y:y + h, x:x + w] = 1
    parts = cv2.dilate(parts, np.ones((15, 15), np.uint8))
    panel = (cv2.erode(body, np.ones((9, 9), np.uint8)) > 0) & (parts == 0)
    floor = float(np.percentile(mag_real[panel], 95)) if panel.any() else float(np.percentile(mag_real, 50))
    real_edge = (mag_real > 2.0 * floor)                 # a "real edge" must clearly exceed panel noise

    rows, edge_cache = [], {}
    for c in comps:
        m = _full_mask(c, full_shape, W, H)
        d = max(c.bbox[2], c.bbox[3]) * SC
        k = max(2, int(0.04 * d))
        if k not in edge_cache:
            edge_cache[k] = cv2.dilate(real_edge.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8))
        edge_d = edge_cache[k]
        r = 6 if c.kind == "body" else max(4, int(0.25 * d))   # big bodies: tiny window (already aligned)

        outline = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        contour_cov, dx, dy = _best_shift(np.where(outline > 0), edge_d, r, H, W)

        region = cv2.dilate(m, np.ones((max(3, int(0.06 * d)),) * 2, np.uint8))
        detail_pts = np.where((cad_edges > 0) & (region > 0))
        if len(detail_pts[0]) > 20:
            recall, ddx, ddy = _best_shift(detail_pts, edge_d, r, H, W)
            # two-way check: real edges inside the (shifted) region must also be explained by the CAD
            T = np.float32([[1, 0, ddx], [0, 1, ddy]])
            region_s = cv2.warpAffine(region, T, (W, H), flags=cv2.INTER_NEAREST)
            cad_ref = ((cad_edges > 0) | (outline > 0)).astype(np.uint8)
            cad_ref = cv2.dilate(cad_ref, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
            cad_ref_s = cv2.warpAffine(cad_ref, T, (W, H), flags=cv2.INTER_NEAREST)
            real_in = real_edge & (region_s > 0)
            n_real = int(real_in.sum())
            precision = float((real_in & (cad_ref_s > 0)).sum() / n_real) if n_real > 20 else 0.0
            detail_cov = 0.0 if recall + precision == 0 else 2 * recall * precision / (recall + precision)
        else:
            detail_cov = np.nan

        inner = m > 0
        energy = float(np.percentile(mag_real[inner], 90)) / (floor + 1e-6)
        rows.append(dict(id=c.id, name=c.name, kind=c.kind, reliability=c.reliability,
                         bbox=c.bbox, contour=contour_cov, detail=detail_cov, energy=energy,
                         shift_x=dx / SC, shift_y=dy / SC, size_px=d / SC))
    return pd.DataFrame(rows), floor


def _peer_ratio(series, peers_mask):
    med = np.nanmedian(series[peers_mask])
    if not np.isfinite(med) or med <= 1e-6:
        return pd.Series(1.0, index=series.index)
    return (series / med).clip(0, 1)


def classify(sig, present_t=PRESENT_T, missing_t=MISSING_T):
    sig = sig.copy()
    scores, status, reason, off_dev = [], [], [], []
    non_body = sig.kind != "body"
    for i, r in sig.iterrows():
        peers = (sig.kind == r.kind) & (sig.reliability == "normal")
        if peers.sum() < 3:                    # too few same-kind peers: use all non-body parts
            peers = non_body & (sig.reliability == "normal")
        pr = {s: _peer_ratio(sig[s], peers)[i] for s in ("contour", "detail", "energy")}
        if np.isnan(sig.loc[i, "detail"]):
            pr["detail"] = pr["contour"]       # no internal CAD edges: fall back to shape evidence
        score = W_CONTOUR * pr["contour"] + W_DETAIL * pr["detail"] + W_ENERGY * pr["energy"]
        # position deviation relative to the peers' typical (residual-alignment) shift
        mx, my = np.median(sig.shift_x[peers]), np.median(sig.shift_y[peers])
        dev = float(np.hypot(r.shift_x - mx, r.shift_y - my))
        off_dev.append(dev)

        why = (f"shape {pr['contour']:.2f}, detail {pr['detail']:.2f}, energy {pr['energy']:.2f} "
               f"vs peers")
        if r.kind == "body":
            st = "PRESENT" if r.contour >= 0.5 else "REVIEW"
            score = r.contour
            why = f"outline matches real edges for {r.contour:.0%} of its length"
        elif r.energy < 1.0 and r.contour < 0.15:
            st, why = "MISSING", f"no structure above panel noise at expected location ({why})"
        elif score >= present_t:
            st, why = "PRESENT", f"good match to CAD ({why})"
        elif score < missing_t:
            st, why = "MISSING", f"weak match to CAD at expected location ({why})"
        else:
            st, why = "REVIEW", f"borderline match, manual check advised ({why})"
        if r.reliability == "low" and st == "PRESENT":
            st, why = "REVIEW", f"small/thin visible area, low reliability ({why})"
        scores.append(round(float(score), 3)); status.append(st); reason.append(why)
    sig["match_score"], sig["status"], sig["reason"], sig["offset_dev_px"] = scores, status, reason, np.round(off_dev, 1)
    return sig


def detect(case, align, comps, present_t=PRESENT_T, missing_t=MISSING_T):
    sig, floor = compute_signals(case, align, comps)
    return classify(sig, present_t, missing_t), floor