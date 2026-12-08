"""CAD-to-real alignment: ECC affine registration on edge-magnitude images, with a safety gate."""
from dataclasses import dataclass
import cv2
import numpy as np

WORK_WIDTH = 1000       # register at low resolution (fast), then scale the result up
MIN_GAIN = 0.02         # apply ECC only if it improves correlation by at least this much


@dataclass
class AlignResult:
    M: np.ndarray           # 2x3 full-resolution matrix (use with WARP_INVERSE_MAP)
    cad: np.ndarray         # CAD render warped into the real-image frame
    mask: np.ndarray        # label mask warped into the real-image frame
    zncc_before: float
    zncc_after: float
    applied: bool
    note: str


def _edge_mag(img, scale):
    """Gradient-magnitude image: ignores colour/texture/lighting, keeps structure."""
    g = cv2.cvtColor(cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                     cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 2)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    mag = cv2.GaussianBlur(mag, (0, 0), 2)
    return mag / (mag.max() + 1e-6)


def _zncc(a, b, m):
    a, b = a[m > 0], b[m > 0]
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


def _sane(M, W):
    """Reject wild transforms: scale 0.9-1.1, shear/rotation small, shift < 5% of width."""
    sx, sy = np.hypot(M[0, 0], M[1, 0]), np.hypot(M[0, 1], M[1, 1])
    shift = np.hypot(M[0, 2], M[1, 2])
    return 0.9 < sx < 1.1 and 0.9 < sy < 1.1 and abs(M[1, 0]) < 0.1 and shift < 0.05 * W


def align_case(case):
    H, W = case.cad.shape[:2]
    sc = WORK_WIDTH / W
    sil = (case.mask > 0).astype(np.uint8)
    sil = cv2.resize(sil, None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST)
    sil = cv2.dilate(sil, np.ones((25, 25), np.uint8))      # restrict to the object region
    real_e, cad_e = _edge_mag(case.real, sc), _edge_mag(case.cad, sc)

    before = _zncc(real_e, cad_e, sil)
    M, applied, note = np.eye(2, 3, dtype=np.float32), False, ""
    try:
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
        _, Mw = cv2.findTransformECC(real_e, cad_e, np.eye(2, 3, dtype=np.float32),
                                     cv2.MOTION_AFFINE, crit, sil, 5)
        warped = cv2.warpAffine(cad_e, Mw, real_e.shape[::-1],
                                flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
        sil_w = cv2.warpAffine(sil, Mw, real_e.shape[::-1],
                               flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP)
        after = _zncc(real_e, warped, sil_w)
        if not _sane(Mw * np.array([[1, 1, 1 / sc], [1, 1, 1 / sc]]), W):
            note, after = "ECC transform rejected (implausible); kept identity", before
        elif after - before < MIN_GAIN:
            note, after = "ECC gain too small; CAD already registered, kept identity", before
        else:
            M = Mw.copy(); M[:, 2] /= sc                    # translation back to full resolution
            applied, note = True, "ECC affine applied"
    except cv2.error:
        note, after = "ECC did not converge; kept identity", before

    flags_l = cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
    cad_w = cv2.warpAffine(case.cad, M, (W, H), flags=flags_l)
    mask_w = cv2.warpAffine(case.mask, M, (W, H), flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP)
    return AlignResult(M, cad_w, mask_w, before, after, applied, note)