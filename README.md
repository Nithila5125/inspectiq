<img width="575" height="695" alt="image" src="https://github.com/user-attachments/assets/5ccece62-dc95-4f4d-8485-1d28dda2933d" />﻿# InspectIQ - Intelligent CAD-to-Real Quality Inspection

InspectIQ compares a real photo of an assembly with its CAD render and reports, for every
visible component, whether it is **present**, **missing** or **needs review**. It outputs annotated
images, a component-wise report, a completeness percentage and a PASS / FAIL / REVIEW verdict.
It uses classical computer vision (OpenCV), with no model training and no paid APIs.

## Screenshots
| Dashboard | Missing-part inspector |
|---|---|
| ![dashboard](docs/screenshots/dashboard.png) | ![inspector](docs/screenshots/inspector.png) |

## Quick start
Tested on Python 3.13 (Windows).

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Open https://inspectiq-eiefcmftzdnm9z2whhk8ba.streamlit.app/
, choose a dataset and a real image in the sidebar, then press **Run Inspection**.
Press Ctrl + C in the terminal to stop the app.

Each case folder under `data/` holds four inputs: the real photo (`BG_*.png`), the CAD render (`FG_*.png`),
the component mask (`Mask_*.bmp`) and the part-name JSON (`*.json`). You can also upload your own four files in the app.

## How it works
1. **Extract components**: the mask stores a part ID per pixel (red channel). Connected regions give each visible part
   a bounding box, area and centroid. The JSON maps IDs to part names. Tiny stray regions from anti-aliasing are filtered out.
2. **Align**: the CAD render is registered to the photo with an edge-based affine ECC fit. A safety check rejects an
   implausible transform (large scale, shear or shift) and keeps the original alignment.
3. **Score each part** with three signals, each compared with same-type peers in the same image:
   outline coverage, internal-detail agreement (two-way edge match) and edge energy.
4. **Decide**: score >= 0.75 is PRESENT, score < 0.65 is MISSING, in between is REVIEW. Verdict is FAIL if any part is
   missing, otherwise REVIEW if any part is uncertain, otherwise PASS.
5. **Report**: green outlines for present parts, red at the expected location of missing parts, amber for uncertain
   parts, plus a table, charts, a per-component inspector and CSV / image export.

Parts hidden from the camera angle cannot be judged, so they are excluded from the completeness percentage
and are not reported as missing.

## Results on the provided samples
| Input | Present / expected | Missing | Verdict |
|---|---|---|---|
| case1 / BG_00 | 13 / 14 | 0 | REVIEW (thin edge sliver flagged low-reliability) |
| case1 / BG_00_TestImage | 11 / 14 | 2 | FAIL |
| case1 / BG_00_TestImage2 | 13 / 14 | 0 | REVIEW (anomaly not detected, see below) |
| case1 / BG_00_TestImage3 | 13 / 14 | 0 | REVIEW (anomaly not detected, see below) |
| case2 / BG_00 | 6 / 8 | 2 | FAIL |

Validation was a manual check on these five images, because no ground truth was provided.
See `docs/VALIDATION.md`. These are not accuracy figures.

## Honest limitations
- Match scores are **similarity values**, not probabilities or statistical confidence.
- The thresholds were calibrated on the provided samples only. The margin on case2 is narrow
  (0.63 against the 0.65 line).
- A displaced bolt (TestImage2) and a scribbled-over bolt head (TestImage3) are **not detected**.
- Peer comparison assumes most parts of each type are present.
- Thin slivers on the object edge are capped at REVIEW.
- Presence is checked. Dimensions and orientation are designed in `docs/ARCHITECTURE.md` but not implemented.

## Project structure
```
app.py                  Streamlit dashboard
src/
  loader.py             load the four inputs
  components.py         extract components from the mask and JSON
  align.py              CAD-to-photo registration
  detect.py             scoring and PRESENT / REVIEW / MISSING decision
  pipeline.py           end-to-end run, annotation, KPIs and verdict
scripts/                command-line steps used while developing
docs/
  VALIDATION.md         manual validation record
  ARCHITECTURE.md       Problem Statement 2 design document
  screenshots/          dashboard screenshots
data/                   case1, case2 (input files)
outputs/                generated images and CSV reports
.streamlit/config.toml  dark theme
requirements.txt
```

## Command-line use
```
python scripts/step4_detect.py data/case1 BG_00_TestImage.png
python scripts/step4_detect.py data/case2
```
Prints the per-part table and verdict, and saves annotated images and a CSV report to `outputs/`.

## Sample outputs
Annotated images and CSV reports for all five inputs are in docs/samples/.

## Sample outputs
Annotated images and CSV reports for all five inputs are in docs/samples/.
