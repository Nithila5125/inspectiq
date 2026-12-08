# InspectIQ - Validation record

## How this was validated
No ground-truth labels were provided with the dataset. Validation is therefore a
**documented manual check**: each annotated output was inspected by eye against the
real photo, and the detector verdict was compared with what is visibly present or absent.
This is a small-sample sanity check, not a measured accuracy figure.
Match scores are similarity values (0-1), not probabilities or statistical confidence.

## Results on the five provided inputs
Thresholds used: PRESENT >= 0.75, MISSING < 0.65, otherwise REVIEW.

| Input | Visible expected | Present | Missing | Review | Completeness | Verdict | Manual check |
|---|---|---|---|---|---|---|---|
| case1 / BG_00 (baseline) | 14 | 13 | 0 | 1 | 92.9% | REVIEW | Agrees. Nothing is missing. The REVIEW is part 27, a thin sliver on the object edge, flagged low-reliability on purpose. |
| case1 / BG_00_TestImage | 14 | 11 | 2 | 1 | 78.6% | FAIL | Agrees. Large washer (10) and hex head (24) are visibly removed from the photo. Both flagged MISSING (0.28 and 0.00). |
| case1 / BG_00_TestImage2 | 14 | 13 | 0 | 1 | 92.9% | REVIEW | Detector misses the anomaly. A bolt is present but displaced; this is a position error, not a missing part. |
| case1 / BG_00_TestImage3 | 14 | 13 | 0 | 1 | 92.9% | REVIEW | Detector misses the anomaly. A bolt head is scribbled over; the outline still matches. |
| case2 / BG_00 | 8 | 6 | 2 | 0 | 75.0% | FAIL | Agrees. Bolts_M8_2 and Bolts_M8_1 show empty holes. Scores 0.58 and 0.63. |

Hidden parts (not visible from this camera angle) are excluded from the count:
18 in case1, 24 in case2. They are not reported as missing.

## What the numbers do and do not show
- Part-removal cases (TestImage, case2): 4 removed parts, 4 flagged MISSING, no false MISSING on the other parts of those images.
- Two tamper cases (TestImage2, TestImage3) are NOT detected. The REVIEW verdict on them comes
  only from the thin-sliver rule on part 27, which also fires on the untouched baseline. It must not be read as detection.
- Detection rate on the provided samples is 2 of 4 anomalous images (the two with removed parts). That is not an accuracy estimate.

## Threshold calibration
The PRESENT and MISSING thresholds were chosen from the gap between the lowest score of a
visibly present part (0.77) and the highest score of a visibly absent part (0.63) on these samples.
The margin is narrow (0.63 for case2 part 31 against the 0.65 line), so the thresholds are
sample calibration only and would need re-checking on new data. The dashboard exposes both as sliders.

## Rejected approaches
- Colour-deviation cue: gave 40+ dLab on correctly present inner bolts (16, 32), so it would cause false alarms.
- Offset check as a decision signal: too noisy, so offset is shown for information only.

## Known limitations
- Displaced, rotated or defaced-but-present parts can pass (TestImage2, TestImage3).
- Peer normalisation assumes most parts of each type are present.
- Thin slivers on the object edge are capped at REVIEW.
- Occluded parts cannot be judged and are excluded.
- Thresholds are calibrated on five images only.
