# Lens-corrected view selection: result

## Outcome

Geometry check on the first 10 sheets: not passed. Work stopped at the check. No sheets beyond the first 10 were built and no verdicts were extracted. `haiku.jsonl` is unchanged.

The red line lands on a building facade in most photos. The target building is not confirmed in any of the 10 sheets. In several photos the line falls on trees, a van, a church tower or the street. For Bootshaus FFZ (191775312) no photo shows the lake or the boathouse. The check cannot pass without target identity.

## Data

Mapillary index: 2831 images in the 300 m box, with quadrant split and no truncation. All images carry `camera_parameters`, computed heading and computed position. Camera types: perspective 2291, equirectangular 420, fisheye 120.

Heading source. Old selection used `compass_angle`. In the old selection 108 of 712 views (15%) had heading 0 or 4294967295. These are missing values, and the old code treated them as valid bearings. The new selection uses `computed_compass_angle`, which has no missing values. On images with valid compass, the perspective median absolute difference between the two sources is 33.0° (p90 112°). The two sources disagree too much to use either without a check.

Lens model. Perspective: half field of view = atan((w/2) / (f·max(w,h))), f from `camera_parameters[0]`. Fisheye: equidistant, half angle = (w/2) / (f·max(w,h)). Panoramas: 90° crop as before, ±30° limit. Frame limit for perspective and fisheye: |theta| ≤ 0.8 × half field of view.

## Selection, old versus new

| Metric | Old (fixed 65°, heading `compass`) | New (true lens, heading `ccompass`) |
|---|---|---|
| Buildings with a view | 243 | 235 (24 with fewer than 3 views) |
| Views | 712 | 679 |
| Unique photos | 353 | 353 (206 downloaded, 0 failures) |
| Distance, median / p90 (m) | 30.6 / — | 28.6 / 48.5 |
| Incidence, median / p90 (°) | 13.7 / — | 17.9 / 39.4 |
| |theta|, median / p90 (°) | — | 18.1 / 27.7 |
| Camera mix | perspective, panorama, fisheye | perspective 506, panorama 154, fisheye 19 |

Perspective half field of view across selected views: 49.9° to 105.2° (hfov), median 67.4°. Fisheye hfov: 130.7°.

## Files

- `s9_lens_select.py`: lens-aware selection.
- `views_lens.json`: 679 views.
- `lens_needed.json`: 206 IDs downloaded by `s9_lens_dl.py` (log `lens_dl.log`, ends "done").
- `s9_lens_sheets.py`: sheet builder with per-photo lens projection.
- `sheets_lens/`: 10 sheets (first 10 in sorted key order).

## Limitations

The target building is not visible in most selected photos at 27 to 57 m from the photographer. The bearing error of the SfM heading is unknown. The position error of the computed geometry (median 4 m, p90 17 m on used photos) remains. Zytturm (191781411) has no view.

## Decision needed

Options: (a) identify the target by hand on the 10 sheets to set the true pass rate, (b) test the heading source on a building whose footprint and photo are both confirmed, (c) accept the current selection with usable=false everywhere.
