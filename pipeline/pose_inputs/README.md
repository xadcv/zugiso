# Zug facade pilot: inputs for the Street View pose test

Copies of working files from pipeline/.work/facades/ (gitignored). Copy them back before running any script:

    cp pipeline/pose_inputs/* pipeline/.work/facades/

Run scripts from /workspace/zugiso/pipeline with uv run --no-project python -I.

| File | Content |
|---|---|
| pilot.json | 289 pilot building records (EGID or b-key, index) |
| faces.json | 893 outward faces: midpoint, normal, length, zmin, zmax, building index |
| mly_keys.txt | 243 building keys with Mapillary photos |
| mly_index2.json | 2831 Mapillary images: camera parameters, SfM heading (ccompass), GPS heading (compass; 0 or 4294967295 = missing), SfM position (clat, clon) |
| views_lens.json | 679 lens-corrected views for 235 buildings (photo id, face index, theta, half-FOV) |
| target_check.json | Hand identity answers for 30 photos (yes, no, unsure) |
| lens_report.md | Geometry check result and decisions |
| s8_mly_params.py | Mapillary quadrant-split index query |
| s9_lens_select.py | Lens-aware view selection |
| s9_lens_dl.py | Photo download for new view IDs |
| s9_lens_sheets.py | Contact sheets with per-photo lens projection |

Not included: bldg.npz (36 MB building mesh) and photo files in .raw/photos/.
