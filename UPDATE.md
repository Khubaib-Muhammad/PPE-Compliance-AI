# PPE Compliance AI — cloud video playback upgrade

Replace only `dashboard/app.py` and `packages.txt` in the existing GitHub submission repository. Keep the existing `requirements.txt`, project modules, artifacts, and Streamlit Secrets intact.

1. Extract this ZIP into the root of the submission repository, allowing the two files to be replaced.
2. In PowerShell at the repository root:
   ```powershell
   git status --short
   python -m py_compile dashboard/app.py
   git add dashboard/app.py packages.txt
   git diff --cached --stat
   git commit -m "Add full clip processing and native annotated video playback"
   git push origin main
   ```
3. Allow Streamlit Cloud to rebuild with FFmpeg (added in packages.txt). Reboot the app if necessary.
4. Use the monitoring page and upload an authorized clip. Choose YOLO11n optimized 480 and Original for the first test. Choose Video with tracking boxes only if displaying source pixels is permitted.
5. Select a processing mode and start live tracking. The processed video appears in the Monitoring tab with native playback and MP4 download.

For the 760-frame, 29.97 FPS clip:
- Fast: stride 10, 76 inferred images, cap 120.
- Balanced: stride 3, 254 inferred images, cap 300.
- Full quality: stride 1, 760 inferred images, YOLO cloud cap 1,000.
- Custom: explicit stride and cap; optional automatic stride adjustment.

Fast and Balanced can increase the stride for longer clips to fit their frame caps. They skip inference on unsampled frames. Sampled playback follows source timing, but motion may appear less smooth. Full quality processes every decoded frame only if it finishes within the budget. YOLO cloud time budget is approximately 300 seconds after initialization; RT-DETR has a cap of 300 samples and approximately 180 seconds. These are application limits, not hosting guarantees. Cloud may interrupt a longer run. The UI reports partial runs. RT-DETR remains enabled only if the administrator sets PPE_ENABLE_RTDETR = true in Streamlit Secrets.

MP4 is silent H.264, contains the rendered tracking overlays and follows the sampled timeline. Default cloud output is pixel-free. Authorized source-pixel display exports recognizable footage, not anonymized video. The original upload temp file and intermediate MP4 are removed; output bytes remain session-local until cleared or the run is replaced. A 48 MiB output cap and fallback to schematic replay avoid keeping oversized videos in session memory. Use the Clear processed video / results button when finished; it is not a guarantee of deletion from the client or hosting platform.

No training, checkpoint, metrics, model selection, privacy-alert schema, or showcase page has been modified. Python syntax, sampling math, synthetic-video H.264 encoding, and mocked tracking-loop completion/limits were tested. Real checkpoint inference, cloud deployment and browser playback still need a smoke test on your app.
