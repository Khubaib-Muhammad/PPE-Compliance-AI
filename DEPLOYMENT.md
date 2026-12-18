# PPE-Compliance-AI: Streamlit Community Cloud

## Copy these files into your **submission repository** (the one linked to GitHub)

- `dashboard/app.py`: complete seven-page dashboard, cloud and local modes
- `requirements.txt`: Linux deployment dependencies under Python 3.11
- `packages.txt`: native Linux libraries for OpenCV
- `.streamlit/config.toml`: 40 MiB upload limit and disabled usage stats
- `scripts/upload_cloud_checkpoints.py`: optional helper for private model hosting

Do not copy weights, raw datasets or private footage into GitHub. The existing source modules and aggregate result artifacts in your GitHub repository remain necessary. Keep `requirements-local.txt` unchanged.

## 1. Upload model weights privately (no training required)

Use your **original project folder** (not the submission snapshot) as the source for two checkpoint files:

- `results/detection/E01/best.pt` → private Hugging Face file `E01-best.pt`
- `results/detection/E02/best.pt` → private Hugging Face file `E02-best.pt`

You can create a private model repository at https://huggingface.co/new and upload the renamed copies in Files and versions. Do not upload videos, datasets, or last.pt. Confirm that the trained weights may be shared with your examiner under the applicable model/framework licenses.

Or use the helper. In the activated local environment:
```powershell
python -m pip install huggingface_hub
hf auth login
# Sign in interactively using a write token (never paste it into chat or Git).
# Run the following from the GitHub-linked submission folder:
python scripts/upload_cloud_checkpoints.py --project "D:\sem7\PPE-Compliance-AI" --repo "YOUR_HF_USERNAME/ppe-compliance-ai-weights"
```

The helper verifies both SHA256 values before upload and refuses a public destination.

## 2. Update GitHub

From the submission repository, with the files copied:
```powershell
git status --short
python -m py_compile dashboard/app.py
git add -- dashboard/app.py requirements.txt packages.txt .streamlit/config.toml scripts/upload_cloud_checkpoints.py DEPLOYMENT.md
git diff --cached --stat
git commit -m "Add Streamlit Cloud deployment with verified private checkpoints"
git push origin main
```

Check that the current repository contains the recorded JSON files under results and the source modules under src. Weights and sensitive runtime records should remain ignored.

## 3. Configure Streamlit

Open https://share.streamlit.io/, connect your GitHub account, create a new app and select:

- Repository: `Khubaib-Muhammad/PPE-Compliance-AI`
- Branch: `main`
- Main file path: `dashboard/app.py`
- Advanced settings / Python version: **3.11**

For a private GitHub repository, authorize access when requested. Keep the app private; invite your examiner as a viewer.

Create a separate READ-only Hugging Face token at https://huggingface.co/settings/tokens with access to your private model repo. Enter this in **Advanced settings → Secrets** (not in Git or chat):

```toml
PPE_CLOUD_MODE = true
PPE_ENABLE_RTDETR = false
PPE_HF_REPO = "YOUR_HF_USERNAME/ppe-compliance-ai-weights"
PPE_HF_TOKEN = "YOUR_READ_ONLY_TOKEN"
```

Replace placeholder values yourself; do not publish your token. Deploy and inspect the logs. The six project-showcase pages do not need checkpoint downloads. The checkpoint downloads lazily on the first actual live run. Both detectors verify the original local SHA256 recorded in your GitHub artifact metadata.

## 4. Test live inference

Open Live monitoring; choose YOLO11n optimized (480), Original, 40 sampled frames, stride 3. Use a short authorized 720p clip below 40 MiB. Cloud uploads are transmitted to a remote server; no built-in local demos or raw tracking records are published. Pixel-free view is the default. The uploaded temporary file is deleted when processing ends; this is not a guarantee of platform-level deletion or anonymity.

After confirming YOLO works, optionally set `PPE_ENABLE_RTDETR = true` in Streamlit App settings → Secrets and restart/reload. Select RT-DETR-L, 10–20 frames, stride 5–10. Disable it if the resource limit is exceeded. Both live video modes use the existing association, tracking and rule logic.

Cloud inference has lower thread/frame/time limits and a 960 px input long-side cap before distortion. This is an exploratory cloud demonstration, not the original benchmark. The full project results remain visible as recorded. No claim of real-time FPS on the cloud is made.

## Troubleshooting

- Invalid dependency resolution: verify Python 3.11 and inspect the installer logs; the pinned CPU torch and torchvision versions match the locally tested environment, but Linux wheel installation must be confirmed by the cloud build.
- Missing checkpoint: confirm identical private Hub filenames, the read token's access, and the repo ID. The trained experiment metadata must remain in Git.
- Hash mismatch: re-upload the original best.pt, not a renamed last.pt or a modified export. Never bypass verification.
- Memory/time limit: keep RT-DETR disabled; shorter/smaller videos and fewer sampled frames help. Community Cloud capacity is not guaranteed.
- Missing plots: optional plots are not required for the showcase pages. Do not publish private source imagery to fix a missing plot.
