# PPE-Compliance-AI

**Vision-based construction-site PPE monitoring | AIC-304 Computer Vision — Complex Computing Problem (CCP)**

A five-class computer vision research prototype that detects workers and personal protective equipment (PPE), associates PPE with individual workers, tracks them across video frames and identifies persistent potential violations inside a configurable danger zone. An interactive Streamlit dashboard presents the complete experimental workflow and supports live testing with trained YOLO11n and RT-DETR-L detectors.

**Student:** Khubaib Muhammad (01-136232-023) 
**Student:** Kashan Maqsood (01-136232-022) 
**Programme:** BS Artificial Intelligence, Semester 7 — Bahria University Islamabad

> **Research prototype, not a safety-certified system.** Detection results and potential alerts require human review. Unknown PPE status is not evidence of compliance or a confirmed violation. The recorded clip has no independent event or tracking ground truth.

## Contents

- [System architecture](#system-architecture)
- [Dataset](#dataset)
- [Training experiments](#training-experiments)
- [Evaluation results](#evaluation-results)
- [Tracking, zones and privacy](#tracking-zones-and-privacy)
- [CPU optimization and robustness](#cpu-optimization-and-robustness)
- [Interactive dashboard](#interactive-dashboard)
- [Installation and demonstration](#installation-and-demonstration)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Repository structure](#repository-structure)
- [Limitations and future work](#limitations-and-future-work)
- [Data, attribution and responsible use](#data-attribution-and-responsible-use)

## System architecture

```mermaid
flowchart TD
    A[Input video or frames] --> B[Optional synthetic environmental distortion]
    B --> C[YOLO11n or RT-DETR-L detector]
    C --> D[Person-only ByteTrack]
    C --> E[Anatomical PPE association]
    D --> E
    E --> F[Worker compliance state]
    F --> G[Polygon danger-zone membership]
    G --> H[Temporal persistence rule]
    H --> I[Potential violation alerts]
    F --> J[Interactive live dashboard]
    I --> J
    I --> K[Minimal pseudonymous alert CSV]
```

The detector produces person and PPE bounding boxes. ByteTrack maintains frame-to-frame person IDs; anatomical association uses PPE geometry and overlap to assign equipment evidence to workers. The compliance states are **compliant**, **non-compliant** and **unknown**. Explicit missing-equipment evidence, rather than a failure to detect a helmet or vest, supports non-compliance. Zone membership is evaluated at the bottom center of each person box. Continuous in-zone evidence must satisfy the persistence rule before a potential alert is generated.

## Dataset

The project uses the public **Ultralytics Construction-PPE** dataset. The downloaded archive and its provenance were recorded in `results/dataset/acquisition_metadata.json`; source archive: [Construction-PPE ZIP](https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip).

| Dataset audit | Recorded result |
|---|---:|
| Images | 1,000 |
| Original classes | 12 |
| Original annotation rows | 14,863 |
| Selected target annotations | 7,215 |
| Annotations outside project scope | 7,648 |
| Images without target annotations, retained as background | 8 |
| Invalid annotation/image issues found | 0 |
| Exact duplicate groups found | 0 |

The five target classes are remapped to contiguous IDs:

| ID | Class | Train boxes | Validation boxes | Test boxes | Total |
|---:|---|---:|---:|---:|---:|
| 0 | person | 1,979 | 230 | 234 | 2,443 |
| 1 | helmet | 1,270 | 153 | 153 | 1,576 |
| 2 | no_helmet | 671 | 71 | 71 | 813 |
| 3 | vest | 1,498 | 159 | 159 | 1,816 |
| 4 | no_vest | 435 | 65 | 67 | 567 |
| | **Total** | **5,853** | **678** | **684** | **7,215** |

### Data preparation and leakage screening

A reproducible group-aware split (seed 42) contains **700 training, 150 validation and 150 hold-out test images**. All 293 source-prefixed images were assigned to training, as were the eight background images. Validation and test therefore contain only Ultralytics-prefixed images; filenames alone do not establish provenance or scene independence.

Perceptual-hash screening examined 499,500 pairs and flagged 17 candidates. Visual review classified four as same-scene, seven as different and six as uncertain. Related/uncertain groups were kept together during splitting. No exact-hash or recorded group leakage was found; undetected scene overlap remains possible. The test set was excluded from Kaggle training packages and used only after freezing the deployment selection.

Key dataset evidence: `results/dataset/` (audit, EDA, class counts, split manifest, hash review and preparation summaries) and `visualizations/dataset/`.

## Training experiments

Training used pretrained detectors on Kaggle Tesla T4 hardware. Four experiments evaluated architecture, minority-class sampling and higher resolution. All used the same 150-image validation split; E03 changed training exposure counts only.

| ID | Model | Input size | Training samples / exposures | Investigation |
|---|---|---:|---:|---|
| E01 | YOLO11n | 640 | 700 | Lightweight CNN baseline |
| E02 | RT-DETR-L | 640 | 700 | Transformer-based detector |
| E03 | YOLO11n | 640 | 875 | Minority-class oversampling |
| E04 | YOLO11n | 960 | 700 | Higher-resolution input |

E01 used AdamW, initial learning rate 0.001, batch 16, up to 100 epochs, patience 20, mixed precision and seed 42. E02 used AdamW, initial learning rate 0.0001, batch 4, without AMP or deterministic mode. E03 followed the baseline training settings with 175 extra training-only exposures; E04 evaluated 960-pixel resolution. Actual run configuration, completed epochs, checkpoint hashes and training histories are retained in experiment artifacts.

The oversampling intervention increased no-helmet instances from 671 to 1,012 and no-vest instances from 435 to 662. It reduced the training max/min class-count ratio from 4.55 to 3.97 but did not improve the key validation recall gate. Extra exposures are repeats, not new independent images; this experiment is not compute-matched.

### Validation comparison

| Experiment | mAP50 (%) | mAP50–95 (%) |
|---|---:|---:|
| E01 — YOLO11n 640 | 95.19 | 80.56 |
| E02 — RT-DETR-L 640 | 94.13 | 81.71 |
| E03 — YOLO11n oversampling | 95.20 | 79.63 |
| E04 — YOLO11n 960 | 94.81 | 80.83 |

Selection used validation recall gates (person ≥ 90%, no-helmet ≥ 85%), proximity to best mAP50–95 and efficiency. E01 was selected as the deployment candidate because it met the recall gates and provided the better latency/complexity trade-off. E02 achieved higher mAP50–95 but was approximately 4.32× slower in the recorded T4 prediction benchmark. E03 failed the recall gates. E04's accuracy gain was marginal and its inference latency was higher. These are single-seed comparisons with differing training settings, not statistically significant claims.

Small/medium/large-object performance was additionally inspected using a custom area-conditioned AP diagnostic at a common 640-pixel reference. E04 improved small-object macro AP50–95 from 20.20% to 24.28%; only 22 small validation objects were available, so this is exploratory.

## Evaluation results

### Frozen deployment detector: YOLO11n PT480

The selected E01 checkpoint was run at 480-pixel resolution after CPU validation. Selection was frozen before accessing the final 150-image test partition.

| Held-out detector metric | Result |
|---|---:|
| Precision | 92.48% |
| Recall | 93.67% |
| mAP50 | 93.96% |
| mAP50–95 | 77.79% |
| Person recall | 93.59% |
| No-helmet recall | 88.71% |
| Test images / target instances | 150 / 684 |

Both recall gates passed. AP is a detector metric, not worker-level or event-level accuracy. Reported precision and recall are at the metric-selected operating point of the validator. The test partition has restricted filename-group distribution.

Evidence: `results/detection/final_evaluation/final_evaluation_summary.json`, `heldout_test_per_class.csv` and `results/detection/final_comparison/`.

## Tracking, zones and privacy

Three association methods (IoA, center containment and anatomical geometry) were compared. On 56 AI-assisted visual-review rows across 20 images, 54 had resolved owner assignments and two were uncertain; all three methods agreed with the resolved references (54/54). This is not independently verified human ground truth and does not establish algorithmic superiority. Anatomical association was retained provisionally.

A 25.36-second, 1920×1080 construction video (760 frames, 29.97 FPS) was used for tracking diagnostics. At the 640-pixel baseline, 31 track IDs were generated and high-confidence person tracking coverage was 95.18%. Track IDs are not necessarily unique individuals; no ground-truth identity labels were available.

- **Danger zone:** configurable normalized polygon using person-box bottom-center membership.
- **Temporal rule:** a primary 1.0-second continuous explicit violation threshold; gaps, unknown states and outside-zone observations interrupt episodes.
- **Recorded result:** 27 candidate episodes, zero potential alerts at 1.0 seconds, and maximum elapsed evidence of 0.20 seconds for the illustrative zone on the baseline clip. An empty log is not proof of safety.
- **Privacy mode:** schematic output containing no original source pixels and session-local worker aliases; minimal alert CSV. Aliases and trajectories can remain linkable, so this is data minimization rather than guaranteed anonymity.

The dashboard also supports local source-pixel display for demonstration. Do not share identifiable footage or worker trajectories without permission.

## CPU optimization and robustness

Local environment: Windows 10, Intel Core i5-6440HQ (4 logical CPUs), approximately 16 GB RAM, Python 3.11.9, Ultralytics 8.4.245 and CPU-only PyTorch 2.16.0+cpu. Trained GPU checkpoints are used locally via PyTorch.

| Local CPU measurement | PT640 | PT480 |
|---|---:|---:|
| Validation mAP50–95 | 80.56% | 78.75% |
| Detector mean prediction time | 100.84 ms | 67.53 ms |
| Detector-only prediction FPS | 9.92 | 14.81 |
| Full recorded video pipeline FPS | 7.10 | 7.98 |

PT480 improved detector-only speed by approximately 1.49×, with a 1.81 percentage-point reduction in validation mAP50–95. The full-pipeline speed improved by approximately 1.12×. **The 10 FPS full-pipeline target was not reached.** Detector timing excludes video decoding, tracking, rendering and encoding; full-pipeline timing includes these stages. ONNX export/runtime benchmarking was skipped, and no OpenVINO or quantization gain is claimed.

Controlled validation-image corruption results for the frozen detector:

| Condition | mAP50–95 (%) | No-helmet recall (%) |
|---|---:|---:|
| Clean resized control | 78.89 | 84.51 |
| Dark (brightness × 0.55) | 78.50 | 87.32 |
| Gaussian blur (7×7, sigma 2) | 76.12 | 82.22 |
| Gaussian noise (std 12, seed 42) | 77.86 | 84.28 |

These are synthetic stress tests on the common resized validation control, not independent field robustness. Blur caused the largest recorded reduction in mAP50–95. The live dashboard also supports motion blur, combined corruption and adjustable intensity, which are exploratory video diagnostics rather than separately validated accuracy results.

## Interactive dashboard

The Streamlit interface provides seven pages:

1. **Overview** — system architecture, workflow and principal results.
2. **Dataset & EDA** — class counts, split distributions, annotation geometry, duplicate screening, imbalance and saved figures.
3. **Training experiments** — E01–E04 epoch curves, configurations, per-class validation and recorded plots.
4. **Detector evaluation** — comparison tables, class-wise metrics, size-conditioned diagnostics and final held-out results.
5. **Tracking & safety** — association, ByteTrack, danger-zone occupancy, temporal and privacy diagnostics.
6. **Optimization & robustness** — CPU performance and controlled degradation comparisons.
7. **Live monitoring** — continuous inference/playback, trained-model selection, adjustable synthetic distortions, compliance tracking and potential alerts.

Live detectors: YOLO11n optimized (480), YOLO11n baseline (640) and RT-DETR-L baseline (640). Environmental modes: original, low light, Gaussian blur, Gaussian noise, motion blur and combined corruption. Distortions are applied before detection; the source video is unchanged.

Saved replay shows previously recorded tracking, whereas live processing runs inference on newly decoded frames. RT-DETR-L is heavier than YOLO11n; use frame skipping when demonstrating on a CPU. Display speed is not guaranteed to match nominal video FPS.

## Installation and demonstration

### 1. Set up the local environment

Run from the project root in Windows PowerShell. On an existing working environment, do **not** recreate the virtual environment or reinstall dependencies unnecessarily.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements-local.txt
# If not already present in the captured environment:
python -m pip install streamlit lap
python -m pip check
```

The requirements snapshot should include the PyTorch CPU extra index and matching CPU wheels. Training used a separate Kaggle environment; see each experiment's `requirements-training.txt`.

### 2. Restore local artifacts

The repository intentionally excludes heavy checkpoints, private footage, datasets and runtime outputs. Restore authorized local copies as needed:

```text
results/detection/E01/best.pt
results/detection/E01/checkpoint_metadata.json
results/detection/E02/best.pt
results/detection/E02/checkpoint_metadata.json
results/optimization/selected_model.json
results/optimization/optimized_tracking/tracking_summary.json
results/optimization/optimized_tracking/worker_observations.csv
results/optimization/optimized_tracking/frame_metrics.csv
results/tracking/tracking_summary.json
results/detection/final_evaluation/final_evaluation_summary.json
assets/videos/construction_test_01.mp4
```

Extract the original training artifact bundles into their corresponding E01–E04 directories if available. Preserve checkpoint metadata and checksums. E01/E02 weights are needed for their respective live detectors; the local source video and tracking records are required for built-in/saved demonstrations. The showcase pages additionally read aggregate result tables and plots. Some optional figures may be absent.

### 3. Run the app

```powershell
python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

Open the displayed local URL. Select **Live monitoring → Run built-in video live** or **Upload a new video**, choose a model and condition, and click **Start live tracking**. Use a 1.0-second persistence threshold and frame stride 1 for the primary settings; use stride 3–5 for a faster demonstration with RT-DETR-L. Select pixel-free privacy view for sharing where possible.

### 4. Run the tests

```powershell
python -m unittest discover -s tests -v
python -m py_compile dashboard/app.py
```

The notebook-generated tests cover spatial association, tracking-adapter logic, polygon membership, temporal persistence and minimal alert export. Dashboard logic was checked separately with representative fixture data; actual model inference and UI should be smoke-tested on the intended machine.

## Reproducing the experiments

1. Run `scripts/download_dataset.py` to acquire the dataset, then `scripts/audit_dataset.py` to validate it.
2. Run notebooks 01–04 in order and preserve the verified split manifest.
3. Package only the training and validation partitions for Kaggle. Run notebooks 05 and 06, then compare baselines in 07.
4. Prepare the oversampling manifest (08), train E03 (09), and train E04 (10).
5. Extract the saved training artifacts into `results/detection/E01` through `E04`. Run 11–12 for selection and size diagnostics.
6. Run notebooks 13–17 for association, manual-reference evaluation, tracking, zone monitoring, temporal rules and privacy outputs, in order (including 13b after 13).
7. Run 18 to select the CPU candidate, 19 for the frozen held-out evaluation, and 19b for optimized pipeline benchmarking. Preserve the frozen checkpoint selection; do not tune against the held-out results.

Training is computationally expensive, especially RT-DETR-L. Use already verified artifacts for the demonstration instead of retraining.

## Repository structure

```text
PPE-Compliance-AI/
├── configs/                  # Original and processed dataset configurations
├── dashboard/
│   └── app.py                # Interactive project showcase and live monitoring
├── notebooks/                # Experimental notebooks, 01–19b
├── scripts/                  # Dataset acquisition and audit
├── src/
│   ├── association/          # Spatial PPE ownership
│   ├── tracking/             # Person-only ByteTrack adapter
│   ├── violations/           # Zone and temporal rules
│   └── privacy/              # Pseudonymous alert export
├── tests/                    # Unit tests
├── results/                  # Recorded aggregate summaries and experiment logs
├── visualizations/           # Approved charts and local review visualizations
├── data/                     # Local-only dataset (ignored)
├── models/                   # Local-only checkpoint storage (ignored)
├── assets/                   # Local-only input media (ignored)
├── outputs/                  # Local-only runtime outputs (ignored)
├── requirements-local.txt
├── .gitignore
└── README.md
```

## Limitations and future work

- Single-seed model experiments, different model/training compute budgets and restricted validation/test distribution.
- Hash screening reduces known overlap risk but does not prove scene independence.
- The local video is short and unlabelled. Worker identity accuracy, event recall/precision and false alerts per hour remain unmeasured.
- Illustrative zones are not physically calibrated. Occlusion, PPE ambiguity, missing detections and ID switches can interrupt evidence.
- Real-time 10 FPS full-pipeline target remains unmet on the recorded local hardware.
- Synthetic corruption tests do not guarantee generalization to real construction sites.
- Future work: independently annotated and permissioned site videos, stronger scene-disjoint evaluation, repeated-seed experiments, calibrated zones, validated event metrics, ONNX/OpenVINO CPU benchmarking and improved privacy review.

## Data, attribution and responsible use

Dataset: Ultralytics Construction-PPE. The upstream release notes and dataset license supplied with the archive identify CC BY 4.0; consult the original `LICENSE.txt` and `README.md` before redistribution. Preserve source attribution and indicate any label remapping or split modifications. The project uses Ultralytics, PyTorch, OpenCV, ByteTrack, NumPy, pandas, Matplotlib and Streamlit. Their respective licenses apply; this README does not grant a new license to third-party assets or the project code.

Do not commit personal footage, images of workers, identifiable review material, raw trajectories, API credentials or datasets/weights without appropriate rights. Keep private demonstration materials local. This project is intended for academic research and demonstration, not autonomous enforcement or safety certification.
