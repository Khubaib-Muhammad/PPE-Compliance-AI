# Baseline architecture comparison
Validation only; no independent test or deployment claim.

Provisional candidate: YOLO11n.
E02 minus E01 mAP50–95: +1.150 pp.

## Overall metrics

experiment     model  images  instances  precision   recall    mAP50  mAP50_95  f1_from_macro_p_r  macro_class_f1
       E01   YOLO11n     150        678   0.959500 0.944603 0.951898  0.805574           0.951993        0.951916
       E02 RT-DETR-L     150        678   0.954765 0.933765 0.941287  0.817075           0.944148        0.944115

## Efficiency

experiment     model  fused_parameters_reported  fused_gflops_reported  best_checkpoint_mib  training_wall_minutes  epochs_completed      gpu  gpu_mean_ms  gpu_p95_ms   gpu_fps
       E01   YOLO11n                    2598023                    6.4             5.235376              17.364587                95 Tesla T4    17.447231   21.971777 57.315686
       E02 RT-DETR-L                   31994015                  105.4            63.171811             273.091822                90 Tesla T4    75.290875   78.857030 13.281822

## Limitations
- Single seed; training settings differ; validation only; restricted filename group distribution.
- Recorded fingerprints compared; E02 ZIP origin hash not supplied.
- Fused complexity values transcribed from logs.
- GPU timing excludes decoding, tracking and alerts.

Next: class imbalance and small-object experiments on train/val; collect independent local labels; freeze model before held-out test.