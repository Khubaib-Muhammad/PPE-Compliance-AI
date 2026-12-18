# Final detection development comparison
Validation only.
Preferred candidate: YOLO11n 640.

## Accuracy

experiment          model  imgsz  images  instances  precision   recall    mAP50  mAP50_95  f1_from_macro_p_r
       E01    YOLO11n 640    640     150        678   0.959500 0.944603 0.951898  0.805574           0.951993
       E02  RT-DETR-L 640    640     150        678   0.954765 0.933765 0.941287  0.817075           0.944148
       E03 YOLO11n OS 640    640     150        678   0.966901 0.932160 0.952019  0.796284           0.949212
       E04    YOLO11n 960    960     150        678   0.967416 0.941782 0.948133  0.808264           0.954427

## Efficiency

experiment          model  imgsz  fused_parameters_reported  reference_gflops_640_reported  native_gflops_estimate  checkpoint_mib  wall_minutes  epochs_completed      gpu  gpu_mean_ms  gpu_p95_ms   gpu_fps
       E01    YOLO11n 640    640                    2598023                            6.4                     6.4        5.235376     17.364587                95 Tesla T4    17.447231   21.971777 57.315686
       E02  RT-DETR-L 640    640                   31994015                          105.4                   105.4       63.171811    273.091822                90 Tesla T4    75.290875   78.857030 13.281822
       E03 YOLO11n OS 640    640                    2598023                            6.4                     6.4        5.233301     14.233888                63 Tesla T4    18.125968   22.497560 55.169467
       E04    YOLO11n 960    960                    2598023                            6.4                    14.4        5.274622     27.664468               100 Tesla T4    21.091226   25.573005 47.413080

## Limitations
- Single-seed and differing training configurations/updates.
- Native input resolution differs for E04.
- Reference GFLOPs transcribed; 960 GFLOPs estimated.
- Validation images from restricted filename group; not scene-independent proof.
- GPU benchmark excludes full pipeline; size-stratified recall/AP and real-world event metrics pending.