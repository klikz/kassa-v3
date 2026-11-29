# Modellar tezligi (2026-11-29 18:42)

GPU: NVIDIA GeForce RTX 4090, ONNX Runtime + TensorRT FP16 (yuz modellari OpenCV, CPU). `tools/benchmark.py` bilan o'lchangan, kadr 1920x1080.

| Model | Paket | ms/chaqiriq | ms/birlik |
|---|---|---|---|
| det_yolox_x_humanart_dyn | 1 | 5.1 | 5.14 |
| det_yolox_x_humanart_dyn | 3 | 9.2 | 3.07 |
| det_yolox_x_humanart_dyn | 8 | 24.4 | 3.05 |
| pose_rtmpose_x_body7_384x288 | 1 odam | 3.3 | 3.25 |
| pose_rtmpose_x_body7_384x288 | 8 odam | 14.1 | 1.76 |
| pose_rtmpose_x_body7_384x288 | 32 odam | 52.3 | 1.63 |
| reid_youtu_2021nov | 1 kesma | 1.1 | 1.05 |
| reid_youtu_2021nov | 16 kesma | 8.3 | 0.52 |
| reid_youtu_2021nov | 32 kesma | 16.6 | 0.52 |
| face_yunet_2023mar (CPU) | 320 px | 1.0 | 1.01 |
| face_sface_2021dec (CPU) | 1 yuz | 2.0 | 1.96 |
