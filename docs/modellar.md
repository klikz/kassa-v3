# Modellar: tanlangan va nomzodlar (T3.7)

Talab: faqat ruxsat beruvchi litsenziya (Apache-2.0, MIT, BSD). AGPL va tijoratsiz litsenziyali
modellar ishlatilmaydi. Tezlik: [modellar-tezlik.md](modellar-tezlik.md) (`tools/benchmark.py`).
Aniqlik solishtiruvi belgilangan test to'plamida (T5.1) o'tkaziladi; yangi model `tools.models`
orqali ko'rsatkichi bilan qo'shiladi va faqat yomon bo'lmasa faollashadi (T5.6).

## Hozir ishlatilayotgan
| Vazifa | Model | Litsenziya | Manba | Izoh |
|---|---|---|---|---|
| Odam detektori | YOLOX-X Human-Art | Apache-2.0 | OpenMMLab (mmpose rtmposev1) | NMS dan oldin kesilgan, paket dinamik |
| Tana nuqtalari | RTMPose-x body7 384x288 | Apache-2.0 | OpenMMLab | 17 nuqta |
| Yuz aniqlash | YuNet 2023mar | Apache-2.0 (OpenCV Zoo) | opencv_zoo | CPU |
| Yuz vektori | SFace 2021dec | Apache-2.0 (OpenCV Zoo) | opencv_zoo | CPU |
| Yuz vektori (2-model) | AuraFace-v1 `glintr100` (ResNet100) | Apache-2.0 | huggingface.co/fal/AuraFace-v1 | GPU, ~5 ms/yuz; SFace bilan o'rtacha |
| Kiyim (re-ID) | Youtu ReID 2021nov | Apache-2.0 (OpenCV Zoo) | opencv_zoo | 768 o'lcham, markazlash bilan |

## Nomzodlar (solishtirish uchun)
| Vazifa | Model | Litsenziya | Holat |
|---|---|---|---|
| Odam detektori | RTMDet-l/x | Apache-2.0 | ONNX eksport kerak (tayyor faqat nano) |
| Odam detektori | D-FINE | Apache-2.0 | yuklab olinmagan |
| Odam detektori | RT-DETRv2 | Apache-2.0 | yuklab olinmagan |
| Odam detektori | RF-DETR (base/large) | Apache-2.0 (ba'zi variantlari boshqa litsenziyada — tekshirish kerak) | yuklab olinmagan |
| Poza (bitta bosqich) | RTMO | Apache-2.0 | yuklab olinmagan |
| Barmoq nuqtalari | RTMW (133 nuqta) | Apache-2.0 | yuklab olinmagan; qo'l harakati (T5.3) uchun |
| Re-ID | OSNet (torchreid) | kod MIT; o'qitilgan vaznlar ma'lumot to'plami shartlariga bog'liq — tekshirish kerak | tayyor ONNX topilmadi |
| Re-ID | OpenVINO person-reidentification-retail | Apache-2.0 | faqat OpenVINO IR formatida |

## Ishlatilmaydi
| Model | Sabab |
|---|---|
| YOLOv5/v8/v11 (Ultralytics) | AGPL-3.0 |
| InsightFace (ArcFace, SCRFD vaznlari) | tijoratsiz (faqat tadqiqot) |

Yuklab olish uchun ruxsat kerak: nomzodni tanlab, manba va hajmini ko'rsatib so'raladi. Keyin
`tools/prepare_models.py` ga sha256 bilan qo'shiladi va `tools/benchmark.py` da o'lchanadi.

## Yuz modellari o'lchovi (2026-11-30)
282 saqlangan yuz rasmi, 11 shaxs; begonalarning 0.1% i o'tadigan chegarada o'z odamini tanish:

| Rasm | SFace | AuraFace | Birga |
|---|---|---|---|
| asl | 93.4% | 93.8% | 96.0% |
| 32 px | 92.3% | 90.8% | 92.7% |
| harakatdan xira | 73.3% | 31.5% | 74.4% |

Yolg'iz AuraFace almashtirishga arzimaydi, birgalikda ishlatiladi (`/settings` da o'chirish mumkin).
Cheklov: belgilar SFace qarorlaridan, ma'lumot kichik, chegara shu ma'lumotda tanlangan, qiyin
sharoit sun'iy. Qayta o'lchash: `uv run python -m tools.face_audit`.
