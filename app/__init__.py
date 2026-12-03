"""kassa-v3.

Hisob-kitob kutubxonalari standart bo'yicha har amal uchun barcha 32 yadroda oqim ochadi, oqimlar
ishdan keyin ham aylanib kutadi. Bizning amallar kichik (kichik matritsalar, bitta kadr):
- OpenBLAS (numpy): 0.25 yadrolik ish ~24 yadroni band qilardi, 1 oqim yetadi;
- OpenCV: NV12 -> BGR aylantirish 32 oqimda 33%, 4 oqimda 5% CPU (o'lchov: 2026-12-03).
numpy va cv2 import qilinishidan oldin o'rnatilishi kerak, shuning uchun paket boshida.
Muhitda berilgan qiymat ustun.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "4")
