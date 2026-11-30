"""O'qitish skriptlari (T5.2-T5.4). Faqat o'qitish muhitida (`deploy/train_env.sh`): torch kerak.

    deploy/train_env.sh                                   # bir marta
    ~/.local/share/kassa-train/bin/python -m train.hand_action --epochs 40
    ~/.local/share/kassa-train/bin/python -m train.money_det \
        --export data/labeling/money/export.json
    ~/.local/share/kassa-train/bin/python -m train.reid_adapter

Har skript qotirilgan test to'plamida ko'rsatkichlarni hisoblaydi, ONNX ga eksport qiladi va
`--register` bilan model reyestriga qo'shadi (`tools.models activate` bilan faollashtiriladi).
"""
