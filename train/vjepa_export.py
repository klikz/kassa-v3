"""V-JEPA 2.1 ViT-B tayanchini ONNX ga eksport qilish (muzlatilgan, o'qitilmaydi).

Alohida jarayonda ishlaydi: V-JEPA reposining paketi ham `app` deb nomlangan, shuning uchun loyiha
kodi import qilinmaydi. O'qitish muhitida (torch, timm, einops):

    git clone https://github.com/facebookresearch/vjepa2 ~/vjepa2
    curl -LO https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt
    cd ~/vjepa2 && PYTHONPATH=. python <kassa-v3>/train/vjepa_export.py \
        --checkpoint ~/vjepa2_1_vitb_dist_vitG_384.pt --out <kassa-v3>/models/handclip_backbone.onnx

Vazn litsenziyasi yuklashdan oldin tekshiriladi (repo MIT / Apache-2.0).
"""

import argparse

N_FRAMES, SIZE = 16, 256  # app/logic/handclip.py bilan bir xil


def main() -> None:
    import torch
    from app.vjepa_2_1.models import vision_transformer as vit

    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # src/hub/backbones.py dagi vjepa2_1_vit_base_384 bilan bir xil; hub dagi yuklash manzili
    # (localhost) ishlamaydi, shuning uchun vazn fayldan o'qiladi
    encoder = vit.vit_base(
        patch_size=16, img_size=(384, 384), num_frames=64, tubelet_size=2, use_sdpa=True,
        use_SiLU=False, wide_SiLU=True, uniform_power=False, use_rope=True,
        img_temporal_dim_size=1, interpolate_rope=True,
    )  # fmt: skip
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["ema_encoder"]
    state = {k.replace("module.", "").replace("backbone.", ""): v for k, v in state.items()}
    got = encoder.load_state_dict(state, strict=False)
    if len(got.missing_keys) > 5:
        raise SystemExit(f"vazn mos emas: {len(got.missing_keys)} kalit yo'q")

    class Tokens(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            out = self.net(x)
            return out[-1] if isinstance(out, (list, tuple)) else out

    net = Tokens(encoder).eval()
    x = torch.randn(1, 3, N_FRAMES, SIZE, SIZE)
    with torch.no_grad():
        y = net(x)
        torch.onnx.export(net, (x,), args.out, input_names=["clip"], output_names=["tokens"],
                          opset_version=17, dynamo=False)  # fmt: skip

    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    diff = float(np.abs(sess.run(None, {"clip": x.numpy()})[0] - y.numpy()).max())
    print(f"tayyor: {args.out}, tokenlar {tuple(y.shape)}, eng katta farq {diff:.5f}")
    if diff > 1e-2:
        raise SystemExit("ONNX natijasi PyTorch bilan mos emas")


if __name__ == "__main__":
    main()
