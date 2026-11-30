"""Re-ID qo'shimcha o'qitish (T5.4): o'z kameralarimiz (umumiy <-> kassa) juftliklarida.

Asosiy re-ID modeli (Youtu, ONNX) o'zgarmaydi; uning markazlangan vektori ustiga kichik
proyeksiya (adapter) o'qitiladi: kameralar orasidagi farq (burchak, yorug'lik) kamayadi, bir
odam vektorlari yaqinlashadi. Ma'lumot: bazadagi kiyim namunalari, bir sessiya = bir odam
(`tools.build_datasets reid` -> `data/datasets/reid.npz`).

    python -m train.reid_adapter --epochs 60 [--register]
    python -m train.reid_adapter --synthetic 300                 # quvurni sinash

Baholash test to'plamida: so'rov - umumiy kamera namunalari, galereya - kassa kameralari.
Rank-1, mAP va to'g'ri bog'lanish ulushi (chegara val to'plamida tanlanadi; maqsad >= 85%),
adaptersiz (asosiy model) natija bilan yonma-yon.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from app.logic.trainmetrics import best_link_threshold, reid_metrics
from train.common import check_onnx, data_dir, device, export_onnx, finish, seed_all


class Adapter(nn.Module):
    """y = normallash(x + MLP(x)) ning proyeksiyasi; boshida deyarli aynan (x)."""

    def __init__(self, dim: int, out: int | None = None, hidden: int = 512):
        super().__init__()
        out = out or dim
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.proj = nn.Linear(dim, out, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(out, dim))

    def forward(self, x):
        return self.proj(x + self.mlp(x))


def l2(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def make_synthetic(n_people: int, dim: int = 768, seed: int = 0) -> dict[str, np.ndarray]:
    """Kamera siljishi bor soxta vektorlar: har kamerada o'z "shovqin" yo'nalishlari (burchak,
    yorug'lik) katta, odamni ajratuvchi farq kichik; adapter shovqin yo'nalishlarini so'ndirishi
    kerak."""
    rng = np.random.default_rng(seed)
    ids = rng.normal(0, 0.3, (n_people, dim))
    cam_bias = {"general": rng.normal(0, 0.5, dim), "cashier": rng.normal(0, 0.5, dim)}
    nuis = {c: np.linalg.qr(rng.normal(0, 1, (dim, 24)))[0] for c in cam_bias}
    vec, sess, cam, role = [], [], [], []
    for p in range(n_people):
        cams = ["general", "cashier"] if p % 3 else ["general"]  # ba'zilari kassaga kelmaydi
        for c in cams:
            for _ in range(int(rng.integers(2, 5))):
                v = ids[p] + cam_bias[c] + nuis[c] @ rng.normal(0, 6.0, 24)
                vec.append(v + rng.normal(0, 0.2, dim))
                sess.append(p)
                cam.append(f"cam-{c}")
                role.append(c)
    split = np.array(["train" if s % 10 < 7 else "val" if s % 10 < 9 else "test" for s in sess])
    return {
        "vectors": l2(np.array(vec, np.float32)),
        "session": np.array(sess),
        "camera": np.array(cam),
        "role": np.array(role),
        "split": split,
    }


def supcon(emb: torch.Tensor, labels: torch.Tensor, tau: float = 0.1) -> torch.Tensor:
    """Supervised contrastive: bir odam namunalari yaqin, boshqalar uzoq (qulashga chidamli)."""
    sim = emb @ emb.T / tau
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    sim = sim.masked_fill(eye, -1e9)
    pos = (labels[:, None] == labels[None, :]) & ~eye
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    n = pos.sum(1)
    valid = n > 0
    return (-(logp * pos).sum(1)[valid] / n[valid]).mean()


def split_qg(z: dict[str, np.ndarray], mask: np.ndarray):
    """So'rov: umumiy kamera, galereya: kassa kameralari (kassir/mijoz)."""
    q = mask & (z["role"] == "general")
    g = mask & (z["role"] != "general")
    return q, g


def evaluate(fn, z, mask, thr=None) -> dict:
    q, g = split_qg(z, mask)
    v = fn(z["vectors"])
    return reid_metrics(v[q], z["session"][q], v[g], z["session"][g], thr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--people", type=int, default=16, help="paketdagi odamlar (P)")
    ap.add_argument("--per", type=int, default=4, help="har odamdan namuna (K)")
    ap.add_argument("--tau", type=float, default=0.1, help="contrastive harorati")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--register", action="store_true")
    args = ap.parse_args()
    seed_all(0)
    if args.synthetic:
        import tempfile

        z = make_synthetic(args.synthetic)
        args.out = args.out or Path(tempfile.mkdtemp(prefix="kassa_reid_")) / "reid_adapter.onnx"
    else:
        zf = np.load(args.data or data_dir() / "datasets" / "reid.npz")
        z = {k: zf[k] for k in ("vectors", "session", "camera", "role", "split")}
    tr = z["split"] == "train"
    va = z["split"] == "val"
    te = z["split"] == "test"
    print(
        {
            "train": int(tr.sum()),
            "val": int(va.sum()),
            "test": int(te.sum()),
            "sessiyalar": len(set(z["session"].tolist())),
        }
    )
    dev = device()
    x = torch.from_numpy(z["vectors"].astype(np.float32)).to(dev)
    sess = z["session"]
    # o'qitishda kamida 2 namunali sessiyalar (afzali ikki kamerada ko'ringanlar)
    by_s: dict[int, np.ndarray] = {}
    for s in np.unique(sess[tr]):
        idx = np.nonzero(tr & (sess == s))[0]
        if len(idx) >= 2:
            by_s[int(s)] = idx
    if len(by_s) < 4:
        raise SystemExit("O'qitish uchun sessiyalar kam (kamida 4 ta, har birida 2+ namuna)")
    model = Adapter(x.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    keys = list(by_s)
    rng = np.random.default_rng(0)

    def embed(v: np.ndarray) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            e = F.normalize(model(torch.from_numpy(v.astype(np.float32)).to(dev)), dim=1)
        return e.cpu().numpy()

    base = evaluate(lambda v: v, z, va)
    print(f"asosiy model (val): rank1 {base['rank1']}, mAP {base['map']}")
    best, best_state = -1.0, None
    iters = max(1, len(keys) // args.people)
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for _ in range(iters):
            pick = rng.choice(keys, size=min(args.people, len(keys)), replace=False)
            idx = np.concatenate(
                [rng.choice(by_s[s], size=args.per, replace=len(by_s[s]) < args.per) for s in pick]
            )
            emb = F.normalize(model(x[idx]), dim=1)
            labels = torch.from_numpy(sess[idx]).to(dev)
            loss = supcon(emb, labels, args.tau)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
        m = evaluate(embed, z, va)
        if (ep + 1) % max(1, args.epochs // 10) == 0:
            print(
                f"davr {ep + 1}/{args.epochs}: loss {tot / iters:.3f}, val rank1 {m['rank1']}, "
                f"mAP {m['map']}"
            )
        score = m["rank1"] + m["map"]
        if score > best:
            best, best_state = score, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    # bog'lanish chegarasi val to'plamida
    qv, gv = split_qg(z, va)
    ev = embed(z["vectors"])
    thr, _ = best_link_threshold(ev[qv], sess[qv], ev[gv], sess[gv])
    qb, gb = split_qg(z, va)
    thr_base, _ = best_link_threshold(z["vectors"][qb], sess[qb], z["vectors"][gb], sess[gb])
    test_mask = te if te.any() else va
    res = evaluate(embed, z, test_mask, thr)
    res_base = evaluate(lambda v: v, z, test_mask, thr_base)
    print(f"test: asosiy {res_base}\n      adapter {res}\n      chegara {thr}")
    out = args.out or Path(__file__).resolve().parents[1] / "models" / (
        f"reid_adapter_{datetime.now():%Y%m%d_%H%M}.onnx"
    )
    model.eval().cpu()
    x0 = torch.from_numpy(z["vectors"][:4].astype(np.float32))
    with torch.no_grad():
        ref = model(x0).numpy()
    export_onnx(model, (x0,), out, ["x"], ["y"], {"link_threshold": thr, "dim": x0.shape[1]})
    check_onnx(out, {"x": x0.numpy()}, [ref])
    metrics = {
        "rank1": res["rank1"],
        "map": res["map"],
        "link_acc": res["link_acc"],
        "base_rank1": res_base["rank1"],
        "base_link_acc": res_base["link_acc"],
    }
    finish(
        "reid_adapter",
        out,
        metrics,
        {
            "link_threshold": thr,
            "base_link_threshold": thr_base,
            "test": res,
            "base_test": res_base,
        },
        args.register and not args.synthetic,
        "umumiy <-> kassa juftliklarida",
    )


if __name__ == "__main__":
    main()
