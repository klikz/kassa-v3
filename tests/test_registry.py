"""Model versiyalari: qo'shish, faollashtirish (yomonroq bo'lsa rad), orqaga qaytarish."""

import pytest

from app.vision import registry as r


def test_registry_flow(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "MODELS_DIR", tmp_path)
    (tmp_path / "reid_a.onnx").write_bytes(b"a")
    (tmp_path / "reid_b.onnx").write_bytes(b"b")
    (tmp_path / "reid_c.onnx").write_bytes(b"c")
    reg = {}
    assert r.active_file("detector", reg).name == r.DEFAULTS["detector"]
    reg = r.add("reid", tmp_path / "reid_a.onnx", {"rank1": 0.80}, "boshlang'ich", reg=reg)
    reg, _ = r.activate("reid", "reid_a.onnx", reg=reg)
    reg = r.add("reid", tmp_path / "reid_b.onnx", {"rank1": 0.75}, reg=reg)
    with pytest.raises(ValueError, match="rank1"):
        r.activate("reid", "reid_b.onnx", reg=reg)  # yomonroq
    reg = r.add("reid", tmp_path / "reid_c.onnx", {"rank1": 0.86}, reg=reg)
    reg, msg = r.activate("reid", "reid_c.onnx", reg=reg)
    assert "0.8 -> 0.86" in msg and r.active_file("reid", reg).name == "reid_c.onnx"
    v = r.active_versions(reg)["reid"]
    assert v.startswith("reid_c.onnx@") and len(v.split("@")[1]) == 12
    reg = r.rollback("reid", reg)
    assert r.active_file("reid", reg).name == "reid_a.onnx"
    reg, _ = r.activate("reid", "reid_b.onnx", force=True, reg=reg)
    assert r.active_file("reid", reg).name == "reid_b.onnx"
    r.save(reg, tmp_path / "registry.json")
    assert r.load(tmp_path / "registry.json")["reid"]["active"] == "reid_b.onnx"
    outside = tmp_path.parent / "tashqarida.onnx"
    outside.write_bytes(b"x")
    with pytest.raises(ValueError):
        r.add("reid", outside, reg=reg)  # models papkasidan tashqarida
