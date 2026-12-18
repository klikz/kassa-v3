"""E'tiborsiz joylar: ekran va aksdagi odamlar aniqlanmaydi, kamera salomatligi ularga qaramaydi."""

import cv2
import numpy as np

from app.logic.camhealth import CameraHealth
from app.logic.ignorezones import IgnoreMask, IgnoreZones
from tests.conftest import requires_db
from tests.test_camhealth import BASE, cfg, noisy, run

SHAPE = (1000, 2000, 3)  # h, w
TV = np.array([[0.5, 0.0], [1.0, 0.0], [1.0, 0.5], [0.5, 0.5]])  # o'ng yuqori chorak


def box(x1, y1, x2, y2, s=0.9):
    return [x1 * 2000, y1 * 1000, x2 * 2000, y2 * 1000, s]


def test_person_on_screen_is_dropped_real_person_in_front_kept():
    m = IgnoreMask([TV])
    on_screen = box(0.6, 0.1, 0.7, 0.4)  # ekrandagi odam: to'liq zonada
    in_front = box(0.6, 0.2, 0.7, 0.95)  # ekran oldida turgan odam: oyog'i zonadan tashqarida
    tall = box(0.6, 0.0, 0.7, 0.6)  # asosan zonada, lekin oyog'i tashqarida: haqiqiy odam
    elsewhere = box(0.1, 0.3, 0.2, 0.9)
    assert m.covered(on_screen, SHAPE) > 0.95 and m.foot_inside(on_screen, SHAPE)
    assert 0.3 < m.covered(in_front, SHAPE) < 0.5
    assert m.covered(tall, SHAPE) > 0.8 and not m.foot_inside(tall, SHAPE)
    assert m.covered(elsewhere, SHAPE) == 0.0
    dets = np.array([on_screen, in_front, tall, elsewhere], np.float32)
    kept = m.keep(dets, SHAPE)
    assert len(kept) == 3 and np.allclose(kept, dets[1:])


CASHIER_ZONE = np.array([[0.8547, 0.6563], [0.5736, 0.2501], [0.5963, 0.0018], [0.9866, 0.0002]])


def test_reflection_at_zone_edge_is_dropped_at_any_resolution_and_jitter():
    """Kassir kamerasi: shisha javon aksi zonaning ingichka pastki uchida; ramka 1-2 px
    siljisa ham (yoki kadr o'lchami o'zgarsa ham) olib tashlanishi kerak."""
    m = IgnoreMask([CASHIER_ZONE])
    for w, h in [(1280, 720), (2560, 1440), (2688, 1520)]:
        k = w / 1280
        for dx in (-3, 0, 3):
            for dy in (-3, 0, 3):
                b = np.array([1040 + dx, 365 + dy, 1085 + dx, 452 + dy], float) * k
                assert m.ignored(b, (h, w, 3)), (w, h, dx, dy)


def test_real_person_in_front_of_cashier_zone_is_kept():
    m = IgnoreMask([CASHIER_ZONE])
    person = np.array([1000, 250, 1080, 700], float)  # oyog'i polda, zonadan ancha pastda
    assert not m.ignored(person, (720, 1280, 3))


def test_zones_per_camera_and_counter():
    z = IgnoreZones(masks={"cam-a": IgnoreMask([TV])})
    dets = np.array([box(0.6, 0.1, 0.7, 0.4)], np.float32)
    assert len(z.filter("cam-a", dets, SHAPE)) == 0
    assert len(z.filter("cam-b", dets, SHAPE)) == 1  # boshqa kamerada zona yo'q
    assert len(z.filter("cam-a", np.zeros((0, 5), np.float32), SHAPE)) == 0
    assert z.dropped == 1


def test_moving_screen_does_not_hide_frozen_stream():
    """Qotgan oqimda ham ekrandagi tasvir o'zgarsa (kamera ekrani), qotish baribir aniqlanadi."""
    tv = np.array([[0.6, 0.0], [1.0, 0.0], [1.0, 0.4], [0.6, 0.4]])
    h, w = BASE.shape[:2]
    frozen = noisy(BASE)

    def frames(n):
        out = []
        for i in range(n):
            f = frozen.copy()
            cv2.rectangle(f, (int(0.62 * w) + 8 * i, 10), (int(0.62 * w) + 8 * i + 40, 90),
                          (255, 255, 255), -1)  # fmt: skip
            out.append(f)
        return out

    plain = CameraHealth("cam", cfg())
    run(plain, [noisy(BASE) for _ in range(4)])
    ch, _ = run(plain, frames(10), t0=2.0)
    assert "camera_frozen" not in [c.kind for c in ch]  # zonasiz: ekran "harakati" aldaydi
    masked = CameraHealth("cam", cfg())
    masked.set_ignore(IgnoreMask([tv]))
    run(masked, [noisy(BASE) for _ in range(4)])
    ch, _ = run(masked, frames(10), t0=2.0)
    assert ("camera_frozen", True) in [(c.kind, c.started) for c in ch]


def test_motion_reference_points_skip_ignored_area():
    tv = IgnoreMask([np.array([[0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]])])
    h = CameraHealth("cam", cfg())
    h.set_reference(BASE)
    h.set_ignore(tv)
    (ref,) = h.refs.values()
    xs = [k.pt[0] for k in ref.kp]
    assert xs and max(xs) < 0.5 * ref.width
    h.set_ignore(None)  # zona o'chirildi: nuqtalar butun kadrdan
    (ref,) = h.refs.values()
    assert max(k.pt[0] for k in ref.kp) > 0.5 * ref.width


@requires_db
def test_zones_from_panel_reach_vision(client):
    from app.storage.db import SessionLocal

    client.login("admin", "admin123")
    zones = [{"name": "Ekran", "purpose": "ignore", "kind": "polygon",
              "points": [[0.5, 0.0], [1.0, 0.0], [1.0, 0.5], [0.5, 0.5]]},
             {"name": "Kutish", "purpose": "waiting", "kind": "polygon",
              "points": [[0, 0], [0.2, 0], [0.2, 0.2]]}]  # fmt: skip
    assert client.put("/api/cameras/cam-k1-cashier/zones", json=zones).status_code == 200
    z = IgnoreZones(SessionLocal)
    z.reload(0.0)
    assert set(z.masks) == {"cam-k1-cashier"} and len(z.masks["cam-k1-cashier"].polygons) == 1
    assert len(z.filter("cam-k1-cashier", np.array([box(0.6, 0.1, 0.7, 0.4)], np.float32),
                        SHAPE)) == 0  # fmt: skip
