"""The desk watch: cells of the desk whose look changed against what the desk looked like, and cells under hands."""

import cv2
import numpy as np

from app.desk.desk_watch import DeskWatch

DESK = [(100, 100), (540, 100), (540, 300), (100, 300)]


def desk_frame(brightness: int = 0, thing: bool = False) -> np.ndarray:
    texture = np.random.default_rng(3).integers(60, 180, (360, 640), dtype=np.uint8)
    texture = cv2.GaussianBlur(texture, (5, 5), 0)
    frame = cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR).astype(np.int16) + brightness
    if thing:
        block = np.indices((40, 60)).sum(axis=0) % 8 < 4
        frame[180:220, 300:360] = np.where(block[..., None], 230, 20)
    return np.clip(frame, 0, 255).astype(np.uint8)


def hand_over(x: float, y: float) -> dict:
    kp = np.zeros((65, 3))
    kp[44:65] = [x, y, 0.9]
    kp[10] = [x, y - 10, 0.9]
    kp[8] = [x, y - 60, 0.9]
    return {"id": 1, "box": [x - 80, 0, x + 80, 360], "kp": kp.tolist()}


def learn(watch: DeskWatch, seconds: float = 3.0) -> float:
    t = 0.0
    while t < seconds:
        watch.update(t, desk_frame(), [])
        t += 0.1
    return t


def test_a_thing_left_on_the_desk_changes_its_cells():
    watch = DeskWatch(DESK)
    t = learn(watch)
    found = watch.update(t, desk_frame(thing=True), [])
    assert found["grid"] == [18, 32] and found["box"] == [100, 100, 540, 300]
    assert len(found["changed"]) >= 4
    rows = {index // 32 for index in found["changed"]}
    cols = {index % 32 for index in found["changed"]}
    assert min(rows) >= 6 and max(rows) <= 12 and min(cols) >= 12 and max(cols) <= 20


def test_the_light_changing_changes_nothing():
    watch = DeskWatch(DESK)
    t = learn(watch)
    assert watch.update(t, desk_frame(brightness=40), [])["changed"] == []


def test_cells_under_a_hand_are_covered_not_changed():
    watch = DeskWatch(DESK)
    t = learn(watch)
    found = watch.update(t, desk_frame(thing=True), [hand_over(330, 200)])
    assert found["covered"] and not set(found["changed"]) & set(found["covered"])


def test_cells_outside_the_desk_polygon_never_count():
    from shapely.geometry import Point, Polygon

    triangle = [(100, 100), (540, 100), (100, 300)]  # the thing straddles its long edge
    watch = DeskWatch(triangle)
    t = learn(watch)
    found = watch.update(t, desk_frame(thing=True), [])
    x1, y1, x2, y2 = found["box"]
    rows, cols = found["grid"]
    shape = Polygon(triangle)
    centres = [
        (
            x1 + (index % cols + 0.5) * (x2 - x1) / cols,
            y1 + (index // cols + 0.5) * (y2 - y1) / rows,
        )
        for index in found["changed"]
    ]
    assert centres and all(shape.contains(Point(*centre)) for centre in centres)


def test_points_given_as_an_array_work_too():
    watch = DeskWatch(DESK)
    t = learn(watch)
    person = hand_over(330, 200)
    person["kp"] = np.array(person["kp"])  # as the perception thread has them
    assert watch.update(t, desk_frame(thing=True), [person])["covered"]


def test_a_body_leaning_over_the_desk_covers_it_without_hips():
    """At the desk the hips are hidden: the head and shoulders bent over it still cover what is under them."""
    watch = DeskWatch(DESK)
    t = learn(watch)
    kp = np.zeros((65, 3))
    kp[0] = [330, 195, 0.9]  # nose
    kp[3], kp[4] = [315, 190, 0.9], [345, 190, 0.9]  # ears
    kp[5], kp[6] = [295, 225, 0.9], [365, 225, 0.9]  # shoulders; hips (11, 12) unseen
    found = watch.update(
        t, desk_frame(thing=True), [{"id": 1, "box": [280, 150, 380, 360], "kp": kp}]
    )
    assert found["changed"] == [], found["changed"]


def test_the_infrared_switch_is_learnt_at_once():
    """Most of the desk changing in one frame is the camera's light, not a thing: the desk is learnt anew."""
    watch = DeskWatch(DESK)
    t = learn(watch)
    rng = np.random.default_rng(11)
    night = cv2.cvtColor(
        cv2.GaussianBlur(rng.integers(60, 180, (360, 640), dtype=np.uint8), (5, 5), 0),
        cv2.COLOR_GRAY2BGR,
    )
    found = watch.update(t, night, [])
    assert found["changed"] == [] and found.get("reset") is True
    later = watch.update(t + 0.1, night, [])
    assert (
        later["changed"] == [] and later.get("reset") is True
    )  # until the camera has written it down
    watch.reported()
    assert "reset" not in watch.update(t + 0.15, night, [])
    thing = night.copy()
    thing[180:220, 300:360] = np.where(
        (np.indices((40, 60)).sum(axis=0) % 8 < 4)[..., None], 230, 20
    )
    assert watch.update(t + 0.2, thing, [])["changed"]  # and things put on it afterwards are seen
