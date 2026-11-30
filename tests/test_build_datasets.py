"""O'qitish to'plamlari: kliplardan kadrlar."""

import cv2
import numpy as np

from tools.build_datasets import read_frames


def test_read_frames_rate_and_width(tmp_path):
    p = tmp_path / "c.avi"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 25, (1600, 900))
    for i in range(75):  # 3 s
        w.write(np.full((900, 1600, 3), i * 3, np.uint8))
    w.release()
    fr = read_frames(p, 1.0, 2.0)
    assert len(fr) in (10, 11) and fr[0][1].shape == (720, 1280, 3)
    assert abs(fr[0][0] - 1.0) < 0.05 and fr[-1][0] <= 2.0
