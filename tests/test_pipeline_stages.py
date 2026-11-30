"""T7.6: ikki bosqichli sikl (GPU oqimi + keyingi ishlov) bir oqimli bilan bir xil natija beradi."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from app.capture.source import Frame
from app.vision.main import CameraWorker, Pipeline


class Src:
    def __init__(self, n=80, fps=20.0):
        self.i, self.n, self.fps = -1, n, fps
        self.stats = SimpleNamespace(fps=fps, connected=True)
        self.img = np.zeros((120, 160, 3), np.uint8)

    def latest(self):
        if self.i + 1 >= self.n:
            return Frame(self.img, 1000.0 + self.i / self.fps, self.i)  # oxirgi kadr qoladi
        self.i += 1
        return Frame(self.img, 1000.0 + self.i / self.fps, self.i)


class Det:
    name = "fake"

    def __call__(self, images):
        return [np.array([[10, 10, 50, 90, 0.9]], np.float32) for _ in images]


class Pose:
    name = "fake"

    def __call__(self, images, boxes):
        return [np.ones((len(b), 17, 3), np.float32) for b in boxes]


class SlowStage:
    """Keyingi ishlov sekin: GPU oqimi kutishi va kadrlar tashlab ketilishi kerak."""

    def __init__(self, delay=0.0):
        self.calls = 0
        self.delay = delay

    def process(self, items, ts):
        self.calls += 1
        if self.delay:
            threading.Event().wait(self.delay)


def _run(pipelined: bool, delay: float = 0.0):
    workers = [CameraWorker("a", Src()), CameraWorker("b", Src())]
    desk = SlowStage(delay)
    pipe = Pipeline(Det(), Pose(), workers, desk=desk)
    stop = threading.Event()
    th = threading.Thread(target=pipe.run, args=(stop, 0.6, pipelined))
    th.start()
    th.join(5)
    return pipe, workers, desk


@pytest.mark.parametrize("pipelined", [False, True])
def test_all_frames_processed(pipelined):
    pipe, workers, desk = _run(pipelined)
    for w in workers:
        assert w.stats.processed == 80
        assert w.stats.dropped == 0
        assert w.stats.ids == {1}
    assert desk.calls == pipe.timing["cycles"]


def test_slow_post_drops_frames_without_backlog():

    class Live(Src):
        """Har chaqiriqda real vaqt bo'yicha eng yangi kadr (kamera kabi)."""

        def __init__(self):
            super().__init__(n=10**9)
            self.t0 = None

        def latest(self):
            import time

            now = time.monotonic()
            self.t0 = self.t0 or now
            i = int((now - self.t0) * 100)  # 100 kadr/s
            return Frame(self.img, 1000.0 + i / 100, i)

    w = CameraWorker("a", Live())
    desk = SlowStage(0.05)
    pipe = Pipeline(Det(), Pose(), [w], desk=desk)
    pipe.run(threading.Event(), 0.5, True)
    # ~20 kadr/s ishlanadi, qolgani tashlanadi; navbat to'planmaydi
    assert w.stats.dropped > w.stats.processed
    assert w.stats.processed <= 0.5 / 0.05 + 2


def test_gpu_error_stops_run():
    class Bad(Det):
        def __call__(self, images):
            raise ValueError("gpu")

    pipe = Pipeline(Bad(), None, [CameraWorker("a", Src())])
    with pytest.raises(RuntimeError, match="GPU"):
        pipe.run(threading.Event(), 2.0, True)
