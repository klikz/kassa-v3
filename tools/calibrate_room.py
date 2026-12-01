"""Xonani kameralar kadridagi tayanch nuqtalar bo'yicha birga kalibrlash.

    uv run python -m tools.calibrate_room fit data/calib_check/landmarks.json
    uv run python -m tools.calibrate_room apply data/calib_check/landmarks.json --user admin

Xona o'lchami va kameralar joyi (faol chizmadan) o'lchangan deb olinadi (`--fit-heights` bilan
balandliklar ham aniqlanadi: chizmadagisi kadrlarga zid chiqsa); har kameraning
burchaklari, ko'rish burchagi va linza egriligi hamda mebel o'lchamlari birgalikda aniqlanadi
(bir nuqta bir nechta kamerada ko'rinsa, ular bir-birini cheklaydi).

`landmarks.json`:
- `params`: nom -> [boshlang'ich, og'ish yoki null (cheklovsiz)] - noma'lum o'lchamlar (m);
- `obs`: [kamera, [px, py], [x, y, z]]: koordinata son, parametr nomi yoki "nom+0.17";
- `holdout_obs`: moslashga kirmaydigan nuqtalar (mustaqil tekshiruv);
- `size`: kamera -> kadr o'lchami (piksel);
- `desks`: chizmadagi stol -> {x0, x1, y0, y1 (parametr yoki son), rotation, cashier_side},
  yoki {"corners": [[kamera, px, py], ...]} (kalibrlangan kameradan stol balandligida olinadi).

`fit` natijani ekranga va `<fayl>.fit.json` ga yozadi (bazaga tegmaydi). `apply` yangi chizma
versiyasi va har kameraga pol hamda stol tekisligi kalibrovkasini saqlaydi.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares

from app.logic.camerapose import Pose, image_to_plane, project

ANGLES = ("yaw", "pitch", "roll", "hfov", "k1")
BOUNDS = {"yaw": (-720, 720), "pitch": (0, 75), "roll": (-15, 15), "hfov": (50, 130),
          "k1": (-0.5, 0.3)}  # fmt: skip
PRIOR_W = 0.006  # parametr bir "og'ish" chetlashsa kadrdagi shuncha xatoga teng
CAM_SIGMA = 0.03  # o'lchangan kamera joyi va balandligi, m


def value(expr, params: dict[str, float]) -> float:
    if isinstance(expr, int | float):
        return float(expr)
    name, _, add = str(expr).partition("+")
    return params[name] + float(add or 0)


class Problem:
    def __init__(self, spec: dict, plan: dict, fit_heights: bool = False) -> None:
        self.spec, self.plan, self.fit_heights = spec, plan, fit_heights
        self.cams = {c["camera_id"]: c for c in plan["cameras"]}
        room = plan["room"]
        self.room = {"W": room["width"], "H": room["height"]}
        self.names = list(spec["params"])
        self.size = spec["size"]
        self.fit_obs = spec["obs"]
        # moslashga kirmaydigan nuqtalar: [kamera, piksel, [nom, 0, balandlik]]
        self.holdout = spec.get("holdout_obs", [])

    def unpack(self, x: np.ndarray) -> tuple[dict[str, Pose], dict[str, float]]:
        poses, i = {}, 0
        for cid in self.cams:
            free = dict(zip(("x", "y", "height", *ANGLES), x[i : i + 8], strict=True))
            w, h = self.size[cid]
            poses[cid] = Pose(**free, aspect=w / h)
            i += 8
        params = dict(zip(self.names, x[i:], strict=True)) | self.room
        return poses, params

    def camera_value(self, expr, params: dict) -> float:
        """ "cam:<id>:x|y|height" - chizmadagi (o'lchangan) kamera joyi."""
        if isinstance(expr, str) and expr.startswith("cam:"):
            _, cid, key = expr.split(":")
            return float(self.cams[cid][key])
        return value(expr, params)

    def residuals(self, x: np.ndarray) -> np.ndarray:
        poses, params = self.unpack(x)
        out = []
        for cam, px, at, *_ in self.fit_obs:
            p = poses[cam]
            uv = project(p, np.array([[self.camera_value(a, params) for a in at]]))[0]
            e = uv - np.array(px) / self.size[cam]
            out.extend(e * [p.aspect, 1.0] if np.isfinite(e).all() else [1.0, 1.0])
        for cid, c in self.cams.items():  # o'lchangan joy va balandlik
            p = poses[cid]
            for got, want in ((p.x, c["x"]), (p.y, c["y"]), (p.height, c["height"])):
                out.append((got - want) / CAM_SIGMA * PRIOR_W)
            if self.fit_heights:
                out[-1] = 0.0
            out.append(p.roll / 3.0 * PRIOR_W)
            out.append(p.k1 / 0.15 * PRIOR_W)
        for name, (init, sigma) in self.spec["params"].items():
            if sigma:
                out.append((params[name] - init) / sigma * PRIOR_W)
        return np.array(out)

    def solve(self) -> tuple[dict[str, Pose], dict[str, float], np.ndarray]:
        best = None
        for pitch, hfov in ((30, 95), (40, 110), (25, 80)):
            x0, lo, hi = [], [], []
            for c in self.cams.values():
                x0 += [c["x"], c["y"], c["height"], c["yaw"], pitch, 0.0, hfov, -0.1]
                dz = 1.5 if self.fit_heights else 0.15
                lo += [c["x"] - 0.15, c["y"] - 0.15, c["height"] - dz]
                hi += [c["x"] + 0.15, c["y"] + 0.15, c["height"] + dz]
                lo += [BOUNDS[a][0] for a in ANGLES]
                hi += [BOUNDS[a][1] for a in ANGLES]
            for init, _sigma in self.spec["params"].values():
                x0.append(init)
                lo.append(-1.0)
                hi.append(8.0)
            res = least_squares(self.residuals, x0, bounds=(lo, hi), loss="soft_l1",
                                f_scale=0.008, x_scale="jac")  # fmt: skip
            if best is None or res.cost < best.cost:
                best = res
        poses, params = self.unpack(best.x)
        return poses, params, best.x

    def errors(self, poses, params, obs) -> list[tuple[float, float, str, list]]:
        """Har kuzatuv: (kadrdagi xato px, shu balandlik tekisligidagi xato m, kamera, nuqta)."""
        out = []
        for cam, px, at, *_ in obs:
            world = np.array([self.camera_value(a, params) for a in at])
            p, size = poses[cam], np.array(self.size[cam])
            uv = project(p, world[None])[0]
            err_px = float(np.linalg.norm(uv * size - px))
            ground = image_to_plane(p, np.array(px) / size, world[2])[0]
            out.append((err_px, float(np.linalg.norm(ground - world[:2])), cam, at))
        return out


def ray_plane(poses, size, cam: str, px, z: float) -> np.ndarray:
    return image_to_plane(poses[cam], np.array(px) / size[cam], z)[0]


def cross_view(problem: Problem, poses, params, obs) -> list[tuple[str, float]]:
    """Bir nuqtani turli kameralar chizmada qayerga qo'yadi: juftliklar orasidagi masofa (m)."""
    seen: dict[str, list[tuple[str, np.ndarray]]] = {}
    for cam, px, at, *_ in obs:
        z = problem.camera_value(at[2], params)
        seen.setdefault(json.dumps(at), []).append(
            (cam, ray_plane(poses, problem.size, cam, px, z))
        )
    out = []
    for key, pts in seen.items():
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                d = float(np.linalg.norm(pts[i][1] - pts[j][1]))
                out.append((f"{key} {pts[i][0][4:]}~{pts[j][0][4:]}", d))
    return out


def new_plan(problem: Problem, poses, params) -> dict:
    plan = json.loads(json.dumps(problem.plan))
    for c in plan["cameras"]:  # joy o'zgarmaydi: yo'nalish, burchak (va so'ralsa balandlik)
        p = poses[c["camera_id"]]
        if problem.fit_heights:
            c["height"] = round(p.height, 2)
        c["yaw"] = round((p.yaw + 180) % 360 - 180, 1)
        c["fov"] = round(p.hfov, 1)
        c["model"] = {k: round(float(v), 5) for k, v in p.model_dump().items()}
    for d in plan["desks"]:
        spec = problem.spec["desks"].get(d["id"])
        if spec is None:
            continue
        if "corners" in spec:
            h = value(spec["height"], params)
            pts = np.array([ray_plane(poses, problem.size, c, (u, v), h)
                            for c, u, v in spec["corners"]])  # fmt: skip
            (x0, y0), (x1, y1) = pts.min(0).tolist(), pts.max(0).tolist()
        else:
            x0, x1, y0, y1 = (float(value(spec[k], params)) for k in ("x0", "x1", "y0", "y1"))
        turned = spec["rotation"] % 180 == 90
        length, depth = (y1 - y0, x1 - x0) if turned else (x1 - x0, y1 - y0)
        d.update(x=round((x0 + x1) / 2, 2), y=round((y0 + y1) / 2, 2), w=round(length, 2),
                 h=round(depth, 2), rotation=spec["rotation"], cashier_side=spec["cashier_side"],
                 height=round(float(value(spec["height"], params)), 2))  # fmt: skip
    for door in plan["doors"]:
        if door["id"] in problem.spec.get("doors", {}):
            a, b = (round(float(value(v, params)), 2) for v in problem.spec["doors"][door["id"]])
            door.update(x1=a, x2=b)
    return plan


def plane_points(pose: Pose, room: dict, z: float, box=None, n: int = 7):
    """Kalibrovka uchun nuqtalar: tekislikning kadrda ko'rinadigan qismidan (model bo'yicha)."""
    x0, y0, x1, y1 = box or (0.0, 0.0, room["width"], room["height"])
    xs, ys = np.meshgrid(np.linspace(x0, x1, 40), np.linspace(y0, y1, 40))
    world = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, z)])
    uv = project(pose, world)
    ok = np.isfinite(uv).all(1) & (uv > 0.04).all(1) & (uv < 0.96).all(1)
    uv, world = uv[ok], world[ok]
    if len(uv):  # linza modeli kadrdan tashqaridagi nuqtani "qaytarib" kiritmasin
        back = image_to_plane(pose, uv, z)
        keep = np.linalg.norm(back - world[:, :2], axis=1) < 0.05
        uv, world = uv[keep], world[keep]
    if len(uv) < 8:
        return None
    cells: dict[tuple[int, int], int] = {}  # kadr bo'ylab teng taqsimot
    for i, (u, v) in enumerate(uv):
        cells.setdefault((int(u * n), int(v * n)), i)
    idx = sorted(cells.values())[:50]
    return uv[idx], world[idx, :2]


def calibrations(problem: Problem, poses, params, plan: dict) -> list[dict]:
    from app.logic import calibration

    out = []
    desk_h = float(value(problem.spec["desk_height"], params))
    for cid, pose in poses.items():
        for plane, z in (("floor", 0.0), ("desk", desk_h)):
            box = None
            if plane == "desk":  # stol tekisligi: stollar atrofi
                boxes = problem.spec["desk_box"]
                box = tuple(value(v, params) for v in boxes)
            got = plane_points(pose, plan["room"], z, box)
            if got is None:
                continue
            uv, xy = got
            res = calibration.compute(uv, xy)
            err = np.linalg.norm(calibration.apply(res.H, uv) - xy, axis=1)
            out.append({"camera_id": cid, "plane": plane, "z": z, "image": uv.round(5).tolist(),
                        "plan": xy.round(3).tolist(), "distortion_m": float(err.mean()),
                        "distortion_max_m": float(err.max()), "H": res.H.tolist()})  # fmt: skip
    return out


def apply_to_db(plan: dict, cals: list[dict], username: str, backup: Path) -> None:
    from sqlalchemy import select

    from app.logic.floorplan import FloorplanData
    from app.storage.db import SessionLocal
    from app.storage.models import Calibration, Plane, User
    from app.web.routes.floorplan import (
        CalibrationIn,
        FloorplanIn,
        active_floorplan,
        save_calibration,
        save_floorplan,
    )

    with SessionLocal() as db:
        user = db.scalar(select(User).where(User.username == username))
        if user is None:
            raise SystemExit(f"Foydalanuvchi topilmadi: {username}")
        prev = active_floorplan(db)
        rows = db.scalars(select(Calibration).where(Calibration.floorplan_id == prev.id))
        backup.write_text(json.dumps({
            "floorplan_id": prev.id, "version": prev.version, "data": prev.data,
            "calibrations": [{"camera_id": c.camera_id, "plane": c.plane.value,
                              "plane_height_m": c.plane_height_m, "image_points": c.image_points,
                              "plan_points": c.plan_points, "homography": c.homography,
                              "error_m": c.error_m} for c in rows],
        }, indent=1))  # fmt: skip
        who = SimpleNamespace(user=user)
        save_floorplan(FloorplanIn(data=FloorplanData.model_validate(plan),
                                   comment="Kadrlar asosida moslandi (calibrate_room)",
                                   base_version=prev.version),
                       who, db)  # fmt: skip
        for c in cals:
            body = CalibrationIn(image_points=c["image"], plan_points=c["plan"],
                                 plane_height_m=round(c["z"], 3))  # fmt: skip
            save_calibration(c["camera_id"], Plane(c["plane"]), body, who, db)
    print("saqlandi; oldingi holat:", backup)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["fit", "apply"])
    ap.add_argument("landmarks", type=Path)
    ap.add_argument("--user", help="apply: amal jurnaliga yoziladigan foydalanuvchi")
    ap.add_argument("--fit-heights", action="store_true")
    args = ap.parse_args()

    from sqlalchemy import select

    from app.storage.db import SessionLocal
    from app.storage.models import Floorplan

    spec = json.loads(args.landmarks.read_text())
    with SessionLocal() as db:
        plan = db.scalar(select(Floorplan).where(Floorplan.is_active.is_(True))).data
    problem = Problem(spec, plan, args.fit_heights)
    poses, params, _ = problem.solve()
    for cid, p in poses.items():
        print(cid, {k: round(v, 3) for k, v in p.model_dump().items()})
    print({k: round(float(v), 3) for k, v in params.items()})
    for title, obs in (("moslash", problem.fit_obs),):
        err = problem.errors(poses, params, obs)
        px = np.array([e[0] for e in err])
        m = np.array([e[1] for e in err])
        print(
            f"{title}: {len(err)} nuqta, kadrda median {np.median(px):.0f} px, tekislikda "
            f"median {np.median(m) * 100:.0f} sm, 90% {np.percentile(m, 90) * 100:.0f} sm"
        )
        for e in sorted(err, reverse=True, key=lambda e: e[1])[:12]:
            print(f"   {e[1] * 100:5.0f} sm {e[0]:5.0f} px {e[2][4:]} {e[3]}")
    for title, obs in (("moslashdagi", problem.fit_obs), ("mustaqil", problem.holdout)):
        pairs = cross_view(problem, poses, params, obs)
        if not pairs:
            continue
        d = np.array([v for _, v in pairs])
        print(
            f"{title} nuqtalarda kameralararo farq: {len(d)} juft, median "
            f"{np.median(d) * 100:.0f} sm, maks {d.max() * 100:.0f} sm"
        )
        if title == "mustaqil":
            for k, v in pairs:
                print(f"   {v * 100:5.0f} sm {k}")
    updated = new_plan(problem, poses, params)
    print("stollar:", updated["desks"], "\neshik:", updated["doors"])
    cals = calibrations(problem, poses, params, updated)
    for c in cals:
        print(
            f"{c['camera_id']} {c['plane']}: {len(c['image'])} nuqta, linza egriligidan qoldiq "
            f"o'rtacha {c['distortion_m'] * 100:.1f} sm, "
            f"maks {c['distortion_max_m'] * 100:.0f} sm"
        )
    args.landmarks.with_suffix(".fit.json").write_text(json.dumps(
        {"poses": {c: p.model_dump() for c, p in poses.items()},
         "params": {k: float(v) for k, v in params.items()}, "plan": updated,
         "calibrations": cals}, indent=1))  # fmt: skip
    if args.command == "apply":
        if not args.user:
            raise SystemExit("--user kerak")
        apply_to_db(updated, cals, args.user, args.landmarks.parent / "backup-oldingi.json")


if __name__ == "__main__":
    main()
