"""바닥 선 검출(amr_vision/floor_lines.py)·결과 그림(floor_lines_view.py) ROS 없는 단위 검사.

합성 바닥(회색, 잡음)에 테이프를 그려 규칙만 확인한다. 실제 정확도는 experiments/ground_range README 13~21절(기록·녹화 평가).
"""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros_ws/src/amr_vision"))
from amr_vision import floor_lines as fl  # noqa: E402
from amr_vision import obstacles  # noqa: E402
from amr_vision.floor_lines_view import Painter  # noqa: E402
from amr_vision import floor_lines_io as fio  # noqa: E402

K = [369.0, 0.0, 320.0, 0.0, 369.0, 240.0, 0.0, 0.0, 1.0]
H, W = 480, 640
HEIGHT, PITCH = 0.45, 6.0


def scene(tape_bgr=None, dist=1.5, width=0.05, seed=0, angle_deg=90.0, x0=0.0, height=HEIGHT, pitch=PITCH):
    """평평한 회색 바닥 + (있으면) 카메라 정면에 수직인 테이프(카메라 아래 바닥점에서 dist m). → color, depth, normal, d."""
    HEIGHT_ = height
    n = obstacles.level_rotation(pitch, 0.0).T @ obstacles.UP
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - K[2]) / K[0], (v - K[5]) / K[4], np.ones((H, W))], -1)
    down = rays @ n
    t = np.where(down < -1e-3, -HEIGHT_ / np.minimum(down, -1e-3), np.inf)
    z = np.where(np.isfinite(t), t, 0.0).astype(np.float32)
    z[z > 8] = 0
    rng = np.random.default_rng(seed)
    color = np.clip(rng.normal(150, 3, (H, W, 3)), 0, 255).astype(np.uint8)
    color[~np.isfinite(t)] = (200, 200, 200)
    if tape_bgr is not None:
        e1, e2 = fl.floor_axes(n)
        p = rays * np.where(np.isfinite(t), t, 0)[..., None] + HEIGHT_ * n     # 카메라 아래 바닥점 기준
        x, y = p @ e1 * (1 if e1[0] >= 0 else -1), p @ e2
        # 선: 점 (x0, dist)를 지나고 진행 방향(y)과 angle_deg 기운 직선(90 = 가로지름, 0 = 앞으로 뻗음), 바닥 0.4~4m만
        a = np.radians(angle_deg)
        d = np.array([np.sin(a), np.cos(a)])
        off = np.abs((x - x0) * d[1] - (y - dist) * d[0])
        color[np.isfinite(t) & (off <= width / 2) & (y > 0.4) & (y < 4.0)] = tape_bgr
    return color, z, K, n, HEIGHT_


class FloorLinesTest(unittest.TestCase):
    def test_green_tape_distance(self):
        lines = fl.detect(*scene((60, 170, 40), dist=1.5), **fl.DEFAULT)
        green = [l for l in lines if l["color"] == "green"]
        self.assertEqual(len(green), 1)
        self.assertAlmostEqual(green[0]["dist"], 1.5, delta=0.05)

    def test_red_tape(self):
        lines = fl.detect(*scene((40, 40, 200), dist=1.0), **fl.DEFAULT)
        self.assertTrue(any(l["color"] == "orange" and abs(l["dist"] - 1.0) < 0.05 for l in lines))

    def test_plain_floor_no_line(self):
        self.assertEqual(fl.detect(*scene(None), **fl.DEFAULT), [])

    def test_person_box_excluded(self):
        color, z, k, n, h = scene((60, 170, 40), dist=1.5)
        self.assertEqual(fl.detect(color, z, k, n, h, exclude_boxes=[[0, 0, W - 1, H - 1]], **fl.DEFAULT), [])

    def test_tracker_needs_consecutive(self):
        line = dict(color="green", dist=1.5, dv=[1.0, 0.0])
        tr = fl.LineTracker(keep=3, max_gap_s=0.5)
        self.assertEqual(tr.update(0.0, [line]), [])
        self.assertEqual(tr.update(0.1, [line]), [])
        self.assertEqual(len(tr.update(0.2, [line])), 1)
        self.assertEqual(tr.update(0.3, []), [])
        self.assertEqual(tr.update(1.5, [line]), [])          # 간격이 벌어지면 처음부터

    def test_painter_draws_side_panel(self):
        color, z, k, n, h = scene((60, 170, 40), dist=1.5)
        lines = fl.detect(color, z, k, n, h, **fl.DEFAULT)
        people = [dict(box=[300, 100, 360, 300], status="ok", floor_m=2.0, depth_m=2.1, point=[0.0, 0.3, 2.0]),
                  dict(box=[100, 100, 150, 250], status="not_grounded", floor_m=None, depth_m=None, point=None)]
        p = Painter()
        out = p.draw(color, k, (n, h), people, lines, [], "test")
        self.assertEqual(out.shape, (H, W + p.map_px + 12, 3))
        self.assertTrue((out[:, :W] != color).any())

    def test_body_floor_distance_matches_ground(self):
        color, z, k, n, h = scene(None)
        # 바닥만 있는 깊이에서 박스 가운데 = 바닥점들 → 그 화소들의 바닥 거리 중앙값과 같아야
        box = [300, 300, 340, 340]
        dist = fl.body_floor_distance(z, k, box, n, h)
        e1, e2 = fl.floor_axes(n)
        v, u = 320, 320
        ray = np.array([(u - k[2]) / k[0], (v - k[5]) / k[4], 1.0])
        p = ray * z[v, u] + h * n
        self.assertAlmostEqual(dist, float(np.hypot(p @ e1, p @ e2)), delta=0.03)

    def test_io_rotation_roundtrip(self):
        color, z, k, n, h = scene((60, 170, 40), dist=1.5)
        lines = fl.detect(color, z, k, n, h, **fl.DEFAULT)
        msg = fio.lines_message(123, "cam", lines, n, 0, W, H)
        self.assertEqual(msg["schema_version"], 1)
        self.assertAlmostEqual(msg["lines"][0]["distance_m"], 1.5, delta=0.05)
        self.assertAlmostEqual(msg["lines"][0]["floor_point_m"][1], 1.5, delta=0.05)   # 앞(y) 1.5m
        rot = fio.lines_message(123, "cam", lines, n, 180, W, H)
        u0, v0 = msg["lines"][0]["points_px"][0]
        u1, v1 = rot["lines"][0]["points_px"][0]
        self.assertAlmostEqual(u0 + u1, W - 1, delta=0.2)
        self.assertAlmostEqual(v0 + v1, H - 1, delta=0.2)
        plane, stamp = fio.plane_from_message(dict(normal=[0.1, -0.9, 0.2], d=0.45, stamp_ns=5), 180)
        self.assertEqual(stamp, 5)
        self.assertTrue(np.allclose(plane[0], [-0.1, 0.9, 0.2]))
        people = fio.people_from_message(dict(stamp_ns=5, items=[dict(box_xyxy=[10, 20, 30, 40], ground_status="ok",
                                                                       ground_floor_m=2.0, depth_z_m=2.1)]), 180, W, H)
        self.assertEqual(people[0]["box"], [W - 30, H - 40, W - 10, H - 20])


    def test_line_along_heading(self):
        # 12-10 C·D: 로봇 앞으로 뻗은 선(오른쪽 0.5m, 0.4~4m) — 예전엔 끝이 2m를 넘어 버려졌다
        lines = fl.detect(*scene((60, 170, 40), dist=2.0, angle_deg=0.0, x0=0.5, width=0.08), **fl.DEFAULT)
        g = [l for l in lines if l["color"] == "green"]
        self.assertTrue(g)
        self.assertLess(g[0]["angle_deg"], 10)
        self.assertAlmostEqual(g[0]["lateral_m"], 0.5, delta=0.06)
        self.assertIsNone(g[0]["ahead_m"])

    def test_line_under_robot_path(self):
        # 12-11 B: 로봇 바로 앞으로 곧게 뻗은 선(카메라 아래점 0.25m 안) — 위에서 본 폭이 일정하면 받음
        for w in (0.05, 0.08):
            lines = fl.detect(*scene((60, 170, 40), dist=2.0, angle_deg=0.0, x0=0.05, width=w), **fl.DEFAULT)
            g = [l for l in lines if l["color"] == "green"]
            self.assertTrue(g, w)
            self.assertLess(g[0]["angle_deg"], 10)
            self.assertAlmostEqual(g[0]["lateral_m"], 0.05, delta=0.05)

    def test_upright_thin_object_rejected(self):
        # 세워진 가는 물체(늘어진 빨간 전선): 화면에서 폭 일정한 세로 띠 → 위에서 보면 멀수록 넓어짐 → 버림
        color, z, k, n, h = scene(None)
        u0 = 322
        v_base = 400                                   # 바닥에 닿는 곳(약 0.8m)
        color[40:v_base, u0 - 3:u0 + 3] = (40, 40, 200)
        lines = fl.detect(color, z, k, n, h, **fl.DEFAULT)
        self.assertFalse([l for l in lines if l["dist"] < 0.25], lines)

    def test_diagonal_line(self):
        lines = fl.detect(*scene((60, 170, 40), dist=1.5, angle_deg=45.0, x0=0.0, width=0.06), **fl.DEFAULT)
        g = [l for l in lines if l["color"] == "green"]
        self.assertTrue(g)
        self.assertAlmostEqual(g[0]["angle_deg"], 45, delta=8)
        self.assertAlmostEqual(g[0]["ahead_m"], 1.5, delta=0.1)

    def test_crossing_line_relation(self):
        lines = fl.detect(*scene((60, 170, 40), dist=1.5), **fl.DEFAULT)
        g = [l for l in lines if l["color"] == "green"][0]
        self.assertGreater(g["angle_deg"], 80)
        self.assertAlmostEqual(g["ahead_m"], 1.5, delta=0.05)
        self.assertIsNone(g["lateral_m"])


    def test_people_from_objects_with_ground_labels(self):
        # 12-11: 박스는 objects(YOLO 주기), 거리 글자는 같은 추적 번호의 ground_range
        ground = fio.ground_by_id(dict(items=[dict(id="t7", ground_status="ok", ground_floor_m=2.3),
                                              dict(id="t9", ground_status="not_grounded", ground_floor_m=None)]))
        objs = [(7, "person", [10, 20, 30, 40]), (9, "person", [50, 60, 70, 80]), (-1, "person", [1, 2, 3, 4]),
                (3, "forklift", [5, 6, 7, 8])]
        people = fio.people_from_objects(objs, ground, {"t7": 2.4}, 0, W, H)
        self.assertEqual([p["track_id"] for p in people], [7, 9, -1])
        self.assertEqual((people[0]["status"], people[0]["floor_m"], people[0]["depth_m"]), ("ok", 2.3, 2.4))
        self.assertEqual(people[1]["status"], "not_grounded")
        self.assertEqual(people[2]["status"], "unknown")
        rot = fio.people_from_objects(objs[:1], ground, {}, 180, W, H)
        self.assertEqual(rot[0]["box"], [W - 30, H - 40, W - 10, H - 20])


    def test_site_kwargs_same_as_default(self):
        # 12-11: 현장 조정값을 설정으로 뺐어도 기본값이면 결과가 같아야
        for args in (dict(tape_bgr=(60, 170, 40), dist=1.5), dict(tape_bgr=(40, 40, 200), dist=1.0),
                     dict(tape_bgr=(60, 170, 40), dist=2.0, angle_deg=0.0, x0=0.05, width=0.05)):
            x = scene(**args)
            a = [(l["color"], round(l["dist"], 4)) for l in fl.detect(*x, **fl.DEFAULT)]
            b = [(l["color"], round(l["dist"], 4)) for l in fl.detect(*x, **fl.site_kwargs())]
            self.assertEqual(a, b)
        kw = fl.site_kwargs(dict(rel_green=9.0, tone_orange=[1, 1, 1], green_hue=[45, 80]))
        self.assertEqual(kw["rel_kw"]["green_thr"], 9.0)
        self.assertEqual(kw["tone"]["orange"], (1.0, 1.0, 1.0))
        self.assertEqual(kw["color_kw"]["green_hue"], (45, 80))

    def test_radial_max_near_site_value(self):
        # 바로 앞 선 '가까이부터 보일 것'은 현장 조정값(site radial_max_near, 기본 1m). 카메라가 높아 화면 아래 바닥이 1.07m면
        # 기본값으로는 못 받고, 값을 키우면 받는다(대신 늘어진 전선 헛선이 늘 수 있음, README 26절)
        x = scene(None)
        g = fl.geometry(x[0].shape[:2], x[1], x[2], x[3], x[4])
        self.assertAlmostEqual(fl.nearest_floor(g), 0.56, delta=0.05)
        x = scene((60, 170, 40), dist=2.5, angle_deg=0.0, x0=0.05, width=0.08, height=1.0, pitch=10.0)
        self.assertFalse([l for l in fl.detect(*x, **fl.site_kwargs()) if l["color"] == "green" and l["dist"] < 0.25])
        g = [l for l in fl.detect(*x, **fl.site_kwargs(dict(radial_max_near=1.5))) if l["color"] == "green"]
        self.assertTrue(g)
        self.assertLess(g[0]["angle_deg"], 10)


if __name__ == "__main__":
    unittest.main()
