"""특허 접지 거리(amr_vision/ground_range.py) ROS 없는 단위 검사.

합성 바닥 평면·카메라로 계산 규칙만 확인한다. 실제 정확도는 experiments/ground_range(기록 평가).
"""
from dataclasses import replace
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros_ws/src/amr_vision"))
from amr_vision import ground_range as gr  # noqa: E402
from amr_vision import obstacles  # noqa: E402

K = [369.0, 0.0, 320.0, 0.0, 369.0, 240.0, 0.0, 0.0, 1.0]
H, W = 480, 640


def plane(height=0.45, pitch_deg=0.0, roll_deg=0.0):
    """장착 높이·pitch(아래로 숙이면 +)·roll의 바닥 평면을 광학 좌표 (normal, d)로(obstacles.floor_plane_optical과 같은 식)."""
    rotation = obstacles.level_rotation(pitch_deg, roll_deg)
    return rotation.T @ obstacles.UP, height


def foot_row(distance, height=0.45, pitch_deg=0.0):
    """수평 거리 distance 바닥점이 찍히는 세로 화소(roll 0, 화면 가운데 열)."""
    angle = math.atan2(height, distance) - math.radians(pitch_deg)   # 광학축 아래로 잰 각
    return K[5] + K[4] * math.tan(angle)


def depth_image(height=0.45, pitch_deg=0.0, noise=0.0, seed=0):
    """평평한 바닥만 있는 깊이 영상(m). 소실선 위는 깊이 없음(0). noise: 깊이 잡음 계수(표준편차 = noise × z²)."""
    n, d = plane(height, pitch_deg)
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - K[2]) / K[0], (v - K[5]) / K[4], np.ones((H, W))])
    down = np.tensordot(n, rays, 1)
    z = np.where(down < -1e-3, -d / np.minimum(down, -1e-3), 0.0)
    z = np.where(z < 8.0, z, 0.0)
    if noise:
        z = z + (z > 0) * np.random.default_rng(seed).normal(0.0, 1.0, z.shape) * noise * z ** 2
    return z.astype(np.float32)


def person(distance, height=0.45, pitch_deg=0.0, tall=1.7, offset_px=0.0):
    """distance(m)에 선 키 tall 사람 박스. 아래 끝 = 발 화소 + offset_px(YOLO가 접지보다 아래로 그리는 만큼)."""
    bottom = foot_row(distance, height, pitch_deg) + offset_px
    top = bottom - K[4] * tall / distance
    return dict(class_name="person", box_xyxy=[300.0, top, 340.0, bottom])


class GroundRangeTest(unittest.TestCase):
    def setUp(self):
        self.gray = np.zeros((H, W), np.uint8)
        self.cfg = replace(gr.GroundRangeConfig(), contact_offset_px=0.0).validate()

    def test_distance_matches_flat_floor(self):
        for pitch in (0.0, -5.0, 8.0):
            for dist in (1.0, 2.0, 3.5):
                res = gr.estimate(person(dist, pitch_deg=pitch), self.gray, K, plane(pitch_deg=pitch), self.cfg)
                self.assertEqual(res["status"], "ok", (pitch, dist))
                self.assertAlmostEqual(res["floor_m"], dist, places=3)

    def test_roll_uses_floor_plane(self):
        # roll이 있어도 가운데 열 바닥점은 평면 교점으로 맞는 거리가 나온다(화면 가운데 열은 roll 축 위).
        n, d = plane(roll_deg=4.0)
        point = gr.ray_floor(320.0, 300.0, K, n, d)
        self.assertAlmostEqual(float(n @ point + d), 0.0, places=6)

    def test_patent_formula_equals_pinhole_at_center_row(self):
        # 특허 청구항 7: 화면 가운데 행(y = H/2)에서 d = h·tan(90° − pitch) = h / tan(pitch)
        h, pitch, fov = 0.45, 10.0, 2 * math.degrees(math.atan(H / 2 / K[4]))
        phi = 90.0 - pitch - fov / 2
        n, d = plane(h, pitch)
        point = gr.ray_floor(320.0, 240.0, K, n, d)
        self.assertAlmostEqual(gr.patent_distance(h, fov, H, H / 2, phi), gr.floor_distance(point, n, d), places=6)
        self.assertAlmostEqual(gr.patent_distance(h, fov, H, H / 2, phi), h / math.tan(math.radians(pitch)), places=6)

    def test_contact_offset(self):
        cfg = replace(self.cfg, contact_offset_px=7.0)
        res = gr.estimate(person(2.5, offset_px=7.0), self.gray, K, plane(), cfg)
        self.assertAlmostEqual(res["floor_m"], 2.5, places=3)
        raw = gr.estimate(person(2.5, offset_px=7.0), self.gray, K, plane(), self.cfg)
        self.assertLess(raw["floor_m"], 2.3)   # 보정 없으면 짧게 나온다

    def test_rejections(self):
        p = person(2.0)
        self.assertEqual(gr.estimate(p, self.gray, K, None, self.cfg)["status"], "no_floor")
        self.assertEqual(gr.estimate(dict(p, class_name="cart"), self.gray, K, plane(), self.cfg)["status"], "not_ground_class")
        clipped = dict(p, box_xyxy=[300.0, 100.0, 340.0, H - 5.0])
        self.assertEqual(gr.estimate(clipped, self.gray, K, plane(), self.cfg)["status"], "clipped_bottom")
        above = dict(p, box_xyxy=[300.0, 100.0, 340.0, 200.0])   # 아래 끝이 소실선(240) 위
        self.assertEqual(gr.estimate(above, self.gray, K, plane(), self.cfg)["status"], "above_horizon")
        self.assertEqual(gr.estimate(person(6.0), self.gray, K, plane(), self.cfg)["status"], "out_of_range")

    def test_height_check(self):
        # 발이 가려져 박스 아래 끝이 발보다 위(=거리가 멀게) → 환산 키가 커져 걸러짐. 얼굴만 잡힌 박스는 키가 작아 걸러짐.
        hidden = person(2.0, tall=1.6)   # 박스 위 끝이 화면 안이어야 키를 본다
        hidden["box_xyxy"][3] -= 40
        self.assertEqual(gr.estimate(hidden, self.gray, K, plane(), self.cfg)["status"], "size_mismatch")
        self.assertEqual(gr.estimate(person(2.0, tall=0.4), self.gray, K, plane(), self.cfg)["status"], "size_mismatch")
        self.assertEqual(gr.estimate(person(2.0, tall=1.2), self.gray, K, plane(), self.cfg)["status"], "ok")   # 앉은 사람

    def test_refine_plane(self):
        # 깊이 잡음이 거리 제곱이라 먼 바닥 점이 흩어져도, 조금 기운 처음 평면을 다시 맞추면 실제 바닥에 가까워진다.
        true = plane(0.45, 5.0)
        start = plane(0.46, 6.5)
        new = gr.refine_plane(depth_image(0.45, 5.0, noise=0.004), K, start, self.cfg)
        self.assertLess(abs(new[1] - true[1]), abs(start[1] - true[1]))
        self.assertGreater(float(new[0] @ true[0]), float(start[0] @ true[0]))
        res = gr.estimate(person(3.0, pitch_deg=5.0), self.gray, K, new, self.cfg)
        self.assertAlmostEqual(res["floor_m"], 3.0, delta=0.1)
        # 처음 평면과 너무 달라지면(바닥이 아닌 면에 끌림) 처음 평면을 그대로 쓴다. 끄기·평면 없음·깊이 없음도 그대로.
        far = plane(0.45, 5.0 + self.cfg.refine_max_tilt_deg)
        tight = replace(self.cfg, refine_max_tilt_deg=1.0)
        self.assertIs(gr.refine_plane(depth_image(0.45, 5.0), K, far, tight), far)
        self.assertIs(gr.refine_plane(depth_image(0.45, 5.0), K, start, replace(self.cfg, refine_plane=False)), start)
        self.assertIsNone(gr.refine_plane(depth_image(), K, None, self.cfg))
        self.assertIs(gr.refine_plane(np.zeros((H, W), np.float32), K, start, self.cfg), start)

    def test_foot_hidden(self):
        # 박스 바로 아래 깊이가 바닥보다 높으면(앞 상자·AMR이 발을 가림) 거리를 내지 않는다.
        p, floor = person(2.0), depth_image()
        self.assertEqual(gr.estimate(p, self.gray, K, plane(), self.cfg, floor)["status"], "ok")
        hidden = floor.copy()
        y2 = int(p["box_xyxy"][3])
        hidden[y2 - 2:y2 + 20, 280:360] = 1.2                 # 사람 앞 1.2m 물체
        self.assertEqual(gr.estimate(p, self.gray, K, plane(), self.cfg, hidden)["status"], "foot_hidden")
        self.assertEqual(gr.estimate(p, self.gray, K, plane(), replace(self.cfg, hidden_height_m=0.0), hidden)["status"], "ok")
        self.assertEqual(gr.estimate(p, self.gray, K, plane(), self.cfg)["status"], "ok")   # 깊이 없이 부르면 안 봄
        blank = np.zeros_like(floor)                           # 아래 깊이가 없으면(유리·반사) 판단할 수 없어 거르지 않음
        self.assertEqual(gr.estimate(p, self.gray, K, plane(), self.cfg, blank)["status"], "ok")
        # 다른 이유로 못 낸 사람의 상태는 그대로(5.9m 초과)
        self.assertEqual(gr.estimate(person(6.0), self.gray, K, plane(), self.cfg, hidden)["status"], "out_of_range")

    def test_not_grounded(self):
        # 바닥에 선 사람은 ok, 20cm 단 위에 선 사람(가까워 머리는 화면 밖 → 키 판정 안 함)은 not_grounded(접지 거리 측정 불가)
        def scene(step, dist):
            depth = depth_image()
            bottom = K[5] + K[4] * (0.45 - step) / dist           # 발(단 위) 행, pitch 0
            top = max(0.0, K[5] + K[4] * (0.45 - step - 1.7) / dist)
            depth[int(top):int(bottom), 300:340] = dist           # 사람 몸(앞면 깊이 dist)
            if step > 0:   # 단 앞면은 깊이 없음(어두운 면). 앞면 깊이가 있으면 먼저 foot_hidden으로 걸린다(그것도 측정 불가)
                v_floor = K[5] + K[4] * 0.45 / dist
                depth[int(bottom):int(v_floor), 280:360] = 0.0
            return depth, dict(class_name="person", box_xyxy=[300.0, top, 340.0, bottom], depth=dict(z_m=dist))
        depth, p = scene(0.0, 2.0)
        res = gr.estimate(p, self.gray, K, plane(), self.cfg, depth)
        self.assertEqual(res["status"], "ok")
        self.assertLess(res["contact_height_m"], 0.15)
        depth, p = scene(0.2, 1.2)
        res = gr.estimate(p, self.gray, K, plane(), self.cfg, depth)
        self.assertEqual(res["status"], "not_grounded")
        self.assertGreater(res["contact_height_m"], 0.15)
        self.assertEqual(gr.estimate(p, self.gray, K, plane(), replace(self.cfg, contact_max_height_m=0.0), depth)["status"], "ok")
        self.assertEqual(gr.estimate(p, self.gray, K, plane(), self.cfg)["status"], "ok")   # 깊이 없이 부르면 안 봄

    def test_floor_plane_check(self):
        n, d = plane()
        self.assertIsNotNone(gr.floor_plane(dict(source="ransac"), n, d, self.cfg))
        self.assertIsNone(gr.floor_plane(dict(source="fixed_fallback"), n, d, self.cfg))
        self.assertIsNone(gr.floor_plane(dict(source="ransac"), n, 0.05, self.cfg))   # 책상 위 같은 엉뚱한 면

    def test_grid_contact_finds_boundary(self):
        # 특허 (b)(c): 박스 아래 띠에서 발(어두움)과 바닥(밝음) 경계 행을 찾는다. (d): 옆 칸 차이로 물체 확인.
        gray = np.full((H, W), 200, np.uint8)
        gray[250:400, 310:330] = 40   # 발/다리
        res = gr.grid_contact(gray, [300.0, 250.0, 340.0, 400.0], replace(self.cfg, grid_cells=10))
        self.assertTrue(res["object"])
        self.assertLess(abs(res["v"] - 400.0), 4.0)
        flat = gr.grid_contact(np.full((H, W), 200, np.uint8), [300.0, 250.0, 340.0, 400.0], self.cfg)
        self.assertFalse(flat["object"])

    def test_fuse(self):
        c = self.cfg
        ok = dict(status="ok", z_m=2.0)
        self.assertEqual(gr.fuse(dict(z_m=2.1, status="roi_estimate"), ok, c), dict(z_m=2.1, source="depth", valid=True, suspect=False))
        self.assertEqual(gr.fuse(dict(z_m=None, status="insufficient_depth"), ok, c)["source"], "ground")
        glass = gr.fuse(dict(z_m=4.7, status="roi_estimate"), ok, c)   # 유리 너머 배경을 찍은 깊이
        self.assertEqual((glass["source"], glass["z_m"], glass["suspect"]), ("ground", 2.0, True))
        none = gr.fuse(dict(z_m=None, status="insufficient_depth"), dict(status="no_floor", z_m=None), c)
        self.assertFalse(none["valid"])
        self.assertTrue(math.isnan(none["z_m"]))

    def test_fill_position(self):
        # 발행 위치(detections) 메우기·바꾸기(2026-11-23): 없음 → 메움, 크게 멂 → 가까운 접지 거리, 맞거나 가까움 → 그대로
        c, box, ok = self.cfg, [300.0, 100.0, 340.0, 380.0], dict(status="ok", z_m=2.0)
        nan = [math.nan] * 3
        position, source = gr.fill_position(nan, box, ok, K, c)
        self.assertEqual(source, "ground_range")
        self.assertAlmostEqual(position[2], 2.0)
        self.assertAlmostEqual(position[0], 0.0)                                   # 박스 가운데 열 = 화면 가운데
        self.assertAlmostEqual(position[1], (240.0 - K[5]) * 2.0 / K[4])
        glass = gr.fill_position([0.1, 0.0, 4.7], box, ok, K, c)                   # 유리 너머 배경을 찍은 위치
        self.assertEqual((glass[1], glass[0][2]), ("ground_range_suspect", 2.0))
        self.assertIsNone(gr.fill_position([0.0, 0.0, 2.3], box, ok, K, c))       # 허용 안(0.5m)이면 깊이 그대로
        self.assertIsNone(gr.fill_position([0.0, 0.0, 1.2], box, ok, K, c))       # 깊이가 더 가까우면 그대로(안전 쪽)
        self.assertIsNone(gr.fill_position(nan, box, dict(status="no_floor", z_m=None), K, c))
        self.assertIsNone(gr.fill_position(nan, box, None, K, c))                  # 사람이 아님(접지 거리 계산 안 함)


if __name__ == "__main__":
    unittest.main()
