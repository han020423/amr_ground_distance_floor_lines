"""사람 발 위치(접지점)와 바닥 평면으로 거리를 구한다(2026-11-18, 특허 10-2928236 실시).

특허(영상 기반 해상 객체 인식 및 거리 추정 방법, 호서대 → 하나에이아이 양도)의 단계를 실내 바닥에 맞게 옮겼다.
- (b) 격자 분할·회색조 평균: 사람 박스 아래 띠를 N×N 칸으로 나눠 칸마다 회색조 평균(grid_contact).
- (c) 행 평균 차이가 가장 큰 구간 = 수평선 → 띠 안에서 발과 바닥의 경계(접지선).
- (d) 경계에 이웃한 두 행에서 옆 칸 차이가 임계치(특허 20) 이상이면 객체 → 발이 바닥에 닿아 있는지 확인.
- (e)·청구항 7 거리식 d = h·tan(α+φ), α = fov/H·(H−y) → 접지점 광선과 바닥 평면의 교점(ray_floor).
  h·φ를 고정값 대신 매 프레임 바닥 평면(높이·pitch·roll)으로 쓰는 일반화이고, roll 0이면 특허식과 같다(patent_distance).
- 청구항 2(자이로·가속도로 기울기 보정) → 깊이 바닥 평면·장착값 자동 추정으로 기울기를 구해 계산에 넣는다.

깊이 ROI 거리가 있으면 깊이를 쓰고, 깊이가 없을 때 기하 거리로 메운다. 둘 다 있는데 많이 다르면(유리 너머 배경 등)
depth_suspect로 표시하고 가까운 값을 쓴다. 둘 다 없으면 거리 없음(NaN). 정확도: experiments/ground_range/README.md.
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

from .obstacles import back_project

DEPTH_OK = ("roi_estimate", "roi_near")


@dataclass
class GroundRangeConfig:
    classes: tuple = ("person",)
    min_range_m: float = 0.3          # 바닥 위 거리 하한
    max_range_m: float = 4.0          # 바닥 위 거리 상한(먼 곳은 1화소 오차가 수십 cm)
    bottom_margin_px: int = 10        # 박스 아래 끝이 화면 아래에서 이 안이면 발이 잘린 것으로 본다(3px에서 다리만 보인 사람이 남음)
    # 접지점 = 박스 아래 끝에서 이만큼 위(화소, 영상 높이 480 기준으로 잰 값을 영상 높이에 비례해 쓴다).
    # YOLO 사람 박스 아래 끝은 실제 접지보다 거리와 상관없이 약 6~7px 아래다(experiments/ground_range, 기록 462명,
    # 세션 절반으로 정한 값을 나머지 절반에 써도 치우침 −11%대 → ±3%대). 11-23 refine_plane과 함께 7 → 6(README 11절).
    contact_offset_px: float = 6.0
    # 키 판정: 박스 위 끝이 화면 안이면 기하 거리로 환산한 키(박스 높이 × 거리 / fy)가 이 범위여야 한다.
    # 발이 가려져 박스 아래 끝이 발보다 위면 거리가 멀게 나와 키가 커지고, 얼굴만 잡힌 박스는 키가 작게 나온다. 0이면 안 봄.
    min_height_m: float = 0.9
    max_height_m: float = 2.2
    floor_height_min_m: float = 0.2   # 바닥 평면이 이 카메라 높이 범위 밖이면 엉뚱한 면으로 보고 쓰지 않는다
    floor_height_max_m: float = 1.2
    grid_cells: int = 8               # 특허 (b) N
    grid_threshold: float = 20.0      # 특허 청구항 6
    grid_above: float = 0.15          # 띠: 박스 아래 끝 위로 박스 높이의 이 비율
    grid_below: float = 0.10          #     아래로 이 비율
    # 특허 (c)(d)를 발 위치 다듬기·발 확인에 쓰는 선택. 기록 평가(11-18)에서 둘 다 나빠지거나 효과가 없어 기본 끔:
    # 접지선으로 다듬으면 1~2m 중앙 오차 8→13%, 발이 가려진 사람 20명을 하나도 못 걸렀다(변화량이 늘 20을 넘음).
    grid_contact: bool = False
    grid_check: bool = False
    # 바닥 평면을 접지 거리 계산에만 깊이 잡음(거리 제곱) 가중 최소제곱으로 다시 맞춘다(장애물 판정의 바닥은 그대로).
    refine_plane: bool = True
    refine_stride: int = 4
    refine_max_tilt_deg: float = 3.0  # 다시 맞춘 평면이 RANSAC 바닥과 이보다 기울거나
    refine_max_height_m: float = 0.05 # 카메라 높이가 이보다 달라지면 RANSAC 바닥을 그대로 쓴다
    # 가림 판정: 박스 바로 아래 12px 깊이가 바닥보다 이만큼 높으면 앞에 가리는 물체가 있다고 보고 거리를 내지 않는다. 0이면 안 봄.
    hidden_height_m: float = 0.08
    # 접지 확인(12-10): 박스 아래 15% 안 사람 몸 깊이 점 중 낮은 쪽(5%)이 바닥 위 이 높이를 넘으면 바닥에 이어지지 않은 사람
    # (단상·계단·물건 위) → not_grounded(접지 거리 측정 불가, 최종 거리는 깊이로). 0이면 안 봄.
    contact_max_height_m: float = 0.15
    agree_abs_m: float = 0.5          # 깊이·기하 차이 허용: max(abs, ratio × 깊이). 걸을 때 앞발과 몸통 깊이가 0.3~0.4m 다르다
    agree_ratio: float = 0.15

    def validate(self):
        if not (0 <= self.min_range_m < self.max_range_m and self.bottom_margin_px >= 0 and abs(self.contact_offset_px) < 100
                and 0 < self.floor_height_min_m < self.floor_height_max_m and self.grid_cells >= 2
                and self.grid_threshold > 0 and self.grid_above > 0 and self.grid_below >= 0
                and self.refine_stride >= 1 and self.refine_max_tilt_deg > 0 and self.refine_max_height_m > 0
                and self.hidden_height_m >= 0 and self.contact_max_height_m >= 0
                and self.agree_abs_m >= 0 and self.agree_ratio >= 0 and self.min_height_m >= 0
                and (self.max_height_m == 0 or self.max_height_m > self.min_height_m)):
            raise ValueError("ground_range_* 설정(거리 범위·바닥 높이 범위·격자·허용 차이)을 확인하세요.")
        return self


def patent_distance(h, fov_deg, image_h, y, phi_deg):
    """특허 청구항 7: d = h·tan(α+φ), α = fov/H·(H−y). φ = 수직 아래에서 화면 아래 끝 광선까지 각도(도).
    y는 위에서 잰 세로 화소. 화각을 화소에 선형으로 나눈 근사라서 화면 가운데 행에서만 핀홀 계산과 정확히 같다."""
    alpha = math.radians(fov_deg) / image_h * (image_h - y)
    angle = alpha + math.radians(phi_deg)
    return h * math.tan(angle) if angle < math.pi / 2 else math.inf


def ray_floor(u, v, k, normal, d):
    """화소 (u, v) 광선과 바닥 평면(normal·p + d = 바닥 위 높이, 광학 좌표)의 교점. 광선이 바닥으로 안 내려가면 None.
    k: 3×3 행 우선 9개."""
    ray = np.array([(u - k[2]) / k[0], (v - k[5]) / k[4], 1.0])
    down = float(np.dot(normal, ray))
    if down >= -1e-6:
        return None
    return ray * (-d / down)


def floor_distance(point, normal, d):
    """카메라 바로 아래 바닥점에서 바닥 위 점까지 거리(m)."""
    return float(np.linalg.norm(np.asarray(point) + d * np.asarray(normal)))


def grid_contact(gray, box, config):
    """특허 (b)~(d)를 사람 박스 아래 띠에 적용. 반환 dict(v: 접지선 화소 행, jump: 경계 행 평균 차이,
    change: 경계 이웃 두 행의 옆 칸 차이 최대, object: change ≥ 임계치) 또는 띠가 너무 작으면 None."""
    H, W = gray.shape[:2]
    x1, y1, x2, y2 = box
    bh = y2 - y1
    top = int(max(0, math.floor(y2 - config.grid_above * bh)))
    bottom = int(min(H, math.ceil(y2 + config.grid_below * bh)))
    left, right = int(max(0, math.floor(x1))), int(min(W, math.ceil(x2)))
    n = config.grid_cells
    if bottom - top < n or right - left < n:
        return None
    # INTER_AREA 축소 = 칸마다 평균(특허 b)
    cells = cv2.resize(gray[top:bottom, left:right].astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
    rows = cells.mean(axis=1)
    diff = np.abs(np.diff(rows))
    i = int(np.argmax(diff))                         # 특허 c: 행 평균 차이가 가장 큰 구간
    v = top + (i + 1) * (bottom - top) / n
    change = float(np.abs(np.diff(cells[i:i + 2], axis=1)).max())   # 특허 d: 경계에 이웃한 두 행
    return dict(v=float(v), jump=float(diff[i]), change=change, object=change >= config.grid_threshold)


def floor_plane(floor, normal, d, config):
    """장면의 바닥 평면을 쓸 수 있으면 (normal, d), 아니면 None. 이번 프레임에서 찾은 평면(ransac·tracked)만 쓰고
    카메라 높이가 범위 밖이면(엉뚱한 면) 버린다. 장착값 평면은 리프트·기울기 변화를 못 따라가 쓰지 않는다."""
    if floor.get("source") not in ("ransac", "tracked"):
        return None
    if not (config.floor_height_min_m <= d <= config.floor_height_max_m):
        return None
    return np.asarray(normal, float), float(d)


def refine_plane(depth_m, k, plane, config):
    """바닥 평면 (normal, d)(광학 좌표)을 둘레 깊이 점으로 다시 맞춘다. 허용 두께·무게를 깊이 잡음(거리 제곱)에 맞춰
    가까운 바닥이 더 크게 작용하게 한다(멀리 튄 점·반사에 덜 끌린다). 너무 달라지거나 점이 적으면 처음 평면을 그대로 돌려준다."""
    if plane is None or not config.refine_plane:
        return plane
    points, _, _ = back_project(depth_m, k, config.refine_stride)
    points = points.astype(np.float64)
    normal, d = np.asarray(plane[0], float), float(plane[1])
    z2 = points[:, 2] ** 2
    tolerance = np.clip(0.015 + 0.004 * z2, 0.02, 0.06)
    weight = (0.01 + 0.004 * z2) ** -2.0
    for _ in range(3):
        near = np.abs(points @ normal + d) <= tolerance
        if near.sum() < 200:
            return plane
        p, w = points[near], weight[near]
        center = (p * w[:, None]).sum(0) / w.sum()
        q = p - center
        new = np.linalg.eigh((q * w[:, None]).T @ q)[1][:, 0]
        normal = -new if new @ normal < 0 else new
        d = -float(normal @ center)
    cosine = float(np.clip(normal @ np.asarray(plane[0], float), -1.0, 1.0))
    if (math.degrees(math.acos(cosine)) > config.refine_max_tilt_deg or abs(d - plane[1]) > config.refine_max_height_m
            or not config.floor_height_min_m <= d <= config.floor_height_max_m):
        return plane
    return normal, d


def hidden_below(depth_m, k, box, plane, config):
    """박스 바로 아래 12px(가운데 60% 폭)가 바닥보다 hidden_height_m 넘게 높으면 True(앞 물체가 발을 가림).
    깊이가 모자라면 판단할 수 없으므로 False(거르지 않음)."""
    H, W = depth_m.shape
    x1, _, x2, y2 = box
    rows = slice(int(min(H - 1, y2)), int(min(H, y2 + 12)))
    cols = slice(int(max(0, x1 + 0.2 * (x2 - x1))), int(min(W, x2 - 0.2 * (x2 - x1))))
    patch = depth_m[rows, cols]
    if patch.shape[0] < 3 or patch.shape[1] < 1:
        return False
    vv, uu = np.nonzero(np.isfinite(patch) & (patch > 0.3) & (patch < 8.0))
    if len(vv) < 15:
        return False
    z = patch[vv, uu].astype(float)
    u, v = uu + cols.start, vv + rows.start
    height = plane[0] @ np.stack([(u - k[2]) / k[0], (v - k[5]) / k[4], np.ones(len(z))]) * z + plane[1]
    return bool(np.median(height) > config.hidden_height_m)


def contact_height(depth_m, k, box, plane, z_ref, min_points=20):
    """사람 발 부분(박스 아래 15%·가운데 60% 폭)에서 사람 몸 거리 근처(z_ref ± max(0.4m, 15%)) 깊이 점 중 바닥 위 3cm 넘는
    점들의 낮은 쪽 5% 높이(m). 바닥 자체(3cm 이하)는 뺀다. 점이 모자라면 None(판단 못 함)."""
    if z_ref is None or not math.isfinite(z_ref):
        return None
    H, W = depth_m.shape
    x1, y1, x2, y2 = box
    rows = slice(int(max(0, y2 - 0.15 * (y2 - y1))), int(min(H, y2)))
    cols = slice(int(max(0, x1 + 0.2 * (x2 - x1))), int(min(W, x2 - 0.2 * (x2 - x1))))
    patch = depth_m[rows, cols]
    near = np.isfinite(patch) & (np.abs(patch - z_ref) <= max(0.4, 0.15 * z_ref))
    vv, uu = np.nonzero(near)
    if len(vv) < min_points:
        return None
    z = patch[vv, uu].astype(float)
    u, v = uu + cols.start, vv + rows.start
    height = plane[0] @ (np.stack([(u - k[2]) / k[0], (v - k[5]) / k[4], np.ones(len(z))]) * z) + plane[1]
    body = height[height > 0.03]
    if len(body) < min_points // 2:
        return None
    return float(np.percentile(body, 5))


def estimate(item, gray, k, plane, config, depth_m=None):
    """사람 한 명의 기하 거리. 반환 dict(status, floor_m, z_m, point, contact_uv, grid).
    status: ok / not_ground_class / no_floor / clipped_bottom / grid_reject / above_horizon / out_of_range / size_mismatch /
    foot_hidden / not_grounded. depth_m(정합 깊이 m)이 있으면 발 가림(foot_hidden)과 바닥 접지(not_grounded, contact_height_m)도 본다.
    접지 확인의 사람 몸 거리는 item["depth"]["z_m"](깊이 ROI)이 있으면 그것, 없으면 접지 거리."""
    out = dict(status="ok", floor_m=None, z_m=None, point=None, contact_uv=None, grid=None)
    if item["class_name"] not in config.classes:
        out["status"] = "not_ground_class"
        return out
    if plane is None:
        out["status"] = "no_floor"
        return out
    H = gray.shape[0]
    x1, y1, x2, y2 = item["box_xyxy"]
    if y2 >= H - 1 - config.bottom_margin_px:
        out["status"] = "clipped_bottom"
        return out
    grid = grid_contact(gray, item["box_xyxy"], config) if (config.grid_contact or config.grid_check) else None
    out["grid"] = grid
    if config.grid_check and grid is not None and not grid["object"]:
        out["status"] = "grid_reject"
        return out
    u, v = (x1 + x2) / 2, float(y2) - config.contact_offset_px * H / 480.0
    if config.grid_contact and grid is not None:
        v = grid["v"]
    out["contact_uv"] = [float(u), v]
    point = ray_floor(u, v, k, plane[0], plane[1])
    if point is None:
        out["status"] = "above_horizon"
        return out
    dist = floor_distance(point, plane[0], plane[1])
    out.update(floor_m=dist, z_m=float(point[2]), point=[float(p) for p in point])
    if not (config.min_range_m <= dist <= config.max_range_m):
        out["status"] = "out_of_range"
    elif y1 > config.bottom_margin_px and (config.min_height_m > 0 or config.max_height_m > 0):
        size = (y2 - y1) * float(point[2]) / k[4]
        out["height_m"] = size
        if (config.min_height_m > 0 and size < config.min_height_m) or (config.max_height_m > 0 and size > config.max_height_m):
            out["status"] = "size_mismatch"
    # 다른 판정을 다 통과한 사람만 본다(다른 상태의 뜻·수가 바뀌지 않게).
    if out["status"] == "ok" and depth_m is not None and config.hidden_height_m > 0 and hidden_below(depth_m, k, item["box_xyxy"], plane, config):
        out["status"] = "foot_hidden"
    if out["status"] == "ok" and depth_m is not None and config.contact_max_height_m > 0:
        z_ref = (item.get("depth") or {}).get("z_m")
        z_ref = z_ref if z_ref is not None and math.isfinite(z_ref) else out["z_m"]
        low = contact_height(depth_m, k, item["box_xyxy"], plane, z_ref)
        out["contact_height_m"] = low
        if low is not None and low > config.contact_max_height_m:
            out["status"] = "not_grounded"
    return out


def fuse(depth, ground, config):
    """깊이 ROI(legacy_core 기록: z_m·status)와 기하 결과 → 최종 거리(광학 Z, depth_z_m과 같은 뜻).
    반환 dict(z_m, source: depth/ground/none, valid, suspect)."""
    dz = depth.get("z_m")
    dz = dz if depth.get("status") in DEPTH_OK and dz is not None and math.isfinite(dz) else None
    g = ground["z_m"] if ground["status"] == "ok" else None
    if dz is not None and g is not None:
        if abs(g - dz) <= max(config.agree_abs_m, config.agree_ratio * dz):
            return dict(z_m=dz, source="depth", valid=True, suspect=False)
        # 깊이가 유리 너머·다리 사이 배경을 찍었거나 접지점이 틀림. 안전 쪽(가까운 값)을 쓰고 표시한다.
        return dict(z_m=min(dz, g), source="ground" if g < dz else "depth", valid=True, suspect=True)
    if dz is not None:
        return dict(z_m=dz, source="depth", valid=True, suspect=False)
    if g is not None:
        return dict(z_m=g, source="ground", valid=True, suspect=False)
    return dict(z_m=math.nan, source="none", valid=False, suspect=False)


def fill_position(position, box, ground, k, config):
    """발행 위치(/amr/vision/detections 사람 항목, 광학 좌표 m)를 접지 거리로 메우거나 바꾼다(2026-11-23).
    접지 거리가 IPC 화면·Jetson 4B 측정값·ACS 이벤트 거리까지 가도록 한다(과제 "IPC·Jetson 둘 다 활용").
    - 발행 위치가 없음(NaN) → 접지 거리로 메움(source ground_range)
    - 발행 위치가 접지 거리보다 max(agree_abs_m, agree_ratio·z) 넘게 멂(유리 너머·배경을 찍음) → 가까운 접지 거리로(ground_range_suspect)
    - 그 밖(위치가 맞거나 더 가까움, 접지 거리 없음) → None(그대로)
    새 위치 = 박스 가운데 화소 광선 위 광학 Z = 접지 거리(scene.roi_point와 같은 방식)."""
    if ground is None or ground.get("status") != "ok":
        return None
    gz = ground.get("z_m")
    if gz is None or not math.isfinite(gz):
        return None
    pz = position[2] if position is not None and len(position) == 3 else math.nan
    if pz is not None and math.isfinite(pz):
        if pz - gz <= max(config.agree_abs_m, config.agree_ratio * pz):
            return None
        source = "ground_range_suspect"
    else:
        source = "ground_range"
    x1, y1, x2, y2 = box
    u, v = (x1 + x2) / 2, (y1 + y2) / 2
    return [(u - k[2]) * gz / k[0], (v - k[5]) * gz / k[4], float(gz)], source
