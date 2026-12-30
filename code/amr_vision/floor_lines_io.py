"""바닥 선 노드의 토픽 읽기·쓰기(ROS 없이 검사 가능, 2026-12-10).
받는 JSON(/amr/vision/floor_plane, /amr/vision/ground_range)은 vision_node가 원본(발행) 영상·광학 좌표로 낸다.
노드는 안에서 영상을 바로 세워(image_rotation_deg) 처리하므로 들어올 때 내부 좌표로, 나갈 때 원본 좌표로 돌린다.
"""
import math

import numpy as np

from . import floor_lines as fl
from . import orientation


def plane_from_message(data, rotation):
    """/amr/vision/floor_plane JSON → 내부(바로 선) 광학 좌표 (normal, d), stamp_ns. 180°면 x·y 부호 반전(자기 역변환)."""
    n = orientation.point_to_source(data["normal"], rotation)
    return (np.asarray(n, float), float(data["d"])), int(data["stamp_ns"])


def people_from_message(data, rotation, width, height):
    """/amr/vision/ground_range JSON → 그림용 사람 목록(내부 영상 박스). 접지 거리는 vision_node 값을 그대로 쓴다."""
    out = []
    for it in data.get("items", []):
        out.append(dict(box=orientation.box_to_source(it["box_xyxy"], width, height, rotation), status=it["ground_status"],
                        floor_m=it.get("ground_floor_m"), depth_z_m=it.get("depth_z_m")))
    return out


def lines_message(stamp, frame_id, lines, normal, rotation, width, height, max_points=24):
    """인정된 선 → /amr/vision/floor_lines JSON(schema 1).
    distance_m: 카메라 바로 아래 바닥점에서 선까지 바닥 위 수직 거리. floor_point_m·floor_dir: 바닥 좌표(x 오른쪽 +, y 앞 +)의 선 위 한 점·방향.
    angle_deg: 진행 방향과 선 사이 각(0 나란함 ~ 90 가로지름), ahead_m: 진행 방향에서 선과 만나는 앞 거리(없으면 null),
    lateral_m: 옆 거리(+ 오른쪽, 진행 방향과 60° 안으로 나란한 선만).
    points_px: 원본(발행) 컬러 영상 화소의 선 위 점들."""
    out = []
    for l in lines:
        c, dv = fl.line_floor(l, normal)
        px = l["line_px"][::max(1, math.ceil(len(l["line_px"]) / max_points))]
        if rotation == 180:
            px = [[(width - 1) - u, (height - 1) - v] for u, v in px]
        out.append(dict(color=l["color"], distance_m=round(float(l["dist"]), 3), method=l["method"],
                        angle_deg=l.get("angle_deg"), ahead_m=l.get("ahead_m"), lateral_m=l.get("lateral_m"),
                        floor_point_m=[round(v, 3) for v in c], floor_dir=[round(v, 4) for v in dv],
                        points_px=[[round(float(u), 1), round(float(v), 1)] for u, v in px]))
    return dict(schema_version=1, stamp_ns=int(stamp), frame_id=frame_id, lines=out)


def ground_by_id(data):
    """/amr/vision/ground_range JSON → {id("t<추적 번호>"): dict(status, floor_m)}. 사람 박스는 /amr/vision/objects에서 받고
    거리 글자만 같은 추적 번호로 붙인다(12-11: ground_range는 장면 처리 주기라 박스가 늦게 따라왔다)."""
    return {it["id"]: dict(status=it["ground_status"], floor_m=it.get("ground_floor_m")) for it in (data or {}).get("items", [])}


def people_from_objects(objects, ground, depth_by_id, rotation, width, height, person="person"):
    """/amr/vision/objects(YOLO 주기) 사람 → 그림용 사람 목록(내부 영상 박스). objects: [(track_id, class_name, box_xyxy 원본 영상)].
    추적 번호가 ground_range에 있으면 그 상태·접지 거리, 없으면 status="unknown"(아직 계산 전). depth_by_id: 노드가 잰 바닥 기준 깊이 거리."""
    out = []
    for tid, name, box in objects:
        if name != person:
            continue
        key = "t%d" % tid if tid >= 0 else None
        g = ground.get(key) if key else None
        out.append(dict(box=orientation.box_to_source(box, width, height, rotation), track_id=tid,
                        status=g["status"] if g else "unknown", floor_m=g["floor_m"] if g else None,
                        depth_m=depth_by_id.get(key) if key else None))
    return out
