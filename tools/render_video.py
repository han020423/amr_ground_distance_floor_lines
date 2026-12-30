"""녹화 bag → 결과 영상(mp4): 사람 거리·측정 불가 이유, 바닥 선과 거리, 위에서 본 작은 지도.
사용(ROS 2 Jazzy 환경): python3 render_video.py <bag 폴더> <출력.mp4> [--repo ~/amr_detection] [--models <모델 폴더>]
                                      [--step 2] [--rot180] [--start 0] [--end 0]
  --repo: 이 기능을 넣은 amr_detection 저장소(docs/3_설치_실행.md). 기본은 환경변수 AMR_DETECTION 또는 ~/amr_detection
  --models: YOLO INT8 모델 폴더(epoch22_int8_openvino_model·yolo11s_coco_int8_openvino_model이 있는 곳). 기본 <repo>/ros_ws/src/amr_vision/models
  --rot180: 카메라를 뒤집어 달고 회전 없이 녹화한 경우(2026-12-10 사무실 녹화가 이 경우)
프레임마다(step장마다) 노드와 같은 처리: 바닥(장착값 자동 추정 + RANSAC + refine_plane) → 사람(지금 모델) → ground_range.estimate
→ floor_lines.detect(DEFAULT) → LineTracker(연속 3번) → floor_lines_view.Painter. 영상은 원래 속도로 재생되게(fps = 원래 fps / step).
사람 '깊이'는 박스 가운데 깊이 점을 바닥에 내린 거리(floor_lines.body_floor_distance, 접지 거리와 같은 기준). 접지 확인의 z_ref는
박스 가운데 깊이 중앙값(노드 깊이 ROI의 근사). 노드(floor_lines_node)는 사람 상태·접지 거리를 /amr/vision/ground_range에서 받는다.
"""
import argparse, os, sys, time
from dataclasses import replace
from pathlib import Path

import cv2, numpy as np, yaml
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--repo", default=os.environ.get("AMR_DETECTION", "~/amr_detection"))
ROOT = Path(os.path.expanduser(_pre.parse_known_args()[0].repo))
sys.path.insert(0, str(ROOT / "ros_ws/src/amr_vision"))
from amr_vision import ground_range as gr  # noqa: E402
from amr_vision import obstacles as ob  # noqa: E402
from amr_vision import inference as inf  # noqa: E402
from amr_vision import floor_lines as fl  # noqa: E402
from amr_vision.floor_lines_view import Painter  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("bag")
ap.add_argument("out")
ap.add_argument("--step", type=int, default=2)
ap.add_argument("--rot180", action="store_true")
ap.add_argument("--start", type=float, default=0)
ap.add_argument("--end", type=float, default=0)
ap.add_argument("--repo", default=str(ROOT))
ap.add_argument("--models", default="")
a = ap.parse_args()

P = yaml.safe_load(open(ROOT / "ros_ws/src/amr_vision/config/vision.yaml", encoding="utf-8"))["amr_vision"]["ros__parameters"]
MOUNT = ("camera_height_m", "camera_pitch_deg", "camera_roll_deg")
INITIAL = ob.ObstacleConfig(**{f: P[k] for f in ob.ObstacleConfig.__dataclass_fields__
                               for k in ((f if f in MOUNT else "obstacle_" + f),) if k in P}).validate()
GC = replace(gr.GroundRangeConfig(), **{f: (tuple(P["ground_range_" + f]) if isinstance(P["ground_range_" + f], list) else P["ground_range_" + f])
                                         for f in gr.GroundRangeConfig.__dataclass_fields__ if "ground_range_" + f in P}).validate()   # 노드와 같은 설정
SHARE = Path(os.path.expanduser(a.models)) if a.models else ROOT / "ros_ws/src/amr_vision/models"
det, device, _ = inf.load_fusion_detector(SHARE / "epoch22_int8_openvino_model", SHARE / "yolo11s_coco_int8_openvino_model",
                                          "openvino", "intel:cpu", 0.25, num_threads=0)
painter, tracker = Painter(), fl.LineTracker(keep=3)


def to_image(msg):
    if msg.encoding in ("rgb8", "bgr8"):
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if msg.encoding == "rgb8" else img.copy()
    return np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.width).copy()


def body_depth(z, box):
    x1, y1, x2, y2 = box
    zz = z[int(y1 + .3 * (y2 - y1)):int(y1 + .7 * (y2 - y1)), int(x1 + .3 * (x2 - x1)):int(x2 - .3 * (x2 - x1))]
    zz = zz[(zz > 0.3) & (zz < 10)]
    return float(np.median(zz)) if len(zz) > 20 else None


r = rosbag2_py.SequentialReader()
r.open(rosbag2_py.StorageOptions(uri=a.bag, storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
types = {t.name: t.type for t in r.get_all_topics_and_types()}
meta = yaml.safe_load(open(os.path.join(a.bag, "metadata.yaml")))["rosbag2_bagfile_information"]
n_col = next(t["message_count"] for t in meta["topics_with_message_count"] if t["topic_metadata"]["name"] == "/camera/color/image_raw")
fps = n_col / (meta["duration"]["nanoseconds"] / 1e9) / a.step
r.set_filter(rosbag2_py.StorageFilter(topics=["/camera/color/image_raw", "/camera/depth/image_raw", "/camera/color/camera_info"]))
start, K, cfg, est, n_color, writer, n_out = None, None, None, [], 0, None, 0
depth_q, pending, proc_times = [], [], []
while r.has_next():
    topic, data, t = r.read_next()
    start = start or t
    if a.end and (t - start) / 1e9 > a.end + 1:
        break
    if topic.endswith("camera_info"):
        K = [float(v) for v in deserialize_message(data, get_message(types[topic])).k]
        continue
    if topic.endswith("depth/image_raw"):
        depth_q = (depth_q + [(t, data)])[-6:]
    else:
        n_color += 1
        if n_color % a.step == 0 and (t - start) / 1e9 >= a.start:
            pending.append((t, data))
    for ct, cdata in list(pending):
        if not depth_q or depth_q[-1][0] <= ct:
            continue
        pending.remove((ct, cdata))
        t0 = time.perf_counter()
        best = min(depth_q, key=lambda x: abs(x[0] - ct))
        color = to_image(deserialize_message(cdata, get_message(types["/camera/color/image_raw"])))
        z = to_image(deserialize_message(best[1], get_message(types["/camera/depth/image_raw"]))).astype(np.float32) / 1000
        k = list(K)
        if a.rot180:
            color, z = color[::-1, ::-1].copy(), z[::-1, ::-1].copy()
            k[2], k[5] = z.shape[1] - 1 - k[2], z.shape[0] - 1 - k[5]
        ts = (ct - start) / 1e9
        if cfg is None:
            e = ob.estimate_mount(z, k, INITIAL, seed=len(est), height_tolerance_m=P["obstacle_auto_mount_height_tolerance_m"],
                                  max_tilt_deg=P["obstacle_auto_mount_max_tilt_deg"])
            if e:
                est.append(e)
            if len(est) >= P["obstacle_auto_mount_frames"]:
                m = ob.combine_mount(est, P["obstacle_auto_mount_min_agree"], P["obstacle_auto_mount_max_height_dev_m"],
                                     P["obstacle_auto_mount_max_angle_dev_deg"])
                cfg = replace(INITIAL, **{q: m[q] for q in MOUNT}) if m else None
                est = [] if m is None else est
        plane, people, lines, kept = None, [], [], []
        if cfg is not None:
            rot = ob.level_rotation(cfg.camera_pitch_deg, cfg.camera_roll_deg)
            pl = ob.fit_floor(ob.back_project(z, k, cfg.stride)[0] @ rot.T.astype(np.float32), cfg, np.random.default_rng(n_out))
            if pl is not None:
                plane = gr.refine_plane(z, k, (rot.T @ np.asarray(pl[0]), float(pl[1])), GC)
                b = det.predict(color, conf=0.25, imgsz=640, device=device, iou=.7, max_det=300, rect=False, quantize=32,
                                augment=False, verbose=False)[0].boxes.data.cpu().numpy()
                boxes = [list(map(float, x[:4])) for x in b[b[:, 5] == det.fine_person]]
                gray = np.zeros((z.shape[0], 1), np.uint8)
                for box in boxes:
                    dz = body_depth(z, box)
                    g = gr.estimate(dict(class_name="person", box_xyxy=box, depth=dict(z_m=dz)), gray, k, plane, GC, z)
                    people.append(dict(box=box, status=g["status"], floor_m=g["floor_m"], point=g["point"],
                                       depth_m=fl.body_floor_distance(z, k, box, plane[0], plane[1])))
                lines = fl.detect(color, z, k, plane[0], plane[1], exclude_boxes=boxes, **fl.DEFAULT)
        kept = tracker.update(ts, lines)
        pend = [l for l in lines if not any(l is m for m in kept)]
        proc_times.append(time.perf_counter() - t0)
        info = f"{ts:6.1f}s  바닥 {plane[1]:.2f}m" if plane is not None else f"{ts:6.1f}s  바닥 없음"
        out = painter.draw(color, k, plane, people, kept, pend, info)
        if writer is None:
            writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out.shape[1], out.shape[0]))
        writer.write(out)
        n_out += 1
        if n_out % 200 == 0:
            print(f"  {ts:.0f}초 처리, 프레임당 {np.median(proc_times[-200:]) * 1e3:.0f}ms", flush=True)
writer.release()
print(f"영상 {a.out}: {n_out}장, {fps:.1f}fps, 처리 중앙 {np.median(proc_times) * 1e3:.0f}ms/장(사람+바닥+선, 그리기 빼고)")
