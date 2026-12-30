"""바닥 선(출입통제선·안전 테이프) 노드(2026-12-10). 특허 10-2928236 적용 과제(experiments/ground_range README 13~22절).

amr_vision 노드(vision_node)는 그대로 두고, 그 노드가 내는 결과를 받아 따로 처리한다(Jetson과 같은 데이터 계약).
  받음: 카메라 컬러·깊이(vision_node와 같은 토픽·QoS), /amr/vision/floor_plane(바닥 평면 JSON),
        /amr/vision/objects(YOLO 추적 결과, 사람 박스), /amr/vision/ground_range(사람 접지 거리 JSON, 추적 번호로 박스에 붙임)
  냄:   /amr/vision/floor_lines(인정된 바닥 선 JSON, schema_version 1)
        /amr/vision/floor_lines_image/compressed(결과 그림 JPEG: 사람·선·거리 + 옆 칸 지도·목록, 받는 쪽이 있을 때만)
선 검출은 floor_lines.detect(DEFAULT)를 max_rate_hz 이하로 최신 프레임에만 하고, 같은 선이 keep_frames번 연속 보여야 인정한다.
영상 방향은 vision_node와 같은 image_rotation_deg(0/180)로 안에서 바로 세우고, 발행 좌표는 원본 영상 기준으로 돌린다.
"""
import json
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import String
from amr_vision_msgs.msg import TrackedObjectArray

from . import floor_lines as fl
from . import ground_range as gr
from . import orientation
from .floor_lines_io import ground_by_id, lines_message, people_from_objects, plane_from_message
from .floor_lines_view import Painter
from .validation import depth_in_meters, stamp_ns

DEFAULTS = dict(
    color_topic="/camera/color/image_raw", depth_topic="/camera/depth/image_raw", color_info_topic="/camera/color/camera_info",
    floor_plane_topic="/amr/vision/floor_plane", ground_range_topic="/amr/vision/ground_range", objects_topic="/amr/vision/objects",
    lines_topic="/amr/vision/floor_lines", image_topic="/amr/vision/floor_lines_image/compressed",
    image_rotation_deg=0, depth_16u_scale_m=0.001, sync_slop_s=0.03,
    max_rate_hz=10.0,          # 선 검출 상한(1.5m/s 주행: 연속 3번 = 0.3초 = 0.45m)
    keep_frames=3, max_gap_s=0.5,
    plane_max_age_s=1.0,       # 이보다 오래된 바닥은 안 씀(선 검출 안 함)
    people_max_age_s=0.5,      # 사람 박스(objects)의 영상과 시각 차 상한
    ground_max_age_s=1.0,      # 거리 글자(ground_range)를 같은 추적 번호 박스에 붙여 쓰는 시각 차 상한
    contact_offset_px=6.0,     # 지도에 사람 점 찍을 때 박스 아래 끝에서 올리는 화소(ground_range_contact_offset_px와 같게)
    image_max_rate_hz=5.0,     # 결과 그림 토픽(네트워크) 상한
    window_max_rate_hz=15.0,   # 이 PC 화면 창 상한(카메라 영상마다 최근 결과를 얹어 그림)
    jpeg_quality=80, show_window=False,
    **{"site_" + k: v for k, v in fl.SITE.items()})   # 현장 조정값(floor_lines.SITE, vision.yaml site_*)


class FloorLinesNode(Node):
    def __init__(self):
        super().__init__("amr_floor_lines")
        s = {k: self.declare_parameter(k, v).value for k, v in DEFAULTS.items()}
        self.s = s
        self.rotation = orientation.check(int(s["image_rotation_deg"]))
        self.bridge = CvBridge()
        self.tracker = fl.LineTracker(keep=int(s["keep_frames"]), max_gap_s=float(s["max_gap_s"]))
        self.detect_kw = fl.site_kwargs({k[5:]: v for k, v in s.items() if k.startswith("site_")})
        self.painter = Painter()
        self.k_source, self.plane_msg, self.people_msg, self.objects = None, None, None, None
        self.depth_by_id = {}       # 추적 번호 → 바닥 기준 깊이 거리(처리 때 잰 값)
        self.packet, self.lock, self.wake = None, threading.Lock(), threading.Event()
        self.stats = dict(frames=0, processed=0, no_plane=0, lines=0, proc_ms=[], obj_age_ms=[])
        sensor_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        sync = ApproximateTimeSynchronizer([Subscriber(self, Image, s["color_topic"], qos_profile=sensor_qos),
                                            Subscriber(self, Image, s["depth_topic"], qos_profile=sensor_qos)],
                                           queue_size=5, slop=float(s["sync_slop_s"]))
        sync.registerCallback(self.on_pair)
        self.create_subscription(CameraInfo, s["color_info_topic"], self.on_info, sensor_qos)
        self.create_subscription(String, s["floor_plane_topic"], self.on_plane, QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL, history=HistoryPolicy.KEEP_LAST))
        self.create_subscription(String, s["ground_range_topic"], self.on_people, QoSProfile(
            depth=5, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST))
        self.create_subscription(TrackedObjectArray, s["objects_topic"], self.on_objects, QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST))
        self.lines_pub = self.create_publisher(String, s["lines_topic"], QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST))
        self.image_pub = self.create_publisher(CompressedImage, s["image_topic"], sensor_qos)
        self.image_next, self.window_next, self.latest = 0.0, 0.0, None
        self.create_timer(10.0, self.report)
        self.window_canvas = None
        if s["show_window"]:
            self.create_timer(0.03, self.show_timer)
        self.worker = threading.Thread(target=self.work, daemon=True)
        self.worker.start()
        self.get_logger().info(f"바닥 선: {s['lines_topic']}, 그림 {s['image_topic']} (≤{s['image_max_rate_hz']}Hz), "
                               f"선 검출 ≤{s['max_rate_hz']}Hz, 연속 {s['keep_frames']}번, 영상 회전 {self.rotation}°")

    def on_info(self, msg):
        self.k_source = [float(v) for v in msg.k]

    def on_plane(self, msg):
        self.plane_msg = json.loads(msg.data)

    def on_people(self, msg):
        self.people_msg = json.loads(msg.data)

    def on_objects(self, msg):
        self.objects = (stamp_ns(msg.header.stamp),
                        [(int(o.track_id), o.class_name, [float(v) for v in o.bbox_xyxy]) for o in msg.objects])

    def current_people(self, stamp, W, H):
        """영상 시각에 맞는 최신 사람 박스(objects) + 같은 추적 번호의 접지 거리(ground_range)·깊이 거리."""
        s, ob, pm = self.s, self.objects, self.people_msg
        if ob is not None:
            self.stats["obj_age_ms"].append((stamp - ob[0]) / 1e6)
        if ob is None or abs(stamp - ob[0]) / 1e9 > float(s["people_max_age_s"]):
            return []
        fresh = pm is not None and abs(stamp - int(pm["stamp_ns"])) / 1e9 <= float(s["ground_max_age_s"])
        return people_from_objects(ob[1], ground_by_id(pm) if fresh else {}, self.depth_by_id, self.rotation, W, H)

    def add_points(self, people, k, plane, H):
        """지도에 찍을 사람 접지점(박스 아래 끝에서 contact_offset_px 올린 화소의 바닥 교점)."""
        for p in people:
            x1, y1, x2, y2 = p["box"]
            pt = None if plane is None else gr.ray_floor((x1 + x2) / 2, y2 - float(self.s["contact_offset_px"]) * H / 480.0,
                                                          k, plane[0], plane[1])
            p["point"] = None if pt is None else [float(v) for v in pt]

    def on_pair(self, color_msg, depth_msg):
        self.stats["frames"] += 1
        with self.lock:
            self.packet = (color_msg, depth_msg)      # 최신만(밀린 프레임은 버림)
        self.wake.set()
        self.draw_frame(color_msg)

    def draw_frame(self, color_msg):
        """12-10 A·B: 결과 그림을 선 검출과 떼어, 카메라 영상이 올 때마다 그 영상에 가장 최근 결과를 얹는다(뚝뚝 끊김 줄임).
        창은 window_max_rate_hz, 토픽(네트워크)은 image_max_rate_hz 이하. 선·박스는 영상보다 최대 한 번 처리만큼 늦게 따라간다."""
        s, now = self.s, time.monotonic()
        want_topic = self.image_pub.get_subscription_count() > 0 and now >= self.image_next
        want_window = bool(s["show_window"]) and now >= self.window_next
        if not (want_topic or want_window) or self.latest is None:
            return
        color = orientation.rotate_image(self.bridge.imgmsg_to_cv2(color_msg, desired_encoding="bgr8"), self.rotation)
        k, plane, _, kept, pending, info = self.latest
        H, W = color.shape[:2]
        people = self.current_people(stamp_ns(color_msg.header.stamp), W, H)    # 12-11: 박스는 YOLO 주기로 새로
        self.add_points(people, k, plane, H)
        canvas = self.painter.draw(color, k, plane, people, kept, pending, info)
        if want_topic:
            self.image_next = now + 1.0 / float(s["image_max_rate_hz"])
            ok, jpg = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, int(s["jpeg_quality"])])
            if ok:
                self.image_pub.publish(CompressedImage(header=color_msg.header, format="jpeg", data=jpg.tobytes()))
        if want_window:
            self.window_next = now + 1.0 / float(s["window_max_rate_hz"])
            self.window_canvas = canvas

    def work(self):
        period, next_start = 1.0 / float(self.s["max_rate_hz"]), 0.0
        while rclpy.ok() and self.context.ok():
            if not self.wake.wait(0.5):
                continue
            delay = next_start - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            with self.lock:
                packet, self.packet = self.packet, None
                self.wake.clear()
            if packet is None or self.k_source is None:
                continue
            next_start = time.monotonic() + period
            try:
                self.process(*packet)
            except Exception as exc:   # 한 프레임 오류로 노드가 멈추지 않게
                self.get_logger().error(f"바닥 선 처리 오류: {exc}", throttle_duration_sec=5.0)

    def process(self, color_msg, depth_msg):
        s, t0 = self.s, time.perf_counter()
        stamp = stamp_ns(color_msg.header.stamp)
        color = orientation.rotate_image(self.bridge.imgmsg_to_cv2(color_msg, desired_encoding="bgr8"), self.rotation)
        raw = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
        z = orientation.rotate_image(depth_in_meters(raw, depth_msg.encoding, float(s["depth_16u_scale_m"])), self.rotation)
        H, W = color.shape[:2]
        if z.shape != (H, W):
            z = cv2.resize(z, (W, H), interpolation=cv2.INTER_NEAREST)
        k = orientation.rotate_k(self.k_source, W, H, self.rotation)
        plane = None
        if self.plane_msg is not None:
            p, pstamp = plane_from_message(self.plane_msg, self.rotation)
            if abs(stamp - pstamp) / 1e9 <= float(s["plane_max_age_s"]):
                plane = p
        people = self.current_people(stamp, W, H)
        lines, kept = [], []
        if plane is None:
            self.stats["no_plane"] += 1
        else:
            n, d = plane
            depth = {}
            for p in people:
                if p["track_id"] >= 0:
                    depth["t%d" % p["track_id"]] = fl.body_floor_distance(z, k, p["box"], n, d)
            self.depth_by_id = depth
            lines = fl.detect(color, z, k, n, d, exclude_boxes=[p["box"] for p in people], **self.detect_kw)
        kept = self.tracker.update(stamp / 1e9, lines)
        if plane is not None:
            self.lines_pub.publish(String(data=json.dumps(lines_message(stamp, color_msg.header.frame_id, kept, plane[0],
                                                                        self.rotation, W, H), allow_nan=False)))
        self.stats["processed"] += 1
        self.stats["lines"] += len(kept)
        self.stats["proc_ms"].append((time.perf_counter() - t0) * 1e3)
        pending = [l for l in lines if not any(l is m for m in kept)]
        info = f"바닥 {plane[1]:.2f}m" if plane is not None else "바닥 없음(floor_plane 확인)"
        self.latest = (k, plane, people, kept, pending, info)     # 그림은 카메라 영상이 올 때마다 이 결과를 얹어 그림(draw_frame)

    def show_timer(self):
        canvas, self.window_canvas = self.window_canvas, None
        if canvas is not None:
            cv2.imshow("amr_floor_lines", canvas)
        cv2.waitKey(1)

    def report(self):
        st = self.stats
        ms = np.median(st["proc_ms"]) if st["proc_ms"] else float("nan")
        age = np.median(st["obj_age_ms"]) if st["obj_age_ms"] else float("nan")
        self.get_logger().info(f"10초: 받은 프레임 {st['frames']}, 처리 {st['processed']}(중앙 {ms:.0f}ms), 바닥 없음 {st['no_plane']}, "
                               f"인정 선 {st['lines']}, 사람 박스 나이 중앙 {age:.0f}ms")
        self.stats = dict(frames=0, processed=0, no_plane=0, lines=0, proc_ms=[], obj_age_ms=[])


def main():
    rclpy.init()
    node = FloorLinesNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):   # Ctrl+C·launch 종료
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
