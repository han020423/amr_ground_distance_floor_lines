"""바닥 선·사람 거리 결과 그림(2026-12-10, 바닥 선 노드와 녹화 결과 영상이 같이 씀).

영상 위: 사람 박스(거리 잼 = 초록, 측정 불가 = 주황 + 이유)와 거리, 인정된 바닥 선(그 색으로 덧그림 + 거리), 아직 인정 전 선(가는 선).
오른쪽 옆 칸: 위에서 본 작은 지도(카메라 바로 아래 바닥점 기준, 1~4m 원, 사람 점, 선)와 그 아래 지금 잡힌 것 목록(가까운 순).
영상을 가리지 않게 옆에 붙여서 결과 영상은 원래보다 map_px+12 넓다.
거리는 모두 '카메라 바로 아래 바닥점에서 바닥을 따라 잰 거리'(사람은 접지점, 선은 선까지 수직 거리).
한글은 PIL 글꼴로 쓴다(글꼴이 없으면 영문 약자).
"""
import os

import cv2
import numpy as np

from .floor_lines import floor_xy, line_floor

FONT_PATHS = ("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc", "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
              "/mnt/c/Windows/Fonts/malgunbd.ttf", "/mnt/c/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/malgunbd.ttf")
STATUS_KO = {"ok": "", "not_grounded": "발 뜸", "foot_hidden": "발 가림", "out_of_range": "범위 밖", "above_horizon": "발 안 보임",
             "clipped_bottom": "발 잘림", "size_mismatch": "크기 이상", "no_floor": "바닥 없음", "grid_reject": "격자 거름",
             "unknown": "계산 중"}
STATUS_EN = {"ok": "", "not_grounded": "feet up", "foot_hidden": "feet hidden", "out_of_range": "out of range",
             "above_horizon": "no feet", "clipped_bottom": "cut", "size_mismatch": "size", "no_floor": "no floor", "grid_reject": "grid",
             "unknown": "pending"}
LINE_KO = {"green": "초록선", "orange": "빨강선"}
LINE_EN = {"green": "G line", "orange": "R line"}
LINE_BGR = {"green": (40, 230, 40), "orange": (30, 60, 255)}
OK_BGR, NG_BGR = (60, 200, 60), (0, 150, 255)


class Painter:
    """영상에 박스·선·글자·작은 지도를 그린다. 글자는 모았다가 한 번에(PIL 변환 1번)."""

    def __init__(self, font_paths=FONT_PATHS, map_range_m=6.0, map_px=260):
        self.font = {}
        self.korean = False
        try:
            from PIL import ImageFont
            for p in font_paths:
                if os.path.exists(p):
                    self.font = {s: ImageFont.truetype(p, s) for s in (14, 16, 18)}
                    self.korean = True
                    break
        except ImportError:
            pass
        self.map_range_m, self.map_px = map_range_m, map_px

    def draw(self, color, k, plane, people, lines, pending=(), info=""):
        """color: BGR 영상(바로 선 것). k: 3×3 내부값(평평한 9개). plane: (normal, d) 광학 좌표 바닥(없으면 None).
        people: [dict(box, status, floor_m, depth_m, point)] floor_m = 접지 거리, depth_m = 깊이를 같은 기준(바닥 거리)으로 바꾼 값
        (floor_lines.body_floor_distance), point = 광학 좌표 접지점(없으면 None).
        lines: 인정된 선 [dict(color, dist, line_px, c, dv)], pending: 인정 전 선. 반환: 그린 BGR 영상."""
        H, W = color.shape[:2]
        S = self.map_px
        im = np.full((H, W + S + 12, 3), 32, np.uint8)
        im[:, :W] = color
        texts = []
        for l in pending:
            self._poly(im, l["line_px"], LINE_BGR[l["color"]], 1)
        for l in lines:
            px = self._poly(im, l["line_px"], LINE_BGR[l["color"]], 4)
            if px is not None:
                u, v = px[len(px) // 2]
                texts.append(((int(u) - 40, int(v) + 8), self.line_label(l), LINE_BGR[l["color"]], 18))
        for p in people:
            x1, y1, x2, y2 = [int(round(v)) for v in p["box"]]
            ok = p["status"] == "ok" and p.get("floor_m") is not None
            c = OK_BGR if ok else NG_BGR
            cv2.rectangle(im, (x1, y1), (x2, y2), c, 2)
            if ok:
                label = (f"사람 {p['floor_m']:.2f}m" if self.korean else f"P {p['floor_m']:.2f}m")
            elif p["status"] == "unknown":      # 새로 잡힌 사람: 접지 거리 계산 전(측정 불가 아님)
                label = "사람(계산 중)" if self.korean else "P(pending)"
            else:
                reason = (STATUS_KO if self.korean else STATUS_EN).get(p["status"], p["status"])
                label = (f"측정 불가({reason})" if self.korean else f"N/A({reason})")
            if p.get("depth_m") is not None:
                label += f" · 깊이 {p['depth_m']:.2f}m" if self.korean else f" d{p['depth_m']:.2f}"
            texts.append(((x1, max(0, y1 - 22)), label, c, 16))
        if plane is not None:
            self._minimap(im, W + 6, 6, plane, people, lines, texts)
        self._listing(W + 8, S + 16, people, lines, texts)
        if info:
            texts.append(((6, 4), info, (255, 255, 255), 14))
        return self._texts(im, texts)

    def line_label(self, l):
        """가로지르는 선(60° 넘음): 수직 거리. 대각선(30~60°): 진행 방향에서 만나는 앞 거리 + 각. 나란한 선(30° 안): 옆 거리."""
        name = (LINE_KO if self.korean else LINE_EN)[l["color"]]
        ang, ahead, lat = l.get("angle_deg"), l.get("ahead_m"), l.get("lateral_m")
        if ang is not None and ang < 30 and lat is not None:
            side = ("오른쪽" if lat > 0 else "왼쪽") if self.korean else ("R" if lat > 0 else "L")
            return f"{name} {side} {abs(lat):.2f}m"
        if ang is not None and ang < 60 and ahead is not None:
            return (f"{name} 앞 {ahead:.2f}m ({ang:.0f}°)" if self.korean else f"{name} ahead {ahead:.2f}m ({ang:.0f}deg)")
        return f"{name} {l['dist']:.2f}m"

    @staticmethod
    def _poly(im, line_px, bgr, width):
        if len(line_px) < 2:
            return None
        px = np.array(line_px, np.float32)
        span = px.max(0) - px.min(0)
        px = px[np.argsort(px[:, 0] if span[0] >= span[1] else px[:, 1])]     # 세로에 가까운 선은 세로로 정렬
        pts = np.int32(np.round(px))
        cv2.polylines(im, [pts], False, (0, 0, 0), width + 2, cv2.LINE_AA)
        cv2.polylines(im, [pts], False, bgr, width, cv2.LINE_AA)
        return px

    def _listing(self, x, y, people, lines, texts):
        rows = [(l["dist"], self.line_label(l), LINE_BGR[l["color"]]) for l in lines]
        for p in people:
            dep = p.get("depth_m")
            dtxt = "" if dep is None else (f" (깊이 {dep:.2f}m)" if self.korean else f" (d {dep:.2f})")
            if p["status"] == "ok" and p.get("floor_m") is not None:
                rows.append((p["floor_m"], (f"사람 {p['floor_m']:.2f}m" if self.korean else f"P {p['floor_m']:.2f}m") + dtxt, OK_BGR))
            elif p["status"] == "unknown":
                rows.append((dep if dep is not None else 99.0, ("사람(계산 중)" if self.korean else "P(pending)") + dtxt, NG_BGR))
            else:
                reason = (STATUS_KO if self.korean else STATUS_EN).get(p["status"], p["status"])
                rows.append((dep if dep is not None else 99.0, (f"사람 측정 불가({reason})" if self.korean else f"P N/A({reason})") + dtxt, NG_BGR))
        for i, (_, s, c) in enumerate(sorted(rows, key=lambda r: r[0])[:10]):
            texts.append(((x, y + i * 22), s, c, 16))

    def _minimap(self, im, x0, y0, plane, people, lines, texts):
        n, d = np.asarray(plane[0], float), float(plane[1])
        S, R = self.map_px, self.map_range_m
        roi = im[y0:y0 + S, x0:x0 + S]
        roi[:] = 12
        sc = (S - 20) / R
        cx, cy = S // 2, S - 10

        def to_px(x, y):
            return int(round(cx + x * sc)), int(round(cy - y * sc))

        for r in range(1, int(R) + 1):
            cv2.ellipse(roi, (cx, cy), (int(r * sc), int(r * sc)), 0, 180, 360, (110, 110, 110), 1, cv2.LINE_AA)
            texts.append(((x0 + cx + 3, y0 + cy - int(r * sc) - 1), f"{r}m", (170, 170, 170), 14))
        cv2.drawMarker(roi, (cx, cy), (255, 255, 255), cv2.MARKER_TRIANGLE_UP, 12, 2)
        for l in lines:
            c, dv = (np.asarray(v, float) for v in line_floor(l, n))
            cv2.line(roi, to_px(*(c - dv * 3)), to_px(*(c + dv * 3)), LINE_BGR[l["color"]], 3, cv2.LINE_AA)
        for p in people:
            if p.get("point") is None:
                continue
            x, y = floor_xy(p["point"], n, d)
            if 0 <= y <= R + 0.5:
                cv2.circle(roi, to_px(x, y), 5, OK_BGR if p["status"] == "ok" else NG_BGR, -1, cv2.LINE_AA)
        cv2.rectangle(im, (x0, y0), (x0 + S, y0 + S), (200, 200, 200), 1)

    def _texts(self, im, texts):
        if not self.font:
            for (x, y), s, c, size in texts:
                cv2.putText(im, s, (x, y + size), cv2.FONT_HERSHEY_SIMPLEX, size / 36, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(im, s, (x, y + size), cv2.FONT_HERSHEY_SIMPLEX, size / 36, c, 1, cv2.LINE_AA)
            return im
        from PIL import Image, ImageDraw
        pil = Image.fromarray(im[..., ::-1])
        dr = ImageDraw.Draw(pil)
        for (x, y), s, c, size in texts:
            dr.text((x, y), s, font=self.font[size], fill=(c[2], c[1], c[0]), stroke_width=2, stroke_fill=(0, 0, 0))
        return np.asarray(pil)[..., ::-1].copy()
