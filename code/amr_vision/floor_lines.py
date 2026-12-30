"""바닥 선(레이저·테이프) 검출 모듈(2026-12-10, experiments/ground_range/line_detect.py에서 옮김. 실험 기록은 그 README 13~21절). floor_line.py(화면 방식)와 floor_line_top.py(위에서 본 바닥 지도, 2m 안)를
한곳에 모으고, 선 후보를 '색만'에서 '색 + 그 자리 바닥 대비'로 고를 수 있게 했다.

대상 색: 빨강~주황(H ≤ 20 또는 ≥ 170), 초록(H 40~85). 채도 ≥ 60·밝기 ≥ 120. 하얗게 탄 가까운 레이저 가운데는 따로 받음
(화면 방식: 밝기 ≥ 235·채도 ≥ 30, 지도 방식: 밝기 ≥ 220·채도 ≥ 30·주황 H ≤ 32).
바닥 대비(contrast=True): 화소 색이 그 둘레(61px) 중앙값 색과 Lab 거리 sqrt((0.5ΔL)² + Δa² + Δb²) ≥ 20(특허 청구항 6과 같은 값)
이어야 선 후보. 바닥 자체가 그 색(노란·초록 바닥, 색 조명)일 때 바닥 전체가 후보가 되는 것을 막는다.
둘레 대비 색(relative=True, 12-10 실측 촬영 뒤 추가): 광택 바닥에서 먼(2m 넘는) 테이프는 채도가 14 정도로 떨어져 절대 기준(채도 60)에서
탈락한다. 그래서 Lab a*(초록-빨강)를 그 자리 둘레(31px 중앙값)와 비교해 '주변보다 더 초록/더 붉은 정도'로도 후보를 받고 절대 기준과 합친다.
가로 9px로 평균해 잡음을 줄이고, 노란 기운(b* 둘레 대비 +4 넘음, 노란 줄자·노란 선)은 초록에서 뺀다. 기준(초록 2.0, 붉은 3.0)은
12-10 선 없는 바닥 잡음 상위 0.1%(초록 1.9~3.6, 붉은 3.6~4.2) 근처다. 한 점은 잡음과 비슷해도 0.8m 넘는 곧은 선이어야 해서 걸러진다.
깊이가 바닥 아래(광택 바닥의 거울상)인 화소는 바닥으로 본다(먼 광택 바닥 깊이는 반사를 잼).
특허 흐름: (b) 띠 × 칸의 후보 비율 → (c) 띠마다 가는 봉우리 → (d) 띠를 기울여 가며 곧은 선으로 0.8m 넘게 이어짐 → (e) 바닥 평면으로 선까지 수직 거리.
"""
import cv2
import numpy as np

COLORS = ("orange", "green")
IMG_ANGLES = (0, -20, 20, -40, 40, -60, 60)
XS = np.arange(-3.0, 3.0, 0.02)
YS = np.arange(5.0, 0.3, -0.02)


def floor_axes(n):
    e2 = np.array([0.0, 0.0, 1.0]) - n * n[2]
    e2 /= np.linalg.norm(e2)
    return np.cross(n, e2), e2


def fit_line(p, tol, iters=200, seed=0):
    """RANSAC 직선: 두 점을 iters번 뽑아 허용 거리 tol 안 점이 가장 많은 직선 → 그 점들로 다시 맞춤(c, 방향, 안쪽 표시).
    12-11: 반복문을 한 번에 묶어 계산(한 장 선 검출 112ms 중 59ms가 여기였다)."""
    p = np.asarray(p, np.float64)
    n = len(p)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, iters)
    j = (i + rng.integers(1, n, iters)) % n                     # i와 다른 점
    d = p[j] - p[i]
    ln = np.linalg.norm(d, axis=1)
    ok = ln > 1e-6
    if not ok.any():
        best = np.ones(n, bool)
    else:
        d = d[ok] / ln[ok, None]
        nrm = np.stack([-d[:, 1], d[:, 0]], 1)
        res = np.abs((p[None, :, :] - p[i[ok]][:, None, :]) @ nrm[:, :, None])[..., 0] <= tol   # (뽑기 수, 점 수)
        best = res[int(np.argmax(res.sum(1)))]
    q = p[best]
    c = q.mean(0)
    return c, np.linalg.svd(q - c)[2][0], best


def chain(proj, gap):
    proj = np.sort(proj)
    best_n, best_span, start = 1, 0.0, 0
    for j in range(1, len(proj) + 1):
        if j == len(proj) or proj[j] - proj[j - 1] > gap:
            if j - start > best_n or (j - start == best_n and proj[j - 1] - proj[start] > best_span):
                best_n, best_span = j - start, float(proj[j - 1] - proj[start])
            start = j
    return best_n, best_span


def thin_peak(score, thr):
    i = int(np.argmax(score))
    ok = score[i] >= thr and (score >= thr).sum() <= 3 and all(score[j] < 0.3 * score[i] for j in (i - 2, i + 2) if 0 <= j < len(score))
    return i if ok else None


_RAYS = {}
_GRID = None


def _rays(shape, k):
    """화소 광선(바닥과 상관없음)과 길이. 영상 크기·K가 같으면 다시 씀(12-11 속도: 바닥 좌표 계산 21ms → 몇 ms)."""
    key = (shape, tuple(float(v) for v in k))
    if key not in _RAYS:
        H, W = shape
        vv, uu = np.mgrid[0:H, 0:W].astype(np.float32)
        rays = np.stack([(uu - k[2]) / k[0], (vv - k[5]) / k[4], np.ones_like(uu)], -1).astype(np.float32)
        _RAYS.clear()
        _RAYS[key] = (rays, np.linalg.norm(rays, axis=-1))
    return _RAYS[key]


def geometry(shape, z, k, n, h0):
    """바닥 평면(normal·p + h0 = 바닥 위 높이)으로 화소마다 바닥 교점·바닥 거리·깊이 점 높이, 위에서 본 지도 좌표.
    광선 z 성분이 1이라 깊이 점 높이 = z·(광선·n) + h0, 바닥 거리² = |교점|² − h0²(카메라 아래점에서)."""
    global _GRID
    H, W = shape
    n = np.asarray(n, np.float64)
    rays, rlen = _rays(shape, k)
    down = rays @ n.astype(np.float32)
    hit = down < -1e-6
    t = np.where(hit, -h0 / np.where(hit, down, -1.0), np.inf).astype(np.float32)
    foot = -h0 * n
    with np.errstate(invalid="ignore"):   # 하늘 쪽(t = inf) × 0 성분은 nan, 아래에서 isfinite로 거른다
        floor_pt = rays * t[..., None]
        floor_dist = np.sqrt(np.maximum((t * rlen) ** 2 - h0 * h0, 0.0))
    floor_dist[~hit] = np.inf
    height = z * down + h0
    e1, e2 = floor_axes(n)
    if _GRID is None:
        _GRID = np.meshgrid(XS, YS)
    gx, gy = _GRID
    P = foot + gx[..., None] * e1 + gy[..., None] * e2
    Z = P[..., 2]
    mu = np.where(Z > 0.05, k[0] * P[..., 0] / np.maximum(Z, 1e-6) + k[2], -1).astype(np.float32)
    mv = np.where(Z > 0.05, k[4] * P[..., 1] / np.maximum(Z, 1e-6) + k[5], -1).astype(np.float32)
    seen = (mu >= 0) & (mu < W - 1) & (mv >= 0) & (mv < H - 1)
    return dict(k=k, n=n, h0=h0, rays=rays, foot=foot, floor_pt=floor_pt, floor_dist=floor_dist, height=height, z=z,
                e1=e1, e2=e2, mu=mu, mv=mv, seen=seen)


def contrast_mask(color, thr=20.0, win=61):
    lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB)
    ref = np.stack([cv2.medianBlur(lab[..., c], win) for c in range(3)], -1).astype(np.float32)
    d = lab.astype(np.float32) - ref
    return np.sqrt((0.5 * d[..., 0]) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2) >= thr


def color_masks(color, contrast, green_hue=(40, 85), orange_hue=(20, 170), sat_min=60, val_min=120,
                core_sat=30, core_val=235, top_core_val=220, top_orange_hue_max=32):
    """절대 색 후보(HSV, OpenCV 색상 0~180). 현장 조정값(이 건물 레이저 기록 기준, SITE 참고):
    초록 green_hue, 빨강~주황 = 색상 ≤ orange_hue[0] 또는 ≥ orange_hue[1], 채도 ≥ sat_min·밝기 ≥ val_min.
    하얗게 탄 가까운 레이저 가운데: 채도 ≥ core_sat·밝기 ≥ core_val(지도 방식은 top_core_val, 주황은 색상 ≤ top_orange_hue_max)."""
    hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    base = (s >= sat_min) & (v >= val_min)
    hue = {"orange": (h <= orange_hue[0]) | (h >= orange_hue[1]), "green": (h >= green_hue[0]) & (h <= green_hue[1])}
    img = {c: (hue[c] & base) | (hue[c] & (s >= core_sat) & (v >= core_val)) for c in COLORS}
    top = {"orange": (hue["orange"] & base) | ((h <= top_orange_hue_max) & (v >= top_core_val) & (s >= core_sat)),
           "green": hue["green"] & (base | ((v >= top_core_val) & (s >= core_sat)))}
    if contrast:
        cm = contrast_mask(color)
        img = {c: m & cm for c, m in img.items()}
        top = {c: m & cm for c, m in top.items()}
    return img, top


LINE_KERNELS = None


def _line_kernels(n=9):
    """가로·세로·두 대각선 방향 n px 선 평균 필터(가는 선을 그 방향으로만 평균해 신호를 안 흐림)."""
    global LINE_KERNELS
    if LINE_KERNELS is None:
        e = np.eye(n, dtype=np.float32) / n
        LINE_KERNELS = [np.full((1, n), 1.0 / n, np.float32), np.full((n, 1), 1.0 / n, np.float32), e, np.fliplr(e).copy()]
    return LINE_KERNELS


def _delta(x, sc, win):
    q = np.clip(np.round(x * sc) + 128, 0, 255).astype(np.uint8)
    return x - (cv2.medianBlur(q, win).astype(np.float32) - 128) / sc


def relative_maps(color, win=31, smooth=9):
    """둘레 대비(둘레 win px 중앙값 뺌) Lab 차이. 12-10 A: 예전엔 가로 smooth px 평균만 해서 세로·대각선 가는 선이 흐려졌다 →
    a*는 가로·세로·대각선 4방향 선 평균을 각각 내어 초록 쪽(가장 낮은 값)·빨강 쪽(가장 높은 값)을 따로 둔다.
    반환 dict(dL: 4방향 중 가장 어두운 값(밝기 조건은 '어두움'만 봄), db: 가로 평균, green: 초록 진하기(−Δa, 4방향 중 최대),
    red: 빨강 진하기(+Δa, 4방향 중 최대)).
    중앙값은 양자화 uint8에서(L 1/2, a·b 1/4 단위)."""
    lab = cv2.cvtColor(color.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    ks = _line_kernels(smooth)
    dL, da, db = _delta(lab[..., 0], 2, win), _delta(lab[..., 1], 4, win), _delta(lab[..., 2], 4, win)
    oa = [cv2.filter2D(da, -1, k) for k in ks]
    # 밝기도 같은 방향 평균(3×3 평균은 1~2px 두께 먼 테이프의 '어두움'을 흐려 3m 테이프가 밝기 조건에서 빠졌다)
    return dict(dL=np.min([cv2.filter2D(dL, -1, k) for k in ks], axis=0), db=cv2.filter2D(db, -1, ks[0]),
                green=-np.min(oa, axis=0), red=np.max(oa, axis=0))


def line_tone(maps, line_px, color="green"):
    """선 화소(둘레 5×5 중 그 색이 가장 진한 곳)의 둘레 대비 색 진하기·밝기 변화 중앙값 → (진하기, ΔL)."""
    tone = maps["green" if color == "green" else "red"]
    dL = maps["dL"]
    H, W = tone.shape
    v = []
    for u, y in line_px:
        u, y = int(round(u)), int(round(y))
        if not (0 <= u < W and 0 <= y < H):
            continue
        y0, y1, u0, u1 = max(0, y - 2), min(H, y + 3), max(0, u - 2), min(W, u + 3)
        win = tone[y0:y1, u0:u1]
        j = np.unravel_index(int(np.argmax(win)), win.shape)
        v.append((float(win[j]), float(dL[y0 + j[0], u0 + j[1]])))
    if not v:
        return None, None
    m = np.median(np.array(v), 0)
    return float(m[0]), float(m[1])


def relative_masks(color, green_thr=2.0, red_thr=3.0, yellow_db=4.0, win=31, smooth=9, maps=None):
    """둘레 대비 색 후보(relative_maps): 초록 = 초록 진하기 ≥ green_thr 이고 노란 기운(Δb)이 yellow_db 안(노란 줄자·노란 선 아님),
    빨강(주황) = 빨강 진하기 ≥ red_thr. 방향 상관없이(가로·세로·대각선 가는 선)."""
    m = relative_maps(color, win, smooth) if maps is None else maps
    return {"green": (m["green"] >= green_thr) & (m["db"] <= yellow_db), "orange": m["red"] >= red_thr}


def line_normal(line_px):
    """화면에서 선의 법선(단위, 화면 위쪽(−v)을 향하게) 과 선 방향. 점이 모자라면 (가로선 가정) 위쪽."""
    p = np.asarray(line_px, np.float64)
    if len(p) < 2:
        return np.array([0.0, -1.0]), np.array([1.0, 0.0])
    d = np.linalg.svd(p - p.mean(0))[2][0]
    nrm = np.array([-d[1], d[0]])
    if nrm[1] > 0 or (abs(nrm[1]) < 1e-6 and nrm[0] < 0):
        nrm = -nrm
    return nrm, d


def side_diff(color, mask, line_px, gap=3, depth=6):
    """선 양쪽 바닥이 같은가: 선 화소마다 선에 수직인 방향(line_normal)으로 이어진 후보 두께를 넘어 gap~gap+depth px 떨어진
    양쪽 띠의 Lab 중앙값 차 sqrt((0.5ΔL)² + Δa² + Δb²). 진짜 바닥 선은 양쪽이 바닥이라 작고, 물건 밑동(바닥과 물건 경계)은 크다.
    12-10 A: 예전엔 화면 위·아래로만 봐서 세로·대각선 선에서는 선 자신을 비교했다."""
    H, W = mask.shape
    lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB).astype(np.float32)
    nrm, along = line_normal(line_px)
    up, dn = [], []
    offs = np.arange(-3, 4)
    for u, v in line_px:
        p0 = np.array([u, v], float)

        def edge(sign):
            t = 0
            while t < 40:
                q = np.round(p0 + sign * (t + 1) * nrm).astype(int)
                if not (0 <= q[0] < W and 0 <= q[1] < H) or not mask[q[1], q[0]]:
                    break
                t += 1
            return t

        sides = []
        for sign in (1.0, -1.0):
            t0 = edge(sign)
            pts = [p0 + sign * (t0 + gap + j) * nrm + o * along for j in range(depth) for o in offs]
            q = np.round(np.array(pts)).astype(int)
            ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
            sides.append(lab[q[ok, 1], q[ok, 0]])
        if len(sides[0]) and len(sides[1]):
            up.append(sides[0])
            dn.append(sides[1])
    if not up:
        return None
    d = np.median(np.concatenate(up), 0) - np.median(np.concatenate(dn), 0)
    return float(np.sqrt((0.5 * d[0]) ** 2 + d[1] ** 2 + d[2] ** 2))


def free_above(g, line_px, near=3, far=12, half=2, rise=0.05):
    """선 점마다 선 너머 쪽(선 법선의 화면 위쪽, near~far px)에 같은 거리쯤의 물건(깊이로 바닥보다 rise m 넘게 솟음, 선보다 15%+0.2m 안쪽)이
    있는지 보고, 물건이 없는(빈 바닥이거나 깊이를 모름) 점의 비율을 낸다. 물건 밑동에만 있는 선(책상 밑 물건 줄, 로봇 받침 가장자리)은 0에
    가깝고, 물건이 일부만 가린 선은 가리지 않은 쪽이 남는다. 12-10 A: 화면에서 거의 세로인 선(로봇 앞으로 뻗은 선)은 '너머'가 없으므로
    양쪽 다 물건일 때만 막힌 것으로 본다(벽 밑을 따라 붙인 테이프는 받음)."""
    z, height, fp = g["z"], g["height"], g["floor_pt"]
    H, W = z.shape
    nrm, along = line_normal(line_px)
    signs = (1.0,) if abs(nrm[1]) >= 0.3 else (1.0, -1.0)
    free = total = 0
    for u, v in line_px:
        ui, vi = int(round(u)), int(round(v))
        if not (0 <= ui < W and 0 <= vi < H) or not np.isfinite(fp[vi, ui, 2]):
            continue
        total += 1
        blocked = []
        for sign in signs:
            pts = np.array([[u, v] + sign * t * nrm + o * along for t in range(near, far) for o in range(-half, half + 1)])
            q = np.round(pts).astype(int)
            ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
            zs, hs = z[q[ok, 1], q[ok, 0]], height[q[ok, 1], q[ok, 0]]
            blocked.append(bool(((zs > 0.3) & (hs > rise) & (zs < fp[vi, ui, 2] * 1.15 + 0.2)).any()))
        if not all(blocked):
            free += 1
    return free / total if total else None


def detect_image(mask, g, bands=16, cell=8, score=0.05, min_bands=3, min_span=0.8, far=6.0, below_ok=False):
    """화면 방식(floor_line.py): 화면을 ang도 돌려 세로 띠 × 칸 봉우리 → 바닥 점 → 곧은 선.
    below_ok: 깊이가 바닥 아래(광택 바닥 거울상)인 화소는 빼지 않음(바닥 위 물체만 뺌)."""
    H, W = mask.shape
    on_floor = g["floor_dist"] <= far
    off = g["height"] > 0.04 if below_ok else np.abs(g["height"]) > 0.04
    mask = mask & on_floor & ~((g["z"] > 0.3) & off)
    if mask.sum() < 30:
        return None
    best = None
    for ang in IMG_ANGLES:
        M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
        rm = cv2.warpAffine(mask.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST) > 0
        rv = cv2.warpAffine(on_floor.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST) > 0
        inv = cv2.invertAffineTransform(M)
        bw, pts = W // bands, []
        for b in range(bands):
            x1, x2 = b * bw, (b + 1) * bw
            rows_in = np.nonzero(rv[:, (x1 + x2) // 2])[0]
            if len(rows_in) < 2 * cell:
                continue
            top, bottom = rows_in.min(), rows_in.max() + 1
            bottom -= (bottom - top) % cell
            sc = rm[top:bottom, x1:x2].reshape(-1, cell, x2 - x1).mean(axis=(1, 2))
            i = thin_peak(sc, score)
            if i is None:
                continue
            ys, xs = np.nonzero(rm[top + i * cell:top + (i + 1) * cell, x1:x2])
            u, v = inv @ np.array([x1 + xs.mean(), top + i * cell + ys.mean(), 1.0])
            if 0 <= u < W and 0 <= v < H and on_floor[int(v), int(u)]:
                pts.append((float(u), float(v)))
        if len(pts) < min_bands:
            continue
        P = np.array([[(g["floor_pt"][int(v), int(u)] - g["foot"]) @ g["e1"], (g["floor_pt"][int(v), int(u)] - g["foot"]) @ g["e2"]] for u, v in pts])
        c, dv, inl = fit_line(P, 0.12)
        m_, span = chain(P[inl] @ dv, 0.6)
        if m_ >= min_bands and span >= min_span and (best is None or m_ > best[0]):
            best = (m_, span, c, dv, [pts[i] for i in np.nonzero(inl)[0]], P[inl])
    if best is None:
        return None
    m_, span, c, dv, px, pin = best
    return dict(method="image", dist=float(abs(np.cross(dv, -c))), span=span, points=m_, line_px=[list(p) for p in px],
                far=float(np.max(np.linalg.norm(pin, axis=1))), c=c, dv=dv)


def floor_support(g, px, tol=0.04):
    """선 화소 중 깊이가 있는 곳이 바닥 높이(±tol m)와 맞는 비율과 깊이가 있는 화소 수."""
    z, height = g["z"], g["height"]
    H, W = z.shape
    hs = [height[int(v), int(u)] for u, v in px if 0 <= int(u) < W and 0 <= int(v) < H and z[int(v), int(u)] > 0.3]
    if not hs:
        return None, 0
    hs = np.asarray(hs)
    return float(np.mean(np.abs(hs) <= tol)), len(hs)


def top_map(mask, g, top_far=3.0):
    """후보 마스크 → 위에서 본 바닥 지도(2cm 칸, 카메라 아래점에서 top_far까지). 반환 (지도, row0)."""
    row0 = int(np.searchsorted(-YS, -top_far))          # YS는 5.0 → 0.3 내림차순. top_far 이하만
    top = cv2.remap(mask.astype(np.float32), g["mu"][row0:], g["mv"][row0:], cv2.INTER_LINEAR, borderValue=0) * g["seen"][row0:]
    return top, row0


def radial_width(mask, g, c, dv, step=0.1, half_px=20, near_px=3):
    """12-11 B: 카메라 바로 아래를 지나는 선(로봇 앞으로 곧게 뻗은 선) 후보의 바닥 폭을 선 따라 step m마다 잰다.
    지도 칸(2cm)으로는 1~2cm 가는 띠의 폭 변화가 안 보여서(예전 기록 헛선 3→65장), 원래 영상에서 선에 수직으로 후보 화소가 이어진
    양 끝을 찾아 그 두 화소의 바닥 교점 사이 거리(선에 수직 방향)로 잰다. 반환 [(카메라 아래점에서 거리 m, 바닥 폭 m)]."""
    H, W = mask.shape
    k, fp = g["k"], g["floor_pt"]
    c, dv = np.asarray(c, float), np.asarray(dv, float)
    if dv[1] < 0:
        dv = -dv
    nv = np.array([-dv[1], dv[0]])                     # 바닥에서 선에 수직
    e1, e2, foot = g["e1"], g["e2"], g["foot"]
    n_floor = nv[0] * e1 + nv[1] * e2

    def px(xy):
        q = foot + xy[0] * e1 + xy[1] * e2
        return None if q[2] <= 0.05 else np.array([k[0] * q[0] / q[2] + k[2], k[4] * q[1] / q[2] + k[5]])

    out = []
    for t in np.arange(-4.0, 4.0, step):
        q = c + t * dv
        if not (0.3 <= q[1] <= 4.0):
            continue
        p0, p1 = px(q), px(q + 0.05 * nv)
        if p0 is None or p1 is None or not (0 <= p0[0] < W and 0 <= p0[1] < H):
            continue
        nimg = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-6)   # 영상에서 바닥 수직 방향
        prof = []
        for o in range(-half_px, half_px + 1):
            u, v = np.round(p0 + o * nimg).astype(int)
            prof.append(bool(0 <= u < W and 0 <= v < H and mask[v, u]))
        prof = np.array(prof)
        mid = half_px
        hit = np.nonzero(prof[mid - near_px:mid + near_px + 1])[0]
        if not len(hit):
            continue
        i = mid - near_px + hit[len(hit) // 2]
        lo = hi = i
        while lo - 1 >= 0 and prof[lo - 1]:
            lo -= 1
        while hi + 1 < len(prof) and prof[hi + 1]:
            hi += 1
        if lo == 0 or hi == len(prof) - 1:
            continue
        ua, va = np.round(p0 + (lo - mid - 0.5) * nimg).astype(int)
        ub, vb = np.round(p0 + (hi - mid + 0.5) * nimg).astype(int)
        if not (0 <= ua < W and 0 <= va < H and 0 <= ub < W and 0 <= vb < H):
            continue
        fa, fb = fp[va, ua], fp[vb, ub]
        if not (np.isfinite(fa).all() and np.isfinite(fb).all()):
            continue
        out.append((float(np.hypot(*q)), float(abs((fb - fa) @ n_floor))))
    return out


def nearest_floor(g):
    """이 카메라에서 보이는 가장 가까운 바닥 거리(m): 화면 맨 아래 가운데 절반 화소의 바닥 거리 중 최소. 카메라 높이·숙임에서 정해진다."""
    row = g["floor_dist"][-1]
    W = row.shape[0]
    mid = row[W // 4:3 * W // 4]
    mid = mid[np.isfinite(mid)]
    return float(mid.min()) if len(mid) else None


def radial_ok(mask, g, c, dv, max_near=1.0, min_reach=0.8, min_w=0.025, max_w=0.20, max_growth=1.5):
    """폭 확인 통과 조건: ① 로봇에서 max_near m 안에서부터 보이고 min_reach m 넘게 이어짐(로봇 앞으로 뻗은 바닥 선은 가까이부터 보인다)
    ② 바닥 폭이 테이프 폭(min_w~max_w) ③ 먼 쪽 폭/가까운 쪽 폭 ≤ max_growth(세워진 물체는 멀수록 넓어짐).
    12-11 확인: 헛선을 실제로 막는 건 ①이다. 벽·수납장 모서리를 따라 늘어진 굵은 전선은 폭이 2.5~5cm로 일정해 ②③을 통과했다.
    ①을 '화면에 보이는 가장 가까운 바닥 + 0.4m'(카메라 기하)로 바꿔 보니, 카메라를 덜 숙인 기록(화면 아래 바닥 0.8~1.0m)에서 허용이
    1.2~1.4m로 넓어져 예전 기록 헛선이 2→8장이 됐다 → 고정 거리(현장 조정값)로 둔다. 카메라 화면 아래가 이 거리보다 멀면 바로 앞 선은 못 받는다."""
    rows = radial_width(mask, g, c, dv)
    if len(rows) < 4:
        return False, None
    rows.sort()
    r, wd = np.array(rows).T
    k = max(1, len(rows) // 3)
    w_near, w_far = float(np.median(wd[:k])), float(np.median(wd[-k:]))
    info = dict(w_near=round(w_near, 3), w_far=round(w_far, 3), r_near=round(float(r[0]), 2), r_far=round(float(r[-1]), 2), n=len(rows))
    info["nearest_floor"] = None if nearest_floor(g) is None else round(nearest_floor(g), 2)
    ok = (r[0] <= max_near and r[-1] - r[0] >= min_reach and min_w <= w_near <= max_w and min_w <= w_far <= max_w
          and w_far / max(w_near, 1e-3) <= max_growth)
    return bool(ok), info


def detect_top(mask, g, band=10, cell=2, score=0.10, min_points=4, min_span=0.8, top_far=3.0, radial_m=0.25, radial_support=None,
               radial_kw=None):
    """바닥 지도 방식(floor_line_top.py): 위에서 본 바닥 지도(2cm 칸)에서 띠 20cm × 칸 4cm, 0~165° 회전(방향 상관없음).
    12-10 C: 예전엔 '선 전체가 2m 안'일 때만 받아 로봇 앞으로 길게 뻗은 선(끝이 2m 넘음)이 통째로 빠졌다 → 지도를 top_far(3m)까지만
    만들고 그 안에 보이는 부분으로 판단한다. 카메라 아래점에서 radial_m 안을 지나는 선(위에서 보면 세워진 물체가 이렇게 보임)은 버린다.
    radial_support(비율)를 주면 선 화소 중 깊이가 있는 곳의 그 비율 넘게 바닥 높이와 맞을 때 받는데(로봇 바로 앞으로 뻗은 선),
    늘어진 전선·문틀처럼 가는 세워진 물체는 깊이가 그 뒤 바닥을 재서 이 확인을 통과했다(예전 기록 헛선 4→8장).
    12-11 B 기본: 그런 선은 위에서 본 폭이 거리에 따라 일정할 때만 받는다(radial_ok)."""
    mask = mask & ~((g["z"] > 0.3) & (g["height"] > 0.05))
    if mask.sum() < 30:
        return None
    top, row0 = top_map(mask, g, top_far)
    if (top > 0.5).sum() < 20:
        return None
    h, w = top.shape
    cands = []
    for ang in range(0, 180, 15):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        r = cv2.warpAffine(top, M, (w, h), flags=cv2.INTER_LINEAR)
        inv = cv2.invertAffineTransform(M)
        pts = []
        for x1 in range(0, w - band + 1, band):
            col = r[:, x1:x1 + band]
            rows = h - h % cell
            sc = col[:rows].reshape(-1, cell, band).mean(axis=(1, 2))
            i = thin_peak(sc, score)
            if i is None:
                continue
            ys, xs = np.nonzero(col[i * cell:(i + 1) * cell] > 0.5)
            if not len(ys):
                continue
            u, v = inv @ np.array([x1 + xs.mean(), i * cell + ys.mean(), 1.0])
            if 0 <= u < w and 0 <= v < h:
                pts.append((XS[0] + u * 0.02, YS[row0] - v * 0.02))
        if len(pts) < min_points:
            continue
        p = np.array(pts)
        c, dv, inl = fit_line(p, 0.06)
        n_, span = chain(p[inl] @ dv, 0.5)
        if n_ >= min_points and span >= min_span:
            cands.append((n_, span, c, dv, p[inl]))
    for n_, span, c, dv, pin in sorted(cands, key=lambda x: -x[0]):
        px = []
        for x, y in pin:
            q = g["foot"] + x * g["e1"] + y * g["e2"]
            if q[2] > 0.05:
                k = g["k"]
                px.append([float(k[0] * q[0] / q[2] + k[2]), float(k[4] * q[1] / q[2] + k[5])])
        dist = float(abs(np.cross(dv, -c)))
        radial = None
        if dist < radial_m:
            if radial_support is not None:          # 예전 방식(깊이 바닥 비율) — 가는 세워진 물체를 못 거름
                sup, nz = floor_support(g, px)
                if sup is None or nz < 3 or sup < radial_support:
                    continue
            else:                                   # 12-11 B: 위에서 본 폭이 거리에 따라 일정해야
                ok, radial = radial_ok(mask, g, c, dv, **(radial_kw or {}))
                if not ok:
                    continue
        return dict(method="top", dist=dist, span=span, points=n_, line_px=px, far=float(np.max(np.linalg.norm(pin, axis=1))), c=c, dv=dv,
                    radial=radial)
    return None


TONE = {"green": (5.0, 3.0, 5.0), "orange": (8.0, 5.0, 10.0)}   # 새로 찾은 선 받기: (진함, 또는 조금 + 주변보다 이만큼 어두움 ΔL ≤ -값)


def detect(color, z, k, n, h0, contrast=False, relative=False, side_max=None, rel_colors=COLORS, rel_kw=None, exclude_boxes=(),
           tone_rule=False, tone=None, free_min=None, color_kw=None, radial_kw=None):
    """색마다 화면 방식 선 + 지도 방식 선(2m 안, 화면 방식과 같은 선이면 하나만) → [dict(color, method, dist, ...)].
    relative=True: 화면 방식 후보에 둘레 대비 색 후보를 더함(절대 기준 OR 둘레 대비). rel_colors: 둘레 대비를 쓸 색, rel_kw: relative_masks 인자.
    side_max: 선 위아래 바닥색 차(side_diff)가 이보다 크면 버림(물건 밑동 경계).
    exclude_boxes: 이 박스들(사람 YOLO 박스, 아래로 10px 더) 안 후보는 뺌(초록 신발 같은 것).
    tone_rule: 둘레 대비 색을 쓰는 색의 선은 '색이 진함(≥tone_strong)' 또는 '색이 조금 있고(≥tone_weak) 밝기도 바뀜(|ΔL|≥tone_dl)'일 때만 받음.
      12-10 확인: 헛선(가구·벽 밑동의 푸르스름한 그늘)은 초록 2~4에 밝기 변화가 거의 없고(|ΔL| 1 안팎), 진짜 테이프는 어둡게(ΔL -8~-16),
      레이저는 밝게 하거나 초록이 진했다(8~22). 빨강(12-10 두 번째 녹화): 3m 테이프 진하기 5.6~6.7·ΔL -13~-15, 3m 레이저 14~16,
      예전 기록 헛선은 진하기 3.9~5.0·ΔL -6~-9라서 빨강은 기준을 높게 둔다. tone: {색: (진함, 조금, |ΔL|)}로 바꿀 수 있음.
    절대 기준으로 찾은 선은 예전 그대로 받고, 둘레 대비를 더해 새로 찾은 선만 밝기 조건·위아래 확인을 거친다.
    free_min: 새로 찾은 선 중 바로 위에 물건이 없는 점의 비율(free_above)이 이보다 작으면 버림(선 전체가 물건 밑동에만 있음)."""
    g = geometry(color.shape[:2], z, k, np.asarray(n, float), float(h0))
    img, top = color_masks(color, contrast, **(color_kw or {}))
    maps = relative_maps(color) if relative else None
    rel = relative_masks(color, maps=maps, **(rel_kw or {})) if relative else None
    if len(exclude_boxes):
        keep = np.ones(color.shape[:2], bool)
        for x1, y1, x2, y2 in exclude_boxes:
            keep[max(0, int(y1)):int(y2) + 10, max(0, int(x1)):int(x2) + 1] = False
        img = {c: m & keep for c, m in img.items()}
        top = {c: m & keep for c, m in top.items()}
        if rel is not None:
            rel = {c: m & keep for c, m in rel.items()}
    if not tone_rule:
        maps = None
    lines = []
    for c in COLORS:
        # 절대 기준으로 찾은 선은 예전 그대로 받고, 둘레 대비를 더해서 새로 찾은 선만 밝기 조건·위아래 확인을 거친다.
        cands = [(detect_image(img[c], g), False), (detect_top(top[c], g, radial_kw=radial_kw), False)]
        if rel is not None and c in rel_colors:
            cands.append((detect_image(img[c] | rel[c], g, below_ok=True), True))
            cands.append((detect_top(top[c] | rel[c], g, radial_kw=radial_kw), True))      # 12-10 C: 대각선·진행 방향 선은 지도 방식이 맞음
        for l, new_line in cands:
            if l is None:
                continue
            if any(abs(l["dist"] - m["dist"]) < 0.15 and abs(float(np.dot(l["dv"], m["dv"]))) > 0.95 for m in lines if m["color"] == c):
                continue
            l["color"], l["relative"] = c, new_line
            if new_line and l["dist"] < 0.25 and l.get("radial") is None:
                # 카메라 바로 아래를 지나는 새 선(화면 방식): 세로로 선 가는 물체(문틀·늘어진 전선)일 수 있어 위에서 본 폭이 일정해야 받음
                ok, l["radial"] = radial_ok(img[c] | rel[c], g, l["c"], l["dv"], **(radial_kw or {}))
                if not ok:
                    continue
            if new_line and maps is not None:
                strong, weak, dl = (tone or TONE)[c]
                l["tone"], l["tone_dl"] = line_tone(maps, l["line_px"], c)
                # 약한 색이면 주변보다 어두워야 함(테이프는 빛을 먹어 어둡다). 약한 색인데 밝으면 바닥 반사로 본다(12-10 헛선 4장: 초록 3~4, ΔL +11~+30).
                if l["tone"] is None or not (l["tone"] >= strong or (l["tone"] >= weak and l["tone_dl"] <= -dl)):
                    continue
            if new_line:
                l["side_de"] = side_diff(color, img[c] | rel[c], l["line_px"])
                if side_max is not None and l["side_de"] is not None and l["side_de"] > side_max:
                    continue
                l["free"] = free_above(g, l["line_px"])
                if free_min is not None and l["free"] is not None and l["free"] < free_min:
                    continue
            lines.append(l)
    for l in lines:
        l["c"], l["dv"] = [float(v) for v in l["c"]], [float(v) for v in l["dv"]]
        l.update(line_relation(l, g["n"]))
    return lines


# 녹화 두 개(12-10)와 예전 기록으로 정한 기본(README 19~21절): 둘레 대비 색 + 약한 색은 어두워야 + 위아래 바닥 확인 + 물건 밑동에만 있는 선 버림
DEFAULT = dict(relative=True, tone_rule=True, side_max=12, free_min=0.3)

# 현장 조정값(12-11): 이 사무실(회백 광택 바닥·밝은 조명·새 테이프, 카메라 0.45m)의 녹화·기록으로 정한 숫자라 다른 현장에서는 다시 맞춰야
# 하는 값들. vision.yaml amr_floor_lines의 같은 이름(site_ 앞붙임)으로 바꾼다. 원리로 정해진 값(폭 확인 기하, 연속 인정 등)은 여기 없음.
SITE = dict(
    green_hue=[40, 85], orange_hue=[20, 170], sat_min=60, val_min=120,      # 절대 색(HSV): 이 건물 레이저 기록
    rel_green=2.0, rel_red=3.0, rel_yellow_db=4.0,                           # 둘레 대비 색: 이 바닥 잡음 상위 0.1%
    tone_green=[5.0, 3.0, 5.0], tone_orange=[8.0, 5.0, 10.0],                # 밝기 조건(진함, 조금 + 어두움): 예전 기록 헛선 값 바로 위
    side_max=12.0,                                                           # 선 양쪽 바닥색 차 상한
    free_min=0.3,                                                            # 물건 밑동 확인(효과 작음: 헛선 1장)
    radial_min_width=0.025, radial_max_near=1.0)                             # 바로 앞 선: 테이프 폭 하한, 이 거리 안부터 보여야(헛선을 실제로 막는 값)


def site_kwargs(site=None):
    """현장 조정값(SITE 형식, 일부만 줘도 됨) → detect 인자. 노드는 vision.yaml site_* 값을 넣는다."""
    v = dict(SITE, **(site or {}))
    return dict(relative=True, tone_rule=True, side_max=float(v["side_max"]), free_min=float(v["free_min"]),
                rel_kw=dict(green_thr=float(v["rel_green"]), red_thr=float(v["rel_red"]), yellow_db=float(v["rel_yellow_db"])),
                tone={"green": tuple(float(x) for x in v["tone_green"]), "orange": tuple(float(x) for x in v["tone_orange"])},
                color_kw=dict(green_hue=tuple(v["green_hue"]), orange_hue=tuple(v["orange_hue"]), sat_min=int(v["sat_min"]),
                              val_min=int(v["val_min"])),
                radial_kw=dict(min_w=float(v["radial_min_width"]), max_near=float(v["radial_max_near"])))


def same_line(a, b, dist_tol=0.2, dot_min=0.9):
    """같은 선인가: 같은 색, 거리 ±dist_tol m, 방향 |cos| ≥ dot_min."""
    return a["color"] == b["color"] and abs(a["dist"] - b["dist"]) < dist_tol and abs(float(np.dot(a["dv"], b["dv"]))) > dot_min


class LineTracker:
    """연속 인정(③): 같은 선이 최근 keep번 처리에서 연속으로 보이면 인정. 처리 사이가 max_gap_s보다 벌어지면 처음부터.
    12-10 녹화(3프레임마다 처리, 약 9Hz)에서 keep=3: 2m 안 선은 100% 유지, 사람 구간 헛선 9→0, 3m 테이프 70~75% 인정."""

    def __init__(self, keep=3, max_gap_s=0.5):
        self.keep, self.max_gap_s = keep, max_gap_s
        self.history = []   # [(t, lines)]

    def update(self, t, lines):
        if self.history and t - self.history[-1][0] > self.max_gap_s:
            self.history = []
        self.history = (self.history + [(t, lines)])[-self.keep:]
        if len(self.history) < self.keep:
            return []
        return [l for l in lines if all(any(same_line(l, m) for m in past) for _, past in self.history[:-1])]


def body_floor_distance(z, k, box, normal, d, min_points=20):
    """사람 깊이를 접지 거리와 같은 기준으로: 박스 가운데(세로·가로 30~70%) 깊이 점을 바닥에 내려
    카메라 바로 아래 바닥점에서 바닥을 따라 잰 거리의 중앙값(m). 깊이 점이 모자라면 None.
    (깊이 Z를 그대로 쓰면 카메라 숙임·옆 거리 때문에 3~4m에서 접지 거리와 +10~16cm 어긋난다: 12-10 녹화 99장)"""
    H, W = z.shape
    x1, y1, x2, y2 = box
    v0, v1 = int(max(0, y1 + .3 * (y2 - y1))), int(min(H, y1 + .7 * (y2 - y1)))
    u0, u1 = int(max(0, x1 + .3 * (x2 - x1))), int(min(W, x2 - .3 * (x2 - x1)))
    if v1 <= v0 or u1 <= u0:
        return None
    vv, uu = np.mgrid[v0:v1, u0:u1]
    zz = z[v0:v1, u0:u1]
    m = (zz > 0.3) & (zz < 12)
    if m.sum() < min_points:
        return None
    n = np.asarray(normal, float)
    pts = np.stack([(uu[m] - k[2]) / k[0], (vv[m] - k[5]) / k[4], np.ones(m.sum())], 1) * zz[m][:, None]
    flat = pts - (pts @ n + d)[:, None] * n
    return float(np.median(np.linalg.norm(flat + d * n, axis=1)))


def line_relation(line, normal):
    """12-10 D: 선과 로봇 진행 방향(바닥 y축)의 관계. 바닥 좌표 x 오른쪽 +, y 앞 +(floor_xy와 같음).
    angle_deg: 선 방향과 진행 방향 사이 각(0 = 나란히 앞으로 뻗음, 90 = 가로질러 막음).
    ahead_m: 진행 방향 선(x = 0)과 만나는 앞 거리(나란하거나 뒤에서 만나면 None).
    lateral_m: 카메라 옆(y = 0 연장)에서 선까지 옆 거리(+ 오른쪽, 가로지르는 선이면 None)."""
    c, dv = line_floor(line, normal)
    c, dv = np.asarray(c, float), np.asarray(dv, float)
    ang = float(np.degrees(np.arccos(min(1.0, abs(dv[1])))))
    ahead = lateral = None
    if abs(dv[0]) > 0.17:          # 진행 방향과 10° 넘게 기울어야 만남
        y = c[1] - c[0] / dv[0] * dv[1]
        ahead = float(y) if y > 0 else None
    if abs(dv[1]) > 0.5:           # 진행 방향과 60° 안으로 나란해야 옆 거리 의미
        lateral = float(c[0] - c[1] / dv[1] * dv[0])
    return dict(angle_deg=round(ang, 1), ahead_m=None if ahead is None else round(ahead, 3),
                lateral_m=None if lateral is None else round(lateral, 3))


def floor_xy(point, normal, d):
    """광학 좌표 점 → 카메라 바로 아래 바닥점 기준 바닥 좌표(x 오른쪽 +, y 앞 +, m). 결과 그림·선 메시지가 같이 쓴다."""
    n = np.asarray(normal, float)
    e1, e2 = floor_axes(n)
    s = 1.0 if e1[0] >= 0 else -1.0
    q = np.asarray(point, float) + d * n
    return float(s * (q @ e1)), float(q @ e2)


def line_floor(line, normal):
    """detect 결과 선의 바닥 좌표 표현(c, dv: floor_axes 기준)을 floor_xy와 같은 방향(x 오른쪽 +)으로."""
    s = 1.0 if floor_axes(np.asarray(normal, float))[0][0] >= 0 else -1.0
    c, dv = line["c"], line["dv"]
    return [s * float(c[0]), float(c[1])], [s * float(dv[0]), float(dv[1])]
