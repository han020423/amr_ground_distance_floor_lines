# AMR 사람 접지 거리 · 바닥 선 검출 (특허 10-2928236 활용)

AMR 앞 카메라(Orbbec Gemini 335L, 컬러+깊이) 영상으로 두 가지를 실시간으로 낸다.

1. **사람 접지 거리**: 사람 발이 바닥에 닿은 점까지의 바닥 거리. 발이 바닥에서 떨어진 사람(의자에 앉아 다리를 든 사람 등)은 "측정 불가"로 거른다.
2. **바닥 선**: 출입통제선(바닥에 쏘는 레이저)과 안전 테이프(빨강~주황, 초록)를 찾아 로봇에서 선까지의 거리·각도를 낸다.

특허 10-2928236(영상 기반 해상 객체 인식 및 거리 추정 방법)의 원리를 실내 AMR에 맞게 적용했다.
특허는 바다 수평선과 카메라 높이·각도로 물체까지 거리를 구한다(`d = h·tan(α+φ)`). 이 구현은 그 높이·각도를 매 프레임 깊이로 찾은 바닥 평면으로 바꿨다.
특허의 격자 칸 비율로 경계를 찾는 방식은 바닥 선 찾기에 썼다. 자세한 대응은 [docs/1_특허_적용.md](docs/1_특허_적용.md).

| 바닥 선 (초록 테이프 3m) | 사람 거리 |
|---|---|
| ![초록 테이프](docs/images/결과_초록테이프_3m.jpg) | ![사람 거리](docs/images/결과_사람_거리.jpg) |
| **대각선 테이프 (옆 거리)** | **발이 뜬 사람 → 측정 불가** |
| ![대각선](docs/images/결과_대각선_테이프.jpg) | ![발 뜬 사람](docs/images/결과_발이_뜬_사람.jpg) |

화면 왼쪽은 카메라 영상(사람 박스·바닥 선·거리), 오른쪽은 위에서 본 지도(1~6m 원)와 지금 잡힌 것 목록(가까운 순)이다.

## 결과 요약 (사무실, 카메라 높이 0.45m)

| 항목 | 결과 |
|---|---|
| 바닥 선 거리 (실측) | 빨강·초록 테이프·레이저, 3m 안 줄자 대비 **오차 0.05m 이내** (노트북 실시간, 2026-12-10) |
| 바닥 선 검출 (녹화) | 빨강·초록 테이프 1·2·3m 정지 구간에서 검출, 레이저는 3.6m까지. 대각선·진행 방향으로 뻗은 선은 옆 거리·각도까지 |
| 헛선 | 선 없는 기록 1,845장 중 2장(깨진 영상·손으로 기울여 든 장면). 화면에는 같은 선이 3번 연속 보여야 표시 |
| 사람 접지 거리 | 1~3m 정지에서 깊이와 차이 3~6cm, 4~10m 사람 75명은 깊이와 차이 중앙 5.4% |
| 발이 뜬 사람 | 54장 중 51장이 "측정 불가"(3장은 의자 다리 때문에 틀린 거리) |
| 처리 시간 | 선 검출 한 장 약 52ms(개발 PC WSL) |

자세한 수치는 [docs/5_검증_결과.md](docs/5_검증_결과.md).

## 폴더 구조

```
amr_ground_distance_floor_lines/
├─ README.md                    지금 문서
├─ docs/
│  ├─ 1_특허_적용.md            특허 청구항 ↔ 구현 대응
│  ├─ 2_동작_원리.md            접지 거리·접지 확인·바닥 선 찾기 단계
│  ├─ 3_설치_실행.md            amr_detection에 넣기, 빌드, 실행, 결과 보기, 녹화로 결과 영상
│  ├─ 4_토픽_설정.md            입력·출력 토픽, JSON 필드, 설정값(현장 조정값 포함)
│  ├─ 5_검증_결과.md            정확도·헛선·속도
│  ├─ 6_한계_남은_일.md
│  └─ images/                   결과 화면
├─ code/
│  ├─ amr_vision/               새 파일 5개(ROS2 amr_vision 패키지에 넣음)
│  │  ├─ ground_range.py        사람 접지 거리·접지 확인
│  │  ├─ floor_lines.py         바닥 선 검출·연속 인정
│  │  ├─ floor_lines_node.py    바닥 선 노드(ROS2)
│  │  ├─ floor_lines_io.py      토픽 JSON 읽기·쓰기
│  │  └─ floor_lines_view.py    결과 그림(박스·선·지도·목록)
│  ├─ patches/
│  │  └─ amr_vision_기존파일_변경.patch   기존 파일 변경(node.py, launch, vision.yaml 등)
│  └─ config/
│     └─ vision_yaml_추가설정.yaml        추가된 설정만 모아 본 발췌
├─ tests/                       단위 시험 2개(test_ground_range.py, test_floor_lines.py)
├─ tools/
│  └─ render_video.py           녹화(bag) → 결과 영상(mp4)
└─ results/                     결과 영상 2개(나스용, GitHub에는 없음)
```

## 빠른 시작

이 기능은 객체탐지 저장소 [han020423/amr_detection](https://github.com/han020423/amr_detection)의 ROS2 패키지 `amr_vision`에 들어가서 돈다.

```bash
cd ~/amr_detection
cp <이 폴더>/code/amr_vision/*.py ros_ws/src/amr_vision/amr_vision/
cp <이 폴더>/tests/*.py tests/
git apply <이 폴더>/code/patches/amr_vision_기존파일_변경.patch
```

빌드한 뒤 실행한다(IPC는 `start_camera:=true` 없이, 노트북은 붙여서).

```bash
ros2 launch amr_vision vision.launch.py floor_lines:=true floor_lines_window:=true start_camera:=true
```

자세한 순서·확인 방법은 [docs/3_설치_실행.md](docs/3_설치_실행.md).

## 기준

- 작성: 2026-12, 하나에이아이 AMR 객체탐지 인턴 과제(특허 활용 과제)
- 코드 기준: amr_detection `main` a226ba4(2026-12-29)에 patch가 그대로 붙는 것을 확인했다.
- 시험 장비: 개발 PC(WSL Ubuntu 24.04, ROS 2 Jazzy), 노트북(WSL), 카메라 Orbbec Gemini 335L
