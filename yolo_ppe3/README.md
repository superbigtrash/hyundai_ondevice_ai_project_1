## 🔍 탐지대상

| 모델 | 이름 | 의미 | 표시 |
|---|---|---|---|
| 안전모 (ppe) | `helmet` | 안전모를 **쓴** 머리 | ✅ 정상 |
| | `head` | 안전모를 **안 쓴** 머리 | 🚨 미착용 (경고 대상) |
| | `vest` | 안전조끼 | ✅ 정상 |
| 불꽃 (fire) | `smoke` | 연기 | ⚠️ |
| | `fire` | 불꽃 | 🔥 |

두 모델은 따로 학습했다 (클래스를 합치면 라벨이 빠진 사진 때문에 성능이 떨어진다).

---

## 📈 성능 비교 (안전모)

A - YOLO 모델 YOLOv8n, construction-ppe 데이터셋 테스트
B - Robbin 데이터셋(ppe3)으로 변경
C - head 이미지 3배 오버샘플링
D - 해상도 변경 (640 학습 → 480 추론)
E - 학습량 20 → 50 epochs
F - E와 같은 설정, **YOLO26n** ⭐ 현재 추천
G - E와 같은 설정, YOLO11n

정확도는 **같은 test 사진 2,751장**, 480px로 비교 (A는 데이터가 달라 직접 비교 불가)

| 단계 | 바꾸는 것 | mAP@0.5 | head recall | FPS (PC CPU) | FPS (Pi) |
|---|---|---|---|---|---|
| A | YOLOv8n, construction-ppe 12클래스, 320px | 0.633 | – | 114 | |
| B | ppe3 3클래스, 320px | 0.883 | 0.759 | 114 | |
| C | head 이미지 3배 오버샘플링 | 0.892 | 0.818 | 114 | |
| D | 640px 학습 → 480px 추론 | 0.924 | 0.860 | 70 | |
| E | 50 epochs (YOLOv8n) | 0.930 | 0.851 | 100 | 7.3 |
| **F ⭐** | **YOLO26n** | **0.939** | **0.863** | 75 | **8.1** |
| G | YOLO11n | 0.933 | 0.867 | 84 | 7.5 |

> - FPS (PC CPU): A~D는 기존 측정(PyTorch), E~G는 NCNN 480×288, 1280×720 프레임 (11-24 밤샘 실험)
> - FPS (Pi): 라즈베리파이 4, NCNN 480×288, 1920×1080 프레임 한 장 20회 평균 (모델 계산 + 전처리·후처리)

### 💡 시사점
1. 미착용 사진을 늘려서 미착용자를 찾는 비율이 76% → 82%로 상승
2. 멀리 있는 머리는 작아서 작은 화면(320px)에서는 인식이 잘 안 됨
3. 파이캠 영상은 와이드(16:9)라서 입력 비율을 맞추면(480×288) 35~45% 빨라짐
4. **PC(x86)와 파이(ARM)에서 모델 속도 순서가 반대.** PC CPU에서는 E(v8)가 F(26)보다 빨랐지만(100 vs 75 FPS) 파이에서는 F가 약 10% 빠름(8.1 vs 7.3 FPS). 연산량이 32% 적은 F의 장점이 ARM에서 살아난 것으로 추정. 배포 기기에서 직접 재야 함

---

## 🍓 라즈베리파이 측정 (Pi 4 Model B, 4GB, 방열판 없음)

### PT vs NCNN (F 모델, 같은 프레임)

| 형식 | 한 장 처리 | FPS |
|---|---|---|
| `best.pt` (PyTorch) | 427 ms | 2.3 |
| NCNN | 124 ms | **8.0 (3.4배)** |

탐지 결과는 같음 (vest 0.94). 파이에서는 PT를 그대로 쓰면 실시간이 안 된다.

### 영상 전체 (`pi_detect.py`, 추적 포함, 1080p 영상 516프레임)

| 모델 | FPS |
|---|---|
| F (YOLO26n) | **6.6** |
| G (YOLO11n) | 6.3 |
| E (YOLOv8n) | 6.0 |

영상 디코딩(1080p)과 추적이 더해져서 한 장 측정보다 낮다. 파이캠(1280×720)은 디코딩이 없어서 이보다 빠를 것으로 예상 (미측정).

### 발열 (방열판 없음, 1280×720으로 쉬지 않고 추론)

| 경과 | 온도 | FPS |
|---|---|---|
| 0~1분 | 62 → 71°C | 8.2~8.4 |
| 약 6분 45초 | 81°C | 8.1 (80°C 제한 처음 걸림) |
| 11분 | 82~83°C | 7.8 |

몇 분짜리 시연은 문제없음. 오래 돌리면 방열판·팬 권장.

---

## 🗜️ 양자화 (NCNN FP16 / INT8)

ultralytics 8.4는 NCNN을 **FP16까지만** 지원해서, INT8은 ncnn 공식 도구(`ncnn2table`, `ncnn2int8`)로 변환했다.
파이용 모델은 480×288 고정 입력이라, test 사진을 가운데 16:9로 잘라 만든 **16:9 test 세트**로 평가했다 (표 안의 모델끼리만 비교할 것).

### 안전모 (F, 16:9 test)

| | mAP@0.5 | head recall | Pi 한 장 처리 | Pi FPS | 크기 |
|---|---|---|---|---|---|
| FP32 | 0.8825 | 0.828 | 121 ms | 8.3 | 9.6 MB |
| FP16 | 0.8824 | 0.828 | 121 ms | 8.2 | 4.8 MB |
| **INT8** | 0.8754 | 0.821 | **106 ms** | **9.4** | 2.5 MB |

### 불꽃 (D-Fire test 4,306장, 16:9 test)

| | mAP@0.5 | fire recall | Pi 한 장 처리 | Pi FPS | 크기 |
|---|---|---|---|---|---|
| FP32 | 0.7404 | 0.617 | 120 ms | 8.3 | 9.6 MB |
| FP16 | 0.7407 | 0.617 | – | – | 4.8 MB |
| INT8 (kl) | 0.7123 | 0.567 | | | |
| INT8 (aciq) | 0.6378 | 0.633 | | | |
| **INT8 (percentile)** | 0.7203 | 0.584 | **103 ms** | **9.7** | 2.5 MB |

### 💡 시사점
1. **FP16은 파이4에서 속도 이득이 없다.** Cortex-A72는 FP16 계산을 못 해서 FP32로 바꿔 계산한다. 이득은 파일 크기 절반뿐
2. **INT8은 약 13~14% 빨라지고 정확도가 조금 떨어진다.** 안전모 head recall −0.8%p, 불꽃 fire recall −3.3%p. 불꽃은 놓치면 안 되므로 속도가 급하지 않으면 FP32 권장
3. **보정(calibration) 이미지 모양은 실제 입력 모양과 같아야 한다.** (아래 "실패와 해결")

### 🧯 실패와 해결: INT8 보정 이미지 모양

| | 안전모 (ppe3) | 불꽃 (D-Fire) |
|---|---|---|
| 데이터 사진 모양 | 전부 정사각형 | 약 85%가 16:9 |
| 무너진 모델 | 480×288로 보정한 파이용 | 480×480으로 보정한 정사각형 |
| 증상 | mAP 0.88 → **0.68**, head recall 0.83 → **0.53**, 조끼 0.94 → 0.20 | mAP 0.76 → **0.24** |
| 원인 | 정사각형 사진을 480×288에 맞추면 **가로 약 40%가 회색 여백** → 층마다 값 범위가 여백 위주로 잡힘 | 16:9 사진을 정사각형에 맞추면 **위아래 약 40%가 회색 여백** (같은 문제, 반대 방향) |
| 해결 | 정사각형 모델에서 만든 보정표를 480×288 모델에 그대로 사용 (층 이름·가중치가 같음) | 파이용은 480×288로 직접 보정 |

정사각형 test만 봤으면 안전모 쪽 문제를 놓쳤을 것이다. 배포 입력과 같은 모양의 test로 꼭 확인할 것.

---

## 🔎 추가로 확인해 본 것

- **야간 근접 영상 (확인용).** 머리가 화면 세로의 약 23%로 크게 찍힌 야간 영상(`vest_test.mp4`)에서는 배포 모델 5개 모두 헬멧 미착용(head)을 기준(0.35) 이상으로 잡지 못했다. PC의 `best.pt`도 같아서 파이·변환 문제는 아니다. 학습 데이터의 head 박스는 세로 비율 중앙값 7%(90%가 13% 이하)라 가까이 크게 찍힌 맨머리는 거의 없고, 화면을 줄이면 맨머리를 helmet으로 보는 경우도 있었다. 검증 데이터(공사장·주간)에서는 head recall 0.95(confusion matrix)라 촬영 환경 차이로 보인다. **시연 장소에서 파이캠 영상으로 마지막으로 확인하면 좋다**
- **방열판 없이 온도 테스트도 해 보았다** (위 "발열" 표). 몇 분짜리 시연은 문제없다
- 파이캠(`--source picam`) 실시간 FPS는 카메라가 없어서 아직 재지 않았다

---

## ▶️ 라즈베리파이에서 실행하기

### 1) 설치 (한 번만)

```bash
mkdir -p ~/yolo && cd ~/yolo                  # pi/ 파일과 models/ 폴더 내용을 여기로 복사
python3 -m venv --system-site-packages .venv  # 시스템 패키지(picamera2 등)도 보이게
source .venv/bin/activate

# 파이의 /tmp는 메모리(약 1.9GB)라 큰 패키지를 받다가 "공간 부족"으로 멈춘다 → 임시 폴더를 디스크로
mkdir -p ~/.pip-tmp
TMPDIR=~/.pip-tmp pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU 전용 (GPU 부속 패키지 제외)
TMPDIR=~/.pip-tmp pip install ultralytics ncnn "lap>=0.5.12"                                       # lap: ByteTrack 추적용
sudo apt install -y python3-picamera2        # 파이캠을 쓸 때
```

### 2) 실행

```bash
source ~/yolo/.venv/bin/activate && cd ~/yolo
python pi_detect.py --source picam --weights ppe_y26_480x288_ncnn_model --imgsz 480x288          # 헬멧 미착용 감지
python pi_detect.py --source 영상.mp4 --weights ppe_y26_480x288_int8_ncnn_model --imgsz 480x288   # INT8, 영상 파일
```

- 모델 폴더 이름은 꼭 `_ncnn_model`로 끝나야 ultralytics가 NCNN으로 인식한다
- `--imgsz`는 모델을 변환한 크기(480x288)와 같아야 한다 (NCNN은 입력 크기 고정)
- SSH 화면에서는 `--show`(창 띄우기)를 쓸 수 없다. 경고 사진은 `alerts/`에 저장

### 3) 실행 코드 (`pi/pi_detect.py`)

탐지 + ByteTrack 추적. 같은 사람(ID)이 최근 10프레임 중 5번 이상 head로 보이면 경고를 한 번 내고 사진을 `alerts/`에 저장한다.

### 4) 다른 코드(예: 키오스크)에 NCNN 적용하기

ultralytics `YOLO(...)`로 모델을 읽는 코드라면 **모델 경로만 바꾸면 된다.**

```python
YOLO("best.pt").export(format="ncnn", imgsz=[288, 480])   # PC에서 변환 → best_ncnn_model 폴더 (imgsz는 [세로, 가로])
model = YOLO("best_ncnn_model", task="detect")             # 코드에서 바꿀 곳
```

---

## 🛠️ PC에서 양자화 다시 하기 (`tools/`)

데이터(`ppe3/`, `archive/`)와 학습 결과(`runs/`)가 있는 PC 작업 폴더에 복사해서 실행한다. 경로는 `quant_common.py`의 `TASKS`에 있다.

```bash
set PYTHONUTF8=1                                            # 한글 Windows에서 ncnn/pnnx 출력 인코딩 오류 방지
py -3.12 ncnn_quant.py --task ppe                           # FP32/FP16 변환 + 정확도
py -3.12 ncnn_int8.py --task ppe --tools <ncnn2table.exe 폴더>   # INT8 변환 + 정확도
py -3.12 rect_eval.py --task ppe deploy/..._ncnn_model deploy/..._int8_ncnn_model   # 파이용 모델 16:9 평가
```

ncnn 도구는 [ncnn 릴리스](https://github.com/Tencent/ncnn/releases/tag/20261020) (사용 버전 20261020, `ncnn-*-windows-vs2022.zip`의 `x64/bin`)에서 받는다.

---

## 📁 파일 설명

| 경로 | 설명 |
|---|---|
| `weights/ppe_y26_best.pt` | 안전모 F 모델 원본 (YOLO26n, ppe3) |
| `weights/fire_y26_best.pt` | 불꽃 모델 원본 (YOLO26n, D-Fire) |
| `models/ppe_y26_480x288_ncnn_model` | 파이용 안전모 FP32 |
| `models/ppe_y26_480x288_int8_ncnn_model` | 파이용 안전모 INT8 (`model.table` = 보정표) |
| `models/fire_y26_480x288_ncnn_model` | 파이용 불꽃 FP32 |
| `models/fire_y26_480x288_int8_ncnn_model` | 파이용 불꽃 INT8 (percentile 보정) |
| `pi/pi_detect.py` | 파이 실시간 감지 코드 |
| `tools/` | PC 양자화·평가 스크립트 |
| `ppe3_train_v2.py` | (기존) 데이터 다운로드, 학습, 평가 코드 (PC용) |
| `compare_abcd/` | (기존) 같은 사진에 B·C·D·E 모델 결과를 나란히 비교한 이미지 |
| `best.pt` | (기존) E 모델 원본 (YOLOv8n) |

저장소에 넣지 않은 것: 데이터셋(ppe3 1.9GB, D-Fire 3.0GB), `runs/`, 시험 영상, INT8 보정 이미지, ncnn 도구, FP16 모델(이득 없음), E·G 비교용 모델
