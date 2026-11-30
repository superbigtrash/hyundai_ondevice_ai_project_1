# NCNN 사용 매뉴얼 (라즈베리파이에서 YOLO 빠르게 돌리기)

**자기 `best.pt`를 NCNN으로 바꿔서 라즈베리파이에서 쓰는 방법**이다. 코드는 거의 그대로 두고 **모델 경로 한 줄**만 바꾼다.

## 0. 한눈에 보기

```
  [PC]  best.pt  ──(변환 명령 1줄)──▶  best_ncnn_model/   ──(복사)──▶  [파이]  코드에서 경로만 바꿈
        PyTorch 형식                  NCNN 형식 폴더                        YOLO("best_ncnn_model", task="detect")
```

| | `best.pt` 그대로 | NCNN으로 변환 |
|---|---|---|
| 파이4에서 속도 (같은 YOLO26n 모델, 같은 사진) | 427 ms → **2.3 FPS** | 124 ms → **8.0 FPS (3.4배)** |
| 탐지 결과 | vest 0.94 | vest 0.94 (같음) |
| 코드 | `YOLO("best.pt")` | `YOLO("best_ncnn_model", task="detect")` |

- **NCNN** = 휴대폰·라즈베리파이 같은 ARM CPU용으로 만든 가벼운 실행 엔진. 학습은 PC에서 PyTorch로 하고, **실행만** NCNN으로 한다
- ultralytics가 폴더 이름(`_ncnn_model`)을 보고 알아서 NCNN으로 실행해 준다. 전처리, 후처리(NMS), `predict`, `track` 코드는 **그대로**
- ncnn만으로 직접 짜는 방식(박스 계산·NMS를 손으로 구현)과는 다르다. ultralytics로 읽으면 그런 걸 짤 필요가 없다

---

## 1. PC에서 변환 (한 번만)

### 1-1. 준비
```cmd
pip install ultralytics ncnn pnnx
```
> 한글 Windows에서는 변환 중 ultralytics가 ncnn/pnnx를 자동 설치하다가 **인코딩(cp949) 오류로 멈출 수 있다.** 그래서 위처럼 미리 설치하고, 변환할 때 `PYTHONUTF8=1`을 켠다.

### 1-2. 변환 명령 (아래 둘 중 하나)

**명령 한 줄 (CMD)**
```cmd
set PYTHONUTF8=1
yolo export model=best.pt format=ncnn imgsz=416
```

**파이썬으로**
```python
from ultralytics import YOLO
YOLO("best.pt").export(format="ncnn", imgsz=416)
```

`imgsz`는 **코드에서 `predict`할 때 쓰는 크기와 같아야 한다.** NCNN은 입력 크기가 고정이다.

| 쓰는 코드 | 지금 크기 | 변환할 때 |
|---|---|---|
| 출입구 키오스크 `Entrance_inspection/ppe_kiosk.py` | `IMG_SIZE = 416` | `imgsz=416` |
| 카메라 모니터 `thermal_test/camera_thermal_test.py` | `YOLO_IMGSZ = 416` | `imgsz=416` |
| 안전모 감지 `yolo_ppe3/pi/pi_detect.py` (파이캠 16:9) | `--imgsz 480x288` | `imgsz=[288, 480]` ← **[세로, 가로]** 순서 |

### 1-3. 결과 확인
`best.pt`와 같은 폴더에 `best_ncnn_model/`이 생긴다.
```
best_ncnn_model/
├── model.ncnn.param   ← 모델 구조
├── model.ncnn.bin     ← 가중치
├── metadata.yaml      ← 클래스 이름, 입력 크기 (꼭 같이 있어야 함)
└── model_ncnn.py      ← 시험용 파일 (없어도 됨)
```
- **폴더 이름은 꼭 `_ncnn_model`로 끝나야 한다.** 바꾸면 ultralytics가 NCNN인 줄 모른다 (예: `kiosk_416_ncnn_model`은 OK, `kiosk_ncnn`은 안 됨)
- **`metadata.yaml`이 없으면** 클래스 이름이 `0, 1, 2` 번호로만 나온다. 이름으로 판단하는 코드(`helmet`, `vest`, `person` …)가 동작하지 않는다

PC에서 바로 돌아가는지 확인:
```cmd
python -c "from ultralytics import YOLO; m=YOLO('best_ncnn_model', task='detect'); print(m.names)"
```

---

## 2. 파이로 복사

```cmd
scp -r best_ncnn_model 계정@파이IP:~/
```
예: `scp -r best_ncnn_model min4379@192.168.20.45:~/`
(폴더라서 `-r`이 필요하다. Windows에서 복사하면 파이에서 폴더 권한이 이상하게 잡힐 수 있으니, 파이에서 `chmod -R u+rwX,go+rX ~/best_ncnn_model` 한 번)

---

## 3. 파이에 설치

### 이미 `best.pt`를 파이에서 돌리고 있었다면 (ultralytics가 이미 있음)
```bash
source ~/venv/bin/activate        # 쓰고 있는 가상환경
pip install ncnn
```

### 처음 설치한다면
```bash
python3 -m venv --system-site-packages ~/venv   # picamera2 같은 시스템 패키지도 보이게
source ~/venv/bin/activate

# 파이의 /tmp는 메모리(약 1.9GB)라 큰 패키지를 받다가 "No space left on device"로 멈춘다 → 임시 폴더를 디스크로
mkdir -p ~/.pip-tmp
TMPDIR=~/.pip-tmp pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU 전용 (GPU 부속 패키지 제외)
TMPDIR=~/.pip-tmp pip install ultralytics ncnn
```
> `pip install`이 **"externally-managed-environment"** 오류를 내면 가상환경을 켜지 않은 것이다. 시스템 파이썬에는 설치하지 말고 가상환경 안에서 설치한다.

---

## 4. 코드에서 바꿀 곳

### 출입구 키오스크 `Entrance_inspection/ppe_kiosk.py`
```python
# 14번째 줄
WEIGHTS = r'C:\hyundai_project\...\best.pt'        # 전
WEIGHTS = 'best_ncnn_model'                         # 후 (파이에서의 폴더 경로)

# 74번째 줄
model = YOLO(WEIGHTS)                               # 전
model = YOLO(WEIGHTS, task="detect")                # 후
```
`IMG_SIZE = 416`, `model.predict(...)` 등 나머지는 그대로. 실행하면 `Classes:` 출력에 `person`, `helmet`, `vest` 등이 원래 이름으로 나오는지 확인한다.

### 카메라 모니터 `thermal_test/camera_thermal_test.py`
```python
# 344번째 줄
weights = Path(__file__).with_name("best.pt").resolve()              # 전
weights = Path(__file__).with_name("best_ncnn_model").resolve()      # 후

# 345번째 줄 (폴더라서 is_file → is_dir)
if not weights.is_file():                                            # 전
if not weights.is_dir():                                             # 후
```
`torch.set_num_threads(2)`(347번째 줄)는 PyTorch에만 적용된다. NCNN은 영향이 없으니 그대로 둬도 된다.

> 이 코드를 바탕으로 판정·MQTT·평소 대비 +8°C를 더한 `thermal_test/thermal_monitor.py`는 **처음부터 NCNN 불꽃 모델**(`fire_y26_480x288_ncnn_model`)을 쓴다. 따로 바꿀 곳이 없다.

### 안전모 감지 `yolo_ppe3/pi/pi_detect.py`
```bash
python pi_detect.py --source picam --weights ppe_y26_480x288_ncnn_model --imgsz 480x288
```
(이미 NCNN 모델 폴더를 받도록 만들어져 있다. 모델은 `yolo_ppe3/models/`)

---

## 5. 빨라졌는지 확인

```bash
python -c "
from ultralytics import YOLO; import numpy as np, time
for w in ['best.pt', 'best_ncnn_model']:
    m = YOLO(w, task='detect'); img = np.zeros((480, 640, 3), np.uint8)
    for _ in range(3): m(img, imgsz=416, verbose=False)          # 워밍업 (첫 실행은 모델 불러오느라 느림)
    t = time.time(); [m(img, imgsz=416, verbose=False) for _ in range(20)]
    print(w, round((time.time() - t) / 20 * 1000), 'ms')
"
```
> **첫 추론은 모델을 불러오느라 파이에서 4초 정도 걸린다.** 실시간 코드에서는 시작할 때 한 번 미리 돌려 두면(워밍업) 첫 판정이 늦어지지 않는다.

---

## 6. 더 빠르게: 양자화 (선택)

| | 방법 | 파이4 결과 (우리 YOLO26n, 480x288) |
|---|---|---|
| FP16 | `yolo export model=best.pt format=ncnn imgsz=416 quantize=16` | **속도 그대로** (파이4 CPU는 FP16 계산을 못 함), 파일만 절반 |
| INT8 (NCNN) | ncnn 공식 도구로 변환 → `yolo_ppe3/tools/ncnn_int8.py` | 약 13% 빠름, 정확도 조금 떨어짐 (head recall −0.8%p, fire recall −3.3%p) |
| INT8 (ONNX) | `yolo export ... format=onnx quantize=8 data=data.yaml` (`Entrance_inspection/export_ppe.py`와 같은 방식) | 파이에서 안 재 봄. 파이에 `pip install onnxruntime` 필요, 코드는 `YOLO("best_int8.onnx", task="detect")` |

**INT8 주의:** 보정(calibration)에 쓰는 사진 모양이 실제 입력 모양과 다르면 모델이 무너진다.
- 정사각형 사진으로 16:9 모델을 보정 → 가로 40%가 회색 여백 → mAP 0.88 → 0.68
- 16:9 사진으로 정사각형 모델을 보정 → 위아래 40%가 회색 여백 → mAP 0.76 → 0.24

INT8로 바꾸면 **실제 입력과 같은 모양의 test로 정확도를 꼭 다시 확인**한다. ncnn 도구는 https://github.com/Tencent/ncnn/releases/tag/20261020 (`ncnn-20261020-windows-vs2022.zip`의 `x64/bin`에 있는 `ncnn2table.exe`, `ncnn2int8.exe`)

---

## 7. 문제가 생기면

| 증상 | 원인 | 해결 |
|---|---|---|
| `not a supported model format` | 폴더 이름이 `_ncnn_model`로 안 끝남 | 폴더 이름 고치기 |
| 클래스가 `0, 1, 2` 번호로 나옴 / `person` 클래스가 없다는 메시지 | `metadata.yaml`이 폴더에 없음 | 변환된 폴더를 통째로 복사 |
| 박스가 엉뚱하거나 크기 관련 오류 | 변환할 때 `imgsz`와 코드의 `imgsz`가 다름 | 같은 크기로 다시 변환 |
| 변환 중 `UnicodeDecodeError` / `cp949` | 한글 Windows 인코딩 | `pip install ncnn pnnx` 먼저, `set PYTHONUTF8=1` 후 변환 |
| 파이에서 `No space left on device` (pip) | `/tmp`가 메모리(1.9GB) | `TMPDIR=~/.pip-tmp pip install ...` |
| 파이에서 `externally-managed-environment` | 가상환경 밖에서 pip | `source ~/venv/bin/activate` 후 설치 |
| 시작 직후 몇 초 멈춤 | 첫 추론에서 모델 불러오기 (약 4초) | 시작할 때 빈 이미지로 한 번 돌려 두기 |
| 몇 분 뒤 조금 느려짐 | 방열판 없이 80°C 도달 (약 6분 45초) | 짧은 시연은 문제없음(11분에 8.1 → 7.8 FPS). 오래 돌리면 방열판·팬 |
