# EXP-06: ncnn 변환과 속도 비교

- **날짜:** 2026-12-02 변환, 2026-12-08 PC 속도 재측정
- **배경:** 키오스크(파이 4)에서 팀원의 `best_int8.onnx`를 onnxruntime으로 돌리면 약 3 FPS라 화면이 끊겼다.
- **질문:** 라즈베리파이 같은 ARM 기기용으로 만들어진 추론 엔진 **ncnn**으로 바꾸면 정확도를 지키면서 빨라질까?
- **코드:** `tools/bench/bench_ncnn.py` (순수 추론 시간 측정)

## 1. ncnn이란

| | onnxruntime | ncnn |
|---|---|---|
| 만든 곳 | Microsoft | Tencent |
| 목표 | 여러 기기·여러 하드웨어에서 범용 | **휴대폰·ARM 기기 CPU**에 최적화 |
| 모델 형식 | `.onnx` 파일 하나 | `.param`(구조, 글자) + `.bin`(가중치) |
| 파이에 설치 | `pip install onnxruntime` | `pip install ncnn` |

## 2. 변환

```python
from ultralytics import YOLO
YOLO("best.pt").export(format="ncnn", imgsz=416)   # → best_ncnn_model/ 폴더
```

내부에서는 PyTorch → **pnnx** → ncnn 순서로 바뀐다. 결과 폴더:

| 파일 | 크기 | 내용 |
|---|---|---|
| `model.ncnn.param` | 26KB | 층 319개, 연결 381개를 글자로 적은 구조도. 입력 이름 `in0`, 출력 이름 `out0` |
| `model.ncnn.bin` | 9.6MB | FP32 가중치 |
| `metadata.yaml` | 0.5KB | 클래스 이름, imgsz, stride |

- 파이(ARM)에서 불러오면 ncnn이 기본으로 **가중치를 FP16으로 저장해서 계산**한다 (`use_fp16_storage`). 파일은 FP32지만 실제 계산은 절반 정밀도로 일부 진행된다. 문제가 의심되면 끄고 비교할 수 있다 (`--no-fp16`, EXP-10).

## 3. 정확도 (같은 val 200장, EXP-00)

| 모델 | 형식 | P | R | mAP50 | mAP50-95 | no_helmet R |
|---|---|---|---|---|---|---|
| 팀원 원본 | PyTorch | 0.893 | 0.723 | 0.771 | 0.562 | 0.525 |
| 팀원 | ONNX INT8 | 0.919 | 0.707 | 0.765 | 0.545 | 0.508 |
| 팀원 | **ncnn FP32** | 0.927 | 0.711 | 0.766 | 0.557 | 0.500 |

**ncnn 변환으로는 정확도를 거의 잃지 않는다.** (PyTorch와 차이 0.005)

## 4. 속도

### PC (인텔 CPU 2스레드, 순수 추론만, 2026-12-08 재측정)

| 모델 (416) | 추론 시간 |
|---|---|
| ONNX FP32 (onnxruntime) | **약 18ms** |
| ncnn FP32 | 약 30ms |
| ONNX INT8 (팀원 `best_int8.onnx`) | 약 45ms |

### 라즈베리파이 4

| 모델 (416) | 측정 | 결과 |
|---|---|---|
| ONNX INT8 (팀원) | 키오스크 전체 실행 | 약 3 FPS (226~468ms) |
| ncnn INT8 (EXP-07에서 만든 것) | 모델만 | **118ms (8.5 FPS)** |
| ncnn FP32 / ONNX FP32 | | 아직 측정 안 함 |

### 해석: PC 숫자로 파이를 예측하면 안 된다

- PC(x86)에서는 **onnxruntime FP32가 가장 빠르고 ncnn이 더 느리다.** onnxruntime이 인텔 CPU에 맞춰 최적화돼 있기 때문.
- PC에서 **INT8 ONNX가 FP32 ONNX보다 2배 넘게 느리다.** INT8로 바꿨다고 항상 빨라지는 게 아니다. QDQ 형식은 층마다 양자화·역양자화 계산이 끼어들고, CPU가 INT8 전용 명령을 잘 쓰지 못하면 그 비용이 더 크다.
- 파이(ARM)에서는 ncnn이 ARM 전용 최적화(NEON)를 쓰기 때문에 순위가 달라진다.
- **결론: 속도는 반드시 실제 기기(파이)에서 재야 한다.** 파이에서 ncnn FP32와 ONNX FP32를 아직 안 쟀다는 게 이 실험의 빈칸이다.

## 5. 겪은 문제

| 문제 | 원인 | 해결 |
|---|---|---|
| `model.val()`이 ncnn 폴더를 못 읽음 | Ultralytics는 폴더 이름이 **`_ncnn_model`로 끝나야** ncnn으로 인식 | 폴더 이름을 `xxx_ncnn_model`로 바꿈 |
| 속도 측정 코드가 갑자기 죽음 (Segmentation fault) | ncnn 파이썬 객체를 지우는 순서가 틀림 (Net보다 Extractor가 늦게 지워짐) | `with ncnn.Net() as net:`, `with net.create_extractor() as ex:`로 순서 보장 |
| 직접 쓴 추론 코드에서 결과가 안 나옴 | 입력·출력 이름이 `images`/`output0`이 아니라 `in0`/`out0` | `.param` 파일의 Input 줄에서 이름 확인 |
| 파이에 복사한 모델이 안 열림 | `.bin` 파일이 빠지거나 덜 복사됨 | 폴더째 zip으로 옮기고, 코드에 파일 존재 확인 추가 |

## 6. 알게 된 것

1. 형식 변환(PyTorch → ncnn)은 정확도를 거의 바꾸지 않는다. 정확도를 바꾸는 건 **양자화(INT8)**다 → EXP-07.
2. **엔진마다 잘하는 CPU가 다르다.** PC에서 빠른 게 파이에서도 빠르다는 보장이 없다.
3. INT8은 "항상 빠름"이 아니다. 형식(QDQ인지)과 CPU(INT8 명령이 있는지)에 달려 있다.

## 재현 방법

```powershell
yolo export model=best.pt format=ncnn imgsz=416
python tools/bench/bench_ncnn.py best_ncnn_model 416 --threads 4
```
