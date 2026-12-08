# EXP-01: 팀원 모델 분석 (best.pt, best_int8.onnx)

- **날짜:** 2026-12-07 (분석은 프로젝트 초반에 했고, 이번에 기록으로 정리)
- **목적:** 입구 키오스크에 쓰인 팀원 모델이 **어떻게 학습됐고, 파일 안에 무엇이 들어 있는지** 확인한다. 이후 실험(재학습, 변환, 양자화)의 출발점.
- **대상 파일:** `Entrance_inspection/best.pt`, `Entrance_inspection/best_int8.onnx`, `Entrance_inspection/export_ppe.py`

## 1. best.pt 안에 들어 있는 것

`.pt` 파일은 모델 하나가 아니라 **파이썬 딕셔너리를 pickle로 저장한 것**이다.

| 항목 | 값 | 의미 |
|---|---|---|
| 파일 크기 | 5.4MB | |
| `model` | YOLO26n `DetectionModel`, **FP16**, 파라미터 약 254만 개 | 학습 끝난 가중치. 저장할 때 FP16으로 줄여 둠 |
| `ema`, `optimizer` | 비어 있음 | 학습이 끝나면 Ultralytics가 지움 → 이 파일로 **이어서 학습(resume)은 불가**, 전이학습 시작점으로는 사용 가능 |
| `names` | helmet, no_helmet, vest, no_vest, person | 5클래스 |
| `version` / `date` | Ultralytics 8.4.215 / 2026-11-25 | |

### 학습 설정 (`train_args`)

| 설정 | 값 |
|---|---|
| 시작 모델 | `yolo26n.pt` (COCO 사전학습 → 전이학습) |
| 데이터 | construction-ppe 5클래스 (`data.yaml`) |
| epochs / patience | 100 / 20 (20번 동안 안 좋아지면 조기 종료) |
| batch / imgsz | 8 / **416** |
| optimizer / lr0 | AdamW / 0.00111 |
| device / amp | GPU(0) / 켜짐 |

### 학습 때 기록된 점수 (`train_metrics`) vs 다시 채점한 점수

| | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| 학습 기록 | 0.909 | 0.721 | 0.774 | 0.565 |
| 재채점 (EXP-00, 같은 val 200장) | 0.893 | 0.723 | 0.771 | 0.562 |

거의 같다. 기록이 믿을 만하고, 우리 재채점 환경도 제대로 맞춰졌다는 확인.

## 2. best_int8.onnx 안에 들어 있는 것

| 항목 | 값 | 의미 |
|---|---|---|
| 파일 크기 | 2.9MB | .pt(FP16)의 절반 정도 |
| opset | 18 | |
| 입력 | `images` [1, 3, 416, 416] | 크기 고정. 416이 아닌 사진은 **letterbox**로 맞춰서 넣어야 함 |
| 출력 | `output0` [1, 9, 3549] | 9 = 박스 4 + 클래스 5, 3549 = 52² + 26² + 13² (세 크기의 격자 칸 수) |
| `end2end` | False | 모델 안에 NMS가 없음 → **코드에서 NMS를 직접 해야 함** |
| 양자화 방식 | QDQ (QuantizeLinear 206개, DequantizeLinear 410개) | ONNX Runtime 정적 양자화. 다른 엔진(ncnn)에서는 그대로 못 씀 |
| 메타데이터 | `names`, `imgsz`, `stride` 등 | 키오스크 코드가 여기서 클래스 이름을 읽을 수 있음 |

## 3. 변환 스크립트 (`export_ppe.py`)

```python
model.export(format="onnx", imgsz=416, quantize=8, data=DATA, fraction=1.0, ...)
```

- `quantize=8` + `data=` → `data.yaml`의 사진으로 **보정(calibration)** 후 INT8로 저장.
- ⚠️ 이때 보정에 쓰이는 사진이 **val 폴더**다. 채점에 쓰는 사진으로 보정하면 시험 문제를 미리 본 셈이라, INT8 모델 점수가 실제보다 좋게 나올 수 있다.
  - 대책: 보정 전용 yaml을 만들어 `val:` 항목을 `images/train`으로 지정 (EXP-07에서 사용).

## 4. 알게 된 것

1. 팀원 모델은 **416으로 학습·추론**했다. 같은 모델을 640으로 채점만 바꿔도 mAP50이 0.771 → 0.837로 오른다 (EXP-04). 작은 물체(멀리 있는 안전모)를 놓치는 게 주된 약점.
2. 클래스별로 보면 **미착용 머리(no_helmet) Recall이 0.525**로 가장 낮다. 출입구에서 제일 중요한 "안 쓴 사람 잡기"가 가장 약한 셈.
3. ONNX INT8은 정확도를 거의 잃지 않았다 (mAP50 0.771 → 0.765). 문제는 정확도가 아니라 **파이 4에서의 속도**(키오스크 약 3 FPS)였다 → EXP-06, EXP-08로 이어짐.
4. 출력에 NMS가 없고 입력 크기가 고정이라, 키오스크 코드의 **전처리(letterbox)와 후처리(NMS)**가 모델과 정확히 맞아야 한다.

## 재현 방법

```python
import torch
ck = torch.load("best.pt", map_location="cpu", weights_only=False)  # 신뢰하는 파일만!
print(ck.keys(), ck["train_args"], ck["train_metrics"])

import onnx
m = onnx.load("best_int8.onnx")
print(m.graph.input, m.graph.output, {p.key: p.value for p in m.metadata_props})
```

`weights_only=False`는 pickle 안의 코드를 실행할 수 있으므로, 출처를 아는 파일에만 쓴다.