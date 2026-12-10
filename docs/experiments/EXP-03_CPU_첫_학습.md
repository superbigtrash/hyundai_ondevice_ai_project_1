# EXP-03: CPU로 첫 학습 (3 epoch)

- **날짜:** 2026-12-01
- **목적:** GPU 없이 노트북 CPU로 팀원과 같은 설정의 학습을 직접 돌려 보고, **학습 과정(loss, mAP 변화)과 걸리는 시간**을 확인한다.
- **코드:** `training/step3_train.py`
- **데이터:** EXP-02에서 만든 `construction-ppe-5class` (train 800장, val 200장)

## 1. 설정

팀원 설정(EXP-01)을 그대로 따르고, **epoch만 100 → 3**으로 줄였다.

| 설정 | 팀원 | 이번 실험 | 이유 |
|---|---|---|---|
| 시작 모델 | yolo26n.pt | yolo26n.pt | 같은 전이학습 |
| imgsz / batch | 416 / 8 | 416 / 8 | 같게 |
| optimizer / lr0 | AdamW / 0.00111 | AdamW / 0.00111 | 자동 선택 결과가 같음 |
| **epochs** | 100 | **3** | CPU라 시간 확인용 |
| device | GPU | **cpu** | |
| workers | 기본값 | **0** | 윈도우에서 보조 프로세스 오류 → 0으로 |

## 2. 결과

### epoch별 변화

| epoch | 누적 시간 | train cls_loss | val cls_loss | val mAP50 | val mAP50-95 |
|---|---|---|---|---|---|
| 1 | 131초 | 3.573 | 2.058 | 0.506 | 0.343 |
| 2 | 253초 | 1.616 | 1.246 | 0.608 | 0.419 |
| 3 | 375초 | 1.227 | 1.044 | 0.634 | 0.439 |

- **한 epoch에 약 2분**(CPU). 팀원처럼 100 epoch을 돌리면 3시간 넘게 걸린다 → 본 학습은 GPU(Colab)로 (EXP-05).
- loss가 계속 내려가고 mAP가 계속 오르는 중에 끝났다. 즉 **덜 학습된 상태**이고, 과적합은 아직 없다 (train과 val loss가 같이 내려감).
- 첫 epoch부터 mAP50이 0.5가 넘는 건 **전이학습** 덕분이다. COCO로 이미 "사람·물체 찾는 법"을 배운 모델에서 시작했기 때문.

### 같은 val 200장으로 재채점 (EXP-00)

| 모델 | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| 팀원 (100 epoch, GPU) | 0.893 | 0.723 | 0.771 | 0.562 |
| 첫 학습 (3 epoch, CPU) | 0.821 | 0.581 | 0.635 | 0.439 |

### 클래스별 Recall

| 클래스 | 팀원 | 첫 학습 | 차이 |
|---|---|---|---|
| helmet | 0.731 | 0.653 | -0.08 |
| **no_helmet** | 0.525 | **0.346** | **-0.18** |
| vest | 0.876 | 0.715 | -0.16 |
| no_vest | 0.616 | 0.431 | -0.19 |
| person | 0.865 | 0.759 | -0.11 |

**미착용 클래스가 가장 많이 뒤처졌다.** 박스 수가 적고(EXP-02의 클래스 불균형) 크기도 작아서(중앙값 10px) 학습이 가장 늦게 된다.

## 3. 겪은 문제

| 문제 | 원인 | 해결 |
|---|---|---|
| `No module named yaml` | `pip install yaml`은 다른 패키지 | `pip install pyyaml` (ultralytics를 설치하면 같이 깔림) |
| 패키지를 깔았는데 못 찾음 | 가상환경 여러 개 중 다른 곳에 설치됨 | 가상환경 활성화 확인 후 `python -m pip install ...` |
| 데이터 경로를 못 찾음 | 압축을 풀 때 `construction-ppe/construction-ppe`로 폴더가 한 번 더 생김 | 안쪽 폴더를 밖으로 이동 |
| 결과가 `runs/detect/runs/detect/...`에 저장됨 | `project=` 경로가 기본 경로에 한 번 더 붙음 | `project` 인자 제거, `model.trainer.save_dir`로 실제 위치 출력 |
| 윈도우에서 학습이 계속 다시 시작됨 | workers가 스크립트를 다시 import | `if __name__ == "__main__":` 안에서 실행, workers=0 |

## 4. 알게 된 것

1. **전이학습은 시작점이 반이다.** 3 epoch만에 팀원 점수의 80% 이상(mAP50 0.635 / 0.771)이 나왔다.
2. **남은 20%를 채우는 데 시간이 대부분 든다.** 그리고 그 20%의 대부분이 미착용(소수·작은 박스) 클래스다.
3. CPU 학습은 "돌아가는지 확인"까지만. 본 학습은 GPU로.
4. confidence 기준(conf)을 바꿔도 mAP는 안 바뀐다. mAP는 모든 기준값을 훑어서 계산하기 때문. 점수를 올리려면 **데이터·입력 크기·학습량**을 바꿔야 한다 → EXP-04, EXP-05.

## 재현 방법

```powershell
python training/step3_train.py      # EPOCHS=3, 약 6분 (CPU)
```
결과: `runs/detect/first_try/weights/best.pt`, `results.png`(epoch별 그래프)
