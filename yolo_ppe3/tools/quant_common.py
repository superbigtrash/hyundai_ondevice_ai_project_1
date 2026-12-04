"""양자화 스크립트(ncnn_quant.py, ncnn_int8.py, rect_eval.py)가 같이 쓰는 설정과 함수

작업(task)마다 원본 모델, 데이터, 결과 폴더 이름이 다르다.
  ppe  : 안전모 (helmet / head / vest), ppe3 데이터 - 사진이 전부 정사각형
  fire : 불꽃   (smoke / fire),        D-Fire 데이터 - 사진 대부분이 16:9 가로
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEPLOY = ROOT / "deploy"
RECT = [288, 480]          # 파이용 입력 [세로, 가로]
SQUARE = 480               # 정사각형 평가용

TASKS = {
    "ppe": dict(
        weights="runs/v2_640_os3_e50_y26/weights/best.pt",
        data="ppe3_v2.yaml",
        train="ppe3/train", test="ppe3/test",
        deploy="C640e50_y26_480x288",        # deploy/<이름>_ncnn_model, _int8_ncnn_model ...
        focus=1,                              # 보정 이미지에 일부러 섞을 클래스 (head, 데이터가 적음)
        pi_calib="square-table",             # 사진이 정사각형 → 정사각형으로 보정한 표를 480x288 모델에 재사용
    ),
    "fire": dict(
        weights="runs/fire_y26_640/weights/best.pt",
        data="archive/fire.yaml",
        train="archive/data/train", test="archive/data/test",
        deploy="fire_y26_480x288",
        focus=1,                              # fire
        pi_calib="rect",                     # 사진이 16:9 → 480x288로 바로 보정 (여백이 거의 없음)
        method="percentile",                 # 16:9 test에서 kl 0.712 / aciq 0.638 / percentile 0.720 (mAP50)
    ),
}


def cfg(task):
    c = dict(TASKS[task])
    c["weights"] = ROOT / c["weights"]
    c["data"] = ROOT / c["data"]
    c["train"] = ROOT / c["train"]
    c["test"] = ROOT / c["test"]
    c["work"] = ROOT / "runs/_quant" / task
    c["record"] = c["weights"].parent.parent / "eval_test_480.json"   # 학습 때 PyTorch 평가 기록
    c["work"].mkdir(parents=True, exist_ok=True)
    return c


def evaluate(model_path, data, work, label, imgsz=SQUARE):
    """ultralytics val로 test split 평가 → mAP와 클래스별 P/R/AP50/AP50-95."""
    from ultralytics import YOLO

    m = YOLO(str(model_path), task="detect").val(
        data=str(data), split="test", imgsz=imgsz, batch=1, device="cpu",
        plots=False, verbose=False, project=str(work), name=f"val_{label}", exist_ok=True)
    b = m.box
    per = {}
    for i, c in enumerate(b.ap_class_index):
        p, r, ap50, ap = b.class_result(i)
        per[m.names[int(c)]] = {"P": p, "R": r, "AP50": ap50, "AP50-95": ap}
    return {"mAP50": b.map50, "mAP50-95": b.map, "per_class": per}


def load_record(c):
    """학습 때 남긴 PyTorch 평가(eval_test_480.json)가 있으면 같은 형식으로 읽음."""
    if not c["record"].exists():
        return None
    old = json.loads(c["record"].read_text(encoding="utf-8"))
    return {"mAP50": old["mAP50"], "mAP50-95": old["mAP50-95"], "per_class": old["per_class"]}


def print_table(results, width=24):
    """결과 dict({라벨: evaluate 결과})를 표로 출력. 클래스별로 재현율(R)과 AP50."""
    classes = list(next(iter(results.values()))["per_class"])
    head = f"{'':{width}s} {'mAP50':>7s} {'mAP50-95':>9s} " + " ".join(
        f"{c + ' R':>9s} {c + ' AP50':>10s}" for c in classes)
    print(head)
    for label, r in results.items():
        pc = r["per_class"]
        cells = " ".join(f"{pc[c]['R']:9.4f} {pc[c]['AP50']:10.4f}" for c in classes)
        print(f"{label:{width}s} {r['mAP50']:7.4f} {r['mAP50-95']:9.4f} {cells}")
