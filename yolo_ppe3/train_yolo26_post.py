"""train_yolo26.sh에서 부르는 도우미 (불꽃 학습 + 밤샘 결과 정리)

    py -3.12 train_yolo26_post.py train-fire [--batch 32]   # D-Fire로 YOLO26n 학습
    py -3.12 train_yolo26_post.py post                      # 평가, NCNN 변환, 속도 측정, 요약표 작성

결과
    runs/fire_y26_640/                       불꽃 모델 (best.pt, 그래프)
    runs/fire_y26_640/eval_test_<px>.json    불꽃 test 평가
    deploy/<이름>_480x288_ncnn_model/         파이용 NCNN 모델
    runs/overnight_summary.md                아침에 볼 요약표
"""
import argparse
import json
import shutil
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
RUNS = BASE / "runs"            # 꼭 절대경로로: 상대경로 'runs'를 주면 runs/detect/runs/ 아래에 저장됨
DEPLOY = BASE / "deploy"
FIRE_YAML = BASE / "archive" / "fire.yaml"
FIRE_RUN = "fire_y26_640"

# 비교할 PPE 모델 (README 이름, runs 폴더)
PPE_RUNS = [
    ("E  YOLOv8n", "v2_640_os3_e50"),
    ("F  YOLO26n", "v2_640_os3_e50_y26"),
    ("G  YOLO11n", "v2_640_os3_e50_y11"),
]
RECT = [288, 480]               # 파이캠 16:9용 입력 [세로, 가로]
CONF = 0.35                     # pi_detect.py 기본값과 같음


# ───────────────────────── 불꽃 학습 ─────────────────────────

def train_fire(args):
    from ultralytics import YOLO

    start = time.perf_counter()
    YOLO(str(BASE / "yolo26n.pt")).train(
        data=str(FIRE_YAML), epochs=50, imgsz=640, batch=args.batch, device=0,
        project=str(RUNS), name=FIRE_RUN, exist_ok=True, patience=20, seed=0,
    )
    sec = time.perf_counter() - start
    (RUNS / FIRE_RUN / "train_time.json").write_text(json.dumps({"seconds": sec}), encoding="utf-8")
    print(f"불꽃 학습 시간: {sec / 60:.1f}분")


# ───────────────────────── 정리 ─────────────────────────

def fire_eval(model, imgsz):
    """불꽃 test 평가. 그래프도 저장(plots=True)."""
    m = model.val(data=str(FIRE_YAML), split="test", imgsz=imgsz, batch=32, device=0, plots=True,
                  project=str(RUNS / FIRE_RUN), name=f"test_{imgsz}", exist_ok=True, verbose=False)
    b = m.box
    per = {}
    for i, c in enumerate(b.ap_class_index):
        p, r, ap50, ap = b.class_result(i)
        per[m.names[int(c)]] = {"P": p, "R": r, "AP50": ap50, "AP50-95": ap}
    res = {"imgsz": imgsz, "mAP50": b.map50, "mAP50-95": b.map, "P": b.mp, "R": b.mr, "per_class": per}
    (RUNS / FIRE_RUN / f"eval_test_{imgsz}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def fire_false_alarm(model):
    """불이 없는 test 사진(빈 라벨) 중에 박스를 하나라도 그린 사진의 비율 = 오경보율."""
    img_dir = FIRE_YAML.parent / "data" / "test" / "images"
    lbl_dir = FIRE_YAML.parent / "data" / "test" / "labels"
    neg = [p for p in sorted(img_dir.iterdir())
           if not (lbl_dir / (p.stem + ".txt")).read_text().strip()]
    hit = 0
    for i in range(0, len(neg), 64):
        for r in model.predict([str(p) for p in neg[i:i + 64]], imgsz=480, conf=CONF, device=0, verbose=False):
            hit += len(r.boxes) > 0
    return len(neg), hit


def export_ncnn(weights, name):
    """best.pt → deploy/<name>_480x288_ncnn_model"""
    from ultralytics import YOLO
    dst = DEPLOY / f"{name}_480x288_ncnn_model"
    if not dst.exists():
        out = Path(YOLO(str(weights)).export(format="ncnn", imgsz=RECT, verbose=False))
        shutil.move(str(out), dst)
    return dst


def cpu_fps(model_dir, frame):
    """파이캠과 같은 1280x720 프레임으로 CPU NCNN 속도 측정 (중앙값)."""
    from ultralytics import YOLO
    m = YOLO(str(model_dir), task="detect")
    kw = dict(imgsz=RECT, device="cpu", verbose=False)
    for _ in range(10):
        m.predict(frame, **kw)
    ts = []
    for _ in range(100):
        t = time.perf_counter()
        m.predict(frame, **kw)
        ts.append(time.perf_counter() - t)
    ts.sort()
    return 1 / ts[len(ts) // 2]


def minutes(run):
    f = RUNS / run / "train_time.json"
    return json.loads(f.read_text(encoding="utf-8"))["seconds"] / 60 if f.exists() else None


def post(args):
    import cv2
    from ultralytics import YOLO

    frame = cv2.resize(cv2.imread(str(next((BASE / "ppe3/test/images").glob("ds2_*")))), (1280, 720))
    lines = [f"# 밤샘 실험 결과 ({time.strftime('%Y-%m-%d %H:%M')})", ""]

    # ── PPE ──
    lines += ["## 안전모 (ppe3 test 2,751장)", "",
              "| 모델 | mAP50 @480 | head recall @480 | head AP50 @480 | mAP50 @640 | 학습(분) | NCNN 480×288 CPU FPS |",
              "|---|---|---|---|---|---|---|"]
    for label, run in PPE_RUNS:
        w = RUNS / run / "weights" / "best.pt"
        if not w.exists():
            lines.append(f"| {label} | 학습 실패 또는 없음 | | | | | |")
            continue
        e = {s: json.loads((RUNS / run / f"eval_test_{s}.json").read_text(encoding="utf-8"))
             for s in (480, 640) if (RUNS / run / f"eval_test_{s}.json").exists()}
        h = e.get(480, {}).get("per_class", {}).get("head", {})
        name = {"v2_640_os3_e50": "C640e50"}.get(run, run.replace("v2_640_os3_e50_", "C640e50_"))
        try:
            fps = f"{cpu_fps(export_ncnn(w, name), frame):.0f}"
        except Exception as ex:               # 변환 실패해도 나머지는 계속
            fps = f"실패: {type(ex).__name__}"
        m480 = f"{e[480]['mAP50']:.3f}" if 480 in e else "-"
        m640 = f"{e[640]['mAP50']:.3f}" if 640 in e else "-"
        mins = minutes(run)
        lines.append(f"| {label} | {m480} | {h.get('R', 0):.3f} | {h.get('AP50', 0):.3f} | {m640} | "
                     f"{f'{mins:.0f}' if mins else '-'} | {fps} |")
    head_txt = RUNS / "overnight_head_at_conf.txt"
    if head_txt.exists():
        lines += ["", "배포 기준 (480px, conf 0.35) 맞힘 / 놓침 / 오탐:", "```",
                  head_txt.read_text(encoding="utf-8", errors="ignore").strip(), "```"]

    # ── 불꽃 ──
    lines += ["", "## 불꽃 (D-Fire test 4,306장)", ""]
    w = RUNS / FIRE_RUN / "weights" / "best.pt"
    if w.exists():
        model = YOLO(str(w))
        lines += ["| 실행 px | mAP50 | mAP50-95 | fire R | fire AP50 | smoke R | smoke AP50 |",
                  "|---|---|---|---|---|---|---|"]
        for s in (480, 640):
            r = fire_eval(model, s)
            f, k = r["per_class"].get("fire", {}), r["per_class"].get("smoke", {})
            lines.append(f"| {s} | {r['mAP50']:.3f} | {r['mAP50-95']:.3f} | {f.get('R', 0):.3f} | "
                         f"{f.get('AP50', 0):.3f} | {k.get('R', 0):.3f} | {k.get('AP50', 0):.3f} |")
        n, hit = fire_false_alarm(model)
        try:
            fps = f"{cpu_fps(export_ncnn(w, 'fire_y26'), frame):.0f}"
        except Exception as ex:
            fps = f"실패: {type(ex).__name__}"
        mins = minutes(FIRE_RUN)
        lines += ["",
                  f"- 오경보: 불 없는 사진 {n:,}장 중 {hit:,}장에 박스 ({hit / max(n, 1) * 100:.1f}%, conf {CONF}, 480px)",
                  f"- 학습 시간: {f'{mins:.0f}분' if mins else '-'}",
                  f"- NCNN 480×288 CPU FPS: {fps}",
                  f"- 그래프: runs/{FIRE_RUN}/test_480/, runs/{FIRE_RUN}/test_640/"]
    else:
        lines.append("학습 실패 또는 없음 (train_yolo26.log 확인)")

    out = RUNS / "overnight_summary.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n저장: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train-fire", "post"])
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    {"train-fire": train_fire, "post": post}[a.cmd](a)
