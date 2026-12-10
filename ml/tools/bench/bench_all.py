"""
EXP-12: 라즈베리파이 4에서 입구 후보 모델 전부 비교

models/ 폴더의 모델을 하나씩 불러서
  1) 속도: 순수 모델 계산 시간 (전처리·후처리 제외). 앞 5번 버리고 30번의 중간값
  2) 탐지 결과: sample.jpg를 넣었을 때 conf 0.35 이상 박스 수 (엔진·정밀도가 달라도 비슷해야 정상)
를 재서 표로 출력하고 results_pi.csv로 저장한다.

ncnn 모델은 FP16 켬(파이 기본) / 끔 두 번 잰다.

사용법 (키오스크를 끄고 실행):
    python bench_all.py                  # 전부, 4스레드
    python bench_all.py --only team_416  # 이름에 team_416이 들어간 것만
    python bench_all.py --threads 2
"""
import argparse
import csv
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

WARMUP, RUNS, CONF, IOU = 5, 30, 0.35, 0.5


def letterbox(img, size):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = round(w * r), round(h * r)
    out = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh))
    return out


def to_chw(img):
    return np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0)


def count_boxes(out, names):
    """out: [4+nc, N] → conf 이상 + NMS 후 클래스별 개수"""
    out = np.asarray(out).reshape(4 + len(names), -1)
    scores = out[4:].max(0)
    cls = out[4:].argmax(0)
    keep = scores >= CONF
    if not keep.any():
        return {}
    b, s, c = out[:4, keep].T, scores[keep], cls[keep]
    boxes = [[float(x - w / 2), float(y - h / 2), float(w), float(h)] for x, y, w, h in b]
    idx = cv2.dnn.NMSBoxesBatched(boxes, s.tolist(), c.tolist(), CONF, IOU)
    cnt = {}
    for i in np.array(idx).flatten():
        n = names[int(c[i])]
        cnt[n] = cnt.get(n, 0) + 1
    return cnt


def fmt(cnt):
    return ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())) or "없음"


def run_ncnn(folder, threads, fp16, x_rand, x_img):
    import ncnn
    times = []
    with ncnn.Net() as net:
        net.opt.num_threads = threads
        net.opt.use_vulkan_compute = False
        net.opt.use_fp16_storage = fp16
        net.opt.use_fp16_packed = fp16
        net.opt.use_fp16_arithmetic = fp16
        net.load_param(str(folder / "model.ncnn.param"))
        net.load_model(str(folder / "model.ncnn.bin"))

        def forward(x):
            with net.create_extractor() as ex:
                ex.input("in0", ncnn.Mat(x).clone())
                _, out = ex.extract("out0")
                return np.array(out)

        for i in range(WARMUP + RUNS):
            t0 = time.perf_counter()
            forward(x_rand)
            if i >= WARMUP:
                times.append((time.perf_counter() - t0) * 1000)
        det = forward(x_img) if x_img is not None else None
    return times, det


def run_onnx(path, threads, x_rand, x_img):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    ses = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    name = ses.get_inputs()[0].name
    times = []
    for i in range(WARMUP + RUNS):
        t0 = time.perf_counter()
        ses.run(None, {name: x_rand[None]})
        if i >= WARMUP:
            times.append((time.perf_counter() - t0) * 1000)
    det = ses.run(None, {name: x_img[None]})[0][0] if x_img is not None else None
    return times, det


def model_info(p):
    """(imgsz, names) — ncnn은 metadata.yaml, onnx는 메타데이터에서"""
    if p.is_dir():
        m = yaml.safe_load(open(p / "metadata.yaml", encoding="utf-8"))
        sz, names = m["imgsz"], m["names"]
    else:
        import ast
        import onnxruntime as ort
        meta = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]).get_modelmeta().custom_metadata_map
        sz, names = ast.literal_eval(meta["imgsz"]), ast.literal_eval(meta["names"])
    sz = sz[0] if isinstance(sz, (list, tuple)) else int(sz)
    return int(sz), [names[k] for k in sorted(names)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    here = Path(__file__).resolve().parent
    sample = cv2.imread(str(here / "sample.jpg"))

    models = sorted(p for p in (here / "models").iterdir()
                    if (p.is_dir() and (p / "model.ncnn.param").exists()) or p.suffix == ".onnx")
    models = [p for p in models if a.only in p.name]
    print(f"기기 {platform.machine()} / {platform.node()} / 스레드 {a.threads} / 모델 {len(models)}개\n", flush=True)

    rows = []
    for p in models:
        try:
            sz, names = model_info(p)
        except Exception as e:
            print(f"  {p.name}: 정보 읽기 실패 → {e}")
            continue
        x_rand = np.random.rand(3, sz, sz).astype(np.float32)
        x_img = to_chw(letterbox(sample, sz)) if sample is not None else None
        variants = ([("ncnn", "FP16 켬", True), ("ncnn", "FP16 끔", False)] if p.is_dir()
                    else [("onnx", "", None)])
        for eng, opt, fp16 in variants:
            label = f"{p.name}" + (f" [{opt}]" if opt else "")
            try:
                if eng == "ncnn":
                    times, det = run_ncnn(p, a.threads, fp16, x_rand, x_img)
                else:
                    times, det = run_onnx(p, a.threads, x_rand, x_img)
            except Exception as e:
                print(f"  {label}: 실패 → {e}", flush=True)
                continue
            med, p90 = float(np.median(times)), float(np.percentile(times, 90))
            boxes = fmt(count_boxes(det, names)) if det is not None else "-"
            rows.append([p.name, eng, opt, sz, round(med, 1), round(p90, 1), round(1000 / med, 1), boxes])
            print(f"  {label:<40} {sz:>4}  중간값 {med:6.1f}ms  느린10% {p90:6.1f}ms  "
                  f"{1000 / med:5.1f} FPS  | sample: {boxes}", flush=True)

    with open(here / "results_pi.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "engine", "option", "imgsz", "median_ms", "p90_ms", "fps", "sample_boxes"])
        w.writerows(rows)
    print("\n| 모델 | 엔진 | 옵션 | 입력 | 중간값 | 느린 10% | FPS | sample.jpg 탐지 |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]:.0f}ms | {r[5]:.0f}ms | {r[6]} | {r[7]} |")
    print("\n→ results_pi.csv 저장")


if __name__ == "__main__":
    main()
