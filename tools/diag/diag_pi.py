"""
라즈베리파이 진단: '모델 문제'인지 '카메라 문제'인지 가려내기

  python diag_pi.py --model C_640_int8_ncnn_model                  # USB 웹캠
  python diag_pi.py --model C_640_int8_ncnn_model --rotate 180     # 회전 적용
  python diag_pi.py --model C_640_int8_ncnn_model --picam          # 파이 카메라 모듈

[검사 1] 같이 보낸 sample.jpg로 모델 확인 → 노트북 결과와 같아야 정상
         (FP16을 끈 '안전 모드'와도 비교)
[검사 2] 카메라에서 한 장 찍어서 cam_raw.jpg(원본), cam_result.jpg(박스) 저장
         → 사진을 열어 보면 카메라 영상이 정상인지 바로 알 수 있어요
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import ncnn

from pi_ppe_ncnn import NcnnYolo, ROTATE

# 노트북(x86)에서 sample.jpg를 넣었을 때 나온 정답 (C_640 / team_416)
EXPECTED = {"C_640": "helmet 3, no_vest 1, person 3, vest 2",
            "team_416": "helmet 2, no_vest 1, person 3, vest 2"}


def summarize(dets):
    cnt = {}
    for d in dets:
        cnt[d[5]] = cnt.get(d[5], 0) + 1
    return ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())) or "아무것도 없음"


def raw_scores(model, frame):
    """conf 기준과 상관없이, 모델이 낸 클래스별 최고 점수"""
    x, *_ = model.preprocess(frame)
    with model.net.create_extractor() as ex:
        ex.input("in0", ncnn.Mat(x).clone())
        _, out = ex.extract("out0")
        pred = np.array(out)
    return {n: float(pred[4 + i].max()) for i, n in enumerate(model.names)}, pred.shape


def make_safe(model_dir, threads):
    """ARM에서 쓰는 FP16/BF16 최적화를 모두 끈 버전"""
    m = NcnnYolo(model_dir, None, threads)
    m.net.clear()
    m.net = ncnn.Net()
    o = m.net.opt
    o.num_threads = threads
    o.use_vulkan_compute = False
    o.use_fp16_storage = o.use_fp16_packed = o.use_fp16_arithmetic = False
    o.use_bf16_storage = False
    m.net.load_param(str(Path(model_dir) / "model.ncnn.param"))
    m.net.load_model(str(Path(model_dir) / "model.ncnn.bin"))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", default="0")
    ap.add_argument("--picam", action="store_true")
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270])
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    print("=" * 60)
    print(f"ncnn 버전: {ncnn.__version__ if hasattr(ncnn, '__version__') else '?'}  OpenCV: {cv2.__version__}")
    model = NcnnYolo(a.model, None, a.threads)
    o = model.net.opt
    print(f"모델: {a.model} (입력 {model.imgsz})")
    print(f"기본 설정: fp16_storage={o.use_fp16_storage} fp16_arith={o.use_fp16_arithmetic} "
          f"bf16={o.use_bf16_storage} int8={o.use_int8_inference}")

    # ── 검사 1: 같은 사진으로 모델 확인 ──
    print("\n[검사 1] sample.jpg 로 모델 확인")
    img = cv2.imread("sample.jpg")
    if img is None:
        print("  sample.jpg 가 없어요. 같은 폴더에 두세요.")
    else:
        safe = make_safe(a.model, a.threads)
        for tag, m in (("기본 모드", model), ("안전 모드(FP16 끔)", safe)):
            dets = m.infer(img, 0.35, 0.45)
            sc, shape = raw_scores(m, img)
            print(f"  {tag:<16}: {summarize(dets)}")
            print(f"  {'':<16}  클래스별 최고점수 " + " ".join(f"{k}={v:.2f}" for k, v in sc.items()))
        key = "C_640" if "640" in a.model else "team_416"
        print(f"  노트북 기준 정답 : {EXPECTED[key]}")

    # ── 검사 2: 카메라 한 장 ──
    print("\n[검사 2] 카메라에서 한 장 찍기")
    if a.picam:
        from picamera2 import Picamera2
        cam = Picamera2()
        cam.configure(cam.create_preview_configuration(main={"size": (640, 480), "format": "RGB888"}))
        cam.start(); time.sleep(1.5)
        frame = cam.capture_array(); cam.stop()
    else:
        src = int(a.source) if a.source.isdigit() else a.source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            print(f"  카메라를 열 수 없어요: {a.source}  (ls /dev/video* 로 번호 확인)")
            return
        for _ in range(10):                  # 처음 몇 장은 어둡거나 초점이 안 맞을 수 있어서 버림
            ok, frame = cap.read()
        cap.release()
        if not ok:
            print("  카메라에서 영상을 못 읽었어요.")
            return
    if ROTATE[a.rotate] is not None:
        frame = cv2.rotate(frame, ROTATE[a.rotate])
    print(f"  영상 크기 {frame.shape}, 밝기 평균 {frame.mean():.0f} (0이면 검은 화면), "
          f"채널별 평균 B/G/R = {frame[..., 0].mean():.0f}/{frame[..., 1].mean():.0f}/{frame[..., 2].mean():.0f}")
    cv2.imwrite("cam_raw.jpg", frame)

    dets = model.infer(frame, 0.10, 0.45)          # 낮은 기준으로 '조금이라도' 잡는지 확인
    sc, _ = raw_scores(model, frame)
    print(f"  conf 0.10 기준 탐지: {summarize(dets)}")
    print("  클래스별 최고점수: " + " ".join(f"{k}={v:.2f}" for k, v in sc.items()))
    vis = frame.copy()
    for x1, y1, x2, y2, s, n in dets:
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(vis, f"{n} {s:.2f}", (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.imwrite("cam_result.jpg", vis)
    print("  저장: cam_raw.jpg (카메라 원본, 회전 적용), cam_result.jpg (탐지 결과)")
    print("=" * 60)


if __name__ == "__main__":
    main()
