"""라즈베리파이 + 파이캠3: 지나가는 사람의 헬멧 미착용 감지

동작
  - 매 프레임 YOLO로 helmet / head / vest 탐지 + ByteTrack으로 박스 추적
  - 같은 추적 ID가 최근 WINDOW 프레임 중 MIN_HITS번 이상 'head'(미착용)로
    보이면 그 사람(ID)에 대해 한 번만 경고  → 프레임 단위 오경보를 줄임
  - 경고 시 로그 출력 + alerts/ 폴더에 스냅샷 저장

사용법 (라즈베리파이)
    sudo apt install -y python3-picamera2
    pip install ultralytics ncnn "lap>=0.5.12"     # lap: ByteTrack 추적에 필요
    # PC에서 NCNN으로 변환한 모델 폴더를 복사해 와서:
    python pi_detect.py --source picam --weights best_ncnn_model --imgsz 480x288

사용법 (PC에서 동작 확인)
    py -3.12 pi_detect.py --source video.mp4 --weights runs/<run>/weights/best.pt
    py -3.12 pi_detect.py --source frames_folder --weights ... --show

NCNN 변환 (PC에서) - 파이캠 16:9 영상이면 직사각형 입력이 35~45% 빠름
    py -3.12 -c "from ultralytics import YOLO; YOLO('best.pt').export(format='ncnn', imgsz=[288, 480])"
    → best_ncnn_model 폴더 생성. 폴더 이름은 꼭 '_ncnn_model'로 끝나야 인식됨
    → 실행 시 같은 크기로:  --imgsz 480x288   (가로x세로)

한계
  - 데이터셋에 person 클래스가 없어 '조끼 미착용'은 판단하지 못함 (vest 탐지만 표시)
  - 학습 데이터 대부분이 정지 사진이라 실제 설치 위치 영상으로 꼭 다시 검증할 것
"""

import argparse
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


# ───────────────────────── 입력 소스 ─────────────────────────

def frames_from(source, width, height):
    """picam / 카메라 번호 / 영상 파일 / 이미지 폴더에서 BGR 프레임을 낸다."""
    if source == "picam":
        from picamera2 import Picamera2
        cam = Picamera2()
        # RGB888은 메모리상 BGR 순서라 OpenCV에 그대로 쓸 수 있음
        cam.configure(cam.create_video_configuration(
            main={"size": (width, height), "format": "RGB888"}))
        cam.start()
        try:
            while True:
                yield cam.capture_array()
        finally:
            cam.stop()
        return

    p = Path(source)
    if p.is_dir():
        for f in sorted(x for x in p.iterdir() if x.suffix.lower() in IMG_EXT):
            frame = cv2.imread(str(f))
            if frame is not None:
                yield frame
        return

    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"열 수 없음: {source}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


# ───────────────────────── 판정 ─────────────────────────

class Judge:
    """추적 ID별로 최근 프레임의 클래스를 모아 미착용을 확정한다."""

    def __init__(self, bad_id, window, min_hits):
        self.bad_id = bad_id
        self.min_hits = min_hits
        self.history = defaultdict(lambda: deque(maxlen=window))
        self.alerted = set()
        self.last_seen = {}

    def update(self, frame_idx, track_ids, classes):
        new_alerts = []
        for tid, cls in zip(track_ids, classes):
            h = self.history[tid]
            h.append(cls == self.bad_id)
            self.last_seen[tid] = frame_idx
            if tid not in self.alerted and sum(h) >= self.min_hits:
                self.alerted.add(tid)
                new_alerts.append(tid)
        # 오래 안 보인 ID 정리 (메모리 누수 방지)
        for tid in [t for t, f in self.last_seen.items() if frame_idx - f > 300]:
            self.history.pop(tid, None)
            self.last_seen.pop(tid, None)
        return new_alerts


def parse_imgsz(text):
    """'480' → 480, '480x288' (가로x세로) → [288, 480] (ultralytics는 [세로, 가로])."""
    if "x" in text.lower():
        w, h = (int(v) for v in text.lower().split("x"))
        return [h, w]
    return int(text)


def class_id(names, wanted):
    for i, n in names.items():
        if n == wanted:
            return i
    raise SystemExit(f"모델에 '{wanted}' 클래스가 없습니다: {list(names.values())}")


# ───────────────────────── main ─────────────────────────

def main(args):
    from ultralytics import YOLO

    model = YOLO(args.weights, task="detect")
    bad_id = class_id(model.names, args.violation_class)
    judge = Judge(bad_id, args.window, args.min_hits)
    out_dir = Path(args.alerts)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"모델 {args.weights} | 입력 {args.imgsz} | 미착용 클래스 '{args.violation_class}' "
          f"| 확정 조건 {args.min_hits}/{args.window} 프레임")

    t0 = time.perf_counter()
    tick, n_alerts = t0, 0
    frame_idx = -1
    for frame_idx, frame in enumerate(frames_from(args.source, args.width, args.height)):
        r = model.track(frame, imgsz=args.imgsz, conf=args.conf, persist=True,
                        tracker=args.tracker, device=args.device, verbose=False)[0]
        boxes = r.boxes
        if boxes.id is not None:
            ids = boxes.id.int().tolist()
            classes = boxes.cls.int().tolist()
            for tid in judge.update(frame_idx, ids, classes):
                n_alerts += 1
                stamp = time.strftime("%Y%m%d_%H%M%S")
                snap = out_dir / f"{stamp}_id{tid}.jpg"
                cv2.imwrite(str(snap), r.plot())
                print(f"[경고] {stamp} 헬멧 미착용 ID {tid} → {snap}")

        if args.show:
            cv2.imshow("ppe", r.plot())
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if frame_idx and frame_idx % 50 == 0:
            now = time.perf_counter()
            print(f"frame {frame_idx}: {50 / (now - tick):.1f} FPS")
            tick = now
        if args.max_frames and frame_idx + 1 >= args.max_frames:
            break

    total = time.perf_counter() - t0
    n = frame_idx + 1
    if n:
        print(f"\n프레임 {n}개 | 평균 {n / total:.1f} FPS | 경고 {n_alerts}건")
    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="헬멧 미착용 영상 감지")
    p.add_argument("--source", default="picam",
                   help="picam / 카메라 번호 / 영상 파일 / 이미지 폴더")
    p.add_argument("--weights", required=True, help="best.pt 또는 NCNN 모델 폴더")
    p.add_argument("--imgsz", type=parse_imgsz, default=[288, 480],
                   help="480 (정사각형) 또는 480x288 (가로x세로, 16:9용)")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--device", default="cpu")
    p.add_argument("--tracker", default="bytetrack.yaml")
    p.add_argument("--violation-class", default="head")
    p.add_argument("--window", type=int, default=10, help="판정에 쓰는 최근 프레임 수")
    p.add_argument("--min-hits", type=int, default=5, help="그중 미착용으로 보여야 하는 횟수")
    p.add_argument("--width", type=int, default=1280, help="파이캠 해상도")
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--alerts", default="alerts")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--show", action="store_true")
    main(p.parse_args())
