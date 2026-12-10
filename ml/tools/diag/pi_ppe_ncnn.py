"""
라즈베리파이용 안전모/조끼 탐지 (ncnn 또는 ONNX Runtime + 화면/추론 분리)

[구조]  화면이 끊기지 않도록 일을 셋으로 나눠요.
  스레드 1 (카메라) : 계속 최신 프레임을 읽어 둠
  스레드 2 (추론)   : 가장 최근 프레임 하나를 가져와 탐지 → 결과 저장 → 반복
  메인 (화면)       : 최신 프레임 + 가장 최근 탐지 결과(박스)를 그려서 표시
  → 영상은 카메라 속도로 부드럽게 나오고, 박스만 추론 속도에 맞춰 갱신돼요.

[모델]  --model 에 넣는 것에 따라 엔진이 자동으로 정해져요.
  xxx.onnx 파일      → ONNX Runtime   (pip install onnxruntime)
  xxx_ncnn_model 폴더 → ncnn          (pip install ncnn)

[설치] (라즈베리파이 OS 64비트)
  pip install onnxruntime ncnn opencv-python numpy pyyaml
  # 파이 카메라 모듈을 쓰면: sudo apt install python3-picamera2  (가상환경은 --system-site-packages로 만들기)

[실행 예]
  python pi_ppe_ncnn.py --model C_640_int8.onnx --rotate 180          # ONNX (우리 모델)
  python pi_ppe_ncnn.py --model team_416_int8_ncnn_model              # ncnn, USB 웹캠(0번)
  python pi_ppe_ncnn.py --model C_640_int8_ncnn_model --picam         # 파이 카메라 모듈
  python pi_ppe_ncnn.py --model team_416_int8_ncnn_model --source video.mp4
  python pi_ppe_ncnn.py --model team_416_int8_ncnn_model --all            # 모든 사람 표시
  종료: 화면에서 q

[표시 방식] 기본은 '박스가 가장 큰 사람' 한 명과, 그 사람에게 속한 안전모/조끼만 표시해요.
  HELMET / VEST 판정:  OK = 착용,  MISSING = 미착용,  ? = 안 보임(가려졌거나 못 잡음)
"""
import argparse
import threading
import time
from pathlib import Path

import cv2
import numpy as np

try:
    import ncnn          # ONNX만 쓸 때는 없어도 돼요
except ImportError:
    ncnn = None

DEFAULT_NAMES = ["helmet", "no_helmet", "vest", "no_vest", "person"]
# BGR 색: 착용(초록 계열), 미착용(빨강 계열), 사람(파랑)
COLORS = {"helmet": (0, 200, 0), "no_helmet": (0, 0, 255), "vest": (0, 220, 120),
          "no_vest": (0, 80, 255), "person": (255, 150, 0)}


# ───────────────────────── 모델 ─────────────────────────
class NcnnYolo:
    def __init__(self, model_dir, imgsz=None, threads=4, no_fp16=False):
        if ncnn is None:
            raise SystemExit("ncnn이 설치돼 있지 않아요: pip install ncnn")
        model_dir = Path(model_dir)
        if not (model_dir / "model.ncnn.param").exists() or not (model_dir / "model.ncnn.bin").exists():
            raise SystemExit(f"모델 파일을 못 찾았어요: {model_dir.resolve()}\n"
                             f"  이 폴더 안에 model.ncnn.param, model.ncnn.bin 이 있어야 해요 (ls 로 위치 확인)")
        meta = {}
        if (model_dir / "metadata.yaml").exists():
            import yaml
            meta = yaml.safe_load((model_dir / "metadata.yaml").read_text(encoding="utf-8")) or {}
        names = meta.get("names", DEFAULT_NAMES)
        self.names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
        self.is_pose = "kpt_shape" in meta                     # 자세 모델인지
        sz = meta.get("imgsz", 416)
        self.imgsz = imgsz or (sz[0] if isinstance(sz, (list, tuple)) else int(sz))

        self.net = ncnn.Net()
        self.net.opt.num_threads = threads          # 파이 4는 코어 4개
        self.net.opt.use_vulkan_compute = False
        if no_fp16:                                  # ARM에서 FP16 계산이 문제일 때 끄기
            o = self.net.opt
            o.use_fp16_storage = o.use_fp16_packed = o.use_fp16_arithmetic = False
            o.use_bf16_storage = False
        self.net.load_param(str(model_dir / "model.ncnn.param"))
        self.net.load_model(str(model_dir / "model.ncnn.bin"))

    def preprocess(self, frame):
        """letterbox (비율 유지 + 회색 테두리) → RGB → 0~1 → [3, H, W]"""
        h0, w0 = frame.shape[:2]
        s = self.imgsz
        r = s / max(h0, w0)
        nw, nh = round(w0 * r), round(h0 * r)
        dx, dy = (s - nw) // 2, (s - nh) // 2
        canvas = np.full((s, s, 3), 114, np.uint8)
        canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        return np.ascontiguousarray(x), r, dx, dy

    def forward(self, x):
        """전처리된 입력 [3, H, W] → 모델 원본 출력 [채널 수, 후보 수]"""
        with self.net.create_extractor() as ex:
            ex.input("in0", ncnn.Mat(x).clone())
            _, out = ex.extract("out0")
            return np.array(out)

    def infer(self, frame, conf=0.35, iou=0.45):
        x, r, dx, dy = self.preprocess(frame)
        pred = self.forward(x).T                     # [후보 수, 4 + 클래스 수]
        return self.postprocess(pred, r, dx, dy, frame.shape, conf, iou)

    def postprocess(self, pred, r, dx, dy, shape, conf, iou):
        scores = pred[:, 4:]
        cls = scores.argmax(1)
        sc = scores[np.arange(len(scores)), cls]
        keep = sc > conf
        if not keep.any():
            return []
        cx, cy, w, h = pred[keep, :4].T
        cls, sc = cls[keep], sc[keep]
        boxes = np.stack([cx - w / 2, cy - h / 2, w, h], 1)          # 좌상단 x, y, w, h (모델 좌표)
        if hasattr(cv2.dnn, "NMSBoxesBatched"):                       # 클래스별 NMS
            idx = cv2.dnn.NMSBoxesBatched(boxes.tolist(), sc.tolist(), cls.tolist(), conf, iou)
        else:
            idx = cv2.dnn.NMSBoxes(boxes.tolist(), sc.tolist(), conf, iou)
        H, W = shape[:2]
        dets = []
        for i in np.array(idx).flatten():
            bx, by, bw, bh = boxes[i]
            x1 = int(np.clip((bx - dx) / r, 0, W - 1)); y1 = int(np.clip((by - dy) / r, 0, H - 1))
            x2 = int(np.clip((bx + bw - dx) / r, 0, W - 1)); y2 = int(np.clip((by + bh - dy) / r, 0, H - 1))
            dets.append((x1, y1, x2, y2, float(sc[i]), self.names[int(cls[i])]))
        return dets


# ───────────────────────── 카메라 스레드 ─────────────────────────
ROTATE = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


class Camera:
    def __init__(self, source, picam, width, height, rotate=0, flip=False):
        self.frame, self.frame_id, self.stopped = None, 0, False
        self.rotate, self.flip = ROTATE[rotate], flip
        self.lock = threading.Lock()
        self.is_file = False
        if picam:
            from picamera2 import Picamera2
            self.picam = Picamera2()
            self.picam.configure(self.picam.create_preview_configuration(
                main={"size": (width, height), "format": "RGB888"}))   # RGB888 = OpenCV의 BGR 순서
            self.picam.start()
            self.read = lambda: (True, self.picam.capture_array())
        else:
            src = int(source) if str(source).isdigit() else source
            self.is_file = not str(source).isdigit()
            self.cap = cv2.VideoCapture(src)
            if not self.is_file:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)        # 오래된 프레임이 쌓이지 않게
            if not self.cap.isOpened():
                raise SystemExit(f"카메라/영상을 열 수 없어요: {source}")
            self.fps_file = self.cap.get(cv2.CAP_PROP_FPS) or 30
            self.read = self.cap.read
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self.stopped:
            ok, f = self.read()
            if not ok:
                self.stopped = True
                break
            # 추론 '전에' 돌려야 해요: 모델은 똑바로 선 사람으로 학습했어요
            if self.rotate is not None:
                f = cv2.rotate(f, self.rotate)
            if self.flip:
                f = cv2.flip(f, 1)                   # 좌우 반전 (거울 모드)
            with self.lock:
                self.frame, self.frame_id = f, self.frame_id + 1
            if self.is_file:                         # 영상 파일은 원래 속도로 재생
                time.sleep(1 / self.fps_file)

    def latest(self):
        with self.lock:
            return (None, 0) if self.frame is None else (self.frame.copy(), self.frame_id)


# ───────────────────────── 추론 스레드 ─────────────────────────
class Detector:
    """같은 프레임에 보호구 모델(model)과 자세 모델(pose)을 차례로 돌림. 둘 중 하나만 있어도 됨"""
    def __init__(self, model, cam, conf, iou, pose=None, fall=None, pose_conf=0.4, pose_every=1):
        self.model, self.cam, self.conf, self.iou = model, cam, conf, iou
        self.pose, self.fall, self.pose_conf = pose, fall, pose_conf
        self.pose_every, self.cycle = max(1, pose_every), 0   # 자세 모델은 N번에 한 번만 (쓰러짐은 3초 판단이라 충분)
        self.dets, self.infer_ms, self.infer_fps = [], 0.0, 0.0
        self.tracks, self.events = [], []            # 자세 추적 결과, 새로 생긴 쓰러짐 알림
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        """종료할 때 탐지 중이던 계산이 끝날 때까지 기다림 (안 기다리면 종료 순간 오류 메시지가 남)"""
        self.cam.stopped = True
        self.thread.join(timeout=3)

    def _loop(self):
        last_id, t_prev = -1, time.perf_counter()
        while not self.cam.stopped:
            frame, fid = self.cam.latest()
            if frame is None or fid == last_id:      # 새 프레임이 올 때까지 잠깐 대기
                time.sleep(0.002)
                continue
            last_id = fid
            t0 = time.perf_counter()
            dets = self.model.infer(frame, self.conf, self.iou) if self.model else []
            tracks, events, ran_pose = None, [], False
            if self.pose and self.cycle % self.pose_every == 0:
                poses = self.pose.infer(frame, self.pose_conf, self.iou)
                tracks, events = self.fall.update(poses, time.monotonic())
                ran_pose = True
            self.cycle += 1
            t1 = time.perf_counter()
            with self.lock:
                self.dets = dets
                if ran_pose:
                    self.tracks = tracks
                self.events.extend(events)
                self.infer_ms = (t1 - t0) * 1000
                self.infer_fps = 0.9 * self.infer_fps + 0.1 / max(t1 - t_prev, 1e-6)
            t_prev = t1

    def latest(self):
        with self.lock:
            return list(self.dets), self.infer_ms, self.infer_fps

    def latest_pose(self):
        """(현재 추적 중인 사람들, 새로 생긴 쓰러짐 알림) - 알림은 한 번 꺼내면 비워짐"""
        with self.lock:
            ev, self.events = self.events, []
            return list(self.tracks), ev


class OnnxYolo(NcnnYolo):
    """ONNX Runtime 버전. 전처리/후처리는 ncnn 버전과 똑같이 씀"""
    def __init__(self, onnx_path, imgsz=None, threads=4):
        import ast
        try:
            import onnxruntime as ort
        except ImportError:
            raise SystemExit("onnxruntime이 설치돼 있지 않아요: pip install onnxruntime")
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        meta = self.sess.get_modelmeta().custom_metadata_map      # Ultralytics가 넣어둔 정보
        names = ast.literal_eval(meta["names"]) if "names" in meta else DEFAULT_NAMES
        self.is_pose = "kpt_shape" in meta
        self.names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
        shape = self.sess.get_inputs()[0].shape                   # [1, 3, H, W]
        self.imgsz = imgsz or (shape[2] if isinstance(shape[2], int) else 640)

    def forward(self, x):
        return self.sess.run(None, {self.inp: x[None]})[0][0]    # [채널 수, 후보 수]


def load_model(path, imgsz=None, threads=4, no_fp16=False):
    if str(path).lower().endswith(".onnx"):
        return OnnxYolo(path, imgsz, threads)
    return NcnnYolo(path, imgsz, threads, no_fp16)


# ───────────────────── 자세(포즈) 모델 + 쓰러짐 판단 ─────────────────────
# COCO 키포인트 17개: 0 코, 1·2 눈, 3·4 귀, 5·6 어깨, 7·8 팔꿈치, 9·10 손목, 11·12 엉덩이, 13·14 무릎, 15·16 발목
SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]


class PoseModel:
    """yolo26n-pose 같은 자세 모델 (ncnn 폴더 또는 .onnx). 사람마다 박스 + 키포인트 17개"""
    def __init__(self, path, threads=4, no_fp16=False):
        self.m = load_model(path, None, threads, no_fp16)
        if not self.m.is_pose:
            raise SystemExit(f"{path} 은 자세 모델이 아니에요 (보호구 모델은 --model 로)")
        self.imgsz = self.m.imgsz

    def infer(self, frame, conf=0.4, iou=0.45):
        x, r, dx, dy = self.m.preprocess(frame)
        p = self.m.forward(x).T                      # [후보 수, 4 박스 + 1 점수 + 17×3 키포인트]
        keep = p[:, 4] > conf
        if not keep.any():
            return []
        p = p[keep]
        boxes = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 2], p[:, 3]], 1)
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), p[:, 4].tolist(), conf, iou)
        H, W = frame.shape[:2]
        out = []
        for i in np.array(idx).flatten():
            bx, by, bw, bh = boxes[i]
            box = (int(np.clip((bx - dx) / r, 0, W - 1)), int(np.clip((by - dy) / r, 0, H - 1)),
                   int(np.clip((bx + bw - dx) / r, 0, W - 1)), int(np.clip((by + bh - dy) / r, 0, H - 1)))
            k = p[i, 5:].reshape(17, 3).copy()       # (x, y, 보이는 정도 0~1)
            k[:, 0] = (k[:, 0] - dx) / r
            k[:, 1] = (k[:, 1] - dy) / r
            out.append((box, float(p[i, 4]), k))
        return out


def lying_check(box, k, angle_limit=55, kp_conf=0.4):
    """누워 있는지 판단 → (누움 여부, 몸통 각도 또는 None)
    1순위: 어깨 중심 → 엉덩이 중심 선이 수직에서 angle_limit도 이상 기울면 누움
    2순위: 어깨/엉덩이가 안 보이면 박스가 옆으로 길쭉한지(가로 > 세로 × 1.3)로 판단"""
    sh = [k[i, :2] for i in (5, 6) if k[i, 2] >= kp_conf]
    hp = [k[i, :2] for i in (11, 12) if k[i, 2] >= kp_conf]
    if sh and hp:
        v = np.mean(hp, 0) - np.mean(sh, 0)
        angle = float(np.degrees(np.arctan2(abs(v[0]), abs(v[1]) + 1e-6)))   # 0 = 서 있음, 90 = 누움
        return angle >= angle_limit, angle
    x1, y1, x2, y2 = box
    return (x2 - x1) > 1.3 * (y2 - y1), None


def box_iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(union, 1)


class FallMonitor:
    """사람마다 '누운 상태가 몇 초째인지' 추적해서, fall_seconds 이상이면 쓰러짐으로 판단
    - 프레임 사이 같은 사람은 박스가 겹치는 정도(IoU)로 이어 붙임
    - 잠깐(0.5초 미만) 일어선 것처럼 보이는 건 무시 (키포인트가 흔들려도 타이머가 끊기지 않게)"""
    def __init__(self, fall_seconds=3.0, angle_limit=55):
        self.fall_seconds, self.angle_limit = fall_seconds, angle_limit
        self.tracks, self.next_id = [], 1

    def update(self, poses, now):
        events = []
        used = set()
        for box, score, k in poses:
            lying, angle = lying_check(box, k, self.angle_limit)
            best, best_iou = None, 0.3
            for t in self.tracks:
                if id(t) not in used:
                    iou = box_iou(box, t["box"])
                    if iou > best_iou:
                        best, best_iou = t, iou
            if best is None:
                best = {"id": self.next_id, "lying_since": None, "upright_since": None, "alerted": False}
                self.next_id += 1
                self.tracks.append(best)
            used.add(id(best))
            best.update(box=box, score=score, kpts=k, angle=angle, lying=lying, seen=now)
            if lying:
                best["upright_since"] = None
                if best["lying_since"] is None:
                    best["lying_since"] = now
            else:
                if best["upright_since"] is None:
                    best["upright_since"] = now
                if now - best["upright_since"] >= 0.5:   # 0.5초 이상 서 있으면 타이머 초기화
                    best["lying_since"], best["alerted"] = None, False
            dur = now - best["lying_since"] if best["lying_since"] is not None else 0.0
            best["lying_for"] = dur
            best["fallen"] = dur >= self.fall_seconds
            if best["fallen"] and not best["alerted"]:
                best["alerted"] = True
                events.append(best)
        self.tracks = [t for t in self.tracks if now - t["seen"] < 1.0]   # 1초 넘게 안 보이면 삭제
        return [t for t in self.tracks if id(t) in used], events


# ───────────────────── 가장 큰 사람 + 그 사람의 장비만 고르기 ─────────────────────
PPE = ("helmet", "no_helmet", "vest", "no_vest")


def overlap_ratio(ppe, person):
    """장비 박스 넓이 중 사람 박스와 겹치는 비율 (0~1)"""
    ax1, ay1, ax2, ay2 = ppe[:4]
    bx1, by1, bx2, by2 = person[:4]
    iw = max(0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0, min(ay2, by2) - max(ay1, by1))
    area = max(1, (ax2 - ax1) * (ay2 - ay1))
    return iw * ih / area


def expand_up(person, ratio=0.15):
    """안전모가 사람 박스 위로 삐져나오는 경우가 많아서, 사람 박스를 위로 조금 넓힘"""
    x1, y1, x2, y2 = person[:4]
    return (x1, y1 - int((y2 - y1) * ratio), x2, y2)


HEAD_ZONE = 0.35   # 사람 박스 위에서부터 몇 %까지를 '머리 영역'으로 볼지 (--head-zone 으로 변경)


def head_region(person, zone=None):
    """
    머리 영역: 사람 박스의 위쪽 zone 비율 + 위로 15% 여유 + 좌우 10% 여유
    - 전신이 보이면 머리는 맨 위 15% 정도, 웹캠처럼 상반신만 보이면 위쪽 35~40% 정도라서 기본 35%
    """
    zone = HEAD_ZONE if zone is None else zone
    x1, y1, x2, y2 = person[:4]
    w, h = x2 - x1, y2 - y1
    return (x1 - int(0.1 * w), y1 - int(0.15 * h), x2 + int(0.1 * w), y1 + int(zone * h))


def center_in(d, box):
    cx, cy = (d[0] + d[2]) / 2, (d[1] + d[3]) / 2
    return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]


def main_person_only(dets, min_overlap=0.5):
    """
    1) person 중 박스 넓이가 가장 큰 사람을 고름
    2) 각 장비 박스를 '가장 많이 겹치는 사람'에게 배정 (뒤에 있는 다른 사람 장비가 섞이지 않게)
    3) helmet / no_helmet 은 중심이 '머리 영역' 안에 있을 때만 인정
       → 손에 들거나 허리에 건 안전모는 '쓴 것'으로 치지 않음
    4) 가장 큰 사람에게 배정된 장비만 반환
    """
    persons = [d for d in dets if d[5] == "person"]
    if not persons:
        return None, []
    areas = [(d[2] - d[0]) * (d[3] - d[1]) for d in persons]
    main_i = int(np.argmax(areas))
    boxes = [expand_up(p) for p in persons]
    head = head_region(persons[main_i])

    mine = []
    for d in dets:
        if d[5] not in PPE:
            continue
        ratios = [overlap_ratio(d, b) for b in boxes]
        best = int(np.argmax(ratios))
        if best != main_i or ratios[best] < min_overlap:
            continue
        if d[5] in ("helmet", "no_helmet") and not center_in(d, head):
            continue                     # 머리 위치가 아닌 안전모(손에 든 것 등)는 무시
        mine.append(d)
    return persons[main_i], mine


def every_person_ppe(dets, min_overlap=0.5):
    """화면의 모든 사람마다 (사람 박스, 안전모 판정, 조끼 판정) - 박스가 큰 사람부터
    장비 배정 규칙은 main_person_only 와 같음 (가장 많이 겹치는 사람에게, 안전모는 머리 영역 안만)"""
    persons = [d for d in dets if d[5] == "person"]
    if not persons:
        return []
    boxes = [expand_up(p) for p in persons]
    heads = [head_region(p) for p in persons]
    items = [[] for _ in persons]
    for d in dets:
        if d[5] not in PPE:
            continue
        ratios = [overlap_ratio(d, b) for b in boxes]
        best = int(np.argmax(ratios))
        if ratios[best] < min_overlap:
            continue
        if d[5] in ("helmet", "no_helmet") and not center_in(d, heads[best]):
            continue
        items[best].append(d)
    out = [(p, judge(it, "helmet", "no_helmet"), judge(it, "vest", "no_vest")) for p, it in zip(persons, items)]
    return sorted(out, key=lambda o: -(o[0][2] - o[0][0]) * (o[0][3] - o[0][1]))


def judge(items, yes, no):
    """같은 부위에서 착용/미착용이 둘 다 잡히면 점수가 높은 쪽으로 판정"""
    cand = [d for d in items if d[5] in (yes, no)]
    if not cand:
        return "?"                      # 안 보임 (가려졌거나 못 잡음)
    return "OK" if max(cand, key=lambda d: d[4])[5] == yes else "MISSING"


# ───────────────────────── 화면 (메인) ─────────────────────────
def draw_box(frame, d, thick=2):
    x1, y1, x2, y2, s, n = d
    c = COLORS.get(n, (200, 200, 200))
    cv2.rectangle(frame, (x1, y1), (x2, y2), c, thick)
    cv2.putText(frame, f"{n} {s:.2f}", (x1, max(y1 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)


def draw(frame, dets, infer_ms, infer_fps, disp_fps, show_all=False, debug=False):
    info = f"display {disp_fps:4.1f} FPS | detect {infer_fps:4.1f} FPS ({infer_ms:.0f} ms)"

    if show_all:                                    # 예전처럼 전부 표시
        for d in dets:
            draw_box(frame, d)
        lines = [(info, (255, 255, 255))]
        if any(d[5] in ("no_helmet", "no_vest") for d in dets):
            lines.append(("WARNING: PPE missing", (0, 0, 255)))
    else:                                           # 가장 큰 사람만
        person, mine = main_person_only(dets)
        lines = [(info, (255, 255, 255))]
        if person is None:
            lines.append(("no person", (200, 200, 200)))
        else:
            helmet, vest = judge(mine, "helmet", "no_helmet"), judge(mine, "vest", "no_vest")
            draw_box(frame, person, 3)
            if debug:                                # 머리 영역(노란 선)과 걸러진 박스(회색) 보기
                hx1, hy1, hx2, hy2 = head_region(person)
                cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), (0, 255, 255), 1)
                cv2.putText(frame, "head zone", (hx1, max(hy1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (0, 255, 255), 1, cv2.LINE_AA)
                for d in dets:
                    if d[5] in PPE and d not in mine:
                        cv2.rectangle(frame, d[:2], d[2:4], (150, 150, 150), 1)
            for d in mine:
                draw_box(frame, d)
            col = {"OK": (0, 220, 0), "MISSING": (0, 0, 255), "?": (0, 200, 255)}
            lines.append((f"HELMET: {helmet}", col[helmet]))
            lines.append((f"VEST:   {vest}", col[vest]))

    cv2.rectangle(frame, (0, 0), (460, 8 + 25 * len(lines)), (0, 0, 0), -1)   # 글자 뒤 검은 배경
    for i, (text, c) in enumerate(lines):
        cv2.putText(frame, text, (8, 22 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55 if i == 0 else 0.65, c, 1 if i == 0 else 2, cv2.LINE_AA)
    return frame


def draw_pose(frame, tracks, fall_seconds, info=None):
    """뼈대 + 상태 표시. 초록: 서 있음 / 주황: 누워 있음(시간 세는 중) / 빨강: 쓰러짐"""
    any_fallen = False
    for t in tracks:
        k = t["kpts"]
        if t["fallen"]:
            c, label = (0, 0, 255), f"FALL {t['lying_for']:.1f}s"
            any_fallen = True
        elif t["lying"] or t["lying_for"] > 0:
            c, label = (0, 165, 255), f"lying {t['lying_for']:.1f}/{fall_seconds:.0f}s"
        else:
            c, label = (0, 200, 0), "OK"
        for a_, b_ in SKELETON:
            if k[a_, 2] >= 0.4 and k[b_, 2] >= 0.4:
                cv2.line(frame, (int(k[a_, 0]), int(k[a_, 1])), (int(k[b_, 0]), int(k[b_, 1])), c, 2, cv2.LINE_AA)
        x1, y1, x2, y2 = t["box"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, 3 if t["fallen"] else 1)
        ang = f" {t['angle']:.0f}deg" if t["angle"] is not None else ""
        cv2.putText(frame, f"#{t['id']} {label}{ang}", (x1, max(y1 - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2, cv2.LINE_AA)
    H, W = frame.shape[:2]
    if info:                                         # 자세만 쓸 때 FPS 표시
        cv2.rectangle(frame, (0, 0), (460, 30), (0, 0, 0), -1)
        cv2.putText(frame, info, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    if any_fallen:
        cv2.rectangle(frame, (0, H - 44), (W, H), (0, 0, 255), -1)
        cv2.putText(frame, "FALL DETECTED", (12, H - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="보호구 모델: .onnx 파일 또는 ncnn 모델 폴더 (안 쓰면 생략)")
    ap.add_argument("--pose", default=None, help="자세 모델 (쓰러짐 감지): 예) yolo26n-pose_ncnn_model")
    ap.add_argument("--pose-conf", type=float, default=0.4, help="자세 모델 사람 기준 점수")
    ap.add_argument("--fall-seconds", type=float, default=3.0, help="이 시간(초) 이상 누워 있으면 쓰러짐")
    ap.add_argument("--lying-angle", type=float, default=55, help="몸통이 수직에서 이 각도 이상 기울면 누움")
    ap.add_argument("--pose-every", type=int, default=1,
                    help="자세 모델을 몇 번에 한 번 돌릴지 (보호구와 같이 쓸 때 3 정도면 보호구 탐지가 덜 느려짐)")
    ap.add_argument("--no-fp16", action="store_true", help="(ncnn 전용) ARM의 FP16 계산 끄기")
    ap.add_argument("--imgsz", type=int, default=None, help="비우면 metadata.yaml 값 사용")
    ap.add_argument("--source", default="0", help="웹캠 번호 또는 영상 파일 경로")
    ap.add_argument("--picam", action="store_true", help="파이 카메라 모듈 사용 (picamera2)")
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270],
                    help="카메라 영상 회전 (시계 방향, 도). 카메라를 거꾸로 달았으면 180")
    ap.add_argument("--flip", action="store_true", help="좌우 반전 (거울 모드)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--all", action="store_true", help="모든 사람/장비 표시 (기본: 가장 큰 사람만)")
    ap.add_argument("--head-zone", type=float, default=0.35,
                    help="사람 박스 위쪽 몇 %%를 머리 영역으로 볼지. 전신 위주 CCTV면 0.25, 웹캠 상반신이면 0.4")
    ap.add_argument("--debug", action="store_true", help="머리 영역(노란 선)과 제외된 박스(회색) 표시")
    ap.add_argument("--headless", action="store_true", help="화면 없이 실행 (SSH 등). 통계만 출력")
    ap.add_argument("--save", default=None, help="결과 영상 저장 경로 (예: out.mp4)")
    ap.add_argument("--seconds", type=float, default=0, help="이 시간(초) 후 자동 종료. 0이면 계속")
    a = ap.parse_args()
    global HEAD_ZONE
    HEAD_ZONE = a.head_zone

    if not a.model and not a.pose:
        raise SystemExit("--model(보호구) 또는 --pose(쓰러짐) 중 하나는 있어야 해요")
    model = pose = fall = None
    if a.model:
        model = load_model(a.model, a.imgsz, a.threads, a.no_fp16)
        if model.is_pose:
            raise SystemExit(f"{a.model} 은 자세 모델이에요. --model 대신 --pose 로 넣어주세요")
        print(f"모델: {a.model}  입력 {model.imgsz}  클래스 {model.names}  스레드 {a.threads}")
    if a.pose:
        pose = PoseModel(a.pose, a.threads, a.no_fp16)
        fall = FallMonitor(a.fall_seconds, a.lying_angle)
        print(f"자세 모델: {a.pose}  입력 {pose.imgsz}  | 쓰러짐 기준: {a.lying_angle:.0f}도 이상 기울어 {a.fall_seconds:.0f}초")
    cam = Camera(a.source, a.picam, a.width, a.height, a.rotate, a.flip)
    det = Detector(model, cam, a.conf, a.iou, pose, fall, a.pose_conf, a.pose_every)

    writer, last_id, t_start = None, -1, time.perf_counter()
    disp_fps, t_prev, n_disp, last_print = 0.0, time.perf_counter(), 0, time.perf_counter()
    while not cam.stopped:
        frame, fid = cam.latest()
        if frame is None or fid == last_id:
            time.sleep(0.001)
            continue
        last_id = fid
        dets, infer_ms, infer_fps = det.latest()
        tracks, events = det.latest_pose()
        for ev in events:                            # 쓰러짐 알림 (사람마다 한 번)
            print(f"[ALERT] {time.strftime('%H:%M:%S')} 쓰러짐 감지: #{ev['id']} "
                  f"({ev['lying_for']:.1f}초째 누워 있음)", flush=True)
        if model:
            frame = draw(frame, dets, infer_ms, infer_fps, disp_fps, show_all=a.all, debug=a.debug)
        if pose:
            info = None if model else f"display {disp_fps:4.1f} FPS | detect {infer_fps:4.1f} FPS ({infer_ms:.0f} ms)"
            frame = draw_pose(frame, tracks, a.fall_seconds, info)

        now = time.perf_counter()
        disp_fps = 0.9 * disp_fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev, n_disp = now, n_disp + 1

        if a.save:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
            writer.write(frame)
        if a.headless:
            if now - last_print > 2:
                lines = [f"[{time.strftime('%H:%M:%S')}] 화면 {disp_fps:.1f} FPS | 탐지 {infer_fps:.1f} FPS ({infer_ms:.0f} ms)"]
                if model and a.all:                      # 모든 사람의 안전모/조끼 (한 사람에 한 줄)
                    people = every_person_ppe(dets)
                    kor = {"OK": "착용", "MISSING": "미착용 ⚠", "?": "안보임"}
                    lines.append(f"  보호구: 사람 {len(people)}명")
                    for n, (pb, hel, ves) in enumerate(people, 1):
                        tag = f"사람{n}"
                        if pose:                         # 자세 추적 번호와 연결 (쓰러짐 로그와 같은 번호)
                            match = max(tracks, key=lambda t: box_iou(pb[:4], t["box"]), default=None)
                            if match is not None and box_iou(pb[:4], match["box"]) > 0.3:
                                tag = f"#{match['id']}"
                        lines.append(f"    {tag:<6} 안전모 {kor[hel]:<6} 조끼 {kor[ves]}")
                elif model:
                    person, mine = main_person_only(dets)
                    state = ("사람 없음" if person is None else
                             f"HELMET {judge(mine, 'helmet', 'no_helmet')}, VEST {judge(mine, 'vest', 'no_vest')}")
                    lines.append(f"  가장 큰 사람: {state}")
                if pose:
                    lying = [t for t in tracks if t["lying_for"] > 0]
                    fallen = [t for t in tracks if t["fallen"]]
                    line = f"  자세: 사람 {len(tracks)}명, 누움 {len(lying)}명, 쓰러짐 {len(fallen)}명"
                    for t in lying:
                        ang = f"{t['angle']:.0f}도" if t["angle"] is not None else "박스기준"
                        line += f" [#{t['id']} {t['lying_for']:.1f}초, {ang}]"
                    lines.append(line)
                print("\n".join(lines), flush=True)
                last_print = now
        else:
            cv2.imshow("PPE / fall detection (q: quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if a.seconds and now - t_start > a.seconds:
            break

    det.stop()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
