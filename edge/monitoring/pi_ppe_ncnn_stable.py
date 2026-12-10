"""PPE 객체 탐지 전용: NCNN/ONNX, 안전 위반 표시, 사진 저장, 음성 경고, MQTT 송신.
실행: python3 pi_ppe_ncnn_voice.py --model C_640_int8_ncnn_model --picam --threads 4
voice_test.py 및 alert.wav는 이 파일과 같은 폴더에 둔다.
"""
import argparse
import io
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from queue import Empty
import json
import base64
import socket
import subprocess
import sys
import math
import threading
import time
from pathlib import Path
from collections import deque
from datetime import datetime
from queue import Queue, Full
from uuid import uuid4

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
        sz = meta.get("imgsz", 416)
        expected = int(sz[0] if isinstance(sz, (list, tuple)) else sz)
        if "imgsz" in meta and imgsz is not None and imgsz != expected:
            raise SystemExit(f"NCNN 입력 크기 불일치: 모델 {expected}, 요청 {imgsz}. 해당 크기로 다시 export하세요.")
        self.imgsz = imgsz or expected

        self.net = ncnn.Net()
        self.net.opt.num_threads = threads          # 파이 4는 코어 4개
        self.net.opt.use_vulkan_compute = False
        if no_fp16:                                  # ARM에서 FP16 계산이 문제일 때 끄기
            o = self.net.opt
            o.use_fp16_storage = o.use_fp16_packed = o.use_fp16_arithmetic = False
            o.use_bf16_storage = False
        if self.net.load_param(str(model_dir / "model.ncnn.param")) != 0:
            raise RuntimeError("NCNN param 로드 실패")
        if self.net.load_model(str(model_dir / "model.ncnn.bin")) != 0:
            raise RuntimeError("NCNN bin 로드 실패")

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
        # Keep PPE thresholds unchanged; optionally tune person independently.
        person_conf = getattr(self, "person_conf", None)
        thresholds = np.full(len(sc), conf, dtype=np.float32)
        if person_conf is not None and "person" in self.names:
            thresholds[cls == self.names.index("person")] = person_conf
        keep = sc > thresholds
        if not keep.any():
            return []
        cx, cy, w, h = pred[keep, :4].T
        cls, sc = cls[keep], sc[keep]
        boxes = np.stack([cx - w / 2, cy - h / 2, w, h], 1)          # 좌상단 x, y, w, h (모델 좌표)
        # Per-class NMS, including OpenCV builds without NMSBoxesBatched.
        # Use the lowest threshold after filtering each candidate above.
        nms_conf = min(conf, person_conf) if person_conf is not None else conf
        if hasattr(cv2.dnn, "NMSBoxesBatched"):
            idx = cv2.dnn.NMSBoxesBatched(boxes.tolist(), sc.tolist(), cls.tolist(), nms_conf, iou)
        else:
            idx = []
            for c in np.unique(cls):
                ids = np.flatnonzero(cls == c)
                selected = cv2.dnn.NMSBoxes(boxes[ids].tolist(), sc[ids].tolist(), nms_conf, iou)
                idx.extend(ids[np.asarray(selected, dtype=int).reshape(-1)].tolist())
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
    def __init__(self, source, picam, width, height, rotate=0, flip=False, lores=None):
        self.frame, self.frame_id, self.stopped = None, 0, False
        self.rotate, self.flip = ROTATE[rotate], flip
        self.lock = threading.Lock()
        self.is_file = False
        if picam:
            from picamera2 import Picamera2
            self.picam = Picamera2()
            config_args = {"main": {"size": (width, height), "format": "RGB888"}}
            if lores is not None:
                config_args.update(lores={"size": lores, "format": "YUV420"}, buffer_count=6)
            self.picam.configure(self.picam.create_preview_configuration(**config_args))   # RGB888 = OpenCV의 BGR 순서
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
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def close(self):
        self.stopped = True
        self.thread.join(timeout=2)
        if hasattr(self, "picam"):
            self.picam.stop()
            self.picam.close()
        else:
            self.cap.release()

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
    def __init__(self, model, cam, conf, iou, events=None, warmup=5, camera_settle=2.0):
        self.model, self.cam, self.conf, self.iou = model, cam, conf, iou
        self.events = events
        self.warmup, self.camera_settle = warmup, camera_settle
        self.ready = threading.Event()
        self.dets, self.infer_ms, self.infer_fps = [], 0.0, 0.0
        self.web_sample = None  # latest completed inference: frame geometry and time
        self.web_frame = None
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        """종료할 때 탐지 중이던 계산이 끝날 때까지 기다림 (안 기다리면 종료 순간 오류 메시지가 남)"""
        self.cam.stopped = True
        self.thread.join()

    def _loop(self):
        # 실제 추론과 같은 스레드, 같은 입력 크기로 준비한다.
        if not self.cam.is_file:
            print(f"[WARMUP] 카메라 안정화 {self.camera_settle:g}초", flush=True)
            deadline = time.monotonic() + self.camera_settle
            while not self.cam.stopped and time.monotonic() < deadline:
                time.sleep(0.05)
        print(f"[WARMUP] 모델 추론 {self.warmup}회 시작 (송신/경고/저장 제외)", flush=True)
        for i in range(self.warmup):
            if self.cam.stopped:
                return
            frame, _ = self.cam.latest()
            if frame is None or self.cam.is_file:
                frame = np.full((self.model.imgsz, self.model.imgsz, 3), 114, np.uint8)
            t0 = time.perf_counter()
            self.model.infer(frame, self.conf, self.iou)
            print(f"[WARMUP] {i+1}/{self.warmup}: {(time.perf_counter()-t0)*1000:.1f} ms", flush=True)
        self.ready.set()
        print("[READY] 실시간 탐지 시작", flush=True)
        last_id, t_prev = -1, time.perf_counter()
        while not self.cam.stopped:
            frame, fid = self.cam.latest()
            if frame is None or fid == last_id:      # 새 프레임이 올 때까지 잠깐 대기
                time.sleep(0.002)
                continue
            last_id = fid
            t0 = time.perf_counter()
            captured_at = datetime.now()
            dets = self.model.infer(frame, self.conf, self.iou)
            t1 = time.perf_counter()
            with self.lock:
                self.dets = dets
                self.infer_ms = (t1 - t0) * 1000
                self.infer_fps = 0.9 * self.infer_fps + 0.1 / max(t1 - t_prev, 1e-6)
                self.web_sample = (fid, frame.shape[1], frame.shape[0], time.monotonic())
                self.web_frame = frame  # immutable inference frame, not a new camera frame
            t_prev = t1
            if self.events is not None:
                self.events.update(frame, dets, t1, captured_at, self.infer_ms, self.infer_fps)

    def latest(self):
        with self.lock:
            return list(self.dets), self.infer_ms, self.infer_fps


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
        self.names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
        shape = self.sess.get_inputs()[0].shape                   # [1, 3, H, W]
        self.imgsz = imgsz or (shape[2] if isinstance(shape[2], int) else 640)

    def forward(self, x):
        return self.sess.run(None, {self.inp: x[None]})[0][0]    # [채널 수, 후보 수]


def load_model(path, imgsz=None, threads=4, no_fp16=False):
    if str(path).lower().endswith(".onnx"):
        return OnnxYolo(path, imgsz, threads)
    return NcnnYolo(path, imgsz, threads, no_fp16)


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


def scene_counts(dets):
    return tuple(sum(d[5] == name for d in dets)
                 for name in ("person", "no_helmet", "no_vest"))


def associate_people(dets, min_overlap=0.5):
    persons = [d for d in dets if d[5] == "person"]
    groups = [[] for _ in persons]
    for d in dets:
        if d[5] not in ("no_helmet", "no_vest"):
            continue
        candidates = []
        for i, p in enumerate(persons):
            x1, y1, x2, y2 = p[:4]
            w, h = max(x2-x1, 1), max(y2-y1, 1)
            is_head = d[5] in ("helmet", "no_helmet")
            zone = head_region(p) if is_head else (x1, y1+0.15*h, x2, y1+0.8*h)
            overlap = overlap_ratio(d, expand_up(p) if is_head else p)
            if overlap < min_overlap or not center_in(d, zone):
                continue
            cx, cy = (d[0]+d[2])/2, (d[1]+d[3])/2
            zx, zy = (zone[0]+zone[2])/2, (zone[1]+zone[3])/2
            distance = ((cx-zx)/w)**2 + ((cy-zy)/h)**2
            candidates.append((overlap, -distance, i))
        if candidates:
            groups[max(candidates)[2]].append(d)
    return list(zip(persons, groups))


def person_status(items):
    if any(d[5] in ("no_helmet", "no_vest") for d in items):
        return "SAFETY VIOLATION", (0, 0, 255)
    return "person", COLORS["person"]


def draw(frame, dets, infer_ms, infer_fps, disp_fps, show_all=True, debug=False):
    matched = associate_people(dets)
    violations = 0
    for person, items in matched:
        x1, y1, x2, y2, score, _ = person
        if debug:
            hx1, hy1, hx2, hy2 = head_region(person)
            cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), (0, 255, 255), 1)
        label, color = person_status(items)
        violations += label == "SAFETY VIOLATION"
        if label != "SAFETY VIOLATION":
            label, color = f"person {score:.2f}", COLORS["person"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.45
        (tw, th), baseline = cv2.getTextSize(label, font, scale, 1)
        tx = max(0, min(x1, frame.shape[1]-tw-6))
        ty = y1-5 if y1 > th+6 else min(frame.shape[0]-baseline-2, y1+th+5)
        cv2.rectangle(frame, (tx, max(0, ty-th-3)), (tx+tw+5, ty+baseline+2), (0, 0, 0), -1)
        cv2.putText(frame, label, (tx+2, ty), font, scale, color, 1, cv2.LINE_AA)
    people, no_helmet, no_vest = scene_counts(dets)
    lines = [(f"Display {disp_fps:.1f} | Detect {infer_fps:.1f} FPS ({infer_ms:.0f} ms)", (255,255,255)),
             (f"Persons: {people} | Violations: {violations}", (0,0,255) if violations else (255,255,255)),
             (f"No helmet: {no_helmet} | No vest: {no_vest}", (0,0,255) if no_helmet or no_vest else (255,255,255))]
    cv2.rectangle(frame, (0,0), (350,60), (0,0,0), -1)
    for i, (text, color) in enumerate(lines):
        cv2.putText(frame, text, (5,16+i*18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return frame


# ───────────────────────── 이벤트 사진 저장 ─────────────────────────
class VoiceAlert:
    """별도 프로세스로 voice_test.py 실행. 재생 중 중복 호출하지 않음."""
    def __init__(self, device, gain_db, cooldown):
        folder = Path(__file__).resolve().parent
        self.script = folder / "voice_test.py"
        self.wav = folder / "alert.wav"
        self.device, self.gain_db, self.cooldown = device, gain_db, cooldown
        self.process = None
        self.last_play = -float("inf")
        self.enabled = self.script.is_file() and self.wav.is_file()
        if not self.enabled:
            print("[VOICE] voice_test.py 또는 alert.wav 없음: 음성 경고 비활성화", flush=True)

    def trigger(self, now):
        if not self.enabled:
            return
        if self.process is not None:
            if self.process.poll() is None:
                return
            if self.process.returncode != 0:
                print(f"[VOICE ERROR] 종료 코드 {self.process.returncode}", flush=True)
            self.process = None
        if now - self.last_play < self.cooldown:
            return
        self.last_play = now
        try:
            self.process = subprocess.Popen([sys.executable, str(self.script), str(self.wav),
                                             "--device", self.device, "--gain-db", str(self.gain_db)])
        except OSError as exc:
            print(f"[VOICE ERROR] {exc}", flush=True)

    def close(self):
        # 정상 종료 시 진행 중인 안내 음성만 마저 재생한다.
        if self.process is not None:
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()


class MqttPublisher:
    """MQTT QoS 1: 최신 통계만 유지하고, 사진 이벤트는 디스크에 보관 후 재전송."""
    def __init__(self, host, port, topic, client_id, interval, outbox):
        try:
            import paho.mqtt.client as mqtt
        except ImportError:
            raise SystemExit("MQTT 설치: python -m pip install paho-mqtt")
        self.mqtt = mqtt
        self.topic = topic.rstrip("/")
        self.client_id, self.interval = client_id, interval
        self.host, self.port = host, port
        self.outbox = Path(outbox).resolve() / client_id
        self.outbox.mkdir(parents=True, exist_ok=True)
        self.connected = threading.Event()
        self.stopping = threading.Event()
        self.lock = threading.Lock()
        self.latest = None
        self.last_sent = -float("inf")
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_connect_fail = self._on_connect_fail
        self.client.reconnect_delay_set(min_delay=1, max_delay=30)
        print(f"[MQTT] 연결 시도: {host}:{port} | ID={client_id}", flush=True)
        self.client.connect_async(host, port, keepalive=60)
        self.client.loop_start()
        self.worker = threading.Thread(target=self._loop, daemon=True)
        self.worker.start()

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code == 0:
            self.connected.set()
            print(f"[MQTT CONNECTED] {self.host}:{self.port} | CONNACK={reason_code}", flush=True)
        else:
            print(f"[MQTT] 연결 실패: {reason_code}", flush=True)

    def _on_connect_fail(self, client, userdata):
        self.connected.clear()
        print(f"[MQTT CONNECT FAILED] {self.host}:{self.port} | 자동 재연결 대기", flush=True)

    def _on_disconnect(self, client, userdata, disconnect_flags, reason_code, properties):
        self.connected.clear()
        print(f"[MQTT] 연결 해제: {reason_code}", flush=True)

    def update_counts(self, counts, stamp):
        data = dict(counts, timestamp=stamp.astimezone().isoformat(timespec="milliseconds"), device_id=self.client_id)
        with self.lock:
            self.latest = (data, time.monotonic())

    def store_event(self, path, jpeg, counts, stamp, reason):
        data = dict(counts, timestamp=stamp.astimezone().isoformat(timespec="milliseconds"),
                    device_id=self.client_id, event_id=path.stem, reason=reason,
                    filename=path.name, image_format="jpeg", image_base64=base64.b64encode(jpeg).decode("ascii"))
        target = self.outbox / (path.stem + ".json")
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        temp.replace(target)

    def _publish(self, suffix, payload):
        if not self.connected.is_set():
            return False
        try:
            info = self.client.publish(f"{self.topic}/{suffix}", payload, qos=1, retain=False)
            if info.rc != self.mqtt.MQTT_ERR_SUCCESS:
                print(f"[MQTT SEND FAILED] {suffix}: rc={info.rc}", flush=True)
                return False
            info.wait_for_publish(timeout=3)
            ok = info.is_published()
            if not ok:
                print(f"[MQTT ACK TIMEOUT] {suffix}", flush=True)
            return ok
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"[MQTT ERROR] {exc}", flush=True)
            return False

    def _loop(self):
        while not self.stopping.is_set():
            if self.connected.is_set():
                now = time.monotonic()
                with self.lock:
                    sample = self.latest
                if sample is not None and now - sample[1] <= max(5.0, 2*self.interval) and now - self.last_sent >= self.interval:
                    data = sample[0]
                    self.last_sent = now
                    if self._publish("counts", json.dumps(data, ensure_ascii=False)):
                        print(f"[MQTT COUNTS] {data}", flush=True)
                # 한 번에 한 이벤트씩 송신하여 통계 송신도 계속 수행한다.
                try:
                    pending = sorted(self.outbox.glob("*.json"))
                    if pending and not self.stopping.is_set():
                        path = pending[0]
                        if self._publish("violation", path.read_text(encoding="utf-8")):
                            path.unlink()
                            print(f"[MQTT EVENT] {path.stem}", flush=True)
                except OSError as exc:
                    print(f"[MQTT OUTBOX ERROR] {exc}", flush=True)
            self.stopping.wait(0.2)

    def close(self):
        self.stopping.set()
        self.worker.join()
        self.client.disconnect()
        self.client.loop_stop()


class ViolationEventManager:
    """사람 ID 없이 위반 인원수와 시간만으로 이벤트를 관리한다."""
    def __init__(self, directory="violations", window=1.0, ratio=0.8, min_samples=3, reset=3.0, resave=60.0, voice=None, save_images=True, publisher=None):
        self.voice, self.save_images = voice, save_images
        self.publisher = publisher
        self.directory = Path(directory).resolve()
        if self.save_images:
            self.directory.mkdir(parents=True, exist_ok=True)
        self.window, self.ratio, self.min_samples = window, ratio, min_samples
        self.reset, self.resave = reset, resave
        self.samples = deque()
        self.started = None
        self.last_sample = None
        self.zero_since = None
        self.confirmed_count = 0
        self.last_saved = None
        self.queue = Queue(maxsize=16)
        self.worker = threading.Thread(target=self._save_loop, daemon=True)
        self.worker.start()

    def _save_loop(self):
        while True:
            item = self.queue.get()
            try:
                if item is None:
                    return
                path, image, counts, stamp, reason = item
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if not ok:
                    raise RuntimeError("JPEG encoding failed")
                jpeg = encoded.tobytes()
                if self.save_images:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(jpeg)
                    print(f"[EVENT SAVED] {path}", flush=True)
                if self.publisher is not None:
                    self.publisher.store_event(path, jpeg, counts, stamp, reason)
            except Exception as exc:
                print(f"[EVENT SAVE ERROR] {exc}", flush=True)
            finally:
                self.queue.task_done()

    def close(self):
        self.queue.put(None)
        self.worker.join()

    def _enqueue(self, frame, dets, stamp, infer_ms, infer_fps, count, reason, counts):
        # 최신 표시 프레임이 아니라 실제 추론에 사용한 동일 프레임에 박스를 그린다.
        image = draw(frame.copy(), dets, infer_ms, infer_fps, 0.0)
        path = self.directory / stamp.strftime("%Y-%m-%d") / (
            stamp.strftime("%H%M%S_%f") + f"_V{count}_{reason}_{uuid4().hex[:8]}.jpg")
        try:
            self.queue.put_nowait((path, image, counts, stamp, reason))
            return True
        except Full:
            print("[EVENT] 저장 대기열 가득 참: 다음 추론에서 재시도", flush=True)
            return False

    def update(self, frame, dets, now, stamp, infer_ms, infer_fps):
        # 이 함수는 화면 갱신이 아닌 실제 추론 완료마다 정확히 한 번 실행된다.
        matched = associate_people(dets)
        count = sum(person_status(items)[0] == "SAFETY VIOLATION" for _, items in matched)
        counts = {"total": len(matched), "normal": len(matched) - count, "violation": count}
        if self.publisher is not None:
            self.publisher.update_counts(counts, stamp)
        reason = self.observe(count, now)
        if reason:
            if self.voice is not None:
                self.voice.trigger(now)
            if (self.save_images or self.publisher is not None) and not self._enqueue(frame, dets, stamp, infer_ms, infer_fps, count, reason, counts):
                return
            self.confirmed_count = max(self.confirmed_count, self.candidate_count)
            self.last_saved = now

    def observe(self, count, now):
        # 추론 중단 구간을 연속 관찰 시간으로 잘못 계산하지 않는다.
        if self.last_sample is None or now - self.last_sample > max(2.0, 2*self.window):
            self.samples.clear()
            self.started = now
            self.zero_since = None
        self.last_sample = now
        self.samples.append((now, count))
        while self.samples and self.samples[0][0] < now - self.window - 1e-9:
            self.samples.popleft()
        if count == 0:
            if self.zero_since is None:
                self.zero_since = now
            if now - self.zero_since >= self.reset:
                self.confirmed_count = 0
                self.last_saved = None
            return None
        self.zero_since = None
        if now - self.started < self.window or len(self.samples) < self.min_samples:
            return None
        counts = [v for _, v in self.samples]
        # 최근 1초 동안 해당 인원수 이상이 80% 이상 검출되었는지 확인.
        need = int(np.ceil(self.ratio * len(counts)))
        stable = sorted(counts, reverse=True)[need-1]
        # 감소 역시 검증 후 반영. 0명 초기화는 위의 3초 조건만 사용.
        if 0 < count < self.confirmed_count and sum(v <= count for v in counts) >= need:
            self.confirmed_count = count
        self.candidate_count = min(count, stable)
        if self.candidate_count <= 0:
            return None
        if self.candidate_count > self.confirmed_count:
            return "START" if self.confirmed_count == 0 else "INCREASE"
        if self.resave > 0 and self.last_saved is not None and now - self.last_saved >= self.resave:
            return "REMINDER"
        return None


OVERLAY_HTML = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PPE CCTV</title><style>\n*{box-sizing:border-box}body{margin:0;background:#101419;color:#eee;font:14px system-ui,sans-serif}main{max-width:1000px;margin:auto;padding:8px}.stage{position:relative;width:100%;aspect-ratio:4/3;background:#000;overflow:hidden}img{position:absolute;left:50%;top:50%;width:100%;height:100%;object-fit:fill}canvas{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}.status{padding:8px 0;line-height:1.5}a{color:#a8d5ff}</style></head><body><main><div class="stage" id="stage"><img id="video" src="/stream.mjpg" alt="Live camera"><canvas id="overlay"></canvas></div><div class="status" id="status">Waiting for inference...</div><a href="/stream.mjpg">Raw video</a></main><script>\nconst stage=document.getElementById(\'stage\'),img=document.getElementById(\'video\'),canvas=document.getElementById(\'overlay\'),ctx=canvas.getContext(\'2d\'),status=document.getElementById(\'status\');\nconst config=__CONFIG__;\nfunction layout(w,h){stage.style.aspectRatio=`${w}/${h}`;const quarter=config.rotate===90||config.rotate===270;img.style.width=quarter?`${100*h/w}%`:\'100%\';img.style.height=quarter?`${100*w/h}%`:\'100%\';img.style.transform=`translate(-50%,-50%) scaleX(${config.flip?-1:1}) rotate(${config.rotate}deg)`;if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}}\nlayout(config.width,config.height);\nfunction clear(){ctx.clearRect(0,0,canvas.width,canvas.height);}\nlet lastGood=0;\nasync function poll(){const ctl=new AbortController();const timer=setTimeout(()=>ctl.abort(),1200);try{const response=await fetch(\'/detections\',{cache:\'no-store\',signal:ctl.signal});if(!response.ok)throw Error(\'HTTP \'+response.status);const d=await response.json();layout(d.width,d.height);clear();lastGood=performance.now();if(!d.ready||d.stale){status.textContent=(d.ready?\'Waiting for fresh inference\':\'Warming up\')+\' | MQTT: \'+d.mqtt;return;}ctx.font=\'bold 13px sans-serif\';ctx.lineWidth=2;for(const b of d.boxes){const color=b.violation?\'#ff3030\':\'#2196ff\';ctx.strokeStyle=color;ctx.strokeRect(b.x1,b.y1,b.x2-b.x1,b.y2-b.y1);const label=b.label;const tw=ctx.measureText(label).width+8;const x=Math.max(0,Math.min(b.x1,canvas.width-tw));const y=b.y1>=19?b.y1-19:Math.min(b.y1,canvas.height-19);ctx.fillStyle=\'#000\';ctx.fillRect(x,y,tw,19);ctx.fillStyle=color;ctx.fillText(label,x+4,y+14);}status.textContent=`Total: ${d.total} | Normal: ${d.normal} | Violation: ${d.violation} | YOLO: ${d.fps.toFixed(1)} FPS (${d.infer_ms.toFixed(0)} ms) | MQTT: ${d.mqtt}`;}catch(e){clear();status.textContent=\'Detection connection unavailable\';}finally{clearTimeout(timer);setTimeout(poll,200);}}\nsetInterval(()=>{if(performance.now()-lastGood>2000)clear();},500);poll();\n</script></body></html>'


SYNC_HTML = '<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PPE CCTV - synchronized</title><style>body{margin:0;background:#101419;color:#eee;font:14px system-ui}main{max-width:1000px;margin:auto;padding:8px}canvas{display:block;width:100%;height:auto;background:#000}#status{padding:8px 0}a{color:#a8d5ff}</style></head><body><main><canvas id="view" width="640" height="480"></canvas><div id="status">Waiting for inference...</div><a href="/stream.mjpg">Raw preview (no boxes)</a></main><script>\nconst c=document.getElementById(\'view\'),ctx=c.getContext(\'2d\'),status=document.getElementById(\'status\');let last=-1;\nasync function poll(){const ctl=new AbortController(), timer=setTimeout(()=>ctl.abort(),4000);try{const r=await fetch(\'/sample\',{cache:\'no-store\',signal:ctl.signal});if(!r.ok)throw Error(\'HTTP \'+r.status);const d=await r.json();if(!d.ready||d.stale||!d.image_base64){ctx.clearRect(0,0,c.width,c.height);last=-1;status.textContent=\'Waiting for fresh inference | MQTT: \'+d.mqtt;return;}\nif(d.frame_id!==last){const im=new Image();im.src=\'data:image/jpeg;base64,\'+d.image_base64;await im.decode();c.width=d.width;c.height=d.height;ctx.drawImage(im,0,0,c.width,c.height);ctx.font=\'bold 13px sans-serif\';ctx.lineWidth=2;for(const b of d.boxes){const color=b.violation?\'#ff3030\':\'#2196ff\';ctx.strokeStyle=color;ctx.strokeRect(b.x1,b.y1,b.x2-b.x1,b.y2-b.y1);const tw=ctx.measureText(b.label).width+8,x=Math.max(0,Math.min(b.x1,c.width-tw)),y=b.y1>=19?b.y1-19:Math.min(b.y1,c.height-19);ctx.fillStyle=\'#000\';ctx.fillRect(x,y,tw,19);ctx.fillStyle=color;ctx.fillText(b.label,x+4,y+14);}last=d.frame_id;}\nstatus.textContent=`Total: ${d.total} | Normal: ${d.normal} | Violation: ${d.violation} | YOLO: ${d.fps.toFixed(1)} FPS (${d.infer_ms.toFixed(0)} ms) | MQTT: ${d.mqtt} | Synchronized`; }catch(e){ctx.clearRect(0,0,c.width,c.height);last=-1;status.textContent=\'Preview connection unavailable\';}finally{clearTimeout(timer);setTimeout(poll,__INTERVAL__);}}poll();</script></body></html>'


class WebPreview(io.BufferedIOBase):
    """Latest JPEG only; hardware encoder writes directly to this sink."""
    def __init__(self, host, port, fps, quality, cam, size, hardware=True, detector=None, publisher=None, width=640, height=480, rotate=0, flip=False, synced=False):
        super().__init__()
        self.period, self.quality = 1 / fps, quality
        self.cam, self.size = cam, size
        self.detector, self.publisher = detector, publisher
        self.synced = synced
        self.sample_lock = threading.Lock()
        self.sample_cache = None
        self.sample_jpeg = None
        self.sample_time = -float("inf")
        self.width, self.height = (height, width) if rotate in (90, 270) else (width, height)
        # Software stream already uses rotated/flipped camera frames.
        config = dict(width=self.width, height=self.height, rotate=rotate if hardware else 0, flip=flip if hardware else False)
        self.page = (SYNC_HTML.replace("__INTERVAL__", str(max(100, round(1000/fps)))) if synced else OVERLAY_HTML.replace("__CONFIG__", json.dumps(config))).encode("utf-8")
        self.condition = threading.Condition()
        self.jpeg, self.seq, self.clients = None, 0, 0
        self.last = -float("inf")
        self.stopping = threading.Event()
        self.encoder = None
        self.software = None
        preview = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass
            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path in ("/", "/detections", "/sample"):
                    if path == "/sample" and not preview.synced:
                        self.send_error(404)
                        return
                    body = preview.page if path == "/" else json.dumps(preview.synchronized_sample() if path == "/sample" else preview.detections(), allow_nan=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8" if path == "/" else "application/json; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    try:
                        self.wfile.write(body)
                    except OSError:
                        pass
                    return
                if path not in ("/stream.mjpg", "/video_feed"):
                    self.send_error(404)
                    return
                self.connection.settimeout(5)
                with preview.condition:
                    preview.clients += 1
                    preview.condition.notify_all()
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store, no-cache")
                    self.end_headers()
                    seq = -1
                    while not preview.stopping.is_set():
                        with preview.condition:
                            preview.condition.wait_for(lambda: preview.stopping.is_set() or (preview.jpeg is not None and preview.seq != seq), timeout=1)
                            if preview.stopping.is_set():
                                break
                            if preview.jpeg is None or preview.seq == seq:
                                continue
                            jpeg, seq = preview.jpeg, preview.seq
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                        self.wfile.flush()
                except OSError:
                    pass
                finally:
                    with preview.condition:
                        preview.clients -= 1
                        if not preview.clients:
                            preview.jpeg = None
        self.server = ThreadingHTTPServer((host, port), Handler)
        self.server.daemon_threads = True
        self.http_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.http_thread.start()
        # Hardware encoder starts only when requested; never silently fall back to CPU.
        if hardware:
            try:
                from picamera2.encoders import MJPEGEncoder
                from picamera2.outputs import FileOutput
                self.encoder = MJPEGEncoder()
                self.output = FileOutput(self)
                self.cam.picam.start_encoder(self.encoder, self.output, name="lores")
                print("[WEB] Hardware MJPEG / lores YUV420", flush=True)
            except Exception as exc:
                print(f"[WEB ERROR] Hardware MJPEG unavailable: {exc}. YOLO continues without streaming. Use --web-software explicitly if needed.", flush=True)
                self.server.shutdown()
                self.server.server_close()
                self.http_thread.join()
                self.stopping.set()
                if self.encoder is not None and getattr(self.encoder, "running", False):
                    self.cam.picam.stop_encoder(self.encoder)
                self.encoder = None
                return
        else:
            self.software = threading.Thread(target=self._encode, daemon=True)
            self.software.start()
            print("[WEB] Synchronized inference preview (on-demand JPEG, single camera stream)" if synced else "[WEB] Software MJPEG (raw, on demand)", flush=True)
        print(f"[WEB] http://<Pi IP>:{port}/ (BBox) | /stream.mjpg (raw)", flush=True)

    def detections(self, snapshot=None):
        # Snapshot is captured atomically together with the source image.
        det = self.detector
        if snapshot is None:
            with det.lock:
                sample = det.web_sample
                dets = list(det.dets)
                ms, fps = det.infer_ms, det.infer_fps
        else:
            sample, dets, ms, fps = snapshot
        mqtt = "OFF" if self.publisher is None else ("CONNECTED" if self.publisher.connected.is_set() else "DISCONNECTED")
        result = dict(width=self.width, height=self.height, ready=False, stale=False, total=0, normal=0, violation=0, fps=0.0, infer_ms=0.0, mqtt=mqtt, boxes=[])
        if sample is None:
            return result
        fid, w, h, stamp = sample
        stale = time.monotonic() - stamp > max(2.5, 3 * ms / 1000)
        result.update(width=w, height=h, ready=True, stale=stale, frame_id=fid, fps=float(fps), infer_ms=float(ms))
        if stale:
            return result
        for person, items in associate_people(dets):
            x1, y1, x2, y2, score, _ = person
            violation = person_status(items)[0] == "SAFETY VIOLATION"
            result["boxes"].append(dict(x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2), confidence=float(score), violation=violation, label="SAFETY VIOLATION" if violation else f"person {score:.2f}"))
        result["total"] = len(result["boxes"])
        result["violation"] = sum(b["violation"] for b in result["boxes"])
        result["normal"] = result["total"] - result["violation"]
        return result

    def synchronized_sample(self):
        # Only encode when a browser requests a new inference frame. Share one
        # cached JPEG across clients, cap rate, and never hold the detector lock
        # during JPEG compression. No OpenCV overlay drawing on the Pi.
        with self.sample_lock:
            det = self.detector
            with det.lock:
                snapshot = (det.web_sample, list(det.dets), det.infer_ms, det.infer_fps)
                frame = det.web_frame
            result = self.detections(snapshot)
            if frame is None or not result["ready"] or result["stale"]:
                return result
            now = time.monotonic()
            cached = self.sample_cache
            if cached is not None and (cached["frame_id"] == result["frame_id"] or now-self.sample_time < self.period):
                return dict(cached, mqtt=result["mqtt"])
            # Preserve the inference frame geometry. Browser scales coordinates
            # to the original source dimensions, even when JPEG is downscaled.
            target = self.size[::-1] if frame.shape[0] > frame.shape[1] and self.size[0] > self.size[1] else self.size
            if (frame.shape[1], frame.shape[0]) != target:
                frame = cv2.resize(frame, target, interpolation=cv2.INTER_AREA)
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if not ok:
                return dict(result, ready=False)
            self.sample_jpeg = encoded.tobytes()
            result["image_base64"] = base64.b64encode(self.sample_jpeg).decode("ascii")
            self.sample_cache, self.sample_time = result, now
            return result

    def writable(self):
        return True

    def write(self, data):
        # FileOutput supplies one encoded JPEG frame per write.
        now = time.monotonic()
        with self.condition:
            if self.clients and now - self.last >= self.period and not self.stopping.is_set():
                self.last = now
                self.jpeg = bytes(data)
                self.seq += 1
                self.condition.notify_all()
        return len(data)

    def _encode(self):
        last_id = -1
        while not self.stopping.wait(self.period):
            with self.condition:
                if not self.clients:
                    continue
            if self.synced:
                result = self.synchronized_sample()
                if not result.get("image_base64") or result["frame_id"] == last_id:
                    continue
                last_id = result["frame_id"]
                self.write(base64.b64decode(result["image_base64"]))
                continue
            frame, fid = self.cam.latest()
            if frame is None or fid == last_id:
                continue
            last_id = fid
            frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if ok:
                self.write(encoded.tobytes())

    def close(self):
        if self.stopping.is_set():
            return
        self.stopping.set()
        with self.condition:
            self.condition.notify_all()
        if self.encoder is not None:
            self.cam.picam.stop_encoder(self.encoder)
        self.server.shutdown()
        self.server.server_close()
        self.http_thread.join()
        if self.software is not None:
            self.software.join()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help=".onnx 파일 또는 ncnn 모델 폴더")
    ap.add_argument("--no-fp16", action="store_true", help="(ncnn 전용) ARM의 FP16 계산 끄기")
    ap.add_argument("--imgsz", "--imgs", type=int, default=None, help="비우면 metadata.yaml 값 사용")
    ap.add_argument("--source", default="0", help="웹캠 번호 또는 영상 파일 경로")
    ap.add_argument("--picam", action="store_true", help="파이 카메라 모듈 사용 (picamera2)")
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270],
                    help="카메라 영상 회전 (시계 방향, 도). 카메라를 거꾸로 달았으면 180")
    ap.add_argument("--flip", action="store_true", help="좌우 반전 (거울 모드)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--person-conf", type=float, default=None, help="Optional independent person confidence; PPE uses --conf")
    ap.add_argument("--opencv-threads", type=int, default=1, help="OpenCV CPU thread limit")
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--all", action="store_true", default=True, help="모든 사람 표시 (기본값)")
    ap.add_argument("--head-zone", type=float, default=0.35,
                    help="사람 박스 위쪽 몇 %%를 머리 영역으로 볼지. 전신 위주 CCTV면 0.25, 웹캠 상반신이면 0.4")
    ap.add_argument("--debug", action="store_true", help="머리 영역(노란 선) 표시")
    ap.add_argument("--headless", action="store_true", help="화면 없이 실행 (SSH 등). 통계만 출력")
    ap.add_argument("--save", default=None, help="결과 영상 저장 경로 (예: out.mp4)")
    ap.add_argument("--seconds", type=float, default=0, help="이 시간(초) 후 자동 종료. 0이면 계속")
    ap.add_argument("--event-dir", default="violations", help="위반 사진 저장 폴더")
    ap.add_argument("--event-window", type=float, default=1.0)
    ap.add_argument("--event-ratio", type=float, default=0.8)
    ap.add_argument("--event-min-samples", type=int, default=3)
    ap.add_argument("--event-reset", type=float, default=3.0)
    ap.add_argument("--event-resave", type=float, default=60.0, help="0이면 주기 저장 끄기")
    ap.add_argument("--no-events", action="store_true", help="위반 사진 저장 끄기")
    ap.add_argument("--no-voice", action="store_true", help="음성 경고 끄기")
    ap.add_argument("--voice-device", default="plughw:CARD=Headphones,DEV=0")
    ap.add_argument("--voice-gain-db", type=float, default=8.0)
    ap.add_argument("--voice-cooldown", type=float, default=5.0, help="음성 재생 시작 간 최소 간격(초)")
    ap.add_argument("--broker", default="192.168.20.123", help="MQTT 브로커 IP (pi_entrance.py 기준)")
    ap.add_argument("--mqtt-port", type=int, default=1883)
    ap.add_argument("--mqtt-topic", default="safety/cctv")
    ap.add_argument("--mqtt-client-id", default="pi_cctv_" + socket.gethostname())
    ap.add_argument("--mqtt-interval", type=float, default=1.0)
    ap.add_argument("--mqtt-outbox", default="mqtt_outbox")
    ap.add_argument("--no-mqtt", action="store_true")
    ap.add_argument("--warmup", type=int, default=5, help="초기 모델 워밍업 추론 횟수")
    ap.add_argument("--camera-settle", type=float, default=2.0, help="카메라 안정화 시간(초)")
    ap.add_argument("--web", action="store_true", help="웹브라우저 MJPEG 미리보기")
    ap.add_argument("--web-host", default="0.0.0.0")
    ap.add_argument("--web-port", type=int, default=8080)
    ap.add_argument("--web-mode", choices=["synced", "hardware", "software"], default="synced", help="synced: same inference frame + browser boxes; hardware: separate raw MJPEG; software: legacy raw JPEG")
    ap.add_argument("--web-fps", type=float, default=5.0, help="HTTP 송출 최대 FPS (하드웨어 인코더 자체 FPS는 아님)")
    ap.add_argument("--web-width", type=int, default=640)
    ap.add_argument("--web-height", type=int, default=480)
    ap.add_argument("--web-software", action="store_true", help="CPU JPEG 사용 (하드웨어 미지원 시 수동 선택)")
    ap.add_argument("--web-quality", type=int, default=85)
    a = ap.parse_args()
    if a.web_software:
        a.web_mode = "software"  # backwards compatibility
    hardware_web = a.web and a.web_mode == "hardware"
    if not (0 < a.conf < 1 and (a.person_conf is None or 0 < a.person_conf < 1) and 0 < a.iou < 1 and a.opencv_threads >= 1):
        ap.error("Invalid confidence, IoU or OpenCV thread settings")
    cv2.setNumThreads(a.opencv_threads)
    if not (1 <= a.web_port <= 65535 and math.isfinite(a.web_fps) and 0 < a.web_fps <= 60 and 1 <= a.web_quality <= 100):
        ap.error("Invalid web settings")
    if a.web and (a.web_width <= 0 or a.web_height <= 0 or a.web_width % 2 or a.web_height % 2 or a.web_width > a.width or a.web_height > a.height):
        ap.error("Web dimensions must be positive, even and no larger than camera dimensions")
    if hardware_web and not a.picam:
        ap.error("Hardware MJPEG requires --picam; use --web-software for USB/video")
    if hardware_web and (a.rotate or a.flip):
        print("[WEB] Raw stream unchanged; browser overlay page applies rotation/flip.", flush=True)
    if a.warmup < 0 or not math.isfinite(a.camera_settle) or a.camera_settle < 0:
        ap.error("Invalid warmup settings")
    if not (math.isfinite(a.mqtt_interval) and a.mqtt_interval > 0 and 1 <= a.mqtt_port <= 65535):
        ap.error("Invalid MQTT settings")
    if not a.mqtt_client_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in a.mqtt_client_id):
        ap.error("MQTT client ID: use letters, numbers, underscore or hyphen")
    if not (math.isfinite(a.voice_gain_db) and -60 <= a.voice_gain_db <= 60 and math.isfinite(a.voice_cooldown) and a.voice_cooldown >= 0):
        ap.error("Invalid voice settings")
    if not (a.event_window > 0 and 0 < a.event_ratio <= 1 and a.event_min_samples >= 1 and a.event_reset > 0 and a.event_resave >= 0):
        ap.error("Invalid event settings")
    global HEAD_ZONE
    HEAD_ZONE = a.head_zone

    model = load_model(a.model, a.imgsz, a.threads, a.no_fp16)
    model.person_conf = a.person_conf
    print(f"[CONF] person={a.person_conf if a.person_conf is not None else a.conf:g} | PPE={a.conf:g} | OpenCV threads={a.opencv_threads}", flush=True)
    print(f"추론 엔진: {type(model).__name__}")
    print(f"모델: {a.model}  입력 {model.imgsz}  클래스 {model.names}  스레드 {a.threads}")
    cam = Camera(a.source, a.picam, a.width, a.height, a.rotate, a.flip, lores=(a.web_width, a.web_height) if hardware_web else None)
    voice = None if a.no_voice else VoiceAlert(a.voice_device, a.voice_gain_db, a.voice_cooldown)
    publisher = None if a.no_mqtt else MqttPublisher(a.broker, a.mqtt_port, a.mqtt_topic, a.mqtt_client_id, a.mqtt_interval, a.mqtt_outbox)
    events = None if a.no_events and a.no_voice and a.no_mqtt else ViolationEventManager(
        a.event_dir, a.event_window, a.event_ratio, a.event_min_samples, a.event_reset,
        a.event_resave, voice=voice, save_images=not a.no_events, publisher=publisher)
    if events is not None and not a.no_events:
        print(f"[EVENT] 저장 폴더: {events.directory}")
    det = Detector(model, cam, a.conf, a.iou, events, a.warmup, a.camera_settle)
    web = None

    writer, last_id, t_start = None, -1, time.perf_counter()
    disp_fps, t_prev, n_disp, last_print = 0.0, time.perf_counter(), 0, time.perf_counter()
    try:
        if a.web:
            web = WebPreview(a.web_host, a.web_port, a.web_fps, a.web_quality, cam, (a.web_width, a.web_height), hardware=hardware_web, detector=det, publisher=publisher, width=a.width, height=a.height, rotate=a.rotate, flip=a.flip, synced=a.web_mode == "synced")
        while not cam.stopped:
            if not det.ready.is_set():
                t_start = time.perf_counter()
                time.sleep(0.02)
                continue
            if a.seconds and time.perf_counter() - t_start >= a.seconds:
                break
            if (a.headless or a.web) and not a.save:
                now = time.perf_counter()
                if now - last_print >= 2:
                    dets, infer_ms, infer_fps = det.latest()
                    matched = associate_people(dets)
                    people = len(matched)
                    violations = sum(person_status(items)[0] == "SAFETY VIOLATION" for _, items in matched)
                    mqtt_state = "OFF" if publisher is None else ("CONNECTED" if publisher.connected.is_set() else "DISCONNECTED")
                    print(f"탐지 {infer_fps:.1f} FPS ({infer_ms:.0f} ms) | total={people} normal={people-violations} violation={violations} | MQTT={mqtt_state}", flush=True)
                    last_print = now
                time.sleep(0.05)
                continue
            frame, fid = cam.latest()
            if frame is None or fid == last_id:
                time.sleep(0.001)
                continue
            last_id = fid
            dets, infer_ms, infer_fps = det.latest()
            frame = draw(frame, dets, infer_ms, infer_fps, disp_fps, show_all=a.all, debug=a.debug)

            now = time.perf_counter()
            disp_fps = 0.9 * disp_fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev, n_disp = now, n_disp + 1

            if a.save:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
                writer.write(frame)
            if a.headless or a.web:
                if now - last_print > 2:
                    people, no_helmet, no_vest = scene_counts(dets)
                    violations = sum(person_status(items)[0] == "SAFETY VIOLATION" for _, items in associate_people(dets))
                    mqtt_state = "OFF" if publisher is None else ("CONNECTED" if publisher.connected.is_set() else "DISCONNECTED")
                    print(f"탐지 {infer_fps:.1f} FPS ({infer_ms:.0f} ms) | total={people} normal={people-violations} violation={violations} | MQTT={mqtt_state}", flush=True)
                    last_print = now
            else:
                cv2.imshow("PPE detection (q: quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if a.seconds and now - t_start > a.seconds:
                break
    except KeyboardInterrupt:
        pass
    finally:
        det.stop()
        if web is not None:
            web.close()
        cam.close()
        if events is not None:
            events.close()
        if publisher is not None:
            publisher.close()
        if voice is not None:
            voice.close()
        if writer:
            writer.release()
        if not (a.headless or a.web):
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
