# ============================================
# 입구 보호구 검사 키오스크 - 라즈베리파이용 (3번 파이)
# 원본 ppe_kiosk.py에서 바뀐 점
#  - torch / ultralytics 대신 onnxruntime + best_int8.onnx 로 판정 (설치 가볍고 더 빠름)
#  - 카메라: 라즈베리파이 카메라 모듈(picamera2), 없으면 USB 웹캠(OpenCV)
#  - 화면: 세로(720x1280) 배치, 카메라 영상 회전(CAMERA_ROTATE) 지원
#  - 판정 로직은 원본 그대로
#  - 통신 추가: 아두이노(USB 시리얼)에 R/G/1 신호, 서버(MQTT)에 판정 결과와 문 상태
#    (아두이노나 서버가 연결 안 돼 있어도 키오스크는 그대로 동작한다)
# [2026-12-02 수정]
#  - 입력 크기는 모델 파일에서 자동으로 읽음 (모델 바꿀 때 WEIGHTS 한 줄만 수정)
#  - 끊김 해결: 탐지를 별도 스레드(DetectWorker)로 분리
#      화면은 33ms마다 계속 갱신 / 탐지는 끝나는 대로 최신 프레임으로 반복
#      판정 로직(judge)은 '새 탐지 결과가 나왔을 때만' 실행 → 판정 기준은 원본과 같음
# [2026-12-08 수정]
#  - ncnn 지원: WEIGHTS가 폴더면 ncnn, .onnx 파일이면 onnxruntime
#      파이 4 실측(EXP-12): 팀원 416 ONNX INT8 152ms → ncnn INT8(ACIQ+헤드 FP32) 116ms, 정확도 같음
#  - 화면과 탐지가 CPU 코어 4개를 나눠 쓰도록 조정 (EXP-13)
#      추론 스레드 4 → 2, 화면 확대 Smooth → Fast, 화면 갱신 33ms → 50ms (초당 20번)
#      키오스크 탐지 약 3 FPS → 5.3 FPS
#  - 화면 디자인, 판정 기준, 아두이노/MQTT 통신은 그대로
# 설치: sudo apt install python3-pyqt5 python3-opencv python3-serial
#       pip install onnxruntime ncnn pyyaml paho-mqtt   (가상환경 안에서)
# ============================================
import os
import sys

# SSH로 실행해도 파이의 터치 디스플레이(Wayland 바탕화면)에 창을 띄운다
if sys.platform.startswith('linux'):
    runtime = os.environ.get('XDG_RUNTIME_DIR') or f'/run/user/{os.getuid()}'
    if os.path.exists(os.path.join(runtime, 'wayland-0')):   # 파이 바탕화면이 켜져 있으면
        os.environ['XDG_RUNTIME_DIR'] = runtime
        os.environ['WAYLAND_DISPLAY'] = 'wayland-0'
        os.environ['QT_QPA_PLATFORM'] = 'wayland'
        print('Display: Wayland (', runtime, ')', flush=True)
    else:
        print('Display: 바탕화면을 찾지 못함 - 파이 화면이 켜져 있고 로그인돼 있는지 확인', flush=True)

import time
import json
import threading
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QApplication, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QFrame, QSizePolicy
CAMERA_INDEX = 0
CAMERA_ROTATE = 90                  # 카메라를 돌려 달았을 때 영상 회전: 0, 90(시계 방향), 180, 270
                                    # 사람이 옆으로 누워 보이면 90 <-> 270 으로 바꾸기
FULLSCREEN = True                   # 터치 디스플레이에 꽉 차게 (False면 720x1280 창)
WINDOW_SIZE = (720, 1280)           # FULLSCREEN=False 일 때 창 크기 (노트북 테스트용)
WEIGHTS = 'team_416_int8_ncnn_model'   # 폴더 → ncnn, .onnx 파일 → onnxruntime (이 파일과 같은 폴더에 둔다)
                                    # 예전 모델로 돌아가려면 'best_int8.onnx'
DEVICE = 'cpu'
IMG_SIZE = None                     # None이면 모델 파일에서 자동으로 읽음 (C_640 → 640, best_int8 → 416)
ONNX_THREADS = 2                    # 추론 스레드 수 (ncnn도 같이 사용). 파이 4 코어 4개 중 나머지는 화면·카메라용
                                    # 실측 Detect FPS: 4스레드 3.9 / 3스레드 4.2 / 2스레드 4.9 (EXP-13)
CONF = 0.20
INSPECTION_SECONDS = 3.0
FAIL_DISPLAY_SECONDS = 2.0
MIN_SAMPLES = 3
PASS_RATIO = 0.80
SHOW_BOXES = False
GUIDE_MIN_COVERAGE = 0.85
PERSON_MIN_INSIDE = 0.55
POSITION_FRAMES = 3
PPE_CONF = 0.50
HELMET_GUIDE_INSIDE = 0.85
VEST_GUIDE_INSIDE = 0.85
VEST_CORE_COVERAGE = 0.75
# Fixed chest reference inside the white guide (x1,y1,x2,y2).
VEST_CORE = (155, 218, 285, 365)
HEAD_BOTTOM = 150
SAVE_CONFIG_JSON = True
SAVE_RESULTS_JSON = True
CONFIG_JSON = Path(__file__).resolve().parent / 'ppe_config.json'
RESULTS_JSON = Path(__file__).resolve().parent / 'ppe_results.json'

# ---------- 통신 설정 ----------
BROKER = '192.168.20.123'        # 노트북(MQTT 브로커) IP - 바뀌면 ipconfig로 확인 후 수정
SERIAL_PORT = '/dev/ttyACM0'     # 아두이노 (ls /dev/ttyACM* 로 확인)

def write_json(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4, allow_nan=False)
    temp.replace(path)

def save_config():
    keys = ('CAMERA_INDEX', 'CAMERA_ROTATE', 'WEIGHTS', 'DEVICE', 'IMG_SIZE', 'CONF',
            'INSPECTION_SECONDS', 'FAIL_DISPLAY_SECONDS', 'MIN_SAMPLES',
            'PASS_RATIO', 'SHOW_BOXES', 'GUIDE_MIN_COVERAGE', 'PERSON_MIN_INSIDE',
            'POSITION_FRAMES', 'PPE_CONF', 'HELMET_GUIDE_INSIDE',
            'VEST_GUIDE_INSIDE', 'VEST_CORE_COVERAGE', 'VEST_CORE', 'HEAD_BOTTOM')
    write_json(CONFIG_JSON, {key: globals()[key] for key in keys})
    print('Config saved:', CONFIG_JSON, flush=True)

def save_result(pair):
    record = {
        'timestamp': datetime.now().astimezone().isoformat(timespec='seconds'),
        'result': 'SUCCESS' if pair == ('WORN', 'WORN') else 'FAILED',
        'helmet': pair[0], 'vest': pair[1]
    }
    records = []
    if RESULTS_JSON.exists():
        with RESULTS_JSON.open(encoding='utf-8') as f:
            records = json.load(f)
        if not isinstance(records, list):
            raise ValueError('Result JSON must contain a list')
    records.append(record)
    write_json(RESULTS_JSON, records)
    print('Result saved:', RESULTS_JSON, flush=True)

# ---------- 모델 (model.predict 대신): ncnn 폴더 또는 ONNX 파일 ----------
NAMES = {0: 'helmet', 1: 'no_helmet', 2: 'vest', 3: 'no_vest', 4: 'person'}  # 모델에 저장된 클래스
IOU = 0.45                                   # 겹친 박스 정리 기준 (ultralytics 기본값과 같음)
_wpath = Path(__file__).resolve().parent / WEIGHTS
if _wpath.is_dir():                          # ---- ncnn ----
    import ncnn
    import yaml
    ENGINE = 'ncnn'
    for _f in ('model.ncnn.param', 'model.ncnn.bin', 'metadata.yaml'):
        if not (_wpath / _f).exists():
            sys.exit(f'모델 폴더에 {_f}가 없어요: {_wpath}  (폴더를 통째로 다시 복사하세요)')
    _net = ncnn.Net()
    _net.opt.num_threads = ONNX_THREADS
    _net.opt.use_vulkan_compute = False
    _net.load_param(str(_wpath / 'model.ncnn.param'))
    _net.load_model(str(_wpath / 'model.ncnn.bin'))
    _meta = yaml.safe_load((_wpath / 'metadata.yaml').read_text(encoding='utf-8'))
    NAMES = {int(k): v for k, v in _meta['names'].items()}
    if IMG_SIZE is None:
        _sz = _meta['imgsz']
        IMG_SIZE = int(_sz[0] if isinstance(_sz, (list, tuple)) else _sz)

    def _forward(x):
        """x: [3, H, W] float32 → [9, 후보 수]"""
        with _net.create_extractor() as ex:  # with: 객체를 올바른 순서로 정리 (안 그러면 프로그램이 죽을 수 있음)
            ex.input('in0', ncnn.Mat(x).clone())
            _, out = ex.extract('out0')
            return np.array(out)
elif _wpath.suffix == '.onnx' and _wpath.exists():   # ---- onnxruntime ----
    import onnxruntime as ort
    ENGINE = 'onnxruntime'
    _opts = ort.SessionOptions()
    _opts.intra_op_num_threads = ONNX_THREADS
    session = ort.InferenceSession(str(_wpath), _opts, providers=['CPUExecutionProvider'])
    INPUT_NAME = session.get_inputs()[0].name
    _meta = session.get_modelmeta().custom_metadata_map          # Ultralytics가 모델 안에 넣어둔 정보
    if 'names' in _meta:
        import ast
        NAMES = {int(k): v for k, v in ast.literal_eval(_meta['names']).items()}
    if IMG_SIZE is None:
        _h = session.get_inputs()[0].shape[2]                     # [1, 3, H, W]
        IMG_SIZE = int(_h) if isinstance(_h, int) else 640

    def _forward(x):
        """x: [3, H, W] float32 → [9, 후보 수]"""
        return session.run(None, {INPUT_NAME: x[None]})[0][0]
else:
    sys.exit(f'모델을 찾지 못했어요: {_wpath}  (ncnn 폴더 또는 .onnx 파일)')
print('Model:', WEIGHTS, '|', ENGINE, '| input', IMG_SIZE, '| Classes:', NAMES, flush=True)

if SAVE_CONFIG_JSON:                         # (모델 정보를 읽은 뒤에 저장하도록 위치만 옮김)
    try:
        save_config()
    except (OSError, ValueError) as exc:
        print('Config save error:', exc, flush=True)

def detect(frame):
    """사진(BGR) -> [(이름, (x1,y1,x2,y2), 점수), ...]  (원본의 model.predict 결과와 같은 모양)"""
    h, w = frame.shape[:2]
    s = min(IMG_SIZE / w, IMG_SIZE / h)                  # 비율 유지하며 IMG_SIZE에 맞추기
    nw, nh = int(round(w * s)), int(round(h * s))
    px, py = (IMG_SIZE - nw) // 2, (IMG_SIZE - nh) // 2
    canvas = np.full((IMG_SIZE, IMG_SIZE, 3), 114, np.uint8)   # 남는 곳은 회색
    canvas[py:py + nh, px:px + nw] = cv2.resize(frame, (nw, nh))
    x = np.ascontiguousarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)).astype(np.float32) / 255.0

    pred = _forward(x).T                                 # [후보 수, 9] = 박스 4 + 클래스 점수 5 (416: 3549개, 640: 8400개)
    scores = pred[:, 4:]
    cls, conf = scores.argmax(1), scores.max(1)
    keep = conf >= CONF
    boxes, cls, conf = pred[keep, :4], cls[keep], conf[keep]

    detections = []
    for c in np.unique(cls):                             # 클래스별로 겹친 박스 정리 (NMS)
        idx = np.where(cls == c)[0]
        rects = [[float(cx - bw / 2), float(cy - bh / 2), float(bw), float(bh)] for cx, cy, bw, bh in boxes[idx]]
        for k in np.array(cv2.dnn.NMSBoxes(rects, conf[idx].tolist(), CONF, IOU)).flatten():
            bx, by, bw, bh = rects[k]
            x1 = int(np.clip((bx - px) / s, 0, w)); y1 = int(np.clip((by - py) / s, 0, h))
            x2 = int(np.clip((bx + bw - px) / s, 0, w)); y2 = int(np.clip((by + bh - py) / s, 0, h))
            detections.append((NAMES[int(c)], (x1, y1, x2, y2), float(conf[idx][k])))
    return detections

# ---------- 탐지 스레드 (끊김 해결) ----------
class DetectWorker:
    """탐지를 화면과 따로 돌린다.
    화면(QTimer)은 33ms마다 최신 프레임을 submit() 하고, take()로 새 결과가 있는지만 확인한다.
    이 스레드는 탐지가 끝나는 대로 가장 최근 프레임 하나를 가져와 다시 탐지한다 (밀린 프레임은 버림).
    onnxruntime/ncnn은 계산하는 동안 파이썬을 붙잡지 않아서 화면이 멈추지 않는다."""
    def __init__(self):
        self.lock = threading.Lock()
        self.frame, self.frame_id = None, 0
        self.result, self.result_new = None, False
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def submit(self, frame):
        with self.lock:
            self.frame, self.frame_id = frame, self.frame_id + 1

    def take(self):
        """새 탐지 결과가 있으면 돌려주고, 없으면 None"""
        with self.lock:
            if not self.result_new:
                return None
            self.result_new = False
            return self.result

    def _loop(self):
        last_id, n, t0, ms = 0, 0, time.monotonic(), 0.0
        while self.running:
            with self.lock:
                frame, fid = self.frame, self.frame_id
            if frame is None or fid == last_id:
                time.sleep(0.005)
                continue
            last_id = fid
            t = time.monotonic()
            try:
                dets = detect(frame)
            except Exception as exc:
                print('Detect error:', exc, flush=True)
                time.sleep(0.5)
                continue
            ms = (time.monotonic() - t) * 1000
            with self.lock:
                self.result, self.result_new = dets, True
            n += 1
            if time.monotonic() - t0 >= 5:                    # 5초마다 탐지 속도 출력
                print(f'Detect: {n / (time.monotonic() - t0):.1f} FPS ({ms:.0f} ms/장)', flush=True)
                n, t0 = 0, time.monotonic()

    def stop(self):
        """종료할 때 탐지 중이던 계산이 끝날 때까지 기다림 (안 기다리면 종료 순간 오류 메시지가 남)"""
        self.running = False
        self.thread.join(timeout=3)

# ---------- 카메라 (라즈베리파이 카메라 우선, 없으면 USB 웹캠) ----------
try:
    from picamera2 import Picamera2
except ImportError:
    Picamera2 = None

class Camera:
    def __init__(self):
        self.picam = None
        self.cap = None
        # 리본 케이블(CSI) 카메라가 있을 때만 picamera2를 쓴다.
        # USB 웹캠까지 picamera2로 열면 색이 이상하게(흑백처럼) 나올 수 있어서 OpenCV로 연다.
        csi = []
        if Picamera2 is not None:
            try:
                csi = [c for c in Picamera2.global_camera_info() if 'usb' not in c.get('Id', '').lower()]
            except Exception:
                csi = []
        if csi:
            try:
                self.picam = Picamera2(csi[0]['Num'])
                self.picam.configure(self.picam.create_video_configuration(
                    main={'size': (640, 480), 'format': 'RGB888'}))   # RGB888 = OpenCV의 BGR 순서
                self.picam.start()
                print('Camera: Raspberry Pi camera module (CSI)', flush=True)
                return
            except Exception as exc:
                print('Pi camera error:', exc, flush=True)
                self.picam = None
        backend = cv2.CAP_DSHOW if sys.platform == 'win32' else cv2.CAP_V4L2
        self.cap = cv2.VideoCapture(CAMERA_INDEX, backend)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))   # 웹캠은 MJPG가 빠르다
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        print('Camera: USB webcam (OpenCV index', CAMERA_INDEX, ')', flush=True)

    def read(self):
        if self.picam is not None:
            try:
                return True, self.picam.capture_array()
            except Exception:
                return False, None
        return self.cap.read()

    def release(self):
        if self.picam is not None:
            self.picam.stop()
        if self.cap is not None:
            self.cap.release()
# ---------- 통신 (아두이노 + MQTT) ----------
import queue
import threading
try:
    import serial                      # sudo apt install python3-serial
except ImportError:
    serial = None
try:
    import paho.mqtt.client as mqtt    # pip install paho-mqtt
except ImportError:
    mqtt = None

class Link:
    """아두이노와 서버 통신을 한곳에서 관리한다. 연결이 안 돼 있으면 그냥 건너뛴다.
    [파이 -> 아두이노] R: 빨강, G: 초록+삑, 1: 문 열기
    [아두이노 -> 파이] OPENED, PASSED, CLOSED"""
    def __init__(self):
        self.lines = queue.Queue()      # 아두이노가 보낸 줄을 쌓아두는 우체통
        self.ser = None
        self.led = None                 # 아두이노에 마지막으로 보낸 LED 색
        self.client = None
        self.door_closed = False        # 문이 닫혔다는 알림 (키오스크가 다음 사람 검사를 시작하게)

        if serial is None:
            print('Arduino: python3-serial 미설치 -> 아두이노 없이 실행', flush=True)
        else:
            try:
                self.ser = serial.Serial(SERIAL_PORT, 115200, timeout=1)
                time.sleep(2)           # 연결 직후 아두이노가 재시작될 수 있어서 기다린다
                threading.Thread(target=self._read_arduino, daemon=True).start()
                print('Arduino:', SERIAL_PORT, flush=True)
            except Exception as exc:
                print('Arduino 연결 안 됨 -> 아두이노 없이 실행:', exc, flush=True)
                self.ser = None

        if mqtt is None:
            print('MQTT: paho-mqtt 미설치 -> 서버 전송 없이 실행', flush=True)
        else:
            self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id='pi_entrance')
            self.client.connect_async(BROKER, 1883)   # 브로커가 나중에 켜져도 알아서 접속
            self.client.loop_start()
            print('MQTT broker:', BROKER, flush=True)

    def _read_arduino(self):
        """아두이노가 보낸 줄을 계속 읽어서 우체통에 넣는다 (뒤에서 따로 돈다)"""
        while True:
            try:
                line = self.ser.readline().decode(errors='ignore').strip()
            except Exception:
                return
            if line:
                self.lines.put(line)

    def to_arduino(self, cmd):
        if self.ser is None:
            return
        try:
            self.ser.write(cmd.encode())
            print('[아두이노로]', cmd, flush=True)
        except Exception as exc:
            print('Arduino 전송 실패:', exc, flush=True)

    def set_led(self, color):
        """'R' 또는 'G' - 바뀔 때만 보낸다 (같은 신호를 계속 보내지 않게)"""
        if color != self.led:
            self.led = color
            self.to_arduino(color)

    def publish(self, topic, data):
        if self.client is None:
            return
        self.client.publish(topic, json.dumps(data, ensure_ascii=False))
        print('[MQTT]', topic, data, flush=True)

    def poll(self):
        """아두이노 메시지를 처리해서 서버로 전달한다 (화면 갱신 때마다 호출)"""
        while not self.lines.empty():
            msg = self.lines.get()
            print('[아두이노]', msg, flush=True)
            if msg == 'OPENED':
                self.publish('safety/entrance/door', {'door': 'open'})
            elif msg == 'PASSED':
                self.publish('safety/entrance/pass', {'passed': True})
            elif msg == 'CLOSED':
                self.led = 'R'           # 아두이노가 닫으면서 스스로 빨강으로 바꾼다
                self.door_closed = True
                self.publish('safety/entrance/door', {'door': 'closed'})

    def close(self):
        if self.ser is not None:
            self.ser.close()
        if self.client is not None:
            self.client.loop_stop()
            self.client.disconnect()

ROTATE_CODES = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}

def normalize(name):
    return name.lower().replace('-', '_').replace(' ', '_')
PERSON = {'person', 'people'}
HELMET = {'helmet', 'safety_helmet', 'hardhat', 'hard_hat'}
VEST = {'vest', 'safety_vest', 'reflective_jacket', 'safety_jacket'}
NO_HELMET = {'no_helmet', 'no_hardhat', 'no_hard_hat', 'no_safety_helmet'}
NO_VEST = {'no_vest', 'no_safety_vest', 'no_reflective_jacket'}
class Kiosk(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('PPE Safety Inspection')
        if FULLSCREEN:
            self.setCursor(Qt.BlankCursor)     # 터치 화면에서는 마우스 화살표 숨기기
        # 화면 크기를 보고 배치를 고른다 (잘리지 않게)
        #  세로 화면: 위에 카메라, 아래에 검사 상태 / 안전모 / 안전조끼
        #  가로 화면: 왼쪽 카메라, 오른쪽에 검사 상태 / 안전모 / 안전조끼
        if FULLSCREEN:
            scr = QApplication.primaryScreen().size()
            sw, sh = scr.width(), scr.height()
        else:
            sw, sh = WINDOW_SIZE
            self.resize(sw, sh)
        portrait = sh >= sw
        # 글자 크기 비율: 세로 720x1280 / 가로 1280x720 을 1로 보고 화면에 맞춰 줄이거나 키운다
        self.f = min(sw / 720, sh / 1280) if portrait else min(sw / 1280, sh / 720)
        f = lambda n: max(10, int(n * self.f))
        print(f'Screen: {sw}x{sh}', 'portrait(세로)' if portrait else 'landscape(가로)', flush=True)
        self.setMinimumSize(1, 1)

        self.setStyleSheet('QWidget{background:#101820;color:#f1f5f9;font-family:Segoe UI,Malgun Gothic,Noto Sans CJK KR;} '
                           f'QFrame{{background:#202d38;border-radius:{f(12)}px;}} QLabel{{background:transparent;}} '
                           f'QPushButton{{background:#334155;border:0;border-radius:{f(12)}px;font-size:{f(22)}px;font-weight:bold;padding:{f(14)}px;}} '
                           'QPushButton:hover{background:#475569;}')
        root = QVBoxLayout(self)
        root.setContentsMargins(f(18), f(14), f(18), f(16))
        root.setSpacing(f(10))
        header = QHBoxLayout()
        title = QLabel('PPE SAFETY INSPECTION')
        title.setStyleSheet(f'font-size:{f(26)}px;font-weight:bold;')
        self.camera_status = QLabel('CAMERA ...')
        self.camera_status.setStyleSheet(f'font-size:{f(18)}px;')
        title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)   # 좁으면 줄어들게
        self.camera_status.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        header.addWidget(title, 3)
        header.addWidget(self.camera_status, 1)
        root.addLayout(header)

        # 카메라 화면: 남는 공간을 다 쓰고, 영상은 비율을 지켜 맞춰 보여준다
        self.video = QLabel('Camera unavailable')
        self.video.setAlignment(Qt.AlignCenter)
        self.video.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.video.setStyleSheet('background:transparent;')   # 영상 주변 빈 곳이 배경과 같은 색

        self.message = QLabel()
        self.message.setAlignment(Qt.AlignCenter)
        self.message.setWordWrap(True)
        self.message.setStyleSheet(f'font-size:{f(24)}px;padding:{f(4)}px;')
        self.message.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        reset = QPushButton('RESET / 재검사')
        reset.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        reset.clicked.connect(self.reset)

        if portrait:
            root.addWidget(self.video, 1)
            self.status = self.panel(root,'INSPECTION STATUS')
            row = QHBoxLayout()
            row.setSpacing(f(10))
            self.helmet = self.panel(row,'SAFETY HELMET')
            self.vest = self.panel(row,'SAFETY VEST')
            root.addLayout(row)
            root.addWidget(self.message)
            root.addWidget(reset)
        else:
            body = QHBoxLayout()
            body.setSpacing(f(12))
            body.addWidget(self.video, 3)
            right = QVBoxLayout()
            right.setSpacing(f(8))
            self.status = self.panel(right,'INSPECTION STATUS')
            self.helmet = self.panel(right,'SAFETY HELMET')
            self.vest = self.panel(right,'SAFETY VEST')
            right.addWidget(self.message)
            right.addStretch()
            right.addWidget(reset)
            body.addLayout(right, 2)
            root.addLayout(body, 1)
        self.mask = np.zeros((420,440),np.uint8)
        self.outline = np.array([(220,34),(190,40),(169,58),(158,85),(158,116),(166,144),(184,162),(184,181),(137,194),(104,220),(88,260),(77,409),(363,409),(352,260),(336,220),(303,194),(256,181),(256,162),(274,144),(282,116),(282,85),(271,58),(250,40)],np.int32)
        cv2.fillPoly(self.mask,[self.outline],255)
        self.head_mask = self.mask.copy()
        self.head_mask[HEAD_BOTTOM:,:] = 0
        self.torso_mask = self.mask.copy()
        self.torso_mask[:190,:] = 0
        self.cap = Camera()
        self.link = Link()
        self.detector = DetectWorker()     # 탐지는 별도 스레드에서
        self.led = 'R'                     # 마지막 판정의 LED 색
        self.outline_color = (235,235,235) # 마지막 판정의 가이드 선 색 (흰/초록/빨강)
        self.overlay = []                  # SHOW_BOXES 일 때 그릴 박스
        self.debug_tick = 0
        self.reset()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(50)                 # 초당 20번 (33이면 30번). 탐지에 CPU를 더 주기 위해 (EXP-13)
    def panel(self,parent,title):
        frame = QFrame()
        layout = QVBoxLayout(frame)
        m = lambda n: int(n * self.f)
        layout.setContentsMargins(m(16), m(10), m(16), m(10))
        layout.setSpacing(m(4))
        label = QLabel(title)
        label.setStyleSheet(f'font-size:{max(10, m(17))}px;color:#b7c6d3;font-weight:bold;')
        label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        result = QLabel()
        result.setAlignment(Qt.AlignCenter)
        result.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        layout.addWidget(label)
        layout.addWidget(result)
        parent.addWidget(frame)
        return result
    def paint_label(self,label,text,color,size=18):
        size = max(10, int(size * 1.25 * self.f))  # 화면 크기에 맞춰 글자 크기 조절
        label.setText(text)
        label.setStyleSheet(f'font-size:{size}px;color:{color};font-weight:bold;')
    def reset(self):
        self.position_count = 0
        self.previous = None
        self.target_box = None
        self.count = 0
        self.started_at = None
        self.samples = []
        self.final_pair = None
        self.failed_at = None
        self.paint_label(self.status,'WAITING','#facc15',32)
        self.paint_label(self.helmet,'NOT CHECKED','#94a3b8')
        self.paint_label(self.vest,'NOT CHECKED','#94a3b8')
        self.message.setText('상체를 가이드에 맞춰주세요')
    def on_result(self, pair):
        """3초 검사가 끝났을 때: 서버에 결과를 보내고, 통과면 아두이노에 문 열기(1)"""
        passed = pair == ('WORN', 'WORN')
        self.link.publish('safety/entrance/result', {
            'helmet': pair[0] == 'WORN',
            'vest': pair[1] == 'WORN',
            'persons': 1,
            'result': 'SUCCESS' if passed else 'FAILED',
        })
        if passed:
            self.link.to_arduino('1')
    def update_frame(self):
        """33ms마다: 카메라 → 영상 준비 → (새 탐지 결과가 있으면 판정) → 화면 표시
        탐지 자체는 DetectWorker가 따로 돌려서, 여기서는 기다리지 않는다 (끊김 없음)"""
        self.link.poll()                 # 아두이노 메시지 처리
        if self.link.door_closed:        # 문이 닫혔으면 다음 사람을 위해 처음부터
            self.link.door_closed = False
            self.reset()
        ok,frame = self.cap.read()
        if not ok:
            self.led = 'R'
            self.link.set_led('R')
            self.reset()
            self.camera_status.setText('CAMERA OFF')
            self.video.setText('Camera unavailable')
            return
        self.camera_status.setText('CAMERA ON')
        self.camera_status.setStyleSheet('color:#4ade80;')
        if CAMERA_ROTATE in ROTATE_CODES:          # 돌려 단 카메라 영상을 바로 세운다
            frame = cv2.rotate(frame, ROTATE_CODES[CAMERA_ROTATE])
        frame = cv2.flip(frame,1)
        h,w = frame.shape[:2]
        scale = max(440/w,420/h)
        frame = cv2.resize(frame,(int(np.ceil(w*scale)),int(np.ceil(h*scale))))
        y,x = (frame.shape[0]-420)//2,(frame.shape[1]-440)//2
        frame = frame[y:y+420,x:x+440].copy()

        self.detector.submit(frame)                # 최신 프레임을 탐지 스레드에 넘김 (기다리지 않음)
        result = self.detector.take()              # 새 탐지 결과가 나왔으면 판정
        if result is not None:
            self.judge(result)

        dark = (frame.astype(np.float32)*0.35).astype(np.uint8)
        frame = np.where(self.mask[:,:,None]>0,frame,dark)
        cv2.polylines(frame,[self.outline],True,self.outline_color,2,cv2.LINE_AA)
        if SHOW_BOXES:                             # 마지막 판정 때의 박스를 그림
            for (x1,y1,x2,y2),color,text in self.overlay:
                cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                cv2.putText(frame,text,(x1,max(15,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,0.45,color,2,cv2.LINE_AA)
        self.link.set_led(self.led)
        rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        image = QImage(rgb.data,440,420,rgb.strides[0],QImage.Format_RGB888).copy()
        # 판정은 440x420 그대로, 보여줄 때만 크게: 영상 칸을 꽉 채우고 가이드(실루엣)는 다 보이게
        lw, lh = max(1, self.video.width()), max(1, self.video.height())
        s = max(lw / 440, lh / 420)                 # 칸을 꽉 채우는 배율
        s = min(s, lw / 300, lh / 385)              # 가이드(폭 약 290, 높이 약 375)는 잘리지 않게
        s = max(s, min(lw / 440, lh / 420))         # 적어도 영상 전체가 들어가는 크기
        pw, ph = int(440 * s), int(420 * s)
        pix = QPixmap.fromImage(image).scaled(pw, ph, Qt.IgnoreAspectRatio, Qt.FastTransformation)   # Smooth는 매번 CPU를 많이 씀 (EXP-13)
        cx, cy = max(0, (pw - lw) // 2), max(0, (ph - lh) // 2)
        self.video.setPixmap(pix.copy(cx, cy, min(lw, pw), min(lh, ph)))

    def judge(self, raw_detections):
        """새 탐지 결과가 나올 때마다 한 번 실행되는 판정 (원본 update_frame의 판정 부분 그대로).
        화면에 그리는 대신 self.outline_color / self.overlay / self.led 에 결과를 남긴다."""
        detections = [(normalize(n), b, c) for n, b, c in raw_detections]
        led = 'R'                        # 이번 판정의 LED 색 (기본 빨강)
        self.outline_color = (235,235,235)
        overlay = []
        people = [d for d in detections if d[0] in PERSON]
        def area(box):
            x1,y1,x2,y2 = box
            return max(0,x2-x1)*max(0,y2-y1)
        def intersection(a,b):
            return area((max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])))
        self.debug_tick += 1
        if not people:
            self.reset()
            self.message.setText('사람이 탐지되지 않았습니다' if any(normalize(n) in PERSON for n in NAMES.values()) else '모델에 person 클래스가 필요합니다')
        else:
            target = max(people,key=lambda d: area(d[1]))
            person_box = target[1]
            px1,py1,px2,py2 = person_box
            if self.target_box is not None:
                overlap = intersection(self.target_box,person_box)
                union = area(self.target_box)+area(person_box)-overlap
                if overlap/max(1,union)<0.5:
                    self.reset()
            self.target_box = person_box
            # Rectangle approximation of the person silhouette, using the existing guide mask.
            xlo,ylo = max(0,px1),max(0,py1)
            xhi,yhi = min(440,px2),min(420,py2)
            overlap_pixels = cv2.countNonZero(self.mask[ylo:yhi,xlo:xhi]) if xhi>xlo and yhi>ylo else 0
            guide_coverage = overlap_pixels/max(1,cv2.countNonZero(self.mask))
            person_inside = overlap_pixels/max(1,area(person_box))
            aligned = guide_coverage >= GUIDE_MIN_COVERAGE and person_inside >= PERSON_MIN_INSIDE
            self.position_count = self.position_count+1 if aligned else 0
            ready = self.position_count >= POSITION_FRAMES
            if SHOW_BOXES:
                overlay.append(((px1,py1,px2,py2),(255,180,0),f'Person {target[2]:.2f}'))
            if not ready:
                self.previous = None
                self.count = 0
                self.started_at = None
                self.samples = []
                self.final_pair = None
                self.failed_at = None
                self.paint_label(self.status,'POSITIONING','#facc15',25)
                self.paint_label(self.helmet,'NOT CHECKED','#94a3b8')
                self.paint_label(self.vest,'NOT CHECKED','#94a3b8')
                self.message.setText('상체를 가이드에 맞춰주세요')
                if self.debug_tick % 15 == 1:
                    print(f'Guide={guide_coverage:.2f} Inside={person_inside:.2f} Aligned={aligned}',flush=True)
            else:
                ph = max(1,py2-py1)
                found = set()
                def mask_fraction(mask, box):
                    a,b,c,d = box
                    a,b,c,d = max(0,a),max(0,b),min(440,c),min(420,d)
                    return cv2.countNonZero(mask[b:d,a:c])/max(1,area(box)) if c>a and d>b else 0.0
                candidates = {"helmet": [], "vest": []}
                for name,(x1,y1,x2,y2),score in detections:
                    if name not in HELMET|NO_HELMET|VEST|NO_VEST:
                        continue
                    box = (x1,y1,x2,y2)
                    cx,cy = (x1+x2)//2,(y1+y2)//2
                    if not (px1<=cx<=px2 and py1<=cy<=py2):
                        continue
                    if intersection(box,person_box)/max(1,area(box))<0.5:
                        continue
                    # Ignore equipment better associated with another person.
                    coverage = intersection(box,person_box)/max(1,area(box))
                    if any(intersection(box,d[1])/max(1,area(box))>coverage for d in people if d is not target):
                        continue
                    if name in HELMET|NO_HELMET and cy>py1+ph*0.45:
                        continue
                    if name in VEST|NO_VEST and cy<py1+ph*0.2:
                        continue
                    group = "helmet" if name in HELMET|NO_HELMET else "vest"
                    candidates[group].append((name, box, score))
                for group in candidates.values():
                    if not group:
                        continue
                    name, (x1,y1,x2,y2), score = max(group, key=lambda d: (area(d[1]), d[2]))
                    box = (x1,y1,x2,y2)
                    is_head = name in HELMET|NO_HELMET
                    inside = mask_fraction(self.head_mask if is_head else self.torso_mask, box)
                    core = intersection(box,VEST_CORE)/area(VEST_CORE) if not is_head else 1.0
                    cx,cy = (x1+x2)//2,(y1+y2)//2
                    center_ok = 0<=cx<440 and 0<=cy<420 and bool((self.head_mask if is_head else self.torso_mask)[cy,cx])
                    valid = score >= PPE_CONF and center_ok and inside >= (HELMET_GUIDE_INSIDE if is_head else VEST_GUIDE_INSIDE)
                    if name in VEST:
                        valid = valid and core >= VEST_CORE_COVERAGE
                    if valid:
                        found.add(name)
                    color = ((0,0,255) if name in NO_HELMET|NO_VEST else (0,255,0)) if valid else (0,165,255)
                    if self.debug_tick % 15 == 1:
                        print(f'{name}: conf={score:.2f} guide={inside:.2f} chest={core:.2f} valid={valid}',flush=True)
                    if SHOW_BOXES:
                        overlay.append(((x1,y1,x2,y2),color,f'{name} {score:.2f}' + ('' if valid else ' RECHECK')))
                if self.debug_tick % 15 == 1:
                    print('People:',len(people),'| Target area:',area(person_box),'| Target PPE:',sorted(found),flush=True)
                def state(yes,no):
                    positive,negative = bool(found&yes),bool(found&no)
                    return 'WORN' if positive and not negative else 'NOT WORN' if negative and not positive else 'UNKNOWN'
                pair = (state(HELMET,NO_HELMET),state(VEST,NO_VEST))
                now = time.monotonic()
                if self.started_at is None:
                    self.started_at = now
                elapsed = now - self.started_at
                if self.final_pair is None:
                    self.samples.append(pair)
                    if elapsed >= INSPECTION_SECONDS and len(self.samples) >= MIN_SAMPLES:
                        self.final_pair = tuple(
                            'WORN' if sum(p[i] == 'WORN' for p in self.samples)/len(self.samples) >= PASS_RATIO
                            and not any(p[i] == 'NOT WORN' for p in self.samples)
                            else 'NOT CONFIRMED' for i in range(2))
                        print('Inspection:', self.final_pair, 'samples:', len(self.samples), flush=True)
                        if SAVE_RESULTS_JSON:
                            try:
                                save_result(self.final_pair)
                            except (OSError, ValueError) as exc:
                                print('Result save error:', exc, flush=True)
                        self.on_result(self.final_pair)
                if self.final_pair is None:
                    led = 'G'                    # 가이드에 맞춰 검사 중 -> 초록 + 삑
                    self.paint_label(self.status,'CHECKING','#facc15',28)
                    self.paint_label(self.helmet,'CHECKING','#94a3b8')
                    self.paint_label(self.vest,'CHECKING','#94a3b8')
                    self.message.setText(f'검사 중... {min(elapsed, INSPECTION_SECONDS):.1f} / {INSPECTION_SECONDS:.0f}초')
                else:
                    passed = self.final_pair == ('WORN','WORN')
                    if not passed and self.failed_at is None:
                        self.failed_at = now
                    if not passed and now - self.failed_at >= FAIL_DISPLAY_SECONDS:
                        self.reset()
                        self.paint_label(self.status,'POSITIONING','#facc15',25)
                        self.message.setText('상체를 가이드에 맞춰주세요')
                    else:
                        if passed:
                            led = 'G'            # 통과 -> 초록 유지 (문은 아두이노가 연다)
                        for label,value in zip((self.helmet,self.vest),self.final_pair):
                            self.paint_label(label,value,'#4ade80' if value=='WORN' else '#f87171')
                        self.paint_label(self.status,'SUCCESS' if passed else 'FAILED','#4ade80' if passed else '#f87171',32)
                        self.message.setText('안전장비 착용 완료' if passed else '안전장비 착용을 확인해주세요')
                        self.outline_color = (0,255,0) if passed else (0,0,255)
        self.led = led
        self.overlay = overlay
    def keyPressEvent(self,event):
        if event.key()==Qt.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(event)
    def closeEvent(self,event):
        self.timer.stop()
        self.detector.stop()
        self.cap.release()
        self.link.close()
        super().closeEvent(event)
if __name__=='__main__':
    app = QApplication(sys.argv)
    window = Kiosk()
    if FULLSCREEN:
        window.showFullScreen()          # 종료: ESC 키 (키보드 없으면 SSH에서 Ctrl+C)
        QTimer.singleShot(1500, lambda: print('Window:', window.width(), 'x', window.height(), flush=True))
    else:
        window.show()
    sys.exit(app.exec_())
