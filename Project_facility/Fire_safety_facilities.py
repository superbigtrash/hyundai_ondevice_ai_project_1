"""설비 Pi 실행 (모터는 USB 아두이노): 열화상 판정 · RGB 사람 인식 · 음성 · 브라우저 화면 · LED · 부저

저장소의 파일 이름은 'Fire safety facilities.py' 이고, Pi 에는 new_match4.py 라는 이름으로 올려서 실행한다.
    (PC)  scp "Fire safety facilities.py" linux@<Pi 주소>:~/new_match4.py

상태 2 고정(래치)
  - 상태 2(화재 확정)에 한 번 들어가면 열화상이 식어도 자동으로 내려가지 않는다.
  - 풀려면 중앙 브로커가 토픽 safety/equipment/cmd 로 {"cmd": "RUN"} 을 보낸다 (설비 해제).
    시간 제한은 없다: 상태 2 가 된 직후든 한참 뒤든 RUN 이 오면 바로 풀린다.
  - 해제 직후에는 열화상이 3초 동안 계속 상태 2 조건이 아닐 때까지 다시 상태 2 로 올라가지 않는다.
모터(L293D)와 스피커는 아두이노만 움직이고, Pi 는 USB 로 'M'(동작) / 'S'(정지) / 'V'(음성)를 보낸다.

실행 (Pi)
    ~/venv/bin/python ~/new_match4.py <브로커 IP> --thermal-only       # 열화상만 (모델·음성 없이)
    ~/venv/bin/python ~/new_match4.py <브로커 IP>                      # 사람 인식 + 음성
                      (사람 인식은 모델 폴더, 음성은 USB 아두이노의 스피커에서 나옴: arduino_motor_voice.ino)

화면: ssh -L 8081:127.0.0.1:8081 로 접속하고 PC 브라우저에서
    http://127.0.0.1:8081/        열화상 + RGB
    http://127.0.0.1:8081/camera  RGB 만
종료: Ctrl+C (모두 끔)

배선
    Pi        녹색 LED GPIO22(15번), 빨간 LED GPIO27(13번), 부저 GPIO23(16번)
    USB       Pi USB-A - 아두이노
    아두이노  D9 -> L293D 1번(EN1, 10k옴으로 GND), D7 -> 2번(IN1), A0 -> 스피커 SIG
    모터 전원 외부 5V(+) -> L293D 8번(VCC2), 외부 5V(-) -> 공통 GND, 모터 -> 3·6번
              (전체 배선은 배선/아두이노+Pi최종배선.pdf)

장치 동작
  상태    색상    뜻         녹색 LED  빨간 LED  부저   DC 모터   열화상 판정
   0    green   정상        ON        OFF       OFF    running   NORMAL
   1    yellow  화재 경보   OFF       ON        OFF    running   OVERHEAT
   2    red     화재 확정   OFF       ON        ON     stopped   FIRE_SUSPECT, FIRE
  -1    off     신호 없음   OFF       OFF       OFF    stopped   (10초 이상 판정 없음)
  올라갈 때는 바로, 내려갈 때는 낮은 판정이 5초 이어져야 내린다.
  아두이노는 2초 동안 신호가 없으면 스스로 모터를 끈다.

보내는 토픽
  safety/site/thermal, safety/site/person_danger
  safety/equipment/stage (상태가 바뀔 때), safety/equipment/status (모터가 바뀔 때)
"""

import os
import shutil
import signal
import socket
import sys
import subprocess
import argparse
import math
import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

H, W = 24, 32
STATES = ["NORMAL", "OVERHEAT", "FIRE_SUSPECT", "FIRE"]
KOR = {"NORMAL": "정상", "OVERHEAT": "과열 징후", "FIRE_SUSPECT": "화재 의심(열)", "FIRE": "화재"}


def parse_roi(text):
    """'x1,y1,x2,y2' · 'center'(가운데 16x12) · 'center:가로x세로' · 'none'(구역 없음) → (x1, y1, x2, y2)"""
    t = text.strip().lower()
    if t in ("none", "off", "full"):
        return None
    if t.startswith("center"):
        w, h = 16, 12
        if ":" in t:
            w, h = (int(v) for v in t.split(":", 1)[1].split("x"))
        w, h = min(max(w, 1), W), min(max(h, 1), H)
        x1, y1 = (W - w) // 2, (H - h) // 2
        return x1, y1, x1 + w - 1, y1 + h - 1
    x1, y1, x2, y2 = (int(v) for v in t.split(","))
    x1, x2 = sorted((min(max(x1, 0), W - 1), min(max(x2, 0), W - 1)))
    y1, y2 = sorted((min(max(y1, 0), H - 1), min(max(y2, 0), H - 1)))
    return x1, y1, x2, y2


# ───────────────────────── 입력 ─────────────────────────

class MLXSource:
    def __init__(self, hz):
        import board
        import busio
        import adafruit_mlx90640 as mlx

        self.libs = (board, busio, mlx)
        rates = {1: mlx.RefreshRate.REFRESH_1_HZ, 2: mlx.RefreshRate.REFRESH_2_HZ,
                 4: mlx.RefreshRate.REFRESH_4_HZ, 8: mlx.RefreshRate.REFRESH_8_HZ,
                 16: mlx.RefreshRate.REFRESH_16_HZ}
        self.rate = rates[hz]
        self.i2c, self.dev, self.fails = None, None, 0
        try:
            self.open()
        except (OSError, RuntimeError, ValueError) as e:     # 종료하지 않고 read()에서 다시 연결
            self.dev = None
            print(f"  센서 열기 실패, 계속 다시 시도: {e}", flush=True)
        self.buf = [0.0] * (H * W)

    def open(self):
        board, busio, mlx = self.libs
        self.dev = None                              # 닫은 I2C를 쓰는 옛 객체는 버린다
        if self.i2c is not None:
            self.i2c.deinit()
            self.i2c = None
        self.i2c = busio.I2C(board.SCL, board.SDA, frequency=400_000)
        dev = mlx.MLX90640(self.i2c)
        dev.refresh_rate = self.rate
        self.dev = dev                               # 설정까지 성공했을 때만 사용

    def read(self):
        for _ in range(3):                           # I2C 읽기 오류가 가끔 나서 재시도
            if self.dev is None:                     # 다시 연결이 필요한 상태
                try:
                    self.open()
                except (OSError, RuntimeError, ValueError) as e:
                    print(f"  센서 다시 연결 실패: {e}", flush=True)
                    time.sleep(1)
                    continue
            try:
                self.dev.getFrame(self.buf)
            except ValueError:
                continue
            except (OSError, RuntimeError) as e:     # 통신 끊김 (모터 잡음, 접촉 불량 등)
                self.fails += 1
                print(f"  센서 통신 오류 {self.fails}번: {e}", flush=True)
                time.sleep(0.3)
                if self.fails % 3 == 0:              # 계속 실패하면 I2C를 다시 연다
                    self.dev = None
                continue
            if self.fails:
                print(f"  센서 통신 복구 (실패 {self.fails}번 뒤)", flush=True)
                self.fails = 0
            return np.fliplr(np.array(self.buf, np.float32).reshape(H, W)).copy()
        return None


class SimSource:
    """상온 22°C 배경 → 사람(34°C) → 과열 물체(55°C, 서서히 상승) → 불꽃(150°C 이상, 퍼짐)."""

    def __init__(self, hz):
        self.t0, self.hz, self.i = time.time(), hz, 0
        self.rng = np.random.default_rng(0)

    def read(self):
        time.sleep(1 / self.hz)
        t = self.i / self.hz
        self.i += 1
        f = 22 + self.rng.normal(0, 0.3, (H, W)).astype(np.float32)
        yy, xx = np.mgrid[0:H, 0:W]
        if 3 < t:                                                   # 사람
            f = np.where(((xx - 8) / 3) ** 2 + ((yy - 12) / 7) ** 2 < 1, 34, f)
        if 8 < t:                                                   # 과열 물체 (점점 뜨거워짐)
            temp = min(22 + (t - 8) * 6, 60)
            f = np.where(((xx - 22) / 2) ** 2 + ((yy - 16) / 2) ** 2 < 1, temp, f)
        if 18 < t:                                                  # 불꽃 (퍼짐)
            r = min(1 + (t - 18) * 0.5, 4)
            hot = 150 + 100 * np.exp(-(((xx - 22) ** 2 + (yy - 14) ** 2) / (2 * r ** 2)))
            f = np.where(((xx - 22) ** 2 + (yy - 14) ** 2) < (r * 1.5) ** 2, hot, f)
        return f


class FileSource:
    def __init__(self, path, hz):
        self.frames, self.i, self.hz = np.load(path), 0, hz

    def read(self):
        if self.i >= len(self.frames):
            return None
        time.sleep(1 / self.hz)
        self.i += 1
        return self.frames[self.i - 1].astype(np.float32)


# ───────────────────────── RGB 불꽃 확인 (선택) ─────────────────────────

class RGBFire:
    """열로 '화재 의심'일 때만 RGB 불꽃 모델로 한 번 더 확인 (매 프레임 돌리지 않아 가벼움)."""

    def __init__(self, weights, source, conf, shared_grab=None):
        from ultralytics import YOLO

        self.model = YOLO(weights, task="detect")
        self.fire_id = next(i for i, n in self.model.names.items() if n == "fire")
        self.conf = conf
        if shared_grab is not None:
            self.grab = shared_grab
        elif source == "picam":
            from picamera2 import Picamera2
            self.cam = Picamera2()
            self.cam.configure(self.cam.create_video_configuration(main={"size": (1280, 720), "format": "RGB888"}))
            self.cam.start()
            self.grab = self.cam.capture_array
        else:
            cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
            self.grab = lambda: cap.read()[1]
        # 워밍업: ultralytics는 첫 추론 때 NCNN 모델을 불러옴 (라파에서 약 4초).
        # 미리 해 두지 않으면 첫 '화재 의심' 순간에 4초가 멈춰서 화재 확정이 늦어짐
        self.model(np.zeros((288, 480, 3), np.uint8), imgsz=[288, 480], verbose=False)

    def sees_fire(self):
        frame = self.grab()
        if frame is None:
            return False, 0.0
        r = self.model(frame, imgsz=[288, 480], conf=self.conf, verbose=False)[0]
        confs = [float(b.conf) for b in r.boxes if int(b.cls) == self.fire_id]
        return bool(confs), max(confs, default=0.0)


# ───────────────────────── 판정 ─────────────────────────

class Judge:
    """화면을 두 구역으로 나눠 판정한다.
      가운데(ROI) : 바깥 배경보다 10°C 이상 뜨거우면 과열 (절대온도·상승 속도 조건은 끔, --warn · --rise 로 다시 켤 수 있음)
      화재 확정   : 어디서든 70°C 이상 픽셀이 붙어 있을 때
    """

    def __init__(self, a, hz):
        self.a = a
        self.hist = deque(maxlen=max(2, int(a.rise_window * hz) + 1))   # (시각, 최고온도)
        self.streak = 0
        self.confirm_sec = getattr(a, "confirm_sec", 0.0)       # 단계를 올리기 전에 조건이 이어져야 하는 시간
        self.max_gap = max(0.8, 2.5 / hz)                       # 장 사이가 이보다 벌어지면(센서 끊김) 다시 셈
        self.since = {"OVERHEAT": None, "FIRE_SUSPECT": None}   # 각 단계 조건이 이어지기 시작한 시각
        self.last_now = None
        self.roi = a.roi                                        # (x1, y1, x2, y2) 또는 None

    def update(self, f, now):
        a = self.a
        inside = np.zeros(f.shape, bool)                        # 가운데 구역 표시
        if self.roi:
            x1, y1, x2, y2 = self.roi
            inside[y1:y2 + 1, x1:x2 + 1] = True
        outside = ~inside
        bg = float(np.median(f[outside])) if outside.any() else float(np.median(f))   # 배경 = 바깥 중앙값

        # 과열 픽셀 : 가운데(ROI)에서 배경보다 delta_warn(10°C) 이상 뜨거운 곳.
        # 절대온도 조건은 --warn 0 이면 끔 (--warn 45 처럼 주면 어디서든 그 온도 이상도 과열)
        warn_mask = (f >= a.warn) if a.warn > 0 else np.zeros(f.shape, bool)
        warn_mask |= inside & (f - bg >= a.delta_warn)
        # 화재 픽셀 : 어디서든 70°C 이상  (+ --delta-fire 를 주면 가운데는 배경보다 그만큼 이상도)
        fire_mask = f >= a.fire
        if a.delta_fire > 0:
            fire_mask |= inside & (f - bg >= a.delta_fire)

        mx = float(f.max())                                     # 화면 전체 최고온도
        in_max = float(f[inside].max()) if inside.any() else mx
        delta = in_max - bg                                     # 가운데 최고온도 − 배경
        self.hist.append((now, mx))
        # 실제 장수가 --hz 보다 적어도 상승 속도는 최근 rise_window 초만 본다
        while len(self.hist) > 2 and now - self.hist[0][0] > a.rise_window:
            self.hist.popleft()
        t0, m0 = self.hist[0]
        rise = (mx - m0) / (now - t0) if now > t0 else 0.0

        # 가장 큰 화재 픽셀 덩어리 (흩어진 잡음이 아니라 붙어 있는 영역인지)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(fire_mask.astype(np.uint8), connectivity=8)
        blob = int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0

        # 화면에 그릴 박스 : 과열 픽셀 덩어리마다 하나 (화재 픽셀이 있으면 빨강)
        # (화재 픽셀도 포함: 절대온도 과열 조건을 꺼도 ROI 밖의 불꽃에 박스가 그려지도록)
        wn, wlab, wstats, _ = cv2.connectedComponentsWithStats((warn_mask | fire_mask).astype(np.uint8), connectivity=8)
        boxes = []
        for i in range(1, wn):
            bx, by, bw, bh, _ = (int(v) for v in wstats[i])
            comp = wlab == i
            boxes.append({"xywh": [bx, by, bw, bh],
                          "level": "fire" if (fire_mask & comp).any() else "warn",
                          "zone": "inside" if (inside & comp).any() else "outside",
                          "max": round(float(f[comp].max()), 1)})

        self.streak = self.streak + 1 if blob >= a.min_pixels else 0
        if self.streak >= a.hold:
            state = "FIRE_SUSPECT"
        elif warn_mask.any() or (a.rise > 0 and rise >= a.rise and mx >= a.rise_min):   # 상승 속도 조건은 --rise 0 이면 끔
            state = "OVERHEAT"
        else:
            state = "NORMAL"
        if self.confirm_sec > 0:
            state = self.confirm_rise(state, now)
        y, x = np.unravel_index(int(f.argmax()), f.shape)
        return state, {"max_temp": round(mx, 1), "mean_temp": round(float(f.mean()), 1),
                       "roi_max": round(in_max, 1), "bg_temp": round(bg, 1), "delta": round(delta, 1),
                       "rise_c_per_s": round(rise, 2),
                       "hot_pixels": int(fire_mask.sum()), "warn_pixels": int(warn_mask.sum()),
                       "hot_blob": blob, "hotspot": [int(x), int(y)],
                       "roi": list(self.roi) if self.roi else None, "boxes": boxes}

    def confirm_rise(self, raw, now):
        """단계는 그 조건이 confirm_sec 초 동안 끊김 없이 이어져야 올린다. 내려가는 것은 바로 반영."""
        if self.last_now is not None and now - self.last_now > self.max_gap:
            self.since = dict.fromkeys(self.since)
        self.last_now = now
        met = {"OVERHEAT": raw != "NORMAL", "FIRE_SUSPECT": raw == "FIRE_SUSPECT"}
        state = "NORMAL"
        for name, ok in met.items():                            # 낮은 단계부터
            if not ok:
                self.since[name] = None
                continue
            if self.since[name] is None:
                self.since[name] = now
            if now - self.since[name] >= self.confirm_sec:
                state = name
        return state


class FireConfirm:
    """열 조건(화재 의심)일 때 RGB 확인 결과를 최근 window번 모아, min_hits번 이상이면 화재로 확정.
      - 한 번만 본 것(오탐)으로는 확정하지 않음
      - 확정 뒤에는 열 조건이 유지되는 동안 화재 유지 → RGB가 한두 프레임 놓쳐도 상태가 흔들리지 않음 (히스테리시스)
      - 열 조건이 풀리면 기록을 지우고 처음부터 다시 셈
    """

    def __init__(self, window, min_hits):
        self.hist = deque(maxlen=window)
        self.min_hits = min_hits
        self.confirmed = False

    def need_rgb(self, thermal_state):
        return thermal_state == "FIRE_SUSPECT" and not self.confirmed

    def update(self, thermal_state, rgb_seen=None):
        if thermal_state != "FIRE_SUSPECT":
            self.hist.clear()
            self.confirmed = False
            return thermal_state
        if self.confirmed:
            return "FIRE"
        if rgb_seen is not None:
            self.hist.append(bool(rgb_seen))
        if sum(self.hist) >= self.min_hits:
            self.confirmed = True
            return "FIRE"
        return "FIRE_SUSPECT"


def heatmap(f, info, state, scale=20):
    """32x24 온도 → 크게 키운 컬러 히트맵 + 최고 온도 위치 표시 (사람이 보기 쉽게)."""
    lo, hi = 20.0, max(60.0, float(f.max()))
    img = np.clip((f - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    img = cv2.applyColorMap(cv2.resize(img, (W * scale, H * scale), interpolation=cv2.INTER_CUBIC),
                            cv2.COLORMAP_INFERNO)
    x, y = info["hotspot"]
    cv2.circle(img, (x * scale + scale // 2, y * scale + scale // 2), 12, (255, 255, 255), 2)
    if info.get("roi"):
        x1, y1, x2, y2 = info["roi"]
        cv2.rectangle(img, (x1 * scale, y1 * scale), ((x2 + 1) * scale - 1, (y2 + 1) * scale - 1),
                      (0, 255, 255), 2)                         # 노란 사각형 = ROI
    for b in info.get("boxes", []):                         # 주황 = 과열 덩어리, 빨강 = 화재 기준 덩어리
        bx, by, bw, bh = b["xywh"]
        color = (0, 0, 255) if b["level"] == "fire" else (0, 165, 255)
        p1, p2 = (bx * scale, by * scale), ((bx + bw) * scale - 1, (by + bh) * scale - 1)
        cv2.rectangle(img, p1, p2, color, 3)
        cv2.putText(img, f"{b['max']:.0f}C", (p1[0] + 3, max(p1[1] - 6, 46)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    txt = (f"{state}  max {info['max_temp']:.1f}C  d{info['delta']:+.1f}C  "
           f"hot {info['hot_pixels']}px  rise {info['rise_c_per_s']:+.1f}C/s")
    cv2.putText(img, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return img


# ───────────────────────── 웹으로 영상 보기 (선택) ─────────────────────────

class Feed:
    """가장 최근 히트맵 JPEG 한 장을 보관하고, 새 장이 오면 보는 사람에게 알린다."""

    def __init__(self):
        self.cond = threading.Condition()
        self.jpeg, self.seq = None, 0

    def publish(self, img):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self.cond:
                self.jpeg, self.seq = buf.tobytes(), self.seq + 1
                self.cond.notify_all()

    def wait(self, last):
        with self.cond:
            self.cond.wait_for(lambda: self.seq > last, timeout=5)
            return self.seq, self.jpeg


def start_web(feed, port):
    """127.0.0.1 에만 연다 → PC에서는 SSH 터널(-L)로만 볼 수 있음 (같은 와이파이의 남이 못 봄)."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):                       # 접속 기록으로 터미널이 지저분해지지 않게
            pass

        def do_GET(self):
            if self.path == "/":
                page = ('<!doctype html><meta charset="utf-8"><title>열화상</title>'
                        '<body style="background:#111;margin:0">'
                        '<img src="/thermal.mjpg" style="width:100%;max-width:960px">').encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
            elif self.path == "/thermal.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                seq = 0
                try:
                    while True:
                        seq, jpg = feed.wait(seq)
                        if jpg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return                                      # 탭을 닫아도 감시는 계속
            else:
                self.send_error(404)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"웹 영상 http://127.0.0.1:{port}/  (PC에서는 ssh -L {port}:127.0.0.1:{port} 로 접속 후 열기)")


# ───────────────────────── main ─────────────────────────

def focal(n, fov):
    return n / (2 * math.tan(math.radians(fov)/2))


def intrinsics(a):
    th,tv = (55,35) if a.thermal=='D55' else (110,75)
    defaults = [focal(a.width,a.rgb_hfov),focal(a.height,a.rgb_vfov),(a.width-1)/2,(a.height-1)/2,focal(32,th),focal(24,tv),15.5,11.5]
    names = ['fx_r','fy_r','cx_r','cy_r','fx_t','fy_t','cx_t','cy_t']
    return tuple(getattr(a,n) if getattr(a,n) is not None else d for n,d in zip(names,defaults))


def project(u,v,a,K):
    fxr,fyr,cxr,cyr,fxt,fyt,cxt,cyt = K
    # Baseline is RGB optical center relative to thermal, in aligned axes.
    return (fxr*((u-cxt)/fxt-a.baseline_x_mm/(1000*a.depth_m))+cxr+a.offset_x,
            fyr*((v-cyt)/fyt-a.baseline_y_mm/(1000*a.depth_m))+cyr+a.offset_y)


def match_view(img,a,K):
    """RGB 화면을 열화상 화면과 같은 시야·같은 좌표로 다시 그린다 (보여주기 전용, 인식은 원본으로 한다).
    열화상 화면의 (px, py)는 열화상 좌표 u = (px+0.5)*32/너비 - 0.5 이고, project()로 RGB 위치를 구한다."""
    sx,sy=32/a.width,24/a.height
    x0,y0=project(.5*sx-.5,.5*sy-.5,a,K)
    x1,y1=project(1.5*sx-.5,1.5*sy-.5,a,K)
    M=np.float32([[x1-x0,0,x0],[0,y1-y0,y0]])
    return cv2.warpAffine(img,M,(a.width,a.height),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)


def zone_mask(regions,a):
    mask=np.zeros((a.height,a.width),np.uint8)
    for *_,u,v,rx,ry in regions:
        if a.shape=='rect':
            cv2.rectangle(mask,(math.floor(u-rx),math.floor(v-ry)),(math.ceil(u+rx),math.ceil(v+ry)),1,-1)
        else: cv2.ellipse(mask,(round(u),round(v)),(max(1,round(rx)),max(1,round(ry))),0,0,360,1,-1)
    return mask


def person_judge(box,mask,integral,threshold):
    h,w=mask.shape
    x1,y1,x2,y2=box
    left=max(0,min(w,math.floor(x1))); right=max(0,min(w,math.ceil(x2)))
    top=max(0,min(h,math.floor(y1))); bottom=max(0,min(h,math.ceil(y2)))
    area=max(0,right-left)*max(0,bottom-top)
    inter=int(integral[bottom,right])-int(integral[top,right])-int(integral[bottom,left])+int(integral[top,left]) if area else 0
    ratio=inter/area if area else 0.
    px,py=round((x1+x2)/2),round(y2)
    # A box touching the frame edge has its last visible pixel at h-1.
    px=min(w-1,max(0,px)); py=min(h-1,max(0,py))
    return ratio, ratio>=threshold, bool(area and mask[py,px]), (px,py)


class Dwell:
    def __init__(self,duration,max_gap): self.duration=duration; self.max_gap=max_gap; self.state={}
    def update(self,tid,mode,inside,now):
        key=(tid,mode)
        if not inside:
            self.state.pop(key,None); return 0.,False
        start,last=self.state.get(key,(now,now))
        if now-last>self.max_gap: start=now
        self.state[key]=(start,now)
        elapsed=now-start
        return elapsed,elapsed>=self.duration
    def prune(self,ids):
        for key in list(self.state):
            if key[0] not in ids: del self.state[key]


class WebPreview:
    def __init__(self, port, fps, host):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        self.cv=threading.Condition(); self.pending=None; self.jpeg=None; self.raw_jpeg=None; self.seq=0; self.closed=False
        self.period=1/fps; self.last=0.
        owner=self
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path in ('/','/camera'):
                    data=(owner.html if self.path=='/' else owner.camera_html).encode('utf-8')
                    self.send_response(200); self.send_header('Content-Type','text/html; charset=utf-8'); self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
                elif self.path in ('/stream.mjpg','/video.mjpg'):
                    attr='jpeg' if self.path=='/stream.mjpg' else 'raw_jpeg'
                    self.send_response(200); self.send_header('Content-Type','multipart/x-mixed-replace; boundary=frame'); self.send_header('Cache-Control','no-store'); self.end_headers()
                    seq=-1
                    try:
                        self.connection.settimeout(5)
                        while True:
                            with owner.cv:
                                owner.cv.wait_for(lambda: owner.closed or (getattr(owner,attr) is not None and owner.seq != seq),timeout=5)
                                if owner.closed: break
                                if getattr(owner,attr) is None or owner.seq==seq: continue
                                data=getattr(owner,attr); seq=owner.seq
                            self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(data)).encode()+b'\r\n\r\n'+data+b'\r\n')
                    except (OSError, ConnectionError): pass
                else: self.send_error(404)
            def log_message(self,*args): pass
        self.server=ThreadingHTTPServer((host,port),Handler)
        self.server.daemon_threads=True
        self.http=threading.Thread(target=self.server.serve_forever,daemon=True); self.http.start()
        self.worker=threading.Thread(target=self.encode_loop,daemon=True); self.worker.start()
        print(f'Web preview: http://<Pi-IP>:{port}',flush=True)
    html="""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Thermal RGB Fusion</title><style>body{background:#111827;color:#f3f4f6;font:16px system-ui;margin:24px}main{max-width:1000px;margin:auto}img{width:100%;height:auto;border:1px solid #475569;border-radius:8px}p{color:#cbd5e1}</style><main><h1>Thermal / RGB Fusion</h1><p>왼쪽: 열화상 및 고온 영역 · 오른쪽: RGB 및 변환된 위험구역</p><img src="/stream.mjpg" alt="Live camera stream"><p><a href="/camera" style="color:#93c5fd">RGB 카메라만 크게 보기</a> · 연결이 끊기면 브라우저를 새로고침하세요.</p></main></html>"""
    camera_html="""<!doctype html><html lang="ko"><meta charset="utf-8"><title>Pi 카메라</title><body style="background:#111;margin:0"><img src="/video.mjpg" style="width:100%;max-width:1280px" alt="RGB camera"></html>"""
    def publish(self, rgb, thermal, raw=None):
        now=time.monotonic()
        if now-self.last<self.period: return
        self.last=now
        with self.cv:
            self.pending=(rgb.copy(),thermal.copy(),None if raw is None else raw.copy()); self.cv.notify_all()
    def encode_loop(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda:self.closed or self.pending is not None)
                if self.closed: return
                rgb,thermal,raw=self.pending; self.pending=None
            h=rgb.shape[0]; thermal=cv2.resize(thermal,(round(h*4/3),h),interpolation=cv2.INTER_NEAREST)
            joined=np.hstack((thermal,rgb))
            ok,buf=cv2.imencode('.jpg',joined,[cv2.IMWRITE_JPEG_QUALITY,75])
            raw_buf=None
            if raw is not None:
                raw_ok,b=cv2.imencode('.jpg',raw,[cv2.IMWRITE_JPEG_QUALITY,80])
                if raw_ok: raw_buf=b.tobytes()
            if ok:
                with self.cv:
                    self.jpeg=buf.tobytes()
                    if raw_buf is not None: self.raw_jpeg=raw_buf
                    self.seq+=1; self.cv.notify_all()
    def close(self):
        with self.cv: self.closed=True; self.cv.notify_all()
        self.server.shutdown(); self.server.server_close(); self.worker.join(timeout=2)



# ── RGB person fusion extension (original thermal state is authoritative) ──
def oriented_info(f, info, a):
    """Only display/projection is flipped; original thermal ROI and MQTT coordinates stay raw."""
    g = f[:, ::-1] if a.flip_x else f
    if a.flip_y: g = g[::-1, :]
    q = dict(info)
    def point(x,y): return (31-x if a.flip_x else x, 23-y if a.flip_y else y)
    def rect(x,y,w,h):
        x0,y0=point(x,y); x1,y1=point(x+w-1,y+h-1)
        return [min(x0,x1),min(y0,y1),w,h]
    q['hotspot'] = point(*info['hotspot'])
    q['boxes'] = [dict(b,xywh=rect(*b['xywh'])) for b in info['boxes']]
    if info['roi'] is not None:
        x,y,x2,y2=info['roi']; x,y,w,h=rect(x,y,x2-x+1,y2-y+1)
        q['roi']=[x,y,x+w-1,y+h-1]
    return np.ascontiguousarray(g),q


def projected_regions(info, state, a, K):
    if state == 'NORMAL': return []
    regions=[]
    for b in info['boxes']:
        if a.danger_roi_only and b['zone'] != 'inside': continue
        x,y,w,h=b['xywh']; u=x+(w-1)/2; v=y+(h-1)/2
        ur,vr=project(u,v,a,K)
        rx=max(a.min_radius,abs(K[0]/K[4])*w*a.scale/2)
        ry=max(a.min_radius,abs(K[1]/K[5])*h*a.scale/2)
        if ur+rx<0 or vr+ry<0 or ur-rx>=a.width or vr-ry>=a.height: continue
        regions.append((x,y,w,h,u,v,ur,vr,rx,ry))
    return regions


VOICE_REQUEST = threading.Event()      # 음성 요청이 있으면 켜고, ArduinoLink 가 'V' 를 보낸 뒤 끈다
VOICE_ASKED_AT = [0.0]
VOICE_KEEP_SEC = 3.0                   # 아두이노가 없어서 이 시간 안에 못 보낸 요청은 버린다


def request_voice(reason):
    """아두이노에 음성 재생을 한 번 요청한다 (재생 중이면 아두이노가 무시)."""
    VOICE_ASKED_AT[0] = time.monotonic()
    VOICE_REQUEST.set()
    print(f"[voice] 음성 요청: {reason}", flush=True)


class IntrusionVoice:
    """사람이 위험구역에 들어오는 순간 음성을 요청한다. (상태 2 진입 때의 요청은 Equipment 가 한다)"""

    def __init__(self):
        self.active = False

    def update(self, valid, alarm):
        if not valid:
            return
        entered = alarm and not self.active
        self.active = alarm
        if entered:
            request_voice("사람이 위험구역에 들어옴")

    def close(self):
        pass


class PersonFusion(threading.Thread):
    def __init__(self,a,client,web):
        super().__init__(daemon=True)
        self.a=a; self.client=client; self.web=web; self.K=intrinsics(a)
        self.lock=threading.Lock(); self.stop_event=threading.Event(); self.latest=None; self.frame=None
        self.error=None; self.last_pub=0.; self.last_key=None
    def update_thermal(self,f,info,state):
        g,q=oriented_info(f,info,self.a)
        with self.lock: self.latest=(time.monotonic(),g,q,state)
    def grab(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()
    def publish_person(self, payload):
        now=time.monotonic(); key=(payload['valid'],payload['alarm'],payload['overlap_alarm'],payload['footpoint_alarm'])
        if now-self.last_pub>=self.a.pub_every or key!=self.last_key:
            if self.client: self.client.publish('safety/site/person_danger',json.dumps(payload,ensure_ascii=False))
            print('[person]',json.dumps(payload,ensure_ascii=False),flush=True)
            self.last_pub=now; self.last_key=key
    def run(self):
        a=self.a; cam=None; cap=None; model=None
        voice = IntrusionVoice()
        dwell=Dwell(a.duration,a.max_gap); prev=time.monotonic()
        try:
            if not a.thermal_only:
                try:
                    from ultralytics import YOLO
                    model=YOLO(a.model,task='detect')
                    names=model.names
                    if names.get(a.person_id) != 'person': raise ValueError(f'person-id {a.person_id} mismatch: {names}')
                except Exception as e:          # 사람 인식이 안 돼도 화면은 계속 보여 준다
                    model=None
                    print(f'[AI] 사람 인식을 켜지 못했습니다 (화면은 계속): {type(e).__name__}: {e}',flush=True)
            try:
                if a.rgb_source=='picam':
                    from picamera2 import Picamera2
                    cam=Picamera2(); cam.configure(cam.create_video_configuration(main={'size':(a.width,a.height),'format':'RGB888'},buffer_count=4)); cam.start()
                    grab=cam.capture_array
                else:
                    cap=cv2.VideoCapture(int(a.rgb_source) if a.rgb_source.isdigit() else a.rgb_source)
                    if not cap.isOpened(): raise RuntimeError('RGB camera open failed')
                    grab=lambda: cap.read()[1]
            except Exception as e:                  # 카메라가 없어도 열화상 화면은 계속 보여 준다
                print(f'[RGB] 카메라를 열지 못해 열화상만 표시합니다: {type(e).__name__}: {e}',flush=True)
                if cam is not None:
                    try: cam.close()
                    except Exception: pass
                cam=None; model=None                # 카메라가 없으면 사람 인식도 끔
                blank=np.zeros((a.height,a.width,3),np.uint8)
                cv2.putText(blank,'NO RGB CAMERA',(a.width//2-120,a.height//2),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
                def grab():
                    time.sleep(0.2)
                    return blank.copy()
            while not self.stop_event.is_set():
                frame=grab()
                if frame is None: raise RuntimeError('RGB frame missing')
                if frame.shape[:2]!=(a.height,a.width): frame=cv2.resize(frame,(a.width,a.height))
                if a.rgb_flip: frame=cv2.rotate(frame,cv2.ROTATE_180)
                with self.lock: self.frame=frame.copy()
                detections=[]
                if model is not None:
                    try:
                        b=model.track(frame,persist=True,tracker='bytetrack.yaml',classes=[a.person_id],imgsz=a.imgs,conf=a.conf,device='cpu',verbose=False)[0].boxes
                        if b is not None and len(b):
                            ids=b.id.int().cpu().tolist() if b.id is not None else [None]*len(b)
                            detections=list(zip(b.xyxy.cpu().numpy(),ids))
                    except Exception as e:      # 인식 중 오류(라이브러리 누락 등)가 나면 인식만 끈다
                        model=None; detections=[]
                        print(f'[AI] 사람 인식 중 오류, 인식만 끕니다: {type(e).__name__}: {e}',flush=True)
                now=time.monotonic(); fps=1/max(now-prev,1e-6); prev=now
                with self.lock: latest=self.latest
                valid=latest is not None and now-latest[0]<=a.thermal_stale
                state=latest[3] if valid else 'THERMAL_STALE'
                regions=projected_regions(latest[2],state,a,self.K) if valid else []
                mask=zone_mask(regions,a); integral=cv2.integral(mask); display=frame.copy()
                selected=mask.astype(bool)
                if selected.any(): display[selected]=(display[selected]*.72+np.array([0,0,255])*.28).astype(np.uint8)
                contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(display,contours,-1,(0,0,255),2)
                if valid and latest[2]['roi'] is not None:
                    x,y,x2,y2=latest[2]['roi']; pts=np.array([project(u,v,a,self.K) for u,v in [(x-.5,y-.5),(x2+.5,y-.5),(x2+.5,y2+.5),(x-.5,y2+.5)]],np.int32)
                    cv2.polylines(display,[pts],True,(0,255,255),2)
                for *_,u,v,rx,ry in regions:
                    if 0<=u<a.width and 0<=v<a.height: cv2.circle(display,(round(u),round(v)),4,(0,255,255),-1)
                seen=set(); ao=af=ab=False; persons=[]
                for box,tid in detections:
                    ratio,io,ip,foot=person_judge(box,mask,integral,a.overlap)
                    to=tf=0.; o=f=False
                    if tid is not None:
                        seen.add(tid)
                        if a.mode!='footpoint': to,o=dwell.update(tid,'overlap',valid and io,now)
                        if a.mode!='overlap': tf,f=dwell.update(tid,'footpoint',valid and ip,now)
                    ao|=o; af|=f; ab|=o and f
                    entered=(io and a.mode!='footpoint') or (ip and a.mode!='overlap')
                    color=(0,0,255) if o or f else (0,220,255) if entered else (0,255,0)
                    x1,y1,x2,y2=map(int,box); cv2.rectangle(display,(x1,y1),(x2,y2),color,2); cv2.circle(display,foot,4,color,-1)
                    label=f'Person {tid if tid is not None else "?"}'
                    if a.mode!='footpoint': label+=f' O:{ratio:.0%}/{to:.1f}s'
                    if a.mode!='overlap': label+=f' F:{int(ip)}/{tf:.1f}s'
                    if o or f: label+=' DANGER'
                    cv2.putText(display,label,(max(0,x1),max(40,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
                    persons.append({'id':tid,'bbox':[x1,y1,x2,y2],'overlap':round(ratio,3),'footpoint_inside':ip,'overlap_sec':round(to,2),'footpoint_sec':round(tf,2)})
                dwell.prune(seen)
                alarm=bool(valid and (ao if a.mode=='overlap' else af if a.mode=='footpoint' else {'overlap':ao,'footpoint':af,'either':ao or af,'both':ab}[a.alarm_mode]))
                payload={'valid':valid and model is not None,'alarm':alarm,'overlap_alarm':ao,'footpoint_alarm':af,'thermal_state':state,'persons':persons}
                voice.update(payload["valid"], alarm)
                self.publish_person(payload)
                if a.match_view: display=match_view(display,a,self.K)
                cv2.putText(display,f'{state} | {"PERSON DANGER" if alarm else "PERSON MONITOR"} | {fps:.1f} FPS',(8,22),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,0,255) if alarm or not valid else (0,255,0),2)
                if self.web and now-self.web.last>=self.web.period:
                    if valid:
                        preview=heatmap(latest[1],latest[2],state)
                        for x,y,w,h,u,v,*_ in regions: cv2.circle(preview,(round((u+.5)*20),round((v+.5)*20)),5,(255,255,255),-1)
                    else:
                        preview=np.zeros((480,640,3),np.uint8); cv2.putText(preview,'THERMAL WAIT / STALE',(10,50),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,255),2)
                    self.web.publish(display,preview,frame)
        except Exception as e:
            self.error=str(e); print('[RGB ERROR]',self.error,flush=True)
            if self.web:
                err=np.zeros((a.height,a.width,3),np.uint8); cv2.putText(err,'RGB ERROR - check terminal',(10,50),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,255),2)
                self.web.last=0.; self.web.publish(err,err)
        finally:
            voice.close()
            self.publish_person({'valid':False,'alarm':False,'overlap_alarm':False,'footpoint_alarm':False,'thermal_state':'UNKNOWN','persons':[],'error':self.error})
            if cam is not None: cam.stop(); cam.close()
            if cap is not None: cap.release()


def stop_conflicts(use_gpio):
    """카메라 · 센서 · 8081 포트(use_gpio 면 장치 핀까지)를 잡고 있는 이전 프로그램을 끈다"""
    if not shutil.which("pgrep"):
        return
    pattern = r"^[^ ]*python[0-9.]* ([^ ]* )*[^ ]*(new_match|safety_all|pi_camera_web|thermal_check|thermal_rgb_fusion)[^ /]*\.py"
    if use_gpio:
        pattern += r"|^[^ ]*pi_equipment[a-z_]*( |$)"

    def others():
        r = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
        return [int(p) for p in r.stdout.split() if int(p) not in (os.getpid(), os.getppid())]

    if not others():
        return
    print(f"이전에 켠 프로그램 {len(others())}개를 끕니다", flush=True)
    for sig in (signal.SIGTERM, signal.SIGKILL):          # 먼저 정상 종료(장치 끄기) 기회를 준다
        for pid in others():
            try:
                os.kill(pid, sig)
            except OSError as e:
                print(f"  {pid}번을 끄지 못함: {e}  ->  sudo kill -9 {pid}", flush=True)
        time.sleep(1.5)


def check_port(host, port):
    """웹 화면 포트가 이미 쓰이고 있으면 누가 쓰는지 알려 주고 끝낸다"""
    s = socket.socket()
    try:
        if os.name != "nt":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, port))
    except OSError as e:
        print(f"{port} 포트를 이미 다른 프로그램이 쓰고 있습니다: {e}", flush=True)
        if shutil.which("ss"):
            r = subprocess.run(["ss", "-ltnp"], capture_output=True, text=True)
            print("\n".join(line for line in r.stdout.splitlines() if f":{port} " in line), flush=True)
        sys.exit(f"확인: sudo ss -ltnp | grep {port}    끄기: sudo fuser -k -9 {port}/tcp    또는 --web {port + 2}")
    finally:
        s.close()


def camera_only(a):
    """pi_camera_web.py 대신: 열화상 · 사람 인식 없이 RGB 카메라만 브라우저로"""
    port = a.web or 8081
    web = WebPreview(port, 15., a.web_host)
    print(f"RGB 카메라 화면 http://127.0.0.1:{port}/camera   (종료: Ctrl+C)", flush=True)
    cam = cap = None
    try:
        if a.rgb_source == 'picam':
            from picamera2 import Picamera2
            cam = Picamera2()
            cam.configure(cam.create_video_configuration(main={'size': (a.width, a.height), 'format': 'RGB888'}))
            cam.start()
            grab = cam.capture_array
        else:
            cap = cv2.VideoCapture(int(a.rgb_source) if a.rgb_source.isdigit() else a.rgb_source)
            if not cap.isOpened():
                raise RuntimeError('RGB camera open failed')
            grab = lambda: cap.read()[1]
        blank = np.zeros((480, 640, 3), np.uint8)
        cv2.putText(blank, 'CAMERA ONLY', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, .8, (200, 200, 200), 2)
        t0 = time.time()
        while not a.seconds or time.time() - t0 < a.seconds:
            frame = grab()
            if frame is None:
                raise RuntimeError('RGB frame missing')
            if frame.shape[:2] != (a.height, a.width):
                frame = cv2.resize(frame, (a.width, a.height))
            if a.rgb_flip:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            web.publish(frame, blank, frame)
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        web.close()
        if cam is not None:
            cam.stop(); cam.close()
        if cap is not None:
            cap.release()


# ───────────────────────── 장치: LED · 부저(Pi 핀) + 모터(USB 아두이노) ─────────────────────────

GREEN_GPIO, RED_GPIO, BUZZER_GPIO = 22, 27, 23                     # BCM (물리 15, 13, 16번)
STATE_NONE, STATE_GREEN, STATE_YELLOW, STATE_RED = -1, 0, 1, 2
RELEASE_SEC = 5.0      # 낮은 상태의 판정이 이 시간 이어져야 상태를 내린다
STALE_SEC = 10.0       # 판정이 이 시간 없으면 모두 끈다 (상태 2 래치 중에는 끄지 않고 상태 2 유지)
REARM_SEC = 3.0        # 해제(RUN) 뒤 열화상이 이 시간 동안 계속 상태 2 조건이 아니어야 다시 상태 2 로 올라갈 수 있다
LATCH_FILE = Path.home() / ".new_match4_latch"      # 상태 2 고정 기록 (RUN 으로 풀면 지워짐)
CMD_TOPIC = "safety/equipment/cmd"     # 브로커 -> Pi 명령: {"cmd": "RUN"} 해제

# 상태별 출력표: 동작을 바꾸려면 이 표만 고치면 된다
#             color     뜻           글자색          녹색 빨강 부저 모터
OUTPUTS = {STATE_NONE:   ("off",    "신호 없음", "\033[0m",    0, 0, 0, 0),
           STATE_GREEN:  ("green",  "정상",      "\033[1;32m", 1, 0, 0, 1),
           STATE_YELLOW: ("yellow", "화재 경보", "\033[1;33m", 0, 1, 0, 1),
           STATE_RED:    ("red",    "화재 확정", "\033[1;31m", 0, 1, 1, 0)}


def to_state(text):
    if text == "NORMAL":
        return STATE_GREEN
    if text in ("FIRE_SUSPECT", "FIRE"):
        return STATE_RED
    return STATE_YELLOW          # OVERHEAT 와 알 수 없는 판정은 화재 경보


class ArduinoLink:
    """USB로 꽂은 아두이노에 신호를 보낸다: 'M' = 모터 동작, 'S' = 정지 (0.5초마다), 'V' = 음성 1회"""
    def __init__(self, port):
        self.port = port                      # 'auto' 면 USB 시리얼 장치를 찾아서 사용, 'none' 이면 끔
        self.fd = None
        self.want = 0
        self.ready_at = self.next_send = self.next_open = 0.0
        self.told = False
        self.lock = threading.RLock()

    def find(self):
        if self.port != "auto":
            return self.port
        found = sorted(str(p) for pat in ("ttyACM*", "ttyUSB*") for p in Path("/dev").glob(pat))
        return found[0] if found else None

    def open(self, now):
        self.next_open = now + 2.0
        name = self.find()
        try:
            if name is None:
                raise OSError("USB 시리얼 장치 없음")
            import termios
            fd = os.open(name, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
            try:
                cc = termios.tcgetattr(fd)[6]
                termios.tcsetattr(fd, termios.TCSANOW,
                                  [0, 0, termios.CS8 | termios.CREAD | termios.CLOCAL, 0,
                                   termios.B115200, termios.B115200, cc])
            except Exception:
                os.close(fd)
                raise
        except Exception as e:
            if not self.told:
                print(f"[아두이노] 연결 안 됨: {e} (계속 다시 찾습니다)", flush=True)
                self.told = True
            return
        self.fd, self.told = fd, False
        self.buf, self.board = b"", None
        self.ready_at = now + 2.5             # 포트를 열면 보드가 다시 시작하므로 잠시 기다린다
        self.next_send = 0.0
        print(f"[아두이노] 연결됨: {name}", flush=True)

    def send(self, motor):
        with self.lock:
            if motor != self.want:
                self.want, self.next_send = motor, 0.0
            self.tick()

    def tick(self):
        if self.port == "none":
            return
        with self.lock:
            now = time.monotonic()
            if self.fd is None:
                if now >= self.next_open:
                    self.open(now)
                return
            if now < self.ready_at:
                return
            if VOICE_REQUEST.is_set() and now - VOICE_ASKED_AT[0] > VOICE_KEEP_SEC:
                VOICE_REQUEST.clear()
                print("[voice] 아두이노에 보내지 못해 이번 음성은 건너뜁니다", flush=True)
            if VOICE_REQUEST.is_set():
                try:
                    os.write(self.fd, b"V")
                    VOICE_REQUEST.clear()
                    print("[voice] 아두이노에 재생 요청", flush=True)
                    self.next_send = 0.0              # 바로 아래에서 응답까지 읽는다
                except BlockingIOError:
                    pass
                except OSError as e:
                    print(f"[아두이노] 연결 끊김: {e}", flush=True)
                    self.close()
                    return
            if now < self.next_send:
                return
            try:
                os.write(self.fd, b"M" if self.want else b"S")
                self.next_send = now + 0.5
            except BlockingIOError:
                pass
            except OSError as e:
                print(f"[아두이노] 연결 끊김: {e}", flush=True)
                self.close()
                return
            try:                              # 보드가 보내는 글을 읽어 실제 상태를 확인한다
                self.report(os.read(self.fd, 4096))
            except OSError:
                pass

    def report(self, data):
        """보드의 'motor ON / OFF' 응답이 바뀌면 화면에 보여 준다 (파이의 명령이 도착했는지 확인용)"""
        *lines, self.buf = (self.buf + data).split(b"\n")
        self.buf = self.buf[-200:]
        for line in lines:
            for word in ("voice START", "voice END", "voice ERROR"):
                if word.encode() in line:
                    print(f"[아두이노 응답] {word}", flush=True)
            for word in ("motor ON", "motor OFF"):
                if word.encode() in line and word != self.board:
                    self.board = word
                    print(f"[아두이노 응답] {word}", flush=True)

    def close(self):
        with self.lock:
            if self.fd is not None:
                try:
                    os.close(self.fd)
                except OSError:
                    pass
                self.fd = None


class Equipment(threading.Thread):
    def __init__(self, client, arduino="none"):
        super().__init__(daemon=True)
        self.client = client
        self.arduino = ArduinoLink(arduino)
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.received, self.last_msg, self.lower_since, self.last_text = STATE_GREEN, None, None, ""
        self.shown, self.motor_on = STATE_NONE, 0
        # True 면 상태 2 를 붙잡고 있음 (브로커의 RUN 으로만 풀림).
        # 파일로 남겨 두므로 프로그램을 다시 실행해도 해제 전까지는 상태 2 로 시작한다.
        self.latched = LATCH_FILE.exists()
        if self.latched:
            print(f"[래치] 이전에 상태 2 로 고정된 채 종료됨 -> 상태 2 로 시작 ({LATCH_FILE}). 설비 해제(RUN)가 올 때까지 유지", flush=True)
        self.rearm = False            # 해제 직후: 열화상이 한동안 상태 2 조건이 아닐 때까지 상태 2 로 못 올라감
        self.rearm_since = None
        self.release_now = False      # 해제 직후 한 번은 내림 대기 없이 바로 현재 판정으로
        self.real = shutil.which("pinctrl") is not None
        if not self.real:
            print("[장치] pinctrl 없음: 실제 핀은 움직이지 않고 화면에만 표시", flush=True)
        self.all_off()

    def set_pin(self, gpio, on):
        if not self.real:
            return
        r = subprocess.run(["pinctrl", "set", str(gpio), "op", "dh" if on else "dl"])
        if r.returncode:
            print(f"[장치] GPIO{gpio} 설정 실패", flush=True)

    def set_outputs(self, state):
        _, _, _, green, red, buzzer, motor = OUTPUTS[state]
        self.set_pin(GREEN_GPIO, green)
        self.set_pin(RED_GPIO, red)
        self.set_pin(BUZZER_GPIO, buzzer)
        self.arduino.send(motor)

    def all_off(self):
        with self.lock:
            self.set_outputs(STATE_NONE)
            self.shown, self.motor_on = STATE_NONE, 0

    def publish(self, topic, payload):
        if not self.client:
            return
        msg = json.dumps(payload)
        self.client.publish(topic, msg)
        print(f"[송신] {topic} {msg}", flush=True)

    def send_stage(self, state):
        color, _, _, green, red, buzzer, motor = OUTPUTS[state]
        self.publish("safety/equipment/stage",
                     {"state": state, "color": color, "green_led": bool(green), "red_led": bool(red),
                      "buzzer": bool(buzzer), "motor": "running" if motor else "stopped",
                      "latched": self.latched})

    def send_motor_status(self, on):
        self.publish("safety/equipment/status", {"motor": "running" if on else "stopped"})

    def receive(self, text):
        """열화상 판정이 나올 때마다 호출 (C 의 on_message)"""
        with self.lock:
            now = time.monotonic()
            self.last_msg = now
            self.received = to_state(text)
            if self.rearm:                           # 해제 직후: 상태 2 조건이 3초 이어서 사라질 때까지 상태 2 금지
                if self.received == STATE_RED:
                    self.received = STATE_YELLOW
                    self.rearm_since = None
                else:
                    if self.rearm_since is None:
                        self.rearm_since = now
                    if now - self.rearm_since >= REARM_SEC:
                        self.rearm, self.rearm_since = False, None
                        print("[래치] 해제 대기 끝: 이제 상태 2 조건이 되면 다시 상태 2 로 올라감", flush=True)
            elif self.received == STATE_RED and not self.latched:
                self.latched = True
                self.save_latch(True)
                print("[래치] 상태 2 고정: 설비 해제(safety/equipment/cmd 의 RUN)가 올 때까지 유지", flush=True)
            if self.received >= self.shown:
                self.lower_since = None              # 높은 판정이 다시 오면 내림 시간을 처음부터
            elif self.lower_since is None:
                self.lower_since = now
            if text != self.last_text:
                print(f"[수신] 열화상 판정 {text} -> 상태 {self.received}", flush=True)
                self.last_text = text

    def save_latch(self, on):
        try:
            if on:
                LATCH_FILE.write_text("latched\n")
            elif LATCH_FILE.exists():
                LATCH_FILE.unlink()
        except OSError as e:
            print(f"[래치] 고정 기록 파일 처리 실패: {e}", flush=True)

    def command(self, text):
        """브로커가 safety/equipment/cmd 로 보낸 명령: {"cmd": "RUN"} = 설비 해제 (시간 제한 없이 오는 즉시 풀림).
        그 밖의 값(STOP 등)은 무시한다."""
        try:
            data = json.loads(text)
            cmd = data.get("cmd") if isinstance(data, dict) else data
        except ValueError:
            cmd = text
        cmd = str(cmd).strip().upper()
        with self.lock:
            if cmd == "RUN":
                if not self.latched:
                    print(f"[명령] {cmd} 수신: 이미 해제 상태", flush=True)
                    return
                self.latched = False
                self.save_latch(False)
                self.rearm, self.rearm_since = True, None
                self.release_now = True
                self.lower_since = None
                if self.received == STATE_RED:       # 다음 열화상 판정이 오기 전에도 상태 2 로 되돌아가지 않게
                    self.received = STATE_YELLOW
                print(f"[명령] {cmd} 수신: 상태 2 해제", flush=True)
            else:
                print(f"[명령] 알 수 없는 명령 무시: {text!r}", flush=True)

    def decide_state(self):
        now = time.monotonic()
        if self.latched:
            self.lower_since = None
            return STATE_RED
        if self.last_msg is None or now - self.last_msg > STALE_SEC:
            self.lower_since = None
            return STATE_NONE
        if self.release_now:                         # 브로커가 해제한 직후에는 기다리지 않고 현재 판정으로
            self.lower_since = None
            return self.received
        if self.received < self.shown and self.lower_since is not None and now - self.lower_since < RELEASE_SEC:
            return self.shown
        self.lower_since = None
        return self.received

    def update_outputs(self):
        with self.lock:
            if self.stop_event.is_set():
                return
            state = self.decide_state()
            if state == self.shown:
                self.release_now = False
                return
            self.release_now = False
            color, meaning, screen, green, red, buzzer, motor = OUTPUTS[state]
            self.set_outputs(state)
            if state == STATE_RED:
                request_voice("상태 2 진입")
            onoff = lambda v: "ON" if v else "OFF"
            print(f"{screen}[상태 {state}] {color:6s} {meaning} | 녹색 LED {onoff(green)}, 빨간 LED {onoff(red)}, "
                  f"부저 {onoff(buzzer)}, 모터 {'running' if motor else 'stopped'}\033[0m", flush=True)
            self.send_stage(state)
            if motor != self.motor_on:
                self.send_motor_status(motor)
            self.shown, self.motor_on = state, motor

    def run(self):
        while not self.stop_event.wait(0.1):
            self.update_outputs()
            self.arduino.tick()

    def close(self):
        self.stop_event.set()
        self.all_off()
        self.arduino.close()                  # 신호가 끊기면 아두이노도 2초 안에 스스로 정지
        self.send_stage(STATE_NONE)
        self.send_motor_status(0)
        print("종료: 모두 끔", flush=True)


def main(a):
    if a.source == "mlx":
        src = MLXSource(a.hz)
    elif a.source == "sim":
        src = SimSource(a.hz)
    else:
        src = FileSource(a.source, a.hz)
    rgb = None
    fusion = None
    fusion_web = None

    client = None
    if a.mqtt:
        import paho.mqtt.client as mqtt
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="pi_site_thermal")
        def on_connect(c, u, flags, rc, props):
            print(f"브로커 연결됨: {a.mqtt} ({rc})", flush=True)
            c.subscribe(CMD_TOPIC)                  # 다시 연결될 때마다 명령 토픽을 다시 구독
            print(f"[명령] 구독: {CMD_TOPIC}", flush=True)
        client.on_connect = on_connect
        client.on_disconnect = lambda c, u, flags, rc, props: print(f"브로커 연결 끊김 ({rc}), 다시 시도", flush=True)
        print(f"브로커에 연결 중: {a.mqtt}:1883", flush=True)
        client.connect_async(a.mqtt, 1883)
        client.loop_start()

    out = Path(a.snapshots)
    out.mkdir(exist_ok=True)
    feed = None
    if a.fusion:
        if a.web: fusion_web=WebPreview(a.web,a.web_fps,a.web_host)
        fusion=PersonFusion(a,client,fusion_web)
        fusion.start()
    elif a.web:
        feed = Feed()
        start_web(feed, a.web)
    rgb = RGBFire(a.rgb_weights,a.rgb_source,a.rgb_conf, fusion.grab if fusion else None) if a.rgb_weights else None
    judge = Judge(a, a.hz)
    confirm = FireConfirm(a.rgb_window, a.rgb_min_hits)
    rec, last_state, last_pub, t_start = [], None, 0.0, time.time()
    warn_txt = f"절대 {a.warn}°C 이상 또는 " if a.warn > 0 else ""
    rise_txt = f" 또는 +{a.rise}°C/s" if a.rise > 0 else ""
    print(f"입력 {a.source} | {a.hz}Hz | 과열 {warn_txt}배경 +{a.delta_warn}°C(가운데 구역){rise_txt} | "
          f"화재 확정(상태 2) {a.fire}°C 이상 {a.min_pixels}픽셀 × {a.hold}프레임 | 단계 올림 {a.confirm_sec}초 유지 | "
          f"RGB 확인 {'켬' if rgb else '끔'}")
    if a.roi:
        extra = f" · 화재 Δ{a.delta_fire}°C" if a.delta_fire > 0 else ""
        print(f"가운데 구역 {a.roi} : 배경보다 {a.delta_warn}°C 이상{extra} | 절대온도 과열 조건 {'끔' if a.warn <= 0 else str(a.warn) + '°C'}")
    else:
        print("구역 없음 : 화면 전체를 절대온도로 판정")

    equip = Equipment(client, a.arduino)
    print(f"[명령] 상태 2 해제는 {CMD_TOPIC} 의 " + '{"cmd": "RUN"}' + " 으로만 (시간 제한 없음)", flush=True)
    if client:
        def on_message(c, u, msg):
            text = msg.payload.decode("utf-8", "replace")
            if msg.retain:        # 브로커에 남아 있던 옛 명령은 무시 (다시 연결될 때마다 해제되는 것을 막음)
                print(f"[명령] 남아 있던(retained) 메시지 무시: {text!r}", flush=True)
                return
            print(f"[명령] 수신 {msg.topic} {text!r}", flush=True)
            equip.command(text)
        client.on_message = on_message

    def on_exit(signum, frame):          # Ctrl+C, 창 닫기, Ctrl+Z 모두 먼저 장치를 끈다
        equip.stop_event.set()
        equip.all_off()
        raise KeyboardInterrupt

    for name in ("SIGINT", "SIGTERM", "SIGHUP", "SIGTSTP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), on_exit)
    equip.start()

    try:
        while True:
            f = src.read()
            if f is None:
                if a.source not in ("mlx",):
                    break
                if a.seconds and time.time() - t_start >= a.seconds:
                    break                                # 센서가 계속 실패해도 시간이 되면 끝내고 녹화 저장
                continue
            now = time.time()
            if a.record:
                rec.append(f.copy())
            state, info = judge.update(f, now)
            seen = None
            if rgb and confirm.need_rgb(state):          # 화재 의심인 동안에만 RGB 모델을 돌림 (평소엔 계산 안 함)
                seen, c = rgb.sees_fire()
                info["rgb_fire_conf"] = round(c, 2)
            state = confirm.update(state, seen)
            equip.receive(state)
            if equip.latched:                            # 상태 2 로 고정된 동안은 화면·로그·브로커(safety/site/thermal)에도 화재로 표시
                state = "FIRE"
            if confirm.hist:
                info["rgb_hits"] = f"{sum(confirm.hist)}/{len(confirm.hist)}"
            info["state"] = state
            if fusion: fusion.update_thermal(f,info,state)
            if feed:
                feed.publish(heatmap(f, info, state))               # 브라우저 영상 갱신

            el = now - t_start
            print(f"{el:6.1f}s  {KOR[state]:10s} 최고 {info['max_temp']:6.1f}°C  배경 {info['bg_temp']:5.1f}°C  "
                  f"Δ{info['delta']:+6.1f}°C  "
                  f"상승 {info['rise_c_per_s']:+5.1f}°C/s  {a.fire:.0f}°C↑ {info['hot_pixels']:3d}px (덩어리 {info['hot_blob']})"
                  + (f"  RGB 불꽃 {info['rgb_fire_conf']:.2f} ({info['rgb_hits']})" if "rgb_fire_conf" in info else ""),
                  flush=True)

            if state != last_state:
                stamp = time.strftime("%Y%m%d_%H%M%S")
                snap = out / f"{stamp}_{state}.png"
                cv2.imwrite(str(snap), heatmap(f, info, state))
                print(f"  → 상태 변경 {KOR.get(last_state, '-')} → {KOR[state]}  사진 {snap}")
            if client and (state != last_state or now - last_pub >= a.pub_every):
                client.publish("safety/site/thermal", json.dumps(info, ensure_ascii=False))   # 기존 형식 max_temp 유지
                last_pub = now
            last_state = state
            if a.seconds and el >= a.seconds:
                break

        if a.record and rec:
            np.save(a.record, np.stack(rec))
            print(f"프레임 {len(rec)}개 저장: {a.record}")
    except KeyboardInterrupt:
        pass
    finally:
        equip.close()
        if fusion:
            fusion.stop_event.set(); fusion.join(timeout=5)
        if fusion_web: fusion_web.close()
        if client: client.disconnect(); client.loop_stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="MLX90640 열화상 과열/화재 징후 판단")
    p.add_argument("--source", default="sim", help="mlx / sim / 저장한 .npy 파일")
    p.add_argument("--hz", type=int, default=16, choices=[1, 2, 4, 8, 16], help="센서 갱신 속도")
    p.add_argument("--warn", type=float, default=0.0, help="과열 징후 절대온도(°C). 0 = 끔 (배경 대비 조건만 사용)")
    p.add_argument("--fire", type=float, default=70.0, help="화재 확정(상태 2) 픽셀 온도(°C)")
    p.add_argument("--min-pixels", type=int, default=3, help="화재 의심: 붙어 있는 뜨거운 픽셀 수")
    p.add_argument("--hold", type=int, default=1, help="화재 의심: 연속 프레임 수 (시간 확인은 --confirm-sec)")
    p.add_argument("--confirm-sec", type=float, default=1.0,
                   help="단계를 올리기 전에 조건이 이어져야 하는 시간(초). 0 = 끔")
    p.add_argument("--rise", type=float, default=0.0, help="과열 징후: 최고온도 상승 속도(°C/초). 0 = 끔")
    p.add_argument("--rise-window", type=float, default=3.0, help="상승 속도를 재는 구간(초)")
    p.add_argument("--rise-min", type=float, default=40.0, help="상승 속도 조건은 최고온도가 이 값 이상일 때만")
    p.add_argument("--roi", type=parse_roi, default="10,8,16,15",
                   help="감시 구역. 기본 10,8,16,15 (불꽃 위치) · x1,y1,x2,y2 · center · center:12x8 · none")
    p.add_argument("--delta-warn", type=float, default=10.0, help="가운데 구역: 배경보다 이만큼(°C) 뜨거우면 과열")
    p.add_argument("--delta-fire", type=float, default=0.0,
                   help="가운데 구역: 배경보다 이만큼(°C) 뜨거운 픽셀도 화재 픽셀로 (0 = 끔)")
    p.add_argument("--rgb-weights", help="불꽃 NCNN 모델 폴더 (주면 화재 의심일 때 RGB로 확인)")
    p.add_argument("--rgb-source", default="picam", help="picam / 카메라 번호 / 영상 파일")
    p.add_argument("--rgb-conf", type=float, default=0.35)
    p.add_argument("--rgb-window", type=int, default=4, help="화재 확정: 최근 RGB 확인 횟수")
    p.add_argument("--rgb-min-hits", type=int, default=2, help="화재 확정: 그중 불꽃을 본 횟수")
    p.add_argument("--mqtt", help="브로커 IP (예: 192.168.137.1). 없으면 전송 안 함")
    p.add_argument("--pub-every", type=float, default=2.0, help="상태가 같아도 이 간격(초)마다 전송")
    p.add_argument("--snapshots", default="thermal_snaps")
    p.add_argument("--web", type=int, nargs="?", const=8081, default=0,
                   help="브라우저로 실시간 히트맵 보기. --web 만 쓰면 포트 8081")
    p.add_argument("--record", help="프레임을 .npy로 저장 (임계값 정할 때)")
    p.add_argument("--seconds", type=float, default=0, help="이 시간 뒤 종료 (0이면 계속)")
    p.add_argument('--model', default='C_256_int8_ncnn_model')
    p.add_argument('--person-id', type=int, default=4)
    p.add_argument('--imgs', type=int, default=256)
    p.add_argument('--conf', type=float, default=.25)
    p.add_argument('--mode', choices=['overlap','footpoint','compare'], default='compare')
    p.add_argument('--shape', choices=['rect','ellipse'], default='rect')
    p.add_argument('--thermal', choices=['D55','D110'], default='D55')
    p.add_argument('--scale', type=float, default=2.)
    p.add_argument('--min-radius', type=int, default=25)
    p.add_argument('--overlap', type=float, default=.2)
    p.add_argument('--duration', type=float, default=1.5)
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=480)
    p.add_argument('--rgb-hfov', type=float, default=53.5)
    p.add_argument('--rgb-vfov', type=float, default=41.4)
    for name in ('fx-r','fy-r','cx-r','cy-r','fx-t','fy-t','cx-t','cy-t'):
        p.add_argument('--'+name, type=float, default=None)
    p.add_argument('--offset-x', type=float, default=0.)
    p.add_argument('--offset-y', type=float, default=0.)
    p.add_argument('--baseline-x-mm', type=float, default=20.)
    p.add_argument('--baseline-y-mm', type=float, default=0.)
    p.add_argument('--depth-m', type=float, default=1.)
    p.add_argument('--flip-x', action='store_true')
    p.add_argument('--flip-y', action='store_true')
    p.add_argument('--thermal-stale', type=float, default=3.)
    p.add_argument('--max-gap', type=float, default=1.)
    p.add_argument('--alarm-mode', choices=['overlap','footpoint','either','both'], default='either')
    p.add_argument('--thermal-only', action='store_true', help='Test fusion without YOLO')
    p.add_argument('--web-fps', type=float, default=5.)
    p.add_argument('--fusion', action='store_true', help='Enable shared RGB person/fusion monitor')
    p.add_argument('--web-host', default='127.0.0.1', help='Fusion web bind address; 0.0.0.0 for trusted LAN')
    p.add_argument('--match-view', action='store_true', help='Show RGB cropped/scaled to the thermal field of view')
    p.add_argument('--danger-roi-only', action='store_true', help='Only project thermal boxes touching original ROI')
    p.add_argument('--camera-only', action='store_true', help='RGB 카메라 화면만 (열화상 · 사람 인식 끔)')
    p.add_argument('--rgb-flip', action='store_true', help='RGB 영상 180도 회전')
    p.add_argument('--arduino', default='auto', help="USB 아두이노 포트. auto(자동) / /dev/ttyUSB0 / none(끔)")
    p.add_argument('broker', nargs='?', help='브로커 IP (생략하면 192.168.20.104)')
    p.set_defaults(source='mlx', hz=4, web=8081, fusion=True, match_view=True, mqtt='192.168.20.104',
                   warn=0., rise=0., fire=70., delta_warn=10., roi=parse_roi('18,6,21,17'),
                   baseline_x_mm=20., baseline_y_mm=0., depth_m=0.5, offset_x=10.)
    a=p.parse_args()
    if a.broker: a.mqtt=a.broker
    os.chdir(Path(__file__).resolve().parent)          # 모델 · 음성 · 사진 폴더 기준
    if a.thermal_only: a.fusion=True
    if min(a.width,a.height,a.imgs,a.min_radius,a.duration,a.depth_m,a.scale,a.thermal_stale,a.max_gap,a.web_fps)<=0 or not 0<a.overlap<=1:
        p.error('Invalid fusion settings')
    stop_conflicts(use_gpio=not a.camera_only)
    if a.web: check_port(a.web_host, a.web)
    if a.camera_only: camera_only(a)
    else: main(a)
