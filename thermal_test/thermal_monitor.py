"""열화상(MLX90640) + 파이캠 불꽃 확인 모니터 (1번 파이, 충전 구역 과열 감지)

camera_thermal_test.py(브라우저 화면, 성능 로그, 센서 속도 자동 낮춤)를 바탕으로
thermal_check.py의 판정·MQTT를 합치고, '평소 온도 대비 상승폭'을 더한 버전.

판정 (감시 구역 --roi 안에서만)
  기준 온도  시작 후 --learn초(10) 동안 픽셀마다 평소 온도를 잰다. 이후 '정상'일 때만 아주 천천히 따라간다
             → 충전기가 평소 온도일 때 시작할 것 (처음부터 뜨거우면 그 온도가 '평소'가 된다)
  정상       아래에 해당 없음
  과열 징후  ① 평소보다 +8°C(--rel-delta) 오른 픽셀이 붙어서 --rel-pixels(2)개 이상, --rel-hold초(2) 이상
             ② 최고온도 ≥ --warn(50°C)
             ③ 최고온도 ≥ --rise-min(40°C) 이면서 --rise-window초(3) 동안 초당 --rise(3°C) 이상 상승
             ① 이 '멀리 있는 물체' 대책: 한 픽셀이 넓은 면적의 평균이라 절대 온도는 낮게 찍혀도, 평소보다 오른 폭은 보인다
  화재 의심  --fire(80°C) 이상 픽셀이 붙어서 --min-pixels(3)개 이상, --hold초(1) 이상
  화재       화재 의심 동안 파이캠 불꽃 모델이 최근 --rgb-window(4)번 중 --rgb-min-hits(2)번 이상 fire를 봄
             (열만으로는 화재를 확정하지 않는다. 확정 후에는 열 조건이 유지되는 동안 화재 유지)

사람 체온(약 34°C)도 실내보다 +8°C 이상이라, 감시 구역을 충전기 자리로 좁혀야 사람에게 경고가 안 울린다.

준비 (camera_thermal_test.py가 돌던 가상환경이면 두 개만 추가)
    pip install ncnn paho-mqtt
    같은 폴더에 fire_y26_480x288_ncnn_model/ (yolo_ppe3/models/, metadata.yaml 포함 폴더째)

실행 (파이, 모델 폴더와 같은 곳에서)
    python thermal_monitor.py                                        # 브라우저 화면만
    python thermal_monitor.py --roi 18,8,26,16 --mqtt 192.168.20.123 # 감시 구역 + MQTT
    python thermal_monitor.py -h                                     # 모든 옵션
  PC 브라우저: SSH -L 터널 후 http://127.0.0.1:8080/ (camera_monitor_manual.md와 같은 방법)

꼭 알아둘 것
  1) 시작 후 10초는 평소 온도를 재는 시간 (화면에 learning baseline...). 이때 충전기는 평소 온도여야 한다
  2) 감시 구역(--roi)을 꼭 정한다. 화면 전체로 두면 사람이 지나갈 때 '과열 징후'가 뜬다 (시험에서 확인)
     정하는 법: --roi 없이 실행 → 충전기 자리 왼쪽 위·오른쪽 아래 모서리에 손을 대고 브라우저 상태의
     hotspot [x, y]를 적는다 → --roi 왼x,위y,오른x+1,아래y+1 (센서 32x24 픽셀 기준)
  3) 실내에서는 불을 피우지 않는다. 화재 의심 단계는 --fire 55처럼 낮춰서 뜨거운 물로 시험,
     화재 확정은 파이캠에 불꽃 사진·영상을 보여 주며 시험
  4) MQTT(--mqtt 노트북IP)는 상태가 바뀔 때 + 2초마다 --topic(기본 safety/site/thermal)으로 보낸다.
     내용은 브라우저 상태 표시(/status.json)와 같다: state, max_temp, delta_max, reason, rgb_hits ...
     브로커가 꺼져 있어도 멈추지 않고, 연결되면 자동으로 보낸다
"""

import argparse
from collections import Counter, deque
from contextlib import closing, contextmanager
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
from threading import Condition, Event, Lock, Thread
import time
from urllib.parse import urlsplit

import cv2
import numpy as np

H, W = 24, 32
JPEG_QUALITY = 70
DISPLAY_TEMPS = (20, 25, 30, 50, 80)
DISPLAY_LEVELS = (20, 65, 200, 235, 255)
KOR = {"NORMAL": "정상", "OVERHEAT": "과열 징후", "FIRE_SUSPECT": "화재 의심(열)", "FIRE": "화재"}
ARGS = None   # main()에서 설정


def local_time():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


# ───────────────────────── 성능 로그 (camera_thermal_test.py 그대로) ─────────────────────────

class FlowStats:
    def __init__(self):
        self.lock = Lock()
        self.counts = Counter()
        self.hz = None
        self.errors = {}

    def add(self, key, amount=1):
        with self.lock:
            self.counts[key] += amount

    def rate(self, hz):
        with self.lock:
            self.hz = hz

    def error(self, source, error):
        with self.lock:
            self.errors[source] = {"time": local_time(), "message": str(error)}

    def snapshot(self):
        with self.lock:
            return self.counts.copy(), self.hz, self.errors.copy()


FLOW = FlowStats()


def read_text(path):
    try:
        return Path(path).read_text(encoding="ascii").strip()
    except OSError:
        return ""


def cpu_ticks():
    lines = read_text("/proc/stat").splitlines()
    if not lines or not lines[0].startswith("cpu "):
        return None
    values = list(map(int, lines[0].split()[1:9]))
    return sum(values), sum(values[3:5])  # idle + iowait


def memory_mib(path, field):
    for line in read_text(path).splitlines():
        if line.startswith(field + ":"):
            return round(int(line.split()[1]) / 1024, 1)
    return None


def throttling(command):
    if command:
        try:
            output = subprocess.check_output([command, "get_throttled"], timeout=1,
                                             stderr=subprocess.DEVNULL, text=True)
            value = int(output.strip().split("=")[-1], 16)
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
        flags = ("undervoltage", "frequency_capped", "throttled", "soft_temp_limit")
        return {"raw": hex(value),
                "now": [flag for i, flag in enumerate(flags) if value & (1 << i)],
                "since_boot": [flag for i, flag in enumerate(flags) if value & (1 << (i + 16))]}
    return None


@contextmanager
def performance_log():
    folder = Path(__file__).resolve().parent / "monitor_logs"
    folder.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = folder / f"monitor_{stamp}_{os.getpid()}.jsonl"
    throttle_cmd = shutil.which("vcgencmd")
    boot_id = read_text("/proc/sys/kernel/random/boot_id") or None
    previous = None
    with path.open("x", encoding="utf-8") as file:
        def record(event, **extra):
            nonlocal previous
            now, proc, ticks = time.monotonic(), time.process_time(), cpu_ticks()
            counts, hz, errors = FLOW.snapshot()
            temp = read_text("/sys/class/thermal/thermal_zone0/temp")
            row = {"time": local_time(), "event": event, "boot_id": boot_id,
                   "pid": os.getpid(), "cpu_temp_c": round(int(temp) / 1000, 1) if temp.lstrip("-").isdigit() else None,
                   "mem_available_mib": memory_mib("/proc/meminfo", "MemAvailable"),
                   "process_rss_mib": memory_mib("/proc/self/status", "VmRSS"),
                   "power": throttling(throttle_cmd), "thermal_hz": hz, "last_errors": errors, **extra}
            if previous is not None:
                last, last_proc, last_ticks, last_counts = previous
                dt = now - last
                diff = counts - last_counts
                row["interval_s"] = round(dt, 3)
                row["process_cpu_pct"] = round(100 * (proc - last_proc) / dt, 1)
                row["board_cpu_pct"] = None
                if ticks and last_ticks and ticks[0] > last_ticks[0]:
                    row["board_cpu_pct"] = round(100 * (1 - (ticks[1] - last_ticks[1])
                                                        / (ticks[0] - last_ticks[0])), 1)
                for key in ("picam", "yolo", "thermal"):
                    row[key + "_fps"] = round(diff[key] / dt, 2)
                for key in ("picam_tx_bytes", "thermal_tx_bytes", "yolo_skipped", "thermal_read_errors",
                            "mqtt_sent"):
                    row[key] = diff[key]
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            file.flush()
            os.fsync(file.fileno())
            previous = now, proc, ticks, counts

        record("start", settings=vars(ARGS) if ARGS else None)
        print(f"성능 로그 (10초 간격): {path}", flush=True)
        done = Event()

        def sample():
            deadline = time.monotonic() + 10
            while not done.wait(max(0, deadline - time.monotonic())):
                try:
                    record("sample")
                except OSError as error:
                    print(f"성능 로그 기록 실패: {error}", flush=True)
                deadline += 10
                if deadline <= time.monotonic():
                    deadline = time.monotonic() + 10

        writer = Thread(target=sample, name="performance-log")
        writer.start()
        reason = "normal"
        try:
            yield
        except BaseException as error:
            reason = f"{type(error).__name__}: {error}"
            raise
        finally:
            done.set()
            writer.join()
            try:
                record("stop", reason=reason)
            except OSError as error:
                print(f"마지막 로그 기록 실패: {error}", flush=True)


# ───────────────────────── 장치 (파이캠, MLX90640) ─────────────────────────

class PiCamera:
    """파이캠. read()는 BGR 순서 이미지(picamera2의 RGB888은 메모리상 BGR)."""

    def __init__(self, size, fps):
        from picamera2 import Picamera2
        self.cam = Picamera2()
        config = self.cam.create_video_configuration(main={"size": size, "format": "RGB888"},
                                                     controls={"FrameRate": float(fps)})
        self.cam.start(config)

    def read(self):
        return self.cam.capture_array("main")

    def close(self):
        self.cam.close()


class MLXSensor:
    """MLX90640. read()는 24x32 온도(°C) 배열. 읽기 실패는 ValueError / RuntimeError로 올린다."""

    def __init__(self):
        import adafruit_mlx90640 as mlx
        import board
        import busio
        self.mlx = mlx
        self.i2c = busio.I2C(board.SCL, board.SDA)
        self.dev = mlx.MLX90640(self.i2c)
        self.buf = [0.0] * (H * W)
        self.rates = [(16, mlx.RefreshRate.REFRESH_16_HZ), (8, mlx.RefreshRate.REFRESH_8_HZ),
                      (4, mlx.RefreshRate.REFRESH_4_HZ), (2, mlx.RefreshRate.REFRESH_2_HZ),
                      (1, mlx.RefreshRate.REFRESH_1_HZ)]

    def set_rate(self, index):
        self.dev.refresh_rate = self.rates[index][1]
        return self.rates[index][0]

    def read(self):
        self.dev.getFrame(self.buf)
        return np.asarray(self.buf, np.float32).reshape(H, W)

    def close(self):
        self.i2c.deinit()


# ───────────────────────── 판정 ─────────────────────────

def largest_blob(mask):
    """붙어 있는 True 픽셀 덩어리 중 가장 큰 것의 픽셀 수 (흩어진 잡음 픽셀은 작게 나온다)."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0


class Judge:
    """감시 구역 안에서 평소 대비 상승폭 · 절대 온도 · 상승 속도로 과열/화재 의심을 판정."""

    def __init__(self, a):
        self.a = a
        self.x1, self.y1, self.x2, self.y2 = a.roi
        self.hist = deque()          # (시각, 구역 최고온도) - 최근 rise_window초
        self.base = None             # 픽셀별 평소 온도 (24x32)
        self.learn, self.learn_t0 = [], None
        self.fire_since = self.rel_since = None
        self.last_t = None

    def roi(self, f):
        return f[self.y1:self.y2, self.x1:self.x2]

    def update(self, f, now):
        a = self.a
        r = self.roi(f)
        mx = float(r.max())

        # 상승 속도: 최근 rise_window '초' 기준 (센서 속도가 16→4Hz로 바뀌어도 같은 뜻)
        self.hist.append((now, mx))
        while now - self.hist[0][0] > a.rise_window:
            self.hist.popleft()
        t0, m0 = self.hist[0]
        rise = (mx - m0) / (now - t0) if now - t0 >= 0.5 else 0.0

        # 화재 의심: 절대 온도 a.fire 이상 덩어리
        fire_blob = largest_blob(r >= a.fire)
        self.fire_since = (self.fire_since or now) if fire_blob >= a.min_pixels else None

        # 평소 대비 상승폭
        if self.base is None:
            delta_max, rel_blob = None, 0
        else:
            d = r - self.roi(self.base)
            delta_max, rel_blob = float(d.max()), largest_blob(d >= a.rel_delta)
        self.rel_since = (self.rel_since or now) if rel_blob >= a.rel_pixels else None

        reasons = []
        if self.fire_since and now - self.fire_since >= a.hold:
            state = "FIRE_SUSPECT"
            reasons.append(f"{a.fire:.0f}°C 이상 {fire_blob}px")
        else:
            if self.rel_since and now - self.rel_since >= a.rel_hold:
                reasons.append(f"평소+{a.rel_delta:.0f}°C {rel_blob}px")
            if mx >= a.warn:
                reasons.append(f"{a.warn:.0f}°C 이상")
            if rise >= a.rise and mx >= a.rise_min:
                reasons.append(f"상승 {rise:.1f}°C/s")
            state = "OVERHEAT" if reasons else "NORMAL"

        self._update_base(f, now, state)
        y, x = np.unravel_index(int(r.argmax()), r.shape)
        learning_left = None if self.base is not None else max(0.0, a.learn - (now - (self.learn_t0 or now)))
        info = {"max_temp": round(mx, 1), "mean_temp": round(float(r.mean()), 1),
                "delta_max": None if delta_max is None else round(delta_max, 1),
                "rise_c_per_s": round(rise, 2), "rel_pixels": rel_blob, "hot_pixels": fire_blob,
                "hotspot": [int(x) + self.x1, int(y) + self.y1], "reason": reasons,
                "baseline_ready": self.base is not None}
        if learning_left is not None:
            info["learning_left_s"] = round(learning_left, 1)
        return state, info

    def _update_base(self, f, now, state):
        a = self.a
        dt = 0.0 if self.last_t is None else now - self.last_t
        self.last_t = now
        if self.base is None:                                   # 처음 learn초: 모아서 중앙값
            self.learn_t0 = self.learn_t0 or now
            self.learn.append(f.copy())
            if now - self.learn_t0 >= a.learn and len(self.learn) >= 3:
                self.base = np.median(np.stack(self.learn), axis=0).astype(np.float32)
                self.learn = []
                print(f"평소 온도 기준 완료 (감시 구역 평균 {float(self.roi(self.base).mean()):.1f}°C)", flush=True)
        elif state == "NORMAL":                                 # 정상일 때만 천천히 따라감 (과열은 섞지 않음)
            alpha = min(1.0, dt / a.base_tau)
            self.base = (1 - alpha) * self.base + alpha * f


class FireConfirm:
    """화재 의심 동안 파이캠 불꽃 모델 결과를 최근 window번 모아 min_hits번 이상이면 화재 확정.
    확정 뒤에는 열 조건이 유지되는 동안 화재 유지, 열 조건이 풀리면 처음부터 다시 셈."""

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


# ───────────────────────── 화면 ─────────────────────────

def heatmap(f, info, state, roi, scale=20):
    """32x24 온도 → 고정 색 범위 히트맵 + 감시 구역 + 최고 온도 위치 + 상태 글자."""
    img = np.interp(f, DISPLAY_TEMPS, DISPLAY_LEVELS).round().astype(np.uint8)
    img = cv2.applyColorMap(cv2.resize(img, (W * scale, H * scale), interpolation=cv2.INTER_LINEAR),
                            cv2.COLORMAP_INFERNO)
    x1, y1, x2, y2 = roi
    if (x1, y1, x2, y2) != (0, 0, W, H):
        cv2.rectangle(img, (x1 * scale, y1 * scale), (x2 * scale - 1, y2 * scale - 1), (255, 255, 0), 2)
    x, y = info["hotspot"]
    cv2.circle(img, (x * scale + scale // 2, y * scale + scale // 2), 12, (255, 255, 255), 2)
    color = {"NORMAL": (255, 255, 255), "OVERHEAT": (0, 200, 255),
             "FIRE_SUSPECT": (0, 120, 255), "FIRE": (0, 0, 255)}[state]
    delta = "-" if info["delta_max"] is None else f"{info['delta_max']:+.1f}C"
    lines = [f"{state}  max {info['max_temp']:.1f}C  base {delta}  rise {info['rise_c_per_s']:+.1f}C/s"]
    if "learning_left_s" in info:
        lines.append(f"learning baseline... {info['learning_left_s']:.0f}s")
    if "rgb_hits" in info:
        lines.append(f"camera fire {info['rgb_hits']}")
    for k, t in enumerate(lines):
        cv2.putText(img, t, (10, 28 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    return img


class JpegFeed:
    def __init__(self):
        self.ready = Condition()
        self.sequence = 0
        self.jpeg = None
        self.finished = False

    def publish(self, image):
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if ok:
            with self.ready:
                self.jpeg = encoded.tobytes()
                self.sequence += 1
                self.ready.notify_all()

    def next_jpeg(self, previous):
        with self.ready:
            self.ready.wait_for(lambda: self.finished or self.sequence > previous)
            return self.sequence, self.jpeg if self.sequence > previous else None

    def finish(self):
        with self.ready:
            self.finished = True
            self.ready.notify_all()


class ThermalWebHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass  # 요청마다 터미널에 찍히지 않게

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            colors = cv2.applyColorMap(np.uint8(DISPLAY_LEVELS).reshape(-1, 1), cv2.COLORMAP_INFERNO)
            swatches = []
            for temp, (b, g, r) in zip(DISPLAY_TEMPS, colors[:, 0]):
                label = f"{temp}°C"
                if temp == DISPLAY_TEMPS[0]:
                    label += " 이하"
                elif temp == DISPLAY_TEMPS[-1]:
                    label += " 이상"
                swatches.append(f'<span><i style="background:rgb({r},{g},{b})"></i>{label}</span>')
            title = "PiCam 불꽃 · MLX90640 열화상"
            page = ("""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>""" + title + """</title>
<style>body{font:16px system-ui;margin:1.5rem;background:#141414;color:white}
img{width:640px;max-width:100%;height:auto;display:block}
main{display:flex;flex-wrap:wrap;gap:1rem}section{max-width:100%;min-width:0}
main.dual{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));max-width:1296px}
h2{font-size:1.05rem;margin:0 0 .5rem}#st{font:15px ui-monospace,monospace;white-space:pre-wrap;margin:.75rem 0}
figcaption{display:flex;flex-wrap:wrap;gap:1em;margin-top:.65em}figure{margin:0}
i{display:inline-block;width:1em;height:1em;margin-right:.35em;vertical-align:-.12em;border:1px solid #999}</style>
""" + f'<h1>{title}</h1><div id="st">상태 불러오는 중…</div><main class="dual">'
                    '<section><h2>PiCam · 불꽃 모델</h2><img src="/picam.mjpg" alt="모델 첫 추론 대기 중"></section>'
                    '<section><h2>MLX90640 · 열화상</h2><figure><img src="/thermal.mjpg" width="640" height="480" '
                    'alt="열화상 프레임 대기 중"><figcaption>' + "".join(swatches) +
                    "</figcaption></figure></section></main>"
                    "<script>async function t(){try{const s=await (await fetch('/status.json')).json();"
                    "document.getElementById('st').textContent=JSON.stringify(s,null,1)}catch(e){}}"
                    "setInterval(t,1000);t()</script></html>").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
            return
        if path == "/status.json":                       # 마지막 판정 결과 (MQTT로 보내는 것과 같은 내용)
            body = json.dumps(self.server.status, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        feed = {"/thermal.mjpg": self.server.thermal, "/picam.mjpg": self.server.picam}.get(path)
        if feed is None:
            self.send_error(404)
            return

        self.connection.settimeout(5)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            sequence = 0
            while True:
                sequence, jpeg = feed.next_jpeg(sequence)
                if jpeg is None:
                    self.wfile.write(b"--frame--\r\n")
                    return
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii"))
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
                FLOW.add("picam_tx_bytes" if path == "/picam.mjpg" else "thermal_tx_bytes", len(jpeg))
        except (ConnectionError, TimeoutError):
            return  # 탭을 닫거나 연결이 끊겨도 센서 측정은 계속한다.


def status_image(message):
    image = np.zeros((480, 640, 3), np.uint8)
    cv2.putText(image, message, (12, 240), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2)
    return image


class FpsMeter:
    def __init__(self, name):
        self.name = name
        self.start = time.monotonic()
        self.count = 0

    def tick(self):
        self.count += 1
        now = time.monotonic()
        elapsed = now - self.start
        if elapsed >= 5:
            print(f"{self.name}: {self.count / elapsed:.1f} FPS", flush=True)
            self.start, self.count = now, 0


# ───────────────────────── 파이캠 불꽃 모델 ─────────────────────────

class LiveDetector:
    """입력 한 장만 보관한다. 추론 도중 도착한 프레임 중 가장 최근 것을 다음 입력으로 쓴다.
    화면용 박스와 함께, 열화상 쪽 화재 확정에 쓸 '불꽃을 봤는지'도 남긴다 (카메라를 따로 열지 않음)."""

    def __init__(self, a):
        self.a = a
        self.ready = Condition()
        self.pending = None
        self.closed = False
        self.result = (None, (), "model loading")
        self.fire = (0, None, False, 0.0)   # (번호, 촬영 시각, 불꽃 봤는지, 최고 신뢰도)

    def submit(self, frame, timestamp):
        with self.ready:
            if self.pending is not None:
                FLOW.add("yolo_skipped")
            self.pending = (frame, timestamp)
            self.ready.notify()
            return self.result

    def latest_fire(self):
        with self.ready:
            return self.fire

    def close(self):
        with self.ready:
            self.closed = True
            self.ready.notify()

    def run(self):
        a = self.a
        try:
            from ultralytics import YOLO

            weights = Path(a.model)
            if not weights.is_absolute():
                weights = Path(__file__).resolve().parent / weights
            if not weights.exists():
                raise FileNotFoundError(weights)
            if weights.suffix == ".pt":                       # PyTorch일 때만 스레드 제한 (NCNN은 영향 없음)
                import torch
                torch.set_num_threads(a.torch_threads)
            model = YOLO(str(weights), task="detect")
            fire_ids = {i for i, n in model.names.items() if n == "fire"}
            if not fire_ids:
                print(f"주의: 모델에 fire 클래스가 없음 {model.names} → 화재 확정을 할 수 없음", flush=True)
            # 워밍업: 첫 추론은 모델을 불러오느라 파이에서 약 4초 → 시작할 때 미리
            h, w = (a.imgsz, a.imgsz) if isinstance(a.imgsz, int) else a.imgsz
            model(np.zeros((h, w, 3), np.uint8), imgsz=a.imgsz, verbose=False)
            meter = FpsMeter("불꽃 모델 추론")
            seq = 0
            while True:
                with self.ready:
                    self.ready.wait_for(lambda: self.closed or self.pending is not None)
                    if self.closed:
                        return
                    frame, captured = self.pending
                    self.pending = None
                pred = model.predict(frame, imgsz=a.imgsz, conf=a.rgb_conf, device="cpu", verbose=False)[0]
                boxes = pred.boxes.cpu()
                detections, fire_confs = [], []
                for xy, cls, conf in zip(boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist()):
                    detections.append((tuple(map(int, xy)), f"{pred.names[int(cls)]} {conf:.2f}", int(cls) in fire_ids))
                    if int(cls) in fire_ids:
                        fire_confs.append(conf)
                seq += 1
                with self.ready:
                    self.result = (captured, detections, "")
                    self.fire = (seq, captured, bool(fire_confs), max(fire_confs, default=0.0))
                meter.tick()
                FLOW.add("yolo")
        except Exception as error:
            FLOW.error("YOLO", error)
            print(f"불꽃 모델 중단: {error}", flush=True)
            with self.ready:
                self.result = (None, (), "model stopped - see Pi terminal")


def capture_picam(feed, stop, detector):
    a = ARGS
    meter = FpsMeter("PiCam 미리보기")
    with closing(PiCamera(a.cam_size, a.cam_fps)) as camera:
        worker = Thread(target=detector.run, name="fire-inference", daemon=True)
        worker.start()
        try:
            while not stop.is_set():
                frame = camera.read()
                now = time.monotonic()
                captured, boxes, label = detector.submit(frame, now)
                view = frame.copy()  # 추론에 전달한 원본과 그리기 버퍼 분리
                if captured is not None:
                    age = now - captured
                    label = f"model {age:.1f}s ago"
                    if age <= a.max_box_age:
                        for (x1, y1, x2, y2), name, is_fire in boxes:
                            color = (0, 140, 255) if is_fire else (80, 255, 90)
                            cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
                            cv2.putText(view, name, (x1, max(17, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
                cv2.putText(view, label, (8, view.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
                feed.publish(view)
                meter.tick()
                FLOW.add("picam")
        finally:
            detector.close()
            worker.join(timeout=2)


# ───────────────────────── 열화상 판정 + MQTT ─────────────────────────

class Mqtt:
    """브로커가 꺼져 있어도 프로그램이 멈추지 않게 비동기 접속 (연결되면 자동으로 보냄)."""

    def __init__(self, host, topic):
        import paho.mqtt.client as mqtt
        self.topic = topic
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="thermal_monitor")
        self.client.connect_async(host, 1883)
        self.client.loop_start()

    def send(self, info):
        self.client.publish(self.topic, json.dumps(info, ensure_ascii=False))
        FLOW.add("mqtt_sent")

    def close(self):
        self.client.loop_stop()
        self.client.disconnect()


def capture_thermal(feed, stop, detector, server):
    a = ARGS
    judge = Judge(a)
    confirm = FireConfirm(a.rgb_window, a.rgb_min_hits)
    mqtt = Mqtt(a.mqtt, a.topic) if a.mqtt else None
    snapshots = Path(a.snapshots)
    snapshots.mkdir(exist_ok=True)
    last_state, last_pub, last_warning, used_seq = None, 0.0, None, 0
    sensor = MLXSensor()
    try:
        rate_index, failures = 0, 0
        FLOW.rate(sensor.set_rate(rate_index))
        meter = FpsMeter("열화상 완성 영상")
        while not stop.is_set():
            try:
                temperatures = sensor.read()
            except (ValueError, RuntimeError) as error:
                if isinstance(error, RuntimeError) and str(error) != "Too many retries":
                    raise
                failures += 1
                FLOW.add("thermal_read_errors")
                FLOW.error("MLX90640", error)
                if failures >= 3 and rate_index + 1 < len(sensor.rates):
                    rate_index += 1
                    hz = sensor.set_rate(rate_index)
                    FLOW.rate(hz)
                    print(f"MLX90640 읽기 실패 연속 3회 · {hz} Hz로 낮춤", flush=True)
                    failures = 0
                tick = time.monotonic()
                if last_warning is None:
                    feed.publish(status_image("MLX90640: retrying sensor read"))
                if last_warning is None or tick - last_warning >= 10:
                    print(f"MLX90640 프레임 읽기 실패 ({error}) · 재시도 중", flush=True)
                    last_warning = tick
                stop.wait(.25)
                continue
            if last_warning is not None:
                print("MLX90640 프레임 수신 재개", flush=True)
                last_warning = None
            failures = 0

            now = time.monotonic()
            state, info = judge.update(temperatures, now)
            seen = None
            if confirm.need_rgb(state):
                # 파이캠 불꽃 모델의 '새' 결과만 한 번씩 쓴다 (같은 결과를 여러 번 세지 않음, 오래된 결과도 안 씀)
                seq, captured, fire_seen, fire_conf = detector.latest_fire()
                if seq > used_seq and captured is not None and now - captured <= a.max_box_age:
                    used_seq, seen = seq, fire_seen
                    info["rgb_fire_conf"] = round(fire_conf, 2)
            state = confirm.update(state, seen)
            if confirm.hist:
                info["rgb_hits"] = f"{sum(confirm.hist)}/{len(confirm.hist)}"
            info.update(state=state, time=local_time())
            server.status = info

            image = heatmap(temperatures, info, state, a.roi)
            feed.publish(image)
            meter.tick()
            FLOW.add("thermal")
            if state != last_state:
                name = time.strftime("%Y%m%d_%H%M%S") + f"_{state}.png"
                cv2.imwrite(str(snapshots / name), image)
                why = ", ".join(info["reason"]) or "-"
                print(f"{KOR.get(last_state, '-')} → {KOR[state]} · 최고 {info['max_temp']:.1f}°C · {why}", flush=True)
            if mqtt and (state != last_state or now - last_pub >= a.pub_every):
                mqtt.send(info)
                last_pub = now
            last_state = state
    finally:
        sensor.close()
        if mqtt:
            mqtt.close()


def run_camera(capture, name, feed, *args):
    try:
        capture(feed, *args)
    except Exception as error:
        FLOW.error(name, error)
        print(f"{name} 중단: {error}", flush=True)
        feed.publish(status_image(f"{name} stopped - see Pi terminal"))


def main():
    a = ARGS
    cv2.setNumThreads(1)
    try:
        server = ThreadingHTTPServer((a.host, a.port), ThermalWebHandler)
    except OSError as error:
        raise SystemExit(f"{a.port} 포트를 열 수 없습니다: {error}") from error
    print(f"감시 구역 {a.roi} | 평소+{a.rel_delta}°C × {a.rel_pixels}px × {a.rel_hold}s · {a.warn}°C · "
          f"상승 {a.rise}°C/s(≥{a.rise_min}°C) | 화재 의심 {a.fire}°C × {a.min_pixels}px × {a.hold}s | "
          f"카메라 확인 {a.rgb_min_hits}/{a.rgb_window} | MQTT {a.mqtt or '끔'}", flush=True)
    with server:
        stop = Event()
        server.picam = JpegFeed()
        server.thermal = JpegFeed()
        server.status = {"state": "STARTING"}
        detector = LiveDetector(a)
        workers = []
        try:
            for capture, name, feed, extra in ((capture_picam, "PiCam", server.picam, (stop, detector)),
                                               (capture_thermal, "MLX90640", server.thermal, (stop, detector, server))):
                feed.publish(status_image(f"{name}: starting"))
                worker = Thread(target=run_camera, args=(capture, name, feed, *extra), daemon=True)
                worker.start()
                workers.append(worker)
            print(f"모니터 http://{a.host}:{a.port}/", flush=True)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
            server.picam.finish()
            server.thermal.finish()
            for worker in workers:
                worker.join(timeout=3)


def parse_args(argv=None):
    def size(text):
        w, h = (int(v) for v in text.lower().split("x"))
        return (w, h)

    def imgsz(text):
        if "x" in text.lower():
            w, h = (int(v) for v in text.lower().split("x"))
            return [h, w]                       # ultralytics는 [세로, 가로]
        return int(text)

    def roi(text):
        x1, y1, x2, y2 = (int(v) for v in text.split(","))
        if not (0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H):
            raise argparse.ArgumentTypeError(f"감시 구역은 0≤x1<x2≤{W}, 0≤y1<y2≤{H} (센서 픽셀 기준)")
        return (x1, y1, x2, y2)

    p = argparse.ArgumentParser(description="MLX90640 과열·화재 감지 + 파이캠 불꽃 확인 모니터")
    g = p.add_argument_group("감시 구역 · 평소 대비")
    g.add_argument("--roi", type=roi, default=(0, 0, W, H), help="x1,y1,x2,y2 (센서 32x24 픽셀). 예: 10,6,22,18")
    g.add_argument("--rel-delta", type=float, default=8.0, help="평소보다 몇 °C 오르면 과열 픽셀로 볼지")
    g.add_argument("--rel-pixels", type=int, default=2, help="과열 픽셀이 붙어서 몇 개 이상")
    g.add_argument("--rel-hold", type=float, default=2.0, help="그 상태가 몇 초 이상")
    g.add_argument("--learn", type=float, default=10.0, help="시작 후 평소 온도를 재는 시간(초)")
    g.add_argument("--base-tau", type=float, default=600.0, help="정상일 때 평소 온도가 따라가는 속도(초, 클수록 느림)")
    g = p.add_argument_group("절대 온도 · 상승 속도 · 화재 의심")
    g.add_argument("--warn", type=float, default=50.0, help="과열 징후 절대 온도(°C)")
    g.add_argument("--rise", type=float, default=3.0, help="과열 징후 상승 속도(°C/초)")
    g.add_argument("--rise-min", type=float, default=40.0, help="상승 속도 조건은 최고온도가 이 값 이상일 때만")
    g.add_argument("--rise-window", type=float, default=3.0, help="상승 속도를 재는 구간(초)")
    g.add_argument("--fire", type=float, default=80.0, help="화재 의심 픽셀 온도(°C)")
    g.add_argument("--min-pixels", type=int, default=3, help="화재 의심: 붙어 있는 뜨거운 픽셀 수")
    g.add_argument("--hold", type=float, default=1.0, help="화재 의심: 몇 초 이상 이어져야 하는지")
    g = p.add_argument_group("파이캠 불꽃 모델 (화재 확정)")
    g.add_argument("--model", default="fire_y26_480x288_ncnn_model", help="불꽃(fire 클래스) 모델. NCNN 폴더 권장")
    g.add_argument("--imgsz", type=imgsz, default=[288, 480], help="모델 입력 크기. 480x288 (가로x세로) 또는 416")
    g.add_argument("--rgb-conf", type=float, default=0.35)
    g.add_argument("--rgb-window", type=int, default=4, help="화재 확정: 최근 카메라 확인 횟수")
    g.add_argument("--rgb-min-hits", type=int, default=2, help="화재 확정: 그중 불꽃을 본 횟수")
    g.add_argument("--max-box-age", type=float, default=2.0, help="이보다 오래된 모델 결과는 화면·확정에 안 씀(초)")
    g.add_argument("--cam-size", type=size, default=(640, 360), help="파이캠 해상도 (16:9 권장)")
    g.add_argument("--cam-fps", type=float, default=20)
    g.add_argument("--torch-threads", type=int, default=2, help=".pt 모델일 때만 사용")
    g = p.add_argument_group("출력")
    g.add_argument("--mqtt", help="브로커 IP (노트북). 없으면 전송 안 함")
    g.add_argument("--topic", default="safety/site/thermal", help="MQTT 토픽 (팀과 맞출 것)")
    g.add_argument("--pub-every", type=float, default=2.0, help="상태가 같아도 이 간격(초)마다 전송")
    g.add_argument("--snapshots", default="thermal_snaps", help="상태가 바뀔 때 히트맵 사진 저장 폴더")
    g.add_argument("--host", default="127.0.0.1", help="웹 화면 주소 (SSH 터널로 볼 때 127.0.0.1)")
    g.add_argument("--port", type=int, default=8080)
    return p.parse_args(argv)


if __name__ == "__main__":
    ARGS = parse_args()

    def handle_termination(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, handle_termination)
    with performance_log():
        main()
