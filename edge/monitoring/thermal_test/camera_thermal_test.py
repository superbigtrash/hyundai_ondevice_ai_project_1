"""CSI PiCam YOLO26 + MLX90640 웹 모니터. 같은 폴더에 best.pt를 두고 python camera_monitor.py 실행."""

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
PICAM_FPS = 20
YOLO_IMGSZ = 416
JPEG_QUALITY = 70
MAX_BOX_AGE = 2.0  # 촬영 시각 기준. 오래된 박스를 현재 위치로 오인하지 않게 한다.
DISPLAY_TEMPS = (20, 25, 30, 50, 80)
DISPLAY_LEVELS = (20, 65, 200, 235, 255)


def local_time():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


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
                for key in ("picam_tx_bytes", "thermal_tx_bytes", "yolo_skipped", "thermal_read_errors"):
                    row[key] = diff[key]
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            file.flush()
            os.fsync(file.fileno())
            previous = now, proc, ticks, counts

        record("start")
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


class Judge:
    def __init__(self):
        self.hist = deque(maxlen=13)  # 최근 완성 프레임 최대 13장의 최고 온도 기록
        self.streak = 0

    def update(self, f, now):
        mx = float(f.max())
        hot_warn = int((f >= 50.0).sum())
        hot_fire = int((f >= 80.0).sum())
        self.hist.append((now, mx))
        t0, m0 = self.hist[0]
        rise = (mx - m0) / (now - t0) if now > t0 else 0.0
        # 가장 큰 뜨거운 덩어리 크기 (흩어진 잡음 픽셀이 아니라 붙어 있는 영역인지)
        n, lab, stats, _ = cv2.connectedComponentsWithStats((f >= 80.0).astype(np.uint8), connectivity=8)
        blob = int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0

        self.streak = self.streak + 1 if blob >= 3 else 0
        if self.streak >= 4:
            state = "FIRE_SUSPECT"
        elif mx >= 50.0 or (rise >= 3.0 and mx >= 40.0):     # 사람이 들어올 때(34°C)는 무시
            state = "OVERHEAT"
        else:
            state = "NORMAL"
        y, x = np.unravel_index(int(f.argmax()), f.shape)
        return state, {"max_temp": round(mx, 1), "mean_temp": round(float(f.mean()), 1),
                       "rise_c_per_s": round(rise, 2), "hot_pixels": hot_fire, "warn_pixels": hot_warn,
                       "hot_blob": blob, "hotspot": [int(x), int(y)]}


def heatmap(f, info, state, scale=20):
    """32x24 온도 → 크게 키운 컬러 히트맵 + 최고 온도 위치 표시 (사람이 보기 쉽게)."""
    img = np.interp(f, DISPLAY_TEMPS, DISPLAY_LEVELS).round().astype(np.uint8)
    img = cv2.applyColorMap(cv2.resize(img, (W * scale, H * scale), interpolation=cv2.INTER_LINEAR),
                            cv2.COLORMAP_INFERNO)
    x, y = info["hotspot"]
    cv2.circle(img, (x * scale + scale // 2, y * scale + scale // 2), 12, (255, 255, 255), 2)
    txt = f"{state}  max {info['max_temp']:.1f}C  hot {info['hot_pixels']}px  rise {info['rise_c_per_s']:+.1f}C/s"
    cv2.putText(img, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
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
            title = "PiCam YOLO · MLX90640 열화상"
            page = ("""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>""" + title + """</title>
<style>body{font:16px system-ui;margin:1.5rem;background:#141414;color:white}
img{width:640px;max-width:100%;height:auto;display:block}
main{display:flex;flex-wrap:wrap;gap:1rem}section{max-width:100%;min-width:0}
main.dual{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));max-width:1296px}
h2{font-size:1.05rem;margin:0 0 .5rem}
figcaption{display:flex;flex-wrap:wrap;gap:1em;margin-top:.65em}figure{margin:0}
i{display:inline-block;width:1em;height:1em;margin-right:.35em;vertical-align:-.12em;border:1px solid #999}</style>
""" + f'<h1>{title}</h1><main class="dual">'
                    '<section><h2>PiCam · YOLO</h2><img src="/picam.mjpg" alt="YOLO 첫 추론 대기 중"></section>'
                    '<section><h2>MLX90640 · 열화상</h2><figure><img src="/thermal.mjpg" width="640" height="480" '
                    'alt="열화상 프레임 대기 중"><figcaption>' + "".join(swatches) +
                    "</figcaption></figure></section></main></html>").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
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


class LiveDetector:
    """입력 한 장만 보관한다. 추론 도중 도착한 프레임 중 가장 최근 것을 다음 입력으로 쓴다."""

    def __init__(self):
        self.ready = Condition()
        self.pending = None
        self.closed = False
        self.result = (None, (), "YOLO loading")

    def submit(self, frame, timestamp):
        with self.ready:
            if self.pending is not None:
                FLOW.add("yolo_skipped")
            self.pending = (frame, timestamp)
            self.ready.notify()
            return self.result

    def close(self):
        with self.ready:
            self.closed = True
            self.ready.notify()

    def run(self):
        try:
            from ultralytics import YOLO
            import torch

            weights = Path(__file__).with_name("best.pt").resolve()
            if not weights.is_file():
                raise FileNotFoundError(weights)
            torch.set_num_threads(2)
            model = YOLO(str(weights), task="detect")
            meter = FpsMeter("YOLO 추론")
            while True:
                with self.ready:
                    self.ready.wait_for(lambda: self.closed or self.pending is not None)
                    if self.closed:
                        return
                    frame, captured = self.pending
                    self.pending = None
                pred = model.predict(frame, imgsz=YOLO_IMGSZ, device="cpu", verbose=False)[0]
                boxes = pred.boxes.cpu()
                detections = [(tuple(map(int, xy)), f"{pred.names[int(cls)]} {conf:.2f}")
                              for xy, cls, conf in zip(boxes.xyxy.tolist(), boxes.cls.tolist(),
                                                       boxes.conf.tolist())]
                with self.ready:
                    self.result = (captured, detections, "")
                meter.tick()
                FLOW.add("yolo")
        except Exception as error:
            FLOW.error("YOLO", error)
            print(f"YOLO 중단: {error}", flush=True)
            with self.ready:
                self.result = (None, (), "YOLO stopped - see Pi terminal")


def capture_picam(feed, stop):
    from picamera2 import Picamera2

    detector = LiveDetector()
    meter = FpsMeter("PiCam 미리보기")
    with closing(Picamera2()) as camera:
        config = camera.create_video_configuration(main={"size": (640, 480), "format": "RGB888"},
                                                   controls={"FrameRate": float(PICAM_FPS)})
        camera.start(config)
        worker = Thread(target=detector.run, name="yolo-inference", daemon=True)
        worker.start()
        try:
            while not stop.is_set():
                frame = camera.capture_array("main")
                now = time.monotonic()
                captured, boxes, label = detector.submit(frame, now)
                view = frame.copy()  # 추론에 전달한 원본과 그리기 버퍼 분리
                if captured is not None:
                    age = now - captured
                    label = f"YOLO {age:.1f}s ago"
                    if age <= MAX_BOX_AGE:
                        for (x1, y1, x2, y2), name in boxes:
                            cv2.rectangle(view, (x1, y1), (x2, y2), (80, 255, 90), 2)
                            cv2.putText(view, name, (x1, max(17, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                                        .55, (80, 255, 90), 2)
                cv2.putText(view, label, (8, 470), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
                feed.publish(view)
                meter.tick()
                FLOW.add("picam")
        finally:
            detector.close()
            worker.join(timeout=2)


def capture_thermal(feed, stop):
    import adafruit_mlx90640 as mlx
    import board
    import busio

    judge = Judge()
    snapshots = Path("thermal_snaps")
    snapshots.mkdir(exist_ok=True)
    last_state = None
    last_warning = None
    buf = [0.0] * (H * W)
    i2c = busio.I2C(board.SCL, board.SDA)
    try:
        sensor = mlx.MLX90640(i2c)
        rates = [(16, mlx.RefreshRate.REFRESH_16_HZ), (8, mlx.RefreshRate.REFRESH_8_HZ),
                 (4, mlx.RefreshRate.REFRESH_4_HZ), (2, mlx.RefreshRate.REFRESH_2_HZ),
                 (1, mlx.RefreshRate.REFRESH_1_HZ)]
        rate_index = 0
        failures = 0
        sensor.refresh_rate = rates[rate_index][1]
        FLOW.rate(rates[rate_index][0])
        meter = FpsMeter("열화상 완성 영상")
        while not stop.is_set():
            try:
                sensor.getFrame(buf)
            except (ValueError, RuntimeError) as error:
                if isinstance(error, RuntimeError) and str(error) != "Too many retries":
                    raise
                failures += 1
                FLOW.add("thermal_read_errors")
                FLOW.error("MLX90640", error)
                if failures >= 3 and rate_index + 1 < len(rates):
                    rate_index += 1
                    hz, setting = rates[rate_index]
                    sensor.refresh_rate = setting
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
            temperatures = np.asarray(buf, np.float32).reshape(H, W)
            state, info = judge.update(temperatures, time.monotonic())
            image = heatmap(temperatures, info, state)
            feed.publish(image)
            meter.tick()
            FLOW.add("thermal")
            if state != last_state:
                name = time.strftime("%Y%m%d_%H%M%S") + f"_{state}.png"
                cv2.imwrite(str(snapshots / name), image)
                print(f"MLX90640 {state} · 최고 {info['max_temp']:.1f}°C", flush=True)
                last_state = state
    finally:
        i2c.deinit()


def run_camera(capture, name, feed, stop):
    try:
        capture(feed, stop)
    except Exception as error:
        FLOW.error(name, error)
        print(f"{name} 중단: {error}", flush=True)
        feed.publish(status_image(f"{name} stopped - see Pi terminal"))


def main():
    cv2.setNumThreads(1)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 8080), ThermalWebHandler)
    except OSError as error:
        raise SystemExit(f"8080 포트를 열 수 없습니다: {error}") from error
    with server:
        stop = Event()
        server.picam = JpegFeed()
        server.thermal = JpegFeed()
        workers = []
        try:
            for capture, name, feed in ((capture_picam, "PiCam YOLO", server.picam),
                                         (capture_thermal, "MLX90640", server.thermal)):
                feed.publish(status_image(f"{name}: starting"))
                worker = Thread(target=run_camera, args=(capture, name, feed, stop), daemon=True)
                worker.start()
                workers.append(worker)
            print("카메라 모니터 http://127.0.0.1:8080/", flush=True)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
            server.picam.finish()
            server.thermal.finish()
            for worker in workers:
                worker.join(timeout=3)


if __name__ == "__main__":
    def handle_termination(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, handle_termination)
    with performance_log():
        main()
