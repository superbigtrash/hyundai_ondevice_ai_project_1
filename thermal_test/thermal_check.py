"""열화상(MLX90640) 픽셀 체크로 과열·화재 징후 판단 (라즈베리파이, 현장 감시부)

팀 원칙 (flowcharts/README.md)
  - 열화상은 "지정 구역의 표면 온도 · 상승 추세 · 과열 영역"을 본다
  - 고온 감지만으로 화재를 확정하지 않는다 → 열만으로는 '화재 의심'까지만, 확정은 RGB 불꽃 모델과 같이 볼 때
  - RGB로 학습한 모델을 열화상 영상에 바로 쓰지 않는다 → 열화상은 픽셀 온도 규칙으로만 판단

MLX90640: 32x24 = 768픽셀, 픽셀마다 온도(°C)가 나옴. 한 픽셀이 넓은 면적의 평균이라
  멀리 있는 작은 불꽃은 실제보다 낮게 찍힘 → 최고 온도 하나보다 "뜨거운 픽셀 수"와 "상승 속도"를 같이 본다.

판정 (매 프레임, 아래 값은 옵션으로 조절)
  NORMAL      정상
  OVERHEAT    과열 징후: 최고온도 ≥ --warn(50°C)  또는  (최고온도 ≥ --rise-min(40°C) 이면서 상승 ≥ --rise(3°C/초))
  FIRE_SUSPECT 화재 의심(열): --fire(80°C) 이상 픽셀이 --min-pixels개 이상인 상태가 --hold 프레임 연속
  FIRE        화재: FIRE_SUSPECT 동안 RGB 불꽃 모델이 최근 --rgb-window(4)번 중 --rgb-min-hits(2)번 이상 불꽃을 봄
              (--rgb-weights를 줬을 때만. 한 번 확정되면 열 조건이 유지되는 동안 화재 유지)
  상태가 바뀔 때 히트맵 사진 저장 + MQTT 전송

입력 (--source)
  mlx       실제 센서 (I2C). 준비:
              sudo raspi-config → Interface Options → I2C 켜기
              /boot/firmware/config.txt 에 dtparam=i2c_arm_baudrate=400000 (빠른 갱신에 필요)
              pip install adafruit-circuitpython-mlx90640 adafruit-blinka   (venv 안에서)
  sim       가상 센서 (하드웨어 없이 시험). 상온 → 사람 → 과열 → 불꽃 순서로 바뀜
  파일.npy  저장해 둔 프레임 다시 재생 (--record로 저장 가능, 모양 [프레임, 24, 32])

사용법
    python thermal_check.py --source sim                          # 하드웨어 없이 동작 확인
    python thermal_check.py --source mlx --mqtt 192.168.137.1     # 실제 센서 + MQTT 전송
    python thermal_check.py --source mlx --record thermal_log.npy # 프레임 저장 (임계값 정할 때)
    python thermal_check.py --source mlx --rgb-weights fire_y26_480x288_int8_ncnn_model --rgb-source picam
"""

import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

H, W = 24, 32
STATES = ["NORMAL", "OVERHEAT", "FIRE_SUSPECT", "FIRE"]
KOR = {"NORMAL": "정상", "OVERHEAT": "과열 징후", "FIRE_SUSPECT": "화재 의심(열)", "FIRE": "화재"}


# ───────────────────────── 입력 ─────────────────────────

class MLXSource:
    def __init__(self, hz):
        import board
        import busio
        import adafruit_mlx90640 as mlx

        i2c = busio.I2C(board.SCL, board.SDA, frequency=400_000)
        self.dev = mlx.MLX90640(i2c)
        rates = {1: mlx.RefreshRate.REFRESH_1_HZ, 2: mlx.RefreshRate.REFRESH_2_HZ,
                 4: mlx.RefreshRate.REFRESH_4_HZ, 8: mlx.RefreshRate.REFRESH_8_HZ}
        self.dev.refresh_rate = rates[hz]
        self.buf = [0.0] * (H * W)

    def read(self):
        for _ in range(3):                           # I2C 읽기 오류가 가끔 나서 재시도
            try:
                self.dev.getFrame(self.buf)
                return np.array(self.buf, np.float32).reshape(H, W)
            except ValueError:
                continue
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

    def __init__(self, weights, source, conf):
        from ultralytics import YOLO

        self.model = YOLO(weights, task="detect")
        self.fire_id = next(i for i, n in self.model.names.items() if n == "fire")
        self.conf = conf
        if source == "picam":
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
    def __init__(self, a, hz):
        self.a = a
        self.hist = deque(maxlen=max(2, int(a.rise_window * hz) + 1))   # (시각, 최고온도)
        self.streak = 0

    def update(self, f, now):
        a = self.a
        mx = float(f.max())
        hot_warn = int((f >= a.warn).sum())
        hot_fire = int((f >= a.fire).sum())
        self.hist.append((now, mx))
        t0, m0 = self.hist[0]
        rise = (mx - m0) / (now - t0) if now > t0 else 0.0
        # 가장 큰 뜨거운 덩어리 크기 (흩어진 잡음 픽셀이 아니라 붙어 있는 영역인지)
        n, lab, stats, _ = cv2.connectedComponentsWithStats((f >= a.fire).astype(np.uint8), connectivity=8)
        blob = int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0

        self.streak = self.streak + 1 if blob >= a.min_pixels else 0
        if self.streak >= a.hold:
            state = "FIRE_SUSPECT"
        elif mx >= a.warn or (rise >= a.rise and mx >= a.rise_min):     # 사람이 들어올 때(34°C)는 무시
            state = "OVERHEAT"
        else:
            state = "NORMAL"
        y, x = np.unravel_index(int(f.argmax()), f.shape)
        return state, {"max_temp": round(mx, 1), "mean_temp": round(float(f.mean()), 1),
                       "rise_c_per_s": round(rise, 2), "hot_pixels": hot_fire, "warn_pixels": hot_warn,
                       "hot_blob": blob, "hotspot": [int(x), int(y)]}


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
    txt = f"{state}  max {info['max_temp']:.1f}C  hot {info['hot_pixels']}px  rise {info['rise_c_per_s']:+.1f}C/s"
    cv2.putText(img, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return img


# ───────────────────────── main ─────────────────────────

def main(a):
    if a.source == "mlx":
        src = MLXSource(a.hz)
    elif a.source == "sim":
        src = SimSource(a.hz)
    else:
        src = FileSource(a.source, a.hz)
    rgb = RGBFire(a.rgb_weights, a.rgb_source, a.rgb_conf) if a.rgb_weights else None

    client = None
    if a.mqtt:
        import paho.mqtt.client as mqtt
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="pi_site_thermal")
        client.connect(a.mqtt, 1883)
        client.loop_start()

    out = Path(a.snapshots)
    out.mkdir(exist_ok=True)
    judge = Judge(a, a.hz)
    confirm = FireConfirm(a.rgb_window, a.rgb_min_hits)
    rec, last_state, last_pub, t_start = [], None, 0.0, time.time()
    print(f"입력 {a.source} | {a.hz}Hz | 과열 {a.warn}°C 또는 +{a.rise}°C/s | "
          f"화재 의심 {a.fire}°C 이상 {a.min_pixels}픽셀 × {a.hold}프레임 | RGB 확인 {'켬' if rgb else '끔'}")

    while True:
        f = src.read()
        if f is None:
            if a.source not in ("mlx",):
                break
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
        if confirm.hist:
            info["rgb_hits"] = f"{sum(confirm.hist)}/{len(confirm.hist)}"
        info["state"] = state

        el = now - t_start
        print(f"{el:6.1f}s  {KOR[state]:10s} 최고 {info['max_temp']:6.1f}°C  평균 {info['mean_temp']:5.1f}°C  "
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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="MLX90640 열화상 과열/화재 징후 판단")
    p.add_argument("--source", default="sim", help="mlx / sim / 저장한 .npy 파일")
    p.add_argument("--hz", type=int, default=4, choices=[1, 2, 4, 8], help="센서 갱신 속도")
    p.add_argument("--warn", type=float, default=50.0, help="과열 징후 온도(°C)")
    p.add_argument("--fire", type=float, default=80.0, help="화재 의심 픽셀 온도(°C)")
    p.add_argument("--min-pixels", type=int, default=3, help="화재 의심: 붙어 있는 뜨거운 픽셀 수")
    p.add_argument("--hold", type=int, default=4, help="화재 의심: 연속 프레임 수 (4Hz면 1초)")
    p.add_argument("--rise", type=float, default=3.0, help="과열 징후: 최고온도 상승 속도(°C/초)")
    p.add_argument("--rise-window", type=float, default=3.0, help="상승 속도를 재는 구간(초)")
    p.add_argument("--rise-min", type=float, default=40.0, help="상승 속도 조건은 최고온도가 이 값 이상일 때만")
    p.add_argument("--rgb-weights", help="불꽃 NCNN 모델 폴더 (주면 화재 의심일 때 RGB로 확인)")
    p.add_argument("--rgb-source", default="picam", help="picam / 카메라 번호 / 영상 파일")
    p.add_argument("--rgb-conf", type=float, default=0.35)
    p.add_argument("--rgb-window", type=int, default=4, help="화재 확정: 최근 RGB 확인 횟수")
    p.add_argument("--rgb-min-hits", type=int, default=2, help="화재 확정: 그중 불꽃을 본 횟수")
    p.add_argument("--mqtt", help="브로커 IP (예: 192.168.137.1). 없으면 전송 안 함")
    p.add_argument("--pub-every", type=float, default=2.0, help="상태가 같아도 이 간격(초)마다 전송")
    p.add_argument("--snapshots", default="thermal_snaps")
    p.add_argument("--record", help="프레임을 .npy로 저장 (임계값 정할 때)")
    p.add_argument("--seconds", type=float, default=0, help="이 시간 뒤 종료 (0이면 계속)")
    main(p.parse_args())
