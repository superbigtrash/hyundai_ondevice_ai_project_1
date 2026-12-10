# ============================================
# 중앙 서버 (노트북) - 안전 모니터링 대시보드 (CustomTkinter)
# 실행 방법 (파일 하나로 두 화면)
#   python server_gui.py         -> 설비 화면: 모든 토픽(safety/#), 설비 파이 영상(열화상 + RGB)
#   python server_gui.py site    -> 현장 화면: 현장 토픽만, 현장 CAM · 경보 이력 · MQTT 통신 로그 + 제어 줄 사용
#                                   (열화상 CAM · 미착용 캡처 칸은 비워 둠). 두 화면을 동시에 켜도 된다
# - 화면 구성과 문구는 동료 웹 대시보드(dashboard.html)와 같게 맞췄다
#     위: 현장 CAM / 열화상 CAM (실시간 영상 + 원형 상태등)
#     아래: 미착용 캡처 / 경보 이력 / MQTT 통신 로그
# - MQTT 통신 로그: 메시지를 받을 때마다 날짜 · 토픽 · 중요한 값(ZONE, PERSON, MAX, STATE 등)을 한 줄씩 맨 위에 쌓는다
# - 경보 이력: safety/site/event, safety/thermal/event 를 받으면 한 줄 추가
#     열화상(safety/site/thermal) 단계나 위험 구역 침입(safety/site/person_danger)이 바뀌면
#     서버가 MQTT 문서 형식 {"event_id","ts","from","to","message"} 로 이벤트를 만들어 보낸다
# - [자동 판단] 열화상 위험이면 설비 차단(STOP) + 현장 경보, 정상으로 돌아오면 해제
#              위험 구역에 사람이 머물면 현장 경보 ('자동 차단' 스위치로 끄고 켤 수 있음)
# 설치: pip install customtkinter paho-mqtt pillow
# ============================================
import io
import base64
import json
import queue
import sys
import threading
import time
from datetime import datetime
from urllib.request import urlopen

import customtkinter as ctk
import paho.mqtt.client as mqtt
from PIL import Image

# ---------------- 설정 (여기만 바꾸면 됨) ----------------
BROKER = "localhost"        # 노트북에서 실행하니까 localhost
# ---- 실시간 영상 받기 (MJPEG) ----
# 설비 파이의 new_match3.py 가 영상을 http://주소:8081/stream.mjpg 로 내보낸다
#   이 영상은 [왼쪽 열화상 | 오른쪽 RGB(사람 박스·위험구역 표시)]가 붙어 있는 한 장이라
#   서버가 반으로 잘라서 왼쪽 -> "열화상 CAM", 오른쪽 -> "현장 CAM" 칸에 그린다
# 연결 방법 둘 중 하나:
#   (가) SSH 터널: 노트북에서  ssh -L 8081:127.0.0.1:8081 파이사용자@파이IP  를 켜 둔다 -> VIDEO_IP = "127.0.0.1"
#   (나) 파이에서 --web-host 0.0.0.0 을 붙여 실행  -> VIDEO_IP = 파이IP (예: "192.168.20.45")
VIDEO_IP = "192.168.20.50"      # 설비 파이 IP (파이에서 hostname -I 로 확인)
VIDEO_PORT = 8081               # new_match3.py 의 --web 숫자 (기본 8081)
VIDEO_URL = f"http://{VIDEO_IP}:{VIDEO_PORT}/stream.mjpg" if VIDEO_IP else ""
# ---- 현장 화면(site)에서 쓰는 설정 ----
SITE_VIDEO_IP = "192.168.20.206"       # 현장 영상을 보내는 곳. 노트북에서 보내면 127.0.0.1 (""이면 영상 안 받음)
SITE_VIDEO_PORT = 8080            # 현장 프로그램이 영상을 여는 포트
SITE_VIDEO_URL = f"http://{SITE_VIDEO_IP}:{SITE_VIDEO_PORT}/stream.mjpg" if SITE_VIDEO_IP else ""
SITE_TOPICS = ["safety/site/ppe", "safety/site/event", "safety/site/alarm", "safety/site/capture/#", "safety/cctv/counts", "safety/cctv/violation"]
#   site/thermal, site/person_danger 는 이름은 site지만 설비 파이가 보내는 거라 현장 화면에서는 안 받는다

SITE = any(arg in ("site", "--site") for arg in sys.argv[1:])   # 실행할 때 site 또는 --site 를 붙였는지
PUBLISH_EVENTS = not SITE   # 서버가 만든 경보 이벤트를 safety/.../event 로도 보낼지 (현장 화면은 안 보냄: 두 화면이 같은 이벤트를 두 번 보내지 않게)
STALE_SEC = 5               # 이 시간(초) 넘게 안 오면 "수신 지연/중단"

# ---------------- 색상 (dashboard.html과 같은 값) ----------------
BG = "#0c141b"
PANEL = "#17232d"
LINE = "#31414d"
MUTED = "#a5b6c1"
ACCENT = "#7ce1ce"
TEXT = "#eef4f6"
LAMP = {"green": "#65daa5", "yellow": "#f2c766", "red": "#ff8278"}
OFF = "#46535b"             # 꺼진 등
VIEW = "#0a1015"            # 영상 칸 배경

# ---------------- 문구 (dashboard.html / MQTT 문서와 같은 값) ----------------
PPE_LABEL = {"all_worn": "보호구 착용", "no_helmet": "안전모 미착용", "no_vest": "조끼 미착용",
             "no_both": "안전모·조끼 미착용", "unknown": "착용 판정 불가"}
PPE_EVENT = {"all_worn": ("green", "보호구 모두 착용 · 경보 해제"),
             "no_helmet": ("red", "안전모 미착용"),
             "no_vest": ("red", "안전조끼 미착용"),
             "no_both": ("red", "안전모·안전조끼 미착용"),
             "unknown": ("red", "보호구 착용 여부 확인 불가")}
THERMAL_LABEL = {"green": "정상", "yellow": "화재 경보", "red": "화재 확정"}
# 열화상 코드의 state -> 대시보드 단계 (열만으로는 화재 확정을 하지 않으므로 의심까지는 노랑)
STATE_LEVEL = {"NORMAL": "green", "OVERHEAT": "yellow", "FIRE_SUSPECT": "yellow", "FIRE": "red"}
STATE_KOR = {"NORMAL": "정상", "OVERHEAT": "과열 징후", "FIRE_SUSPECT": "화재 의심", "FIRE": "화재"}
# 열화상 단계가 (이전, 지금)으로 바뀔 때 경보 이력 문구
THERMAL_EVENT = {("green", "yellow"): "화재 경보 발생",
                 ("yellow", "red"): "화재 확정",
                 ("green", "red"): "화재 확정",
                 ("red", "yellow"): "화재 경보 단계로 하향",
                 ("yellow", "green"): "화재 경보 해제",
                 ("red", "green"): "화재 해제 · 정상 복귀"}

ctk.set_appearance_mode("dark")

# MQTT 콜백은 다른 스레드에서 실행되기 때문에 화면을 직접 바꾸면 안 된다.
# 그래서 받은 메시지를 이 "우체통"에 넣어두고, 화면 쪽에서 꺼내 쓴다.
inbox = queue.Queue()

# 지금 상태 기억 (바뀔 때만 이벤트·명령을 보내려고)
now_state = {"thermal": "green", "person": False, "ppe": "all_worn", "thermal_time": None}
auto = {"thermal": False, "person": False}
events = {}             # (토픽, event_id) -> 경보 이력 한 줄
captures = {}           # event_id -> JPEG 바이트 (미착용 캡처)
event_count = {"site": 0, "thermal": 0}


# ---------------- MQTT (뒤에서 도는 부분) ----------------

def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code == 0:
        for topic in (SITE_TOPICS if SITE else ["safety/#"]):
            client.subscribe(topic)
        inbox.put(("__online__", True))


def on_disconnect(client, userdata, flags, reason_code, properties):
    inbox.put(("__online__", False))


def on_message(client, userdata, msg):
    inbox.put((msg.topic, msg.payload))       # 바이트 그대로 넣고, 해석은 화면 쪽에서


def send(topic, data):
    """서버 -> 파이로 보내기. 서버도 safety/# 를 구독하니까 보낸 것도 통신 로그에 다시 찍힌다"""
    client.publish(topic, json.dumps(data, ensure_ascii=False))


# ---------------- 실시간 영상 (MJPEG 받아오기) ----------------

class Video(threading.Thread):
    """주소에서 MJPEG를 계속 읽어서 마지막 한 장만 들고 있는다 (화면은 이걸 가져다 그림)"""

    def __init__(self, url, side=None):
        super().__init__(daemon=True)
        self.url = url
        self.side = side        # "left" = 열화상 부분만, "right" = RGB 부분만, None = 전체
        self.frame = None       # PIL 이미지
        self.seq = 0            # 새 프레임이 올 때마다 1씩 증가
        self.time = None        # 마지막으로 받은 시각

    def run(self):
        while self.url:
            try:
                with urlopen(self.url, timeout=5) as stream:
                    buf = b""
                    while True:
                        chunk = stream.read1(65536)
                        if not chunk:
                            break
                        buf += chunk
                        # JPEG 한 장은 FFD8로 시작해서 FFD9로 끝난다 -> 그 사이를 잘라낸다
                        start = buf.find(b"\xff\xd8")
                        end = buf.find(b"\xff\xd9", start + 2)
                        while start != -1 and end != -1:
                            jpg, buf = buf[start:end + 2], buf[end + 2:]
                            try:
                                img = Image.open(io.BytesIO(jpg))
                                img.load()
                                img = self.cut(img)
                                self.frame, self.seq, self.time = img, self.seq + 1, time.monotonic()
                            except OSError:
                                pass
                            start = buf.find(b"\xff\xd8")
                            end = buf.find(b"\xff\xd9", start + 2)
                        if len(buf) > 4_000_000:   # 이상한 데이터가 쌓이면 버림
                            buf = b""
            except Exception:
                pass
            time.sleep(2)                          # 끊기면 2초 뒤 다시 연결

    def cut(self, img):
        """붙어 있는 영상에서 한쪽만 자른다. 파이 코드에서 열화상 너비 = 높이 x 4/3"""
        w, h = img.size
        tw = round(h * 4 / 3)
        if self.side is None or w <= tw:          # 붙은 영상이 아니면 그대로
            return img
        return img.crop((0, 0, tw, h)) if self.side == "left" else img.crop((tw, 0, w, h))

    def age(self):
        return None if self.time is None else time.monotonic() - self.time


# ---------------- 화면 갱신 함수 ----------------

def now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")     # 2026-12-04T16:05:12+09:00


def hms(ts):
    try:
        return datetime.fromisoformat(ts).strftime("%H:%M:%S")
    except (TypeError, ValueError):
        return datetime.now().strftime("%H:%M:%S")


def set_lamp(bulbs, level):
    """원형 등: level 색 하나만 켜고 나머지는 끈다 (level이 None이면 다 끔)"""
    for color, bulb in bulbs.items():
        bulb.configure(fg_color=LAMP[color] if color == level else OFF)


def write(box, text, tag=None, top=False):
    """읽기 전용 글상자에 글 쓰기"""
    box.configure(state="normal")
    box.insert("1.0" if top else "end", text, tag)
    box.configure(state="disabled")


def log_values(path, content):
    """통신 로그에 붙일 값들을 메시지에서 골라낸다 (들어 있는 것만)"""
    if not isinstance(content, dict):
        text = str(content)
        return [text if len(text) <= 60 else text[:60] + "…"]   # JPEG 크기나 JSON이 아닌 글
    d = content
    info = []
    if path in ("cctv/counts", "cctv/violation"):
        for key, name in (("total", "TOTAL"), ("normal", "NORMAL"), ("violation", "VIOLATION")):
            if type(d.get(key)) is int:
                info.append(f"{name} {d[key]}")
    # ZONE: 뜨거운 곳(boxes)이 가운데 감시 구역(ROI) 안에 있으면 IN, 아니면 OUT  (site/thermal)
    if path == "site/thermal" and isinstance(d.get("boxes"), list):
        inside = any(isinstance(b, dict) and b.get("zone") == "inside" for b in d["boxes"])
        info.append("ZONE IN" if inside else "ZONE OUT")
    # PERSON: 사람 수 (person_danger 는 persons 가 사람 목록, 입구는 숫자)
    persons = d.get("persons")
    if isinstance(persons, list):
        info.append(f"PERSON {len(persons)}")
    elif isinstance(persons, int) and not isinstance(persons, bool):
        info.append(f"PERSON {persons}")
    # 위험 구역 침입 (person_danger)
    if path == "site/person_danger":
        if d.get("valid") is False:
            info.append("판정 불가")
        elif d.get("alarm") is True:
            info.append("DANGER")
    if isinstance(d.get("max_temp"), (int, float)):
        info.append(f"MAX {d['max_temp']:.1f} °C")
    state = d.get("state", d.get("level", d.get("thermal_state")))   # 토픽마다 이름이 다름
    if state is not None:
        info.append(f"STATE {state}")
    if isinstance(d.get("color"), str):              # equipment/stage
        info.append(f"COLOR {d['color']}")
    # 보호구
    if "reason" in d:
        info.append(f"PPE {PPE_LABEL.get(d['reason'], d['reason'])}")
    for key, name in (("helmet", "HELMET"), ("vest", "VEST")):
        if isinstance(d.get(key), bool):
            info.append(f"{name} {'O' if d[key] else 'X'}")
    # 명령 / 상태
    if isinstance(d.get("alarm"), str):              # 서버 -> 현장 경보 on/off (person_danger 의 true/false 는 ZONE 으로 표시)
        info.append(f"ALARM {d['alarm']}")
    for key in ("cmd", "motor", "door", "result", "alert", "entry"):
        if d.get(key) is not None:
            info.append(f"{key.upper()} {d[key]}")
    if d.get("passed") is True:
        info.append("PASSED")
    # 경보 이벤트 문구
    if isinstance(d.get("message"), str):
        info.append(d["message"])
    return info


def add_log(topic, content):
    """MQTT 통신 로그: 날짜 · 토픽 · 중요한 값들을 한 줄로, 새 메시지를 맨 위에"""
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    info = log_values(topic.removeprefix("safety/"), content)
    if log_state["empty"]:
        log_box.configure(state="normal")
        log_box.delete("1.0", "end")
        log_state["empty"] = False
    # 맨 위에 넣으니까 줄 끝부터 거꾸로 넣는다 (줄바꿈 -> 값들 -> 토픽 -> 날짜)
    write(log_box, "\n", top=True)
    if info:
        write(log_box, "   " + "   ".join(info), "yellow", top=True)
    write(log_box, topic, "topic", top=True)
    write(log_box, stamp + "   ", "time", top=True)
    # 너무 길어지면 오래된 것 지우기
    lines = int(log_box.index("end-1c").split(".")[0])
    if lines > 1000:
        log_box.configure(state="normal")
        log_box.delete("800.0", "end")
        log_box.configure(state="disabled")


def add_event(path, ev):
    """경보 이력에 한 줄 추가 (같은 토픽에 같은 event_id면 무시)"""
    key = (path, ev.get("event_id"))
    if not ev.get("event_id") or key in events or ev.get("to") not in LAMP or not isinstance(ev.get("message"), str):
        return
    try:
        when = datetime.fromisoformat(ev.get("ts")).timestamp()
    except (TypeError, ValueError):
        when = time.time()
    # order: 같은 초에 여러 개가 와도 나중에 받은 게 위로 가게
    events[key] = dict(ev, source="현장" if path == "site/event" else "열화상", order=(when, len(events) + time.time()))
    if len(events) > 150:
        events.pop(next(iter(events)))
    show_events()
    if path == "site/event":
        show_capture(ev["event_id"])


def show_events():
    """경보 이력 전체를 발생 시각 최신순으로 다시 그림 (최대 50줄)"""
    rows = sorted(events.values(), key=lambda e: e["order"], reverse=True)[:50]
    event_box.configure(state="normal")
    event_box.delete("1.0", "end")
    for e in rows:
        event_box.insert("end", hms(e.get("ts")) + "   " + e["source"] + "\n", "time")
        event_box.insert("end", e["message"] + "\n\n", e["to"])
    if not rows:
        event_box.insert("end", "수신한 경보가 없습니다.", "time")
    event_box.configure(state="disabled")


def make_event(kind, frm, to, message):
    """서버가 직접 경보 이벤트를 만든다. 형식은 MQTT 문서의 발행 예시와 똑같이"""
    event_count[kind] += 1
    ev = {"event_id": f"{kind}-{datetime.now():%H%M%S}-{event_count[kind]:03d}",
          "ts": now_iso(), "from": frm, "to": to, "message": message}
    add_event(f"{kind}/event", ev)
    if PUBLISH_EVENTS:
        send(f"safety/{kind}/event", ev)


def show_capture(event_id):
    """빨간 현장 이벤트와 같은 ID의 캡처 사진이 있으면 미착용 캡처 칸에 표시"""
    ev = events.get(("site/event", event_id))
    if SITE and not (ev and ev.get("cctv")):
        return
    if not ev or ev["to"] != "red" or event_id not in captures:
        return
    try:
        img = Image.open(io.BytesIO(captures[event_id]))
        img.load()
    except OSError:
        return
    draw_image(cap_box, cap_img, cap_wait, img)


def draw_image(box, label, wait, img):
    """영상 칸 크기에 맞춰(비율 유지) 그림을 그린다"""
    w, h = max(box.winfo_width(), 50), max(box.winfo_height(), 50)
    scale = min(w / img.width, h / img.height)
    size = (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
    label.image = ctk.CTkImage(light_image=img, dark_image=img, size=size)
    label.configure(image=label.image, text="")
    label.place(relx=0.5, rely=0.5, anchor="center")
    wait.place_forget()


def show_wait(label, wait, text):
    label.place_forget()
    wait.configure(text=text)
    wait.place(relx=0.5, rely=0.5, anchor="center")


# ---------------- 현장 / 열화상 상태 ----------------

def set_field(reason, ts=None):
    level = "green" if reason == "all_worn" else "red"
    set_lamp(field_bulbs, level)
    field_state.configure(text=f"{PPE_LABEL.get(reason, reason)} · {hms(ts or now_iso())} 판정")


def set_thermal(level, temp, detail=""):
    now_state["thermal_time"] = time.monotonic()
    set_lamp(thermal_bulbs, level)
    text = THERMAL_LABEL.get(level, level)
    thermal_state.configure(text=f"{text} · {detail}" if detail and detail != text else text)
    if isinstance(temp, (int, float)):
        temp_label.configure(text=f"{temp:.1f} °C")


def thermal_changed(level):
    """열화상 단계가 바뀌었을 때: 경보 이력 + 자동 차단"""
    old = now_state["thermal"]
    if level == old:
        return
    now_state["thermal"] = level
    message = THERMAL_EVENT.get((old, level))
    if message:
        make_event("thermal", old, level, message)
    danger = level != "green"
    if danger != auto["thermal"]:
        auto["thermal"] = danger
        if auto_switch.get() == 1:
            if danger:
                send("safety/equipment/cmd", {"cmd": "STOP"})
                send("safety/site/alarm", {"alarm": "on"})
            else:
                send("safety/equipment/cmd", {"cmd": "RUN"})
                if not auto["person"]:          # 위험 구역에 사람이 남아 있으면 경보 유지
                    send("safety/site/alarm", {"alarm": "off"})


def person_changed(alarm):
    """위험 구역 침입이 바뀌었을 때: 경보 이력 + 자동 경보"""
    if alarm == now_state["person"]:
        return
    now_state["person"] = alarm
    auto["person"] = alarm
    if alarm:
        make_event("site", "green", "red", "위험 구역 침입")
    else:
        make_event("site", "red", "green", "위험 구역 침입 해제")
    if auto_switch.get() == 1:
        if alarm:
            send("safety/site/alarm", {"alarm": "on"})
        elif not auto["thermal"]:               # 열화상 위험이 끝났을 때만 경보 끄기
            send("safety/site/alarm", {"alarm": "off"})


def ppe_reason(data):
    """{"helmet": false, "vest": true} 같은 예전 형식 -> reason"""
    helmet, vest = data.get("helmet"), data.get("vest")
    if helmet is None or vest is None:
        return "unknown"
    if helmet and vest:
        return "all_worn"
    if not helmet and not vest:
        return "no_both"
    return "no_helmet" if not helmet else "no_vest"


# ---------------- 받은 메시지 처리 ----------------

def handle(topic, payload):
    path = topic.removeprefix("safety/")

    # 미착용 캡처 사진 (JSON이 아니라 JPEG 바이트)
    if path.startswith("site/capture/"):
        key = path.removeprefix("site/capture/")
        captures[key] = payload
        if len(captures) > 12:
            captures.pop(next(iter(captures)))
        add_log(topic, f"JPEG · {len(payload):,} B")
        show_capture(key)
        return

    text = payload.decode("utf-8", errors="replace")
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    add_log(topic, data if data is not None else text)
    if not isinstance(data, dict):
        return

    if path == "cctv/counts":
        total, normal, violation = (data.get(k) for k in ("total", "normal", "violation"))
        if not all(type(v) is int and v >= 0 for v in (total, normal, violation)) or total != normal + violation:
            return
        level = "red" if violation else ("green" if total else None)
        set_lamp(field_bulbs, level)
        field_state.configure(text=f"전체: {total}명 | 정상: {normal}명 | 위반: {violation}명")
        now_state["cctv_time"] = time.monotonic()
        return

    if path == "cctv/violation":
        event_id = data.get("event_id")
        violation = data.get("violation")
        if not isinstance(event_id, str) or not event_id or type(violation) is not int or violation <= 0:
            return
        # 기존 site/event ID와 충돌하지 않도록 CCTV 접두사 사용
        event_id = "cctv-" + event_id
        reason = data.get("reason")
        ts = data.get("timestamp") or now_iso()
        message = f"안전장비 미착용 작업자 {violation}명 감지"
        if reason == "REMINDER":
            message += " (지속 위반)"
        elif reason == "INCREASE":
            message += " (위반 인원 증가)"
        ev = {"event_id": event_id, "ts": ts, "from": "green" if reason == "START" else "red",
              "to": "red", "message": message, "cctv": True}
        encoded = data.get("image_base64")
        if isinstance(encoded, str) and encoded:
            try:
                jpeg = base64.b64decode(encoded, validate=True)
                with Image.open(io.BytesIO(jpeg)) as img:
                    img.verify()
                captures[event_id] = jpeg
                if len(captures) > 12:
                    captures.pop(next(iter(captures)))
            except (ValueError, OSError) as exc:
                print(f"[CAPTURE ERROR] {exc}", flush=True)
        add_event("site/event", ev)
        show_capture(event_id)
        return

    if path == "site/ppe":                       # 현장 보호구 상태
        now_state.pop("cctv_time", None)
        if "reason" in data:                     # 팀 명세 형식 {"level","reason","ts"}
            set_field(data["reason"], data.get("ts"))
        else:                                    # 예전 형식 {"helmet","vest"} -> 서버가 이벤트도 만든다
            reason = ppe_reason(data)
            set_field(reason)
            if reason != now_state["ppe"]:
                now_state["ppe"] = reason
                level, message = PPE_EVENT[reason]
                make_event("site", "red" if level == "green" else "green", level, message)

    elif path == "thermal/state":                # 팀 명세 형식 {"level","max_temp","ts"}
        level = data.get("level")
        if level in LAMP:
            set_thermal(level, data.get("max_temp"))
            thermal_changed(level)

    elif path == "site/thermal":                 # 열화상 코드가 실제로 보내는 형식 {"state","max_temp",...}
        state = data.get("state")
        level = STATE_LEVEL.get(state)
        if level is None:                        # state 없이 온도만 오면 온도만 표시
            if isinstance(data.get("max_temp"), (int, float)):
                temp_label.configure(text=f"{data['max_temp']:.1f} °C")
                now_state["thermal_time"] = time.monotonic()
            return
        set_thermal(level, data.get("max_temp"), STATE_KOR.get(state, state))
        thermal_changed(level)

    elif path == "site/person_danger":           # 위험 구역 침입 (valid가 false면 판정 불가라 무시)
        if data.get("valid") is not False:
            person_changed(bool(data.get("alarm")))

    elif path in ("site/event", "thermal/event"):   # 파이가 직접 보낸 경보 이벤트
        add_event(path, data)


def check_inbox():
    """0.1초마다 우체통을 비운다"""
    while not inbox.empty():
        topic, payload = inbox.get()
        if topic == "__online__":
            broker_pill.configure(text="MQTT 연결됨" if payload else "MQTT 연결 대기",
                                  text_color=ACCENT if payload else MUTED)
        else:
            handle(topic, payload)
    root.after(100, check_inbox)


def tick():
    """1초마다: 시계, 열화상 수신 지연 확인"""
    clock.configure(text=datetime.now().strftime("%H:%M:%S"))
    t = now_state["thermal_time"]
    if t is not None and time.monotonic() - t > STALE_SEC:
        set_lamp(thermal_bulbs, None)
        thermal_state.configure(text="측정 수신 지연")
        temp_label.configure(text="— °C")
    cctv_time = now_state.get("cctv_time")
    if cctv_time is not None and time.monotonic() - cctv_time > STALE_SEC:
        set_lamp(field_bulbs, None)
        field_state.configure(text="CCTV 판정 수신 지연")
    root.after(1000, tick)


def draw_videos():
    """약 15fps로, 새 영상 프레임이 있으면 그린다"""
    for video, box, label, wait in ((field_video, field_box, field_img, field_wait),
                                    (thermal_video, thermal_box, thermal_img, thermal_wait)):
        age = video.age()
        if age is None or age > STALE_SEC:
            text = "영상 수신 대기" if age is None else "영상 수신 중단"
            if not video.url:                          # 이 칸은 안 씀
                text = "—"
            else:
                text += "\n" + video.url.removeprefix("http://")   # 어느 주소(IP:포트)를 기다리는지 보여줌
            show_wait(label, wait, text)
            label.seq = -1
        elif video.seq != getattr(label, "seq", -1):
            label.seq = video.seq
            draw_image(box, label, wait, video.frame)
    root.after(66, draw_videos)


# ---------------- 화면 만들기 ----------------

root = ctk.CTk(fg_color=BG)
TITLE = "현장 안전 모니터링" if SITE else "설비 안전 모니터링"
root.title(TITLE)
root.geometry("1400x900")

FONT = "Malgun Gothic"
font_h1 = ctk.CTkFont(FONT, 28, "bold")
font_h2 = ctk.CTkFont(FONT, 17, "bold")
font_body = ctk.CTkFont(FONT, 15)
font_bold = ctk.CTkFont(FONT, 15, "bold")
font_small = ctk.CTkFont(FONT, 12)
font_num = ctk.CTkFont(FONT, 32, "bold")
font_mono = ctk.CTkFont("Consolas", 12)


def panel(parent, title, small):
    """제목 줄이 있는 카드"""
    card = ctk.CTkFrame(parent, fg_color=PANEL, border_color=LINE, border_width=1, corner_radius=12)
    bar = ctk.CTkFrame(card, fg_color="transparent")
    bar.pack(fill="x", padx=16, pady=(10, 6))
    ctk.CTkLabel(bar, text=title, font=font_h2, text_color=TEXT).pack(side="left")
    ctk.CTkLabel(bar, text=small, font=font_small, text_color=MUTED).pack(side="right")
    return card


def view(card, height, wait_text="영상 수신 대기"):
    """영상(사진) 칸: 그림 라벨 + 대기 문구"""
    box = ctk.CTkFrame(card, fg_color=VIEW, height=height, corner_radius=0)
    box.pack(fill="x", padx=1)
    img = ctk.CTkLabel(box, text="")
    wait = ctk.CTkLabel(box, text=wait_text, font=font_body, text_color=MUTED)
    wait.place(relx=0.5, rely=0.5, anchor="center")
    return box, img, wait


def foot(card, colors, text):
    """카드 맨 아래 줄: 원형 상태등(초록/노랑/빨강) + 상태 글자"""
    row = ctk.CTkFrame(card, fg_color="transparent")
    row.pack(side="bottom", fill="x", padx=16, pady=(8, 12))
    ctk.CTkFrame(card, fg_color=LINE, height=1).pack(side="bottom", fill="x", padx=1)
    bulbs = {}
    for color in colors:
        bulb = ctk.CTkFrame(row, width=20, height=20, corner_radius=10, fg_color=OFF)
        bulb.pack(side="left", padx=3)
        bulbs[color] = bulb
    state = ctk.CTkLabel(row, text=text, font=font_bold, text_color=TEXT)
    state.pack(side="left", padx=10)
    return bulbs, state


def textbox(card, font):
    box = ctk.CTkTextbox(card, fg_color=PANEL, text_color=TEXT, font=font, wrap="char", border_width=0)
    box.pack(fill="both", expand=True, padx=8, pady=(0, 10))
    box.tag_config("time", foreground=MUTED)
    box.tag_config("topic", foreground=ACCENT)
    box.tag_config("msg", foreground="#d1dbe1")
    box.tag_config("red", foreground=LAMP["red"])
    box.tag_config("yellow", foreground=LAMP["yellow"])
    box.tag_config("green", foreground=TEXT)
    box.configure(state="disabled")
    return box


# 머리글: 제목 + MQTT 연결 상태 + 시계
header = ctk.CTkFrame(root, fg_color="transparent")
header.pack(fill="x", padx=36, pady=(18, 0))
ctk.CTkLabel(header, text=TITLE, font=font_h1, text_color=TEXT).pack(side="left")
clock = ctk.CTkLabel(header, text="", font=font_body, text_color=MUTED)
clock.pack(side="right")
broker_pill = ctk.CTkLabel(header, text="MQTT 연결 대기", font=font_small, text_color=MUTED,
                           fg_color=PANEL, corner_radius=12, height=26, width=120)
broker_pill.pack(side="right", padx=16)
ctk.CTkFrame(root, fg_color=LINE, height=1).pack(fill="x", padx=36, pady=14)

# 맨 아래 제어 줄: 수동 버튼 + 자동 차단 스위치 (서버 -> 파이 명령)
ctrl = ctk.CTkFrame(root, fg_color=PANEL, border_color=LINE, border_width=1, corner_radius=12)
ctrl.pack(side="bottom", fill="x", padx=36, pady=(0, 18))
ctk.CTkLabel(ctrl, text="제어", font=font_h2, text_color=TEXT).pack(side="left", padx=16, pady=10)
buttons = [("설비 차단", LAMP["red"], lambda: send("safety/equipment/cmd", {"cmd": "STOP"})),
           ("설비 해제", LAMP["green"], lambda: send("safety/equipment/cmd", {"cmd": "RUN"})),
           ("경보 켜기", LAMP["yellow"], lambda: send("safety/site/alarm", {"alarm": "on"})),
           ("경보 끄기", OFF, lambda: send("safety/site/alarm", {"alarm": "off"}))]
for text, color, cmd in buttons:
    ctk.CTkButton(ctrl, text=text, font=font_bold, width=110, height=34, fg_color=color,
                  text_color=BG if color != OFF else TEXT, hover_color=LINE,
                  command=cmd).pack(side="left", padx=5, pady=10)
auto_switch = ctk.CTkSwitch(ctrl, text="자동 차단 (열화상·위험 구역)", font=font_body,
                            text_color=TEXT, progress_color=LAMP["green"])
auto_switch.pack(side="right", padx=16)
auto_switch.select()

body = ctk.CTkFrame(root, fg_color="transparent")
body.pack(fill="both", expand=True, padx=36, pady=(0, 14))

# 위 줄: 현장 CAM / 열화상 CAM
top = ctk.CTkFrame(body, fg_color="transparent")
top.pack(fill="x")
top.grid_columnconfigure(0, weight=173, uniform="top")
top.grid_columnconfigure(1, weight=100, uniform="top")

c_field = panel(top, "현장 CAM", "Pi 3 · YOLO26")
c_field.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
field_bulbs, field_state = foot(c_field, ["green", "red"], "판정 수신 대기")
field_box, field_img, field_wait = view(c_field, 330)

c_thermal = panel(top, "열화상 CAM", "Pi 1 · MLX90640")
c_thermal.grid(row=0, column=1, sticky="nsew", padx=(7, 0))
thermal_bulbs, thermal_state = foot(c_thermal, ["green", "yellow", "red"], "—" if SITE else "측정 수신 대기")
thermal_box, thermal_img, thermal_wait = view(c_thermal, 250)
readout = ctk.CTkFrame(c_thermal, fg_color="transparent")
readout.pack(fill="both", expand=True, padx=16)
ctk.CTkLabel(readout, text="최고 온도", font=font_body, text_color=TEXT).pack(side="left")
temp_label = ctk.CTkLabel(readout, text="— °C", font=font_num, text_color=ACCENT)
temp_label.pack(side="right")

# 아래 줄: 미착용 캡처 / 경보 이력 / MQTT 통신 로그
bottom = ctk.CTkFrame(body, fg_color="transparent")
bottom.pack(fill="both", expand=True, pady=(14, 0))
for col, weight in enumerate((95, 95, 155)):
    bottom.grid_columnconfigure(col, weight=weight, uniform="bottom")
bottom.grid_rowconfigure(0, weight=1)

c_cap = panel(bottom, "미착용 캡처", "최근 감지")
c_cap.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
cap_box, cap_img, cap_wait = view(c_cap, 160, "캡처 수신 대기")
cap_box.pack_configure(fill="both", expand=True, pady=(0, 12))   # 글씨를 뺀 자리까지 사진 칸을 늘림

c_event = panel(bottom, "경보 이력", "발생 시각")
c_event.grid(row=0, column=1, sticky="nsew", padx=7)
event_box = textbox(c_event, ctk.CTkFont(FONT, 14))

c_log = panel(bottom, "MQTT 통신 로그", "날짜 · 토픽 · 값")
c_log.grid(row=0, column=2, sticky="nsew", padx=(7, 0))
log_box = textbox(c_log, font_mono)
log_state = {"empty": True}
write(log_box, "수신한 메시지가 없습니다.", "time")

show_events()

# ---------------- 시작 ----------------

if SITE:
    field_video = Video(SITE_VIDEO_URL)          # 현장 파이 영상 전체
    thermal_video = Video("")                    # 안 씀
else:
    field_video = Video(VIDEO_URL, "right")      # 같은 영상을 두 번 받아서 한쪽씩 쓴다
    thermal_video = Video(VIDEO_URL, "left")
field_video.start()
thermal_video.start()

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="server_site" if SITE else "server")   # 이름이 달라야 두 화면을 같이 켤 수 있음
client.on_connect = on_connect
client.on_disconnect = on_disconnect
client.on_message = on_message
client.connect_async(BROKER, 1883)  # 브로커가 꺼져 있어도 창은 뜨고, 켜지면 알아서 접속
client.loop_start()


def on_close():
    client.loop_stop()
    client.disconnect()
    root.destroy()


root.protocol("WM_DELETE_WINDOW", on_close)
root.after(100, check_inbox)
root.after(0, tick)
root.after(66, draw_videos)
root.mainloop()
