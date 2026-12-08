# ============================================
# 중앙 서버 (노트북) - 통합 안전 모니터링 대시보드 (CustomTkinter)
# 실행:  python server_gui.py          (설비 화면 + 현장 화면을 한 창으로 합침)
#
# - 위: 카메라 칸 3개 (가로 한 줄)
#     현장 CAM  : 현장 CCTV 파이 영상 (보호구 미착용 인원)
#     설비 CAM  : 설비 파이 RGB 영상 (위험 구역 침입) + 설비 상태(정상/경보/확정, 모터)
#     열화상 CAM: 설비 파이 열화상 + 최고 온도
#   칸을 클릭하면 크게 보기, 한 번 더 클릭하면 원래대로
#   (입구 키오스크는 영상 칸 없이 통신 로그와 경보 이력에 [입구]로 나온다)
# - 아래: 미착용 캡처 / 경보 이력 / MQTT 통신 로그
#     통신 로그와 경보 이력은 한곳에 모아서 [설비] [현장] [입구] [서버] 를 붙여 보여준다
# - [자동 판단] 열화상이 화재 확정(빨강)이면 설비 차단(STOP) + 현장 경보, 확정이 풀리면 해제(RUN)
#              (과열 징후·화재 의심(노랑)은 경보 이력에만 남기고 차단하지 않는다)
#              위험 구역에 사람이 머물면 현장 경보 ('자동 차단' 스위치로 끄고 켤 수 있음)
# - 설비 명령(safety/equipment/cmd)은 입구 키오스크도 받는다: STOP = 입구 화재 경고 + 대피용 문 개방, RUN = 해제
#   (retain 으로 보내서 키오스크를 나중에 켜도 현재 상태를 받는다. 설비 파이는 retain 을 무시하므로 영향 없음)
# 설치: pip install customtkinter paho-mqtt pillow
# ============================================
import io
import base64
import json
import queue
import threading
import time
from datetime import datetime
from urllib.request import urlopen

import customtkinter as ctk
import paho.mqtt.client as mqtt
from PIL import Image

# ---------------- 설정 (여기만 바꾸면 됨) ----------------
BROKER = "localhost"        # 노트북에서 실행하니까 localhost
# 설비 파이 영상: [왼쪽 열화상 | 오른쪽 RGB] 가 붙은 한 장 -> 한 번만 받아서 반씩 잘라 두 칸에 그린다
#   (가) SSH 터널: ssh -L 8081:127.0.0.1:8081 파이사용자@파이IP 를 켜 두고 EQUIP_VIDEO_IP = "127.0.0.1"
#   (나) 파이에서 --web-host 0.0.0.0 으로 실행하고 EQUIP_VIDEO_IP = 파이 IP
EQUIP_VIDEO_IP = "192.168.20.50"     # 설비 파이 IP (파이에서 hostname -I 로 확인). ""이면 영상 안 받음
EQUIP_VIDEO_PORT = 8081
SITE_VIDEO_IP = "192.168.20.45"     # 현장 CCTV 파이 IP. ""이면 영상 안 받음
SITE_VIDEO_PORT = 8080
STALE_SEC = 5               # 이 시간(초) 넘게 안 오면 "수신 지연/중단"


def stream_url(ip, port):
    return f"http://{ip}:{port}/stream.mjpg" if ip else ""


# ---------------- 색상 ----------------
BG = "#0c141b"
PANEL = "#17232d"
LINE = "#31414d"
MUTED = "#a5b6c1"
ACCENT = "#7ce1ce"
TEXT = "#eef4f6"
LAMP = {"green": "#65daa5", "yellow": "#f2c766", "red": "#ff8278"}
OFF = "#46535b"             # 꺼진 등
VIEW = "#0a1015"            # 영상 칸 배경
# 로그·이력 앞에 붙는 [출처] 색
SOURCE_COLOR = {"설비": "#f2a766", "현장": "#7cc4e1", "입구": "#c79bf2", "서버": ACCENT, "기타": MUTED}

# ---------------- 문구 ----------------
PPE_LABEL = {"all_worn": "보호구 착용", "no_helmet": "안전모 미착용", "no_vest": "조끼 미착용",
             "no_both": "안전모·조끼 미착용", "unknown": "착용 판정 불가"}
PPE_EVENT = {"all_worn": ("green", "보호구 모두 착용 · 경보 해제"),
             "no_helmet": ("red", "안전모 미착용"),
             "no_vest": ("red", "안전조끼 미착용"),
             "no_both": ("red", "안전모·안전조끼 미착용"),
             "unknown": ("red", "보호구 착용 여부 확인 불가")}
THERMAL_LABEL = {"green": "정상", "yellow": "화재 경보", "red": "화재 확정"}
STATE_LEVEL = {"NORMAL": "green", "OVERHEAT": "yellow", "FIRE_SUSPECT": "yellow", "FIRE": "red"}
STATE_KOR = {"NORMAL": "정상", "OVERHEAT": "과열 징후", "FIRE_SUSPECT": "화재 의심", "FIRE": "화재"}
THERMAL_EVENT = {("green", "yellow"): "화재 경보 발생",
                 ("yellow", "red"): "화재 확정",
                 ("green", "red"): "화재 확정",
                 ("red", "yellow"): "화재 경보 단계로 하향",
                 ("yellow", "green"): "화재 경보 해제",
                 ("red", "green"): "화재 해제 · 정상 복귀"}
STAGE_KOR = {"green": "정상", "yellow": "화재 경보", "red": "화재 확정", "off": "신호 없음"}

ctk.set_appearance_mode("dark")

# MQTT 콜백은 다른 스레드에서 실행되므로 화면을 직접 바꾸지 않고 우체통에 넣는다
inbox = queue.Queue()

now_state = {"thermal": "green", "person": False, "ppe": "all_worn", "thermal_time": None,
             "stage": None, "motor": None,
             "entrance_alert": False}
auto = {"thermal": False, "person": False}
events = {}             # (토픽, event_id) -> 경보 이력 한 줄
captures = {}           # event_id -> JPEG 바이트 (미착용 캡처)
event_count = {"site": 0, "thermal": 0, "entrance": 0}


def source_of(path):
    """토픽(safety/ 뒤) -> 어느 파트에서 온 메시지인지"""
    if path == "equipment/cmd":
        return "서버"                               # 서버가 보낸 설비 명령
    if path.startswith("entrance/"):
        return "입구"
    if path.startswith(("cctv/", "site/capture/")) or path in ("site/ppe", "site/alarm", "site/event"):
        return "현장"
    if path.startswith(("equipment/", "thermal/")) or path in ("site/thermal", "site/person_danger"):
        return "설비"
    return "기타"


# ---------------- MQTT ----------------

def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code == 0:
        client.subscribe("safety/#")
        inbox.put(("__online__", True))


def on_disconnect(client, userdata, flags, reason_code, properties):
    inbox.put(("__online__", False))


def on_message(client, userdata, msg):
    inbox.put((msg.topic, msg.payload))


def send(topic, data):
    """서버 -> 파이로 보내기. 서버도 safety/# 를 구독하니까 보낸 것도 통신 로그에 다시 찍힌다
    설비 명령(STOP/RUN)은 retain: 입구 키오스크를 나중에 켜도 지금 차단 중인지 안다 (설비 파이는 retain 무시)"""
    retain = topic == "safety/equipment/cmd"
    client.publish(topic, json.dumps(data, ensure_ascii=False), retain=retain)


# ---------------- 실시간 영상 (MJPEG) ----------------

class Video(threading.Thread):
    """주소에서 MJPEG를 계속 읽어서 마지막 한 장만 들고 있는다 (자르기는 그리는 쪽에서)"""

    def __init__(self, url):
        super().__init__(daemon=True)
        self.url = url
        self.frame = None
        self.seq = 0
        self.time = None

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
                        start = buf.find(b"\xff\xd8")                 # JPEG 시작
                        end = buf.find(b"\xff\xd9", start + 2)        # JPEG 끝
                        while start != -1 and end != -1:
                            jpg, buf = buf[start:end + 2], buf[end + 2:]
                            try:
                                img = Image.open(io.BytesIO(jpg))
                                img.load()
                                self.frame, self.seq, self.time = img, self.seq + 1, time.monotonic()
                            except OSError:
                                pass
                            start = buf.find(b"\xff\xd8")
                            end = buf.find(b"\xff\xd9", start + 2)
                        if len(buf) > 4_000_000:
                            buf = b""
            except Exception:
                pass
            time.sleep(2)

    def age(self):
        return None if self.time is None else time.monotonic() - self.time


def cut(img, side):
    """설비 파이의 붙은 영상에서 한쪽만 자른다. 열화상 너비 = 높이 x 4/3"""
    w, h = img.size
    tw = round(h * 4 / 3)
    if side is None or w <= tw:
        return img
    return img.crop((0, 0, tw, h)) if side == "left" else img.crop((tw, 0, w, h))


# ---------------- 공통 화면 함수 ----------------

def now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def hms(ts):
    try:
        return datetime.fromisoformat(ts).strftime("%H:%M:%S")
    except (TypeError, ValueError):
        return datetime.now().strftime("%H:%M:%S")


def set_lamp(bulbs, level):
    for color, bulb in bulbs.items():
        bulb.configure(fg_color=LAMP[color] if color == level else OFF)


def write(box, text, tag=None, top=False):
    box.configure(state="normal")
    box.insert("1.0" if top else "end", text, tag)
    box.configure(state="disabled")


def log_values(path, content):
    """통신 로그에 붙일 값들을 메시지에서 골라낸다"""
    if not isinstance(content, dict):
        text = str(content)
        return [text if len(text) <= 60 else text[:60] + "…"]
    d = content
    info = []
    if path in ("cctv/counts", "cctv/violation"):
        for key, name in (("total", "TOTAL"), ("normal", "NORMAL"), ("violation", "VIOLATION")):
            if type(d.get(key)) is int:
                info.append(f"{name} {d[key]}")
    if path == "site/thermal" and isinstance(d.get("boxes"), list):
        inside = any(isinstance(b, dict) and b.get("zone") == "inside" for b in d["boxes"])
        info.append("ZONE IN" if inside else "ZONE OUT")
    persons = d.get("persons")
    if isinstance(persons, list):
        info.append(f"PERSON {len(persons)}")
    elif isinstance(persons, int) and not isinstance(persons, bool):
        info.append(f"PERSON {persons}")
    if path == "site/person_danger":
        if d.get("valid") is False:
            info.append("판정 불가")
        elif d.get("alarm") is True:
            info.append("DANGER")
    if isinstance(d.get("max_temp"), (int, float)):
        info.append(f"MAX {d['max_temp']:.1f} °C")
    state = d.get("state", d.get("level", d.get("thermal_state")))
    if state is not None:
        info.append(f"STATE {state}")
    if isinstance(d.get("color"), str):
        info.append(f"COLOR {d['color']}")
    if "reason" in d:
        info.append(f"PPE {PPE_LABEL.get(d['reason'], d['reason'])}")
    for key, name in (("helmet", "HELMET"), ("vest", "VEST")):
        if isinstance(d.get(key), bool):
            info.append(f"{name} {'O' if d[key] else 'X'}")
    if isinstance(d.get("alarm"), str):
        info.append(f"ALARM {d['alarm']}")
    for key in ("cmd", "motor", "door", "mode", "result", "alert", "entry"):
        if d.get(key) is not None:
            info.append(f"{key.upper()} {d[key]}")
    if d.get("passed") is True:
        info.append("PASSED")
    if isinstance(d.get("message"), str):
        info.append(d["message"])
    return info


def add_log(topic, content):
    """통합 통신 로그: 날짜 · [출처] · 토픽 · 값  (새 메시지를 맨 위에)"""
    path = topic.removeprefix("safety/")
    src = source_of(path)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    info = log_values(path, content)
    if log_state["empty"]:
        log_box.configure(state="normal")
        log_box.delete("1.0", "end")
        log_state["empty"] = False
    # 맨 위에 넣으니까 줄 끝부터 거꾸로 넣는다
    write(log_box, "\n", top=True)
    if info:
        write(log_box, "   " + "   ".join(info), "yellow", top=True)
    write(log_box, topic, "topic", top=True)
    write(log_box, f"[{src}] ", "src_" + src, top=True)
    write(log_box, stamp + "   ", "time", top=True)
    lines = int(log_box.index("end-1c").split(".")[0])
    if lines > 1000:
        log_box.configure(state="normal")
        log_box.delete("800.0", "end")
        log_box.configure(state="disabled")


def add_event(path, ev, source=None):
    """경보 이력에 한 줄 추가 (같은 토픽에 같은 event_id면 무시)"""
    key = (path, ev.get("event_id"))
    if not ev.get("event_id") or key in events or ev.get("to") not in LAMP or not isinstance(ev.get("message"), str):
        return
    try:
        when = datetime.fromisoformat(ev.get("ts")).timestamp()
    except (TypeError, ValueError):
        when = time.time()
    if source is None:
        source = ev.get("source") or {"site/event": "현장", "thermal/event": "설비"}.get(path, "기타")
    events[key] = dict(ev, source=source, order=(when, len(events) + time.time()))
    if len(events) > 150:
        events.pop(next(iter(events)))
    show_events()
    if path == "site/event":
        show_capture(ev["event_id"])


def show_events():
    rows = sorted(events.values(), key=lambda e: e["order"], reverse=True)[:50]
    event_box.configure(state="normal")
    event_box.delete("1.0", "end")
    for e in rows:
        event_box.insert("end", hms(e.get("ts")) + "   ", "time")
        event_box.insert("end", f"[{e['source']}]\n", "src_" + e["source"])
        event_box.insert("end", e["message"] + "\n\n", e["to"])
    if not rows:
        event_box.insert("end", "수신한 경보가 없습니다.", "time")
    event_box.configure(state="disabled")


def make_event(kind, frm, to, message, source=None, publish=True):
    """서버가 직접 경보 이벤트를 만든다 (MQTT 문서 형식)"""
    event_count[kind] += 1
    ev = {"event_id": f"{kind}-{datetime.now():%H%M%S}-{event_count[kind]:03d}",
          "ts": now_iso(), "from": frm, "to": to, "message": message}
    add_event(f"{kind}/event", ev, source)
    if publish:
        send(f"safety/{kind}/event", ev)


def show_capture(event_id):
    """빨간 현장 이벤트와 같은 ID의 캡처 사진이 있으면 미착용 캡처 칸에 표시"""
    ev = events.get(("site/event", event_id))
    if not ev or ev["to"] != "red" or event_id not in captures:
        return
    try:
        img = Image.open(io.BytesIO(captures[event_id]))
        img.load()
    except OSError:
        return
    draw_image(cap_box, cap_img, cap_wait, img)


def draw_image(box, label, wait, img):
    """칸 크기에 맞춰(비율 유지) 그림을 그린다"""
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


# ---------------- 카메라 칸 (클릭하면 크게) ----------------

class Tile:
    """제목 + 영상 + 맨 아래 상태등. 클릭하면 화면 전체로 크게 / 다시 클릭하면 원래대로"""

    def __init__(self, parent, key, title, small, colors, video=None, side=None, wait_text="영상 수신 대기"):
        self.key, self.video, self.side, self.seq = key, video, side, -1
        self.card = panel(parent, title, small + " · 클릭: 크게")
        row, self.bulbs, self.state = foot(self.card, colors, "수신 대기")
        self.row = row
        self.box = ctk.CTkFrame(self.card, fg_color=VIEW, corner_radius=0)
        self.box.pack(fill="both", expand=True, padx=1)
        self.img = ctk.CTkLabel(self.box, text="")
        self.wait = ctk.CTkLabel(self.box, text=wait_text, font=font_body, text_color=MUTED, justify="center")
        self.wait.place(relx=0.5, rely=0.5, anchor="center")
        for w in (self.card, self.box, self.img, self.wait):
            w.bind("<Button-1>", lambda e: toggle_zoom(self.key))

    def draw(self):
        """새 영상 프레임이 있으면 그리고, 없으면 대기 문구"""
        if self.video is None:
            return
        age = self.video.age()
        if age is None or age > STALE_SEC:
            text = "—" if not self.video.url else (
                ("영상 수신 대기" if age is None else "영상 수신 중단") + "\n" + self.video.url.removeprefix("http://"))
            show_wait(self.img, self.wait, text)
            self.seq = -1
        elif self.video.seq != self.seq:
            self.seq = self.video.seq
            draw_image(self.box, self.img, self.wait, cut(self.video.frame, self.side))


zoomed = {"key": None}
ORDER = ["site", "equip", "thermal"]


def layout_tiles():
    """보이는 칸만 가로로 나란히. 크게 보기 중이면 그 칸 하나가 아래 로그 줄까지 덮는다"""
    shown = [k for k in ORDER if show_vars[k].get() == 1]
    if zoomed["key"] not in shown:
        zoomed["key"] = None
    for t in tiles.values():
        t.card.grid_remove()
    if zoomed["key"]:
        shown = [zoomed["key"]]
        bottom.grid_remove()                               # 아래 줄을 숨겨서 세로로도 크게
        body.grid_rowconfigure(1, weight=0, minsize=0)
    else:
        bottom.grid()
        body.grid_rowconfigure(1, weight=2, minsize=180)
    for i in range(3):
        cams.grid_columnconfigure(i, weight=1 if i < max(1, len(shown)) else 0, uniform="cams")
    for i, k in enumerate(shown):
        tiles[k].card.grid(row=0, column=i, sticky="nsew", padx=5, pady=5)
    for t in tiles.values():          # 칸 크기가 바뀌었으니 새 크기로 다시 그림
        t.seq = -1
    root.after(150, lambda: [setattr(t, "seq", -1) for t in tiles.values()])


def toggle_zoom(key):
    """칸을 클릭: 화면 전체(아래 로그 줄 포함)로 크게 / 다시 클릭: 원래대로"""
    zoomed["key"] = None if zoomed["key"] == key else key
    layout_tiles()


# ---------------- 칸별 상태 ----------------

def set_field(reason, ts=None):
    level = "green" if reason == "all_worn" else "red"
    set_lamp(tiles["site"].bulbs, level)
    tiles["site"].state.configure(text=f"{PPE_LABEL.get(reason, reason)} · {hms(ts or now_iso())} 판정")


def set_thermal(level, temp, detail=""):
    now_state["thermal_time"] = time.monotonic()
    set_lamp(tiles["thermal"].bulbs, level)
    text = THERMAL_LABEL.get(level, level)
    tiles["thermal"].state.configure(text=f"{text} · {detail}" if detail and detail != text else text)
    if isinstance(temp, (int, float)):
        temp_label.configure(text=f"{temp:.1f} °C")


def show_equip():
    """설비 칸 아래 줄: 설비 단계 + 모터 + 위험 구역 침입"""
    stage = now_state["stage"]
    parts = []
    if stage is not None:
        parts.append(f"설비 {STAGE_KOR.get(stage, stage)}")
    if now_state["motor"] is not None:
        parts.append(f"모터 {'동작' if now_state['motor'] == 'running' else '정지'}")
    parts.append("위험 구역 침입" if now_state["person"] else "위험 구역 이상 없음")
    level = "red" if now_state["person"] else (stage if stage in LAMP else None)
    set_lamp(tiles["equip"].bulbs, level)
    tiles["equip"].state.configure(text=" · ".join(parts))


def thermal_changed(level):
    old = now_state["thermal"]
    if level == old:
        return
    now_state["thermal"] = level
    message = THERMAL_EVENT.get((old, level))
    if message:
        make_event("thermal", old, level, message, source="설비")
    danger = level == "red"                  # 화재 확정일 때만 자동 차단 (노랑은 이력만)
    if danger != auto["thermal"]:
        auto["thermal"] = danger
        if auto_switch.get() == 1:
            if danger:
                send("safety/equipment/cmd", {"cmd": "STOP"})
                send("safety/site/alarm", {"alarm": "on"})
            else:
                send("safety/equipment/cmd", {"cmd": "RUN"})
                if not auto["person"]:
                    send("safety/site/alarm", {"alarm": "off"})


def person_changed(alarm):
    if alarm == now_state["person"]:
        return
    now_state["person"] = alarm
    auto["person"] = alarm
    show_equip()
    if alarm:
        make_event("site", "green", "red", "위험 구역 침입", source="설비")
    else:
        make_event("site", "red", "green", "위험 구역 침입 해제", source="설비")
    if auto_switch.get() == 1:
        if alarm:
            send("safety/site/alarm", {"alarm": "on"})
        elif not auto["thermal"]:
            send("safety/site/alarm", {"alarm": "off"})


def ppe_reason(data):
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

    if path.startswith("site/capture/"):                 # 미착용 캡처 (JPEG 바이트)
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
    if text == "":                                       # retain 지우기 같은 빈 메시지
        return
    add_log(topic, data if data is not None else text)
    if not isinstance(data, dict):
        return

    # ----- 현장 -----
    if path == "cctv/counts":
        total, normal, violation = (data.get(k) for k in ("total", "normal", "violation"))
        if not all(type(v) is int and v >= 0 for v in (total, normal, violation)) or total != normal + violation:
            return
        level = "red" if violation else ("green" if total else None)
        set_lamp(tiles["site"].bulbs, level)
        tiles["site"].state.configure(text=f"전체: {total}명 | 정상: {normal}명 | 위반: {violation}명")
        now_state["cctv_time"] = time.monotonic()

    elif path == "cctv/violation":
        event_id = data.get("event_id")
        violation = data.get("violation")
        if not isinstance(event_id, str) or not event_id or type(violation) is not int or violation <= 0:
            return
        event_id = "cctv-" + event_id
        reason = data.get("reason")
        message = f"안전장비 미착용 작업자 {violation}명 감지"
        if reason == "REMINDER":
            message += " (지속 위반)"
        elif reason == "INCREASE":
            message += " (위반 인원 증가)"
        ev = {"event_id": event_id, "ts": data.get("timestamp") or now_iso(),
              "from": "green" if reason == "START" else "red", "to": "red", "message": message}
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
        add_event("site/event", ev, "현장")

    elif path == "site/ppe":
        now_state.pop("cctv_time", None)
        if "reason" in data:
            set_field(data["reason"], data.get("ts"))
        else:
            reason = ppe_reason(data)
            set_field(reason)
            if reason != now_state["ppe"]:
                now_state["ppe"] = reason
                level, message = PPE_EVENT[reason]
                make_event("site", "red" if level == "green" else "green", level, message, source="현장")

    # ----- 설비 -----
    elif path == "thermal/state":
        level = data.get("level")
        if level in LAMP:
            set_thermal(level, data.get("max_temp"))
            thermal_changed(level)

    elif path == "site/thermal":
        state = data.get("state")
        level = STATE_LEVEL.get(state)
        if level is None:
            if isinstance(data.get("max_temp"), (int, float)):
                temp_label.configure(text=f"{data['max_temp']:.1f} °C")
                now_state["thermal_time"] = time.monotonic()
            return
        set_thermal(level, data.get("max_temp"), STATE_KOR.get(state, state))
        thermal_changed(level)

    elif path == "site/person_danger":
        if data.get("valid") is not False:
            person_changed(bool(data.get("alarm")))

    elif path == "equipment/stage":
        now_state["stage"] = data.get("color")
        if isinstance(data.get("motor"), str):
            now_state["motor"] = data["motor"]
        show_equip()

    elif path == "equipment/status":
        if isinstance(data.get("motor"), str):
            now_state["motor"] = data["motor"]
            show_equip()

    # ----- 입구 -----
    elif path == "entrance/alert":
        fire = data.get("alert") == "fire"
        if fire != now_state["entrance_alert"]:
            now_state["entrance_alert"] = fire
            if fire:
                make_event("entrance", "green", "red", "입구 화재 경고 · 입장 차단 (대피용 문 개방)",
                           source="입구", publish=False)
            else:
                make_event("entrance", "red", "green", "입구 경고 해제 · 검사 재개", source="입구", publish=False)

    elif path in ("site/event", "thermal/event"):        # 파이가 직접 보낸 경보 이벤트
        add_event(path, data)


def check_inbox():
    while not inbox.empty():
        topic, payload = inbox.get()
        if topic == "__online__":
            broker_pill.configure(text="MQTT 연결됨" if payload else "MQTT 연결 대기",
                                  text_color=ACCENT if payload else MUTED)
        else:
            handle(topic, payload)
    root.after(100, check_inbox)


def tick():
    """1초마다: 시계, 수신 지연 확인"""
    clock.configure(text=datetime.now().strftime("%H:%M:%S"))
    t = now_state["thermal_time"]
    if t is not None and time.monotonic() - t > STALE_SEC:
        set_lamp(tiles["thermal"].bulbs, None)
        tiles["thermal"].state.configure(text="측정 수신 지연")
        temp_label.configure(text="— °C")
    cctv_time = now_state.get("cctv_time")
    if cctv_time is not None and time.monotonic() - cctv_time > STALE_SEC:
        set_lamp(tiles["site"].bulbs, None)
        tiles["site"].state.configure(text="CCTV 판정 수신 지연")
    root.after(1000, tick)


def draw_videos():
    """약 15fps로 영상 칸을 다시 그린다"""
    for t in tiles.values():
        t.draw()
    root.after(66, draw_videos)


# ---------------- 화면 만들기 ----------------

root = ctk.CTk(fg_color=BG)
TITLE = "통합 안전 모니터링"
root.title(TITLE)
root.geometry("1280x760")
root.minsize(1000, 640)
root.after(0, lambda: root.state("zoomed"))   # 윈도우: 작업 표시줄을 뺀 화면에 꽉 차게 (아래 제어 줄이 잘리지 않게)

FONT = "Malgun Gothic"
font_h1 = ctk.CTkFont(FONT, 28, "bold")
font_h2 = ctk.CTkFont(FONT, 17, "bold")
font_body = ctk.CTkFont(FONT, 15)
font_bold = ctk.CTkFont(FONT, 15, "bold")
font_small = ctk.CTkFont(FONT, 12)
font_num = ctk.CTkFont(FONT, 26, "bold")
font_big = ctk.CTkFont(FONT, 22, "bold")
font_mono = ctk.CTkFont("Consolas", 12)


def panel(parent, title, small):
    card = ctk.CTkFrame(parent, fg_color=PANEL, border_color=LINE, border_width=1, corner_radius=12)
    bar = ctk.CTkFrame(card, fg_color="transparent")
    bar.pack(fill="x", padx=16, pady=(10, 6))
    ctk.CTkLabel(bar, text=title, font=font_h2, text_color=TEXT).pack(side="left")
    ctk.CTkLabel(bar, text=small, font=font_small, text_color=MUTED).pack(side="right")
    card.bar = bar
    return card


def foot(card, colors, text):
    """카드 맨 아래 줄: 원형 상태등 + 상태 글자"""
    row = ctk.CTkFrame(card, fg_color="transparent")
    row.pack(side="bottom", fill="x", padx=16, pady=(6, 10))
    ctk.CTkFrame(card, fg_color=LINE, height=1).pack(side="bottom", fill="x", padx=1)
    bulbs = {}
    for color in colors:
        bulb = ctk.CTkFrame(row, width=18, height=18, corner_radius=9, fg_color=OFF)
        bulb.pack(side="left", padx=3)
        bulbs[color] = bulb
    state = ctk.CTkLabel(row, text=text, font=font_bold, text_color=TEXT)
    state.pack(side="left", padx=10)
    return row, bulbs, state


def textbox(card, font):
    box = ctk.CTkTextbox(card, fg_color=PANEL, text_color=TEXT, font=font, wrap="char", border_width=0)
    box.pack(fill="both", expand=True, padx=8, pady=(0, 10))
    box.tag_config("time", foreground=MUTED)
    box.tag_config("topic", foreground=ACCENT)
    box.tag_config("msg", foreground=TEXT)
    box.tag_config("red", foreground=LAMP["red"])
    box.tag_config("yellow", foreground=LAMP["yellow"])
    box.tag_config("green", foreground=TEXT)
    for src, color in SOURCE_COLOR.items():
        box.tag_config("src_" + src, foreground=color)
    box.configure(state="disabled")
    return box


# 머리글: 제목 + MQTT 연결 상태 + 시계
header = ctk.CTkFrame(root, fg_color="transparent")
header.pack(fill="x", padx=36, pady=(14, 0))
ctk.CTkLabel(header, text=TITLE, font=font_h1, text_color=TEXT).pack(side="left")
clock = ctk.CTkLabel(header, text="", font=font_body, text_color=MUTED)
clock.pack(side="right")
broker_pill = ctk.CTkLabel(header, text="MQTT 연결 대기", font=font_small, text_color=MUTED,
                           fg_color=PANEL, corner_radius=12, height=26, width=120)
broker_pill.pack(side="right", padx=16)
# 카메라 칸 보이기/접기
show_vars = {k: ctk.IntVar(value=1) for k in ("site", "equip", "thermal")}
ctk.CTkLabel(header, text="보기", font=font_body, text_color=MUTED).pack(side="left", padx=(40, 8))
for k, name in (("site", "현장"), ("equip", "설비"), ("thermal", "열화상")):
    ctk.CTkCheckBox(header, text=name, variable=show_vars[k], font=font_body, text_color=TEXT,
                    width=70, command=lambda: layout_tiles()).pack(side="left", padx=4)
ctk.CTkFrame(root, fg_color=LINE, height=1).pack(fill="x", padx=36, pady=12)

# 맨 아래 제어 줄: 수동 버튼 + 자동 차단 스위치 (서버 -> 파이 명령)
CTRL_BOTTOM_GAP = 60        # 제어 줄과 화면 아래 사이 간격. 작업 표시줄에 가리면 이 숫자를 키운다
ctrl = ctk.CTkFrame(root, fg_color=PANEL, border_color=LINE, border_width=1, corner_radius=12)
ctrl.pack(side="bottom", fill="x", padx=36, pady=(8, CTRL_BOTTOM_GAP))
ctk.CTkLabel(ctrl, text="제어", font=font_h2, text_color=TEXT).pack(side="left", padx=16, pady=10)
buttons = [("설비 차단", LAMP["red"], lambda: send("safety/equipment/cmd", {"cmd": "STOP"})),
           ("설비 해제", LAMP["green"], lambda: send("safety/equipment/cmd", {"cmd": "RUN"})),
           ("경보 켜기", LAMP["yellow"], lambda: send("safety/site/alarm", {"alarm": "on"})),
           ("경보 끄기", OFF, lambda: send("safety/site/alarm", {"alarm": "off"}))]
for text, color, cmd in buttons:
    ctk.CTkButton(ctrl, text=text, font=font_bold, width=110, height=34, fg_color=color,
                  text_color=BG if color != OFF else TEXT, hover_color=LINE,
                  command=cmd).pack(side="left", padx=5, pady=10)
auto_switch = ctk.CTkSwitch(ctrl, text="자동 차단 (화재 확정·위험 구역)", font=font_body,
                            text_color=TEXT, progress_color=LAMP["green"])
auto_switch.pack(side="right", padx=16)
auto_switch.select()

body = ctk.CTkFrame(root, fg_color="transparent")
body.pack(fill="both", expand=True, padx=31, pady=(0, 6))
body.grid_columnconfigure(0, weight=1)
body.grid_rowconfigure(0, weight=3, minsize=260)   # 카메라 칸
body.grid_rowconfigure(1, weight=2, minsize=180)   # 캡처 · 이력 · 로그

# 위: 카메라 칸 3개 (가로 한 줄)
cams = ctk.CTkFrame(body, fg_color="transparent")
cams.grid(row=0, column=0, sticky="nsew")
for i in range(3):
    cams.grid_columnconfigure(i, weight=1, uniform="cams")
cams.grid_rowconfigure(0, weight=1)

site_video = Video(stream_url(SITE_VIDEO_IP, SITE_VIDEO_PORT))
equip_video = Video(stream_url(EQUIP_VIDEO_IP, EQUIP_VIDEO_PORT))   # 한 번만 받아서 열화상/RGB 두 칸이 나눠 씀

tiles = {
    "site": Tile(cams, "site", "현장 CAM", "현장 CCTV · YOLO26", ["green", "red"], site_video),
    "equip": Tile(cams, "equip", "설비 CAM", "설비 Pi · RGB", ["green", "yellow", "red"], equip_video, "right"),
    "thermal": Tile(cams, "thermal", "열화상 CAM", "설비 Pi · MLX90640", ["green", "yellow", "red"], equip_video, "left"),
}
temp_label = ctk.CTkLabel(tiles["thermal"].row, text="— °C", font=font_num, text_color=ACCENT)
temp_label.pack(side="right")

# 아래: 미착용 캡처 / 경보 이력 / 통신 로그
bottom = ctk.CTkFrame(body, fg_color="transparent")
bottom.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
for col, weight in enumerate((95, 100, 170)):
    bottom.grid_columnconfigure(col, weight=weight, uniform="bottom")
bottom.grid_rowconfigure(0, weight=1)

c_cap = panel(bottom, "미착용 캡처", "[현장] 최근 감지")
c_cap.grid(row=0, column=0, sticky="nsew", padx=5)
cap_box = ctk.CTkFrame(c_cap, fg_color=VIEW, corner_radius=0)
cap_box.pack(fill="both", expand=True, padx=1, pady=(0, 12))
cap_img = ctk.CTkLabel(cap_box, text="")
cap_wait = ctk.CTkLabel(cap_box, text="캡처 수신 대기", font=font_body, text_color=MUTED)
cap_wait.place(relx=0.5, rely=0.5, anchor="center")

c_event = panel(bottom, "경보 이력", "[설비] [현장] [입구]")
c_event.grid(row=0, column=1, sticky="nsew", padx=5)
event_box = textbox(c_event, ctk.CTkFont(FONT, 14))

c_log = panel(bottom, "MQTT 통신 로그", "날짜 · [출처] · 토픽 · 값")
c_log.grid(row=0, column=2, sticky="nsew", padx=5)
log_box = textbox(c_log, font_mono)
log_state = {"empty": True}
write(log_box, "수신한 메시지가 없습니다.", "time")

show_events()
show_equip()
layout_tiles()

# ---------------- 시작 ----------------

site_video.start()
equip_video.start()

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="server")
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
