# 중앙 서버 대시보드 · Windows 노트북

현장 영상과 열화상은 HTTP MJPEG로, 경보·최고 온도·캡처는 MQTT로 받습니다. 위쪽은 현장 CAM과 작은 열화상 CAM, 아래쪽은 최근 미착용 캡처·경보 이력·통신 로그입니다. 출입구 영상과 인원 통계는 표시하지 않습니다.

## 1. 장치별 주소

기존 프로젝트 README의 예시 주소를 이번 구성의 기본값으로 사용합니다. 같은 LAN에서 해당 IP를 사용할 수 있는지 확인하고 공유기 DHCP 예약 또는 장치 네트워크 설정으로 주소를 맞추세요. Python 변수에 주소만 적어도 장치 IP가 바뀌지는 않습니다.

| 장치 | 장치 IP | 실행할 서비스 |
|---|---|---|
| 중앙 노트북 | 192.168.20.123 | Mosquitto 1883, 대시보드 8090 |
| Pi 3 현장 | 192.168.20.168 | HTTP 8080, 경로 `/picam.mjpg` |
| Pi 1 열화상 | 192.168.20.26 | HTTP 8080, 경로 `/thermal.mjpg` |
| Pi 2 출입구 | 192.168.20.45 | 기존 MQTT 화재 알림 수신. 영상 서비스 필요 없음 |

대시보드 주소는 노트북에서 `http://127.0.0.1:8090/`입니다. 브로커 주소는 **각 Pi에서** `192.168.20.123:1883`, **노트북에서** `127.0.0.1:1883`입니다. 주소가 달라지면 대시보드 폴더의 `settings.json`과 해당 Pi 설정을 맞춥니다.

## 2. 각 Pi의 스트리밍 코드에 넣을 설정

아래 값은 기존 영상 서버를 설정하는 예시입니다. 기존 코드에서 실제 HTTP 서버가 이 호스트와 포트로 바인딩되고 GET 경로가 연결되어야 합니다.

```python
# Pi 3 현장 프로그램
HTTP_HOST = "0.0.0.0"
HTTP_PORT = 8080
STREAM_PATH = "/picam.mjpg"
MQTT_HOST = "192.168.20.123"
MQTT_PORT = 1883
```

```python
# Pi 1 열화상 프로그램
HTTP_HOST = "0.0.0.0"
HTTP_PORT = 8080
STREAM_PATH = "/thermal.mjpg"
MQTT_HOST = "192.168.20.123"
MQTT_PORT = 1883
```

각 보드는 자기 영상 한 종류를 제공합니다. Pi 3은 YOLO 박스를 그린 현장 프레임, Pi 1은 온도 색상표를 적용한 열화상 프레임을 사용합니다. 노트북은 두 Pi의 URL에 직접 접속하므로 SSH 포트 포워딩은 필요하지 않습니다. `0.0.0.0`은 Pi의 수신 인터페이스 설정이며, 접속할 때는 표의 실제 Pi 주소를 사용합니다.

기존 `camera_monitor.py`의 경로 및 프레임 형식에 맞췄습니다. OpenCV의 `cv2.imencode(".jpg", frame)` 결과를 MJPEG HTTP 응답으로 제공하세요. 응답 헤더는 `Content-Type: multipart/x-mixed-replace; boundary=frame`, 각 부분에는 아래처럼 **프레임별 Content-Length**가 필요합니다. 이 방식에서는 노트북에 OpenCV를 설치할 필요가 없습니다.

```python
ok, encoded = cv2.imencode(".jpg", frame)
if ok:
    jpeg = encoded.tobytes()
    part = (b"--frame\r\nContent-Type: image/jpeg\r\n"
            + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
            + jpeg + b"\r\n")
    # 기존 스트리밍 핸들러에서 part를 write 또는 yield
```

## 3. 노트북에서 시작하기

Python 3.10 이상에서 ZIP 압축을 풀고 `dashboard.py`가 보이는 폴더에서 CMD를 엽니다. 프로젝트에서 사용하던 Mosquitto 브로커와 제어용 중앙 서버는 기존 방식으로 실행합니다. 대시보드는 별도의 MQTT 클라이언트로 동작하며 센서에 명령을 보내지 않습니다.

최초 1회 설치:

```cmd
py -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
```

대시보드 실행:

```cmd
venv\Scripts\python dashboard.py
```

실행 창은 그대로 두고 새 CMD 또는 브라우저에서 엽니다.

```cmd
start "" http://127.0.0.1:8090/
```

메시지가 없을 때는 수신 대기가 표시됩니다. 브로커나 Pi 스트림이 나중에 켜져도 재접속합니다. MQTT 인증을 사용하는 경우 실행할 CMD에서 `MQTT_USER`, `MQTT_PASSWORD` 환경 변수를 설정합니다. 종료는 실행 창에서 Ctrl+C입니다.

## 4. 수신 데이터

| 토픽 | 화면 |
|---|---|
| `safety/site/ppe` | 현장 신호등과 마지막 판정 시각. green / red |
| `safety/thermal/state` | 최고 온도와 열화상 신호등. green / yellow / red. 5초 동안 새 측정값이 없으면 지연 표시 |
| `safety/site/event`, `safety/thermal/event` | 경보 이력. 발생 시각과 사건 ID로 표시하고 중복 사건은 한 번만 기록 |
| `safety/site/capture/<event_id>` | 바운딩 박스가 포함된 JPEG 원본 바이트. 같은 ID의 현장 적색 경보와 짝지은 뒤 최신 감지 시각의 캡처를 표시 |
| `safety/#` | 실제 브로커 수신 메시지의 토픽·내용·수신 시각·실행 후 경과 초 기록. ‘서버 → Pi’ 등 방향은 프로젝트 토픽 규칙에 따른 논리 방향 |

Pi 2로 가는 화재 알림도 통신 로그에 나타납니다. 제어 명령이 브로커에 보인 사실과 장치에서 실제 적용된 결과는 구분합니다. 출력 결과는 `safety/equipment/status`에서 확인합니다. 이력과 캡처는 실행 중 메모리에 보관합니다.

## 5. 연결 확인

먼저 노트북 브라우저에서 아래 두 URL을 각각 열어 영상이 계속 갱신되는지 봅니다.

- 현장: http://192.168.20.168:8080/picam.mjpg
- 열화상: http://192.168.20.26:8080/thermal.mjpg

직접 URL에서도 안 보이면 해당 Pi의 장치 IP, 실행 중인 영상 프로그램, 바인딩과 경로부터 확인합니다. 영상만 보이고 온도가 비어 있으면 Pi 1의 MQTT 브로커 주소와 `safety/thermal/state` 발행을 확인합니다. 캡처만 비어 있으면 `safety/site/event`의 `event_id`와 JPEG 토픽 끝의 ID가 일치하는지 확인합니다.
