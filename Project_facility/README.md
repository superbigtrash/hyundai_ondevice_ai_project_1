# Project_facility · 1번 라즈베리파이 (설비)

충전 구역의 열화상(MLX90640)을 보고 과열·화재를 판정하고, 상태에 따라 LED · 부저 · DC 모터 · 경고 음성을 제어한다.
판정 결과는 MQTT로 서버에 보내고, 서버의 설비 해제 명령(`RUN`)을 받아 화재 확정 상태를 푼다.

## 폴더 구성

```
Project_facility/
├─ Fire_safety_facilities.py             Pi에서 실행하는 메인 프로그램 (판정 · 장치 제어 · MQTT · 브라우저 화면). Pi에는 new_match4.py로 올린다
├─ C_256_int8_ncnn_model/                사람 탐지 모델 (YOLO26n, 입력 256, ncnn INT8)
│  ├─ model.ncnn.bin · model.ncnn.param  가중치 · 구조
│  └─ metadata.yaml                      클래스 이름, 입력 크기
├─ 배선/
│  └─ 아두이노+Pi최종배선.pdf            전체 배선도와 연결표
├─ arduino_motor_voice/
│  ├─ arduino_motor_voice.ino            Arduino UNO R4 Minima 스케치 (모터 L293D + 음성 스피커)
│  └─ voice_data.h                       경고 음성 데이터 (11025Hz, 8비트, 자동 생성)
└─ voice/
   └─ fire_zone_warning.wav              경고 음성 원본 (영상 편집용, voice_data.h 의 원본)
```

## 구성 한눈에 보기

```
MLX90640 ─I2C→ Pi ──GPIO→ 초록 LED / 빨간 LED / 부저
RGB 카메라 ─→ Pi        └USB→ Arduino ──→ L293D ─→ DC 모터
                               └──→ A0(DAC) ─→ 스피커 모듈 (경고 음성)
                Pi ←──MQTT──→ 노트북(Mosquitto 브로커 · 대시보드)
```

- 모터와 음성은 **Pi가 아니라 USB로 연결한 Arduino**가 움직인다. Pi는 USB 시리얼로 신호만 보낸다.
- 모터를 Pi에 직접 연결했을 때 열화상 I2C 오류가 났다. 모터와 센서 전원·배선을 분리하고, 모터 전원은 외부 5V를 쓴다.

## 상태와 장치 동작

| 상태 | 뜻 | 열화상 판정 | 초록 LED | 빨간 LED | 부저 | 모터 | 음성 |
|---|---|---|---|---|---|---|---|
| 0 | 정상 | NORMAL | 켬 | 끔 | 끔 | 동작 | - |
| 1 | 과열 징후 | OVERHEAT | 끔 | 켬 | 끔 | 동작 | - |
| 2 | 화재 확정 | FIRE_SUSPECT, FIRE | 끔 | 켬 | 켬 | **정지** | 진입할 때 1회 |
| -1 | 신호 없음 | (10초 이상 판정 없음) | 끔 | 끔 | 끔 | 정지 | - |

- 올라갈 때: 열화상 판정이 조건을 `--confirm-sec`(기본 1초) 동안 유지해야 올라가고, 판정이 올라오면 장치는 바로 따라간다.
- 내려갈 때(1→0): 낮은 판정이 **5초 이어져야** 내린다 (`RELEASE_SEC`). 그 사이 높은 판정이 다시 오면 5초를 처음부터 센다.
- **상태 2는 시간으로 내려가지 않는다.** 위 5초는 상태 1에서 0으로 내려갈 때만 쓰이고, 상태 2는 아래 "상태 2 고정과 설비 해제"의 `RUN`으로만 풀린다.
- 판정이 10초 이상 없으면 모두 끈다 (`STALE_SEC`). 상태 2로 고정된 동안에는 끄지 않고 상태 2를 유지한다.
- 안전장치: Pi는 모터 신호를 0.5초마다 보낸다. Pi가 멈추거나 USB가 빠져서 신호가 2초 끊기면 Arduino가 스스로 모터를 끈다. 이때 LED·부저는 Pi 핀이라 마지막 상태로 남을 수 있다.

## 상태 2 고정(래치)와 설비 해제

`Fire_safety_facilities.py`는 상태 2(화재 확정)에 한 번 들어가면 열화상이 식어도 **자동으로 내려가지 않는다**.

1. 상태 2 판정이 들어오면 고정한다. 고정 기록을 `~/.new_match4_latch` 파일로 남겨서 프로그램을 다시 실행해도 상태 2로 시작한다.
2. 풀 수 있는 방법은 서버(브로커)가 `safety/equipment/cmd` 토픽으로 **`{"cmd": "RUN"}`** 을 보내는 것뿐이다 (설비 해제). 시간 제한은 없고, 오는 즉시 풀린다.
3. `RUN` 외의 명령(`STOP` 등)과, 브로커에 남아 있던(retained) 메시지는 무시한다.
4. 해제 직후에는 열화상이 3초 동안 계속 상태 2 조건이 아닐 때까지 다시 상태 2로 올라가지 않는다 (`REARM_SEC`).
5. 고정되어 있는 동안에는 콘솔, 브라우저 화면, `safety/site/thermal`의 `state`도 `FIRE`로 표시한다.

## 열화상 판정 기준

32×24 픽셀의 온도를 장마다 아래 순서로 본다.

| 단계 | 조건 |
|---|---|
| 과열 징후 (상태 1) | 가운데 구역(ROI)에서 배경(바깥 중앙값)보다 `--delta-warn`(10°C) 이상 높음. 절대온도 조건(`--warn`)과 상승 속도 조건(`--rise`)은 기본으로 꺼져 있고, 값을 주면 켠다 |
| 화재 확정 (상태 2) | `--fire`(기본 70°C) 이상인 픽셀이 **붙어서** `--min-pixels`개 이상 (`--hold` 프레임 연속) |
| 단계 올림 | 조건이 `--confirm-sec`(기본 1초) 동안 끊김 없이 이어져야 올린다. 열 판정이 내려가는 것은 바로 반영하지만, 상태 2는 별도로 고정된다 (아래 참고) |

- 32×24는 해상도가 낮아 작은 열원이 1~3픽셀로 깜빡인다. 좁은 열원을 볼 때는 `--min-pixels`를 줄이고, 오탐이 늘면 키운다.
- `--rgb-weights`로 불꽃 인식 모델을 주면, 화재 의심일 때만 RGB로 한 번 더 확인한다. 주지 않으면 열 판정만으로 상태 2가 된다.

## 사람 탐지 모델

`C_256_int8_ncnn_model`은 현장 파트와 같은 모델이다. 5클래스(helmet, no_helmet, vest, no_vest, person) 중 설비에서는 **`person`만** 써서, 열화상 위험구역에 사람이 들어왔는지 본다 (최소 확신도 0.25, ByteTrack 추적, 1.5초 이상 머물면 경고). 사람 인식 결과는 상태 · 모터 · 부저에는 영향을 주지 않는다. 모델 폴더는 실행 파일과 같은 폴더에 둔다.

## 실행 (Pi)

의존 패키지(Pi의 venv): `opencv-python`, `numpy`, `paho-mqtt`(v2), `adafruit-circuitpython-mlx90640`. 사람 인식을 쓰려면 `ultralytics`와 모델 폴더가 더 필요하다.
Pi에는 `pinctrl`(LED·부저 핀 제어)이 있어야 하고, 카메라는 `picamera2`를 쓴다.

- 모델 없이 열화상 · 장치만 시험: `--thermal-only`
- 열화상 · RGB 화면: 브라우저에서 `http://<Pi 주소>:8081/` (`--web-host 0.0.0.0`일 때. 기본값은 127.0.0.1이라 SSH 터널 `-L 8081:127.0.0.1:8081`이 필요)
- 종료: `Ctrl+C` (장치를 모두 끈다)
- 실행하면 `브로커 연결됨`과 `[명령] 구독: safety/equipment/cmd`가 먼저 나와야 해제 명령을 받을 수 있다.

### 열화상과 RGB 위치 맞추기

열화상이 왼쪽, RGB가 오른쪽에 약 2cm 떨어져 붙어 있어서 화면의 위험구역 상자가 어긋난다. 아래 값으로 맞춘다 (카메라 위치마다 다시 맞춰야 한다).

| 옵션 | 뜻 | 사용한 값 |
|---|---|---|
| `--roi x1,y1,x2,y2` | 감시 구역 (열화상 픽셀 좌표, 끝 포함) | `10,6,13,17` |
| `--baseline-x-mm` | 두 카메라 사이 가로 거리 | `25` |
| `--depth-m` | 대상까지의 거리 | `0.3` |
| `--offset-x` | 가로 미세 조정(픽셀). 키우면 RGB 쪽 상자가 왼쪽으로 감 | `170` |

## Arduino 스케치

- 보드: Arduino UNO R4 Minima (`arduino:renesas_uno:minima`). `arduino_motor_voice` 폴더째 열어서 올린다 (`voice_data.h`가 같은 폴더에 있어야 컴파일된다).
- 시리얼 115200. 모터가 켜질 때는 약 1초 동안 서서히 속도를 올린다.
- 모터를 먼저 시험하고 싶으면 외부 5V를 빼고 업로드한다.

### 배선

| 연결 | 핀 |
|---|---|
| Pi → 열화상 | VIN/SDA/SCL/GND = 1/3/5/6번 |
| Pi → 초록 LED | GPIO22 (15번) |
| Pi → 빨간 LED | GPIO27 (13번) |
| Pi → 부저 | GPIO23 (16번), 220Ω |
| Arduino → L293D | D9 → 1번(EN1, 10kΩ로 GND), D7 → 2번(IN1), 7번(IN2) → GND, 5V → 16번(VCC1), 외부 5V(+) → 8번(VCC2), 4·5·12·13번 → Arduino GND + 외부 5V(−), 3·6번 → 모터 |
| Arduino → 스피커 모듈 | SIG → A0(DAC), VCC → 5V, GND → GND |

### 음성 파일 만들기

`voice/fire_zone_warning.wav`를 11025Hz, 8비트로 변환해 `voice_data.h`(배열 `VOICE_DATA`, `VOICE_LEN`, `VOICE_RATE`)로 만든 것이다. 음성을 바꾸려면 같은 형식으로 `voice_data.h`를 다시 만들어서 스케치와 같은 폴더에 둔다. 영상 편집에는 원본 wav를 쓴다.

## MQTT

브로커는 노트북의 Mosquitto(포트 1883). 토픽은 `safety/파트/내용` 규칙을 따른다.

| 토픽 | 방향 | 내용 |
|---|---|---|
| `safety/site/thermal` | Pi → 서버 | 열화상 판정. `state`(NORMAL, OVERHEAT, FIRE_SUSPECT, FIRE), `max_temp`, `roi_max`, `bg_temp`, `delta`, `rise_c_per_s`, `hot_pixels`, `hotspot`, `boxes` 등. 상태가 바뀔 때와 2초마다 |
| `safety/site/person_danger` | Pi → 서버 | RGB 사람 인식과 위험구역 침입 (`valid`, `alarm`, `persons` 등) |
| `safety/equipment/stage` | Pi → 서버 | 장치 상태가 바뀔 때: `state`(0, 1, 2, -1), `color`, `green_led`, `red_led`, `buzzer`, `motor`, `latched` |
| `safety/equipment/status` | Pi → 서버 | 모터가 바뀔 때: `{"motor": "running" \| "stopped"}` |
| `safety/equipment/cmd` | 서버 → Pi | `{"cmd": "RUN"}` = 설비 해제 (상태 2 고정을 푼다) |

## 알려진 한계와 주의

- **설계 의도는 "사람이 판단해서 해제할 때만 `RUN`을 보낸다"이다.** Pi는 `RUN`을 받으면 보낸 쪽을 가리지 않고 바로 푼다. 사람이 누른 `RUN`과 서버가 자동으로 보낸 `RUN`은 내용이 같아서 구분하지 못한다. 그래서 서버가 열이 식은 것을 보고 자동으로 `RUN`을 보내면 의도와 달리 풀린다. 이 부분은 서버(대시보드) 쪽에서 맞춰야 한다.
- 서버가 보내는 `STOP`은 처리하지 않는다. 상태 2에서는 모터를 이미 정지한다.
- 모터를 구동할 때 열화상 I2C 오류(`Errno 5/121`, `More than 4 outlier pixels`)가 난 적이 있다. 배선과 전원을 분리하고 확인한다.
- 센서를 읽지 못하면 10초 뒤 상태 -1이 되어 모두 꺼진다. 단, 상태 2로 고정된 동안에는 상태 2를 유지한다.
- 아두이노가 연결되지 않으면 `[아두이노] 연결 안 됨`이 나온다. 이때 콘솔의 `모터 running`은 판정일 뿐 실제 구동이 아니다.
