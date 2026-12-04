# Raspberry Pi 카메라 모니터 실행 매뉴얼

Windows PC에서 Raspberry Pi 4에 SSH로 접속하고, PC 브라우저 한 페이지에서 CSI PiCam의 YOLO26 검출 영상과 MLX90640 열화상을 확인하는 절차입니다. 현재 프로젝트에서 사용 중인 Pi 계정 `min4379`, 가상환경 `~/venv`, 프로그램 `~/camera_monitor.py`를 기준으로 합니다.

## 1. Windows CMD에서 Raspberry Pi 주소 입력

PC와 Pi를 같은 네트워크에 연결하고 Pi를 켭니다. Windows에서 `Win + R` → `cmd` → `Enter`로 **CMD 창 1**을 여세요. 아래 명령을 실행한 뒤 평소 SSH에 사용하는 Pi의 실제 IP 주소를 입력하고 `Enter`를 누릅니다.

```cmd
set /p "PI_IP=Raspberry Pi IP: "
echo %PI_IP%
```

두 번째 줄에 입력한 주소가 표시됩니다. IP를 모르면 Pi에 연결된 화면의 터미널에서 `hostname -I`를 실행해 PC와 같은 네트워크에 속한 주소를 확인하세요. `%PI_IP%`는 값을 입력한 CMD 창에서 유효합니다.

### 파일을 처음 복사하거나 교체할 때만

Pi 홈 폴더에 최신 `camera_monitor.py`와 사용할 `best.pt`가 이미 있으면 2단계로 이동하세요. 복사가 필요하면 PC에서 해당 파일이 있는 폴더를 확인한 뒤 **CMD 창 1**에서 실행합니다. 아래는 두 파일이 PC의 프로젝트 폴더에 있을 때의 예입니다. 모델을 다른 곳에 보관했다면 두 번째 명령의 PC 경로를 바꾸세요. 같은 이름의 파일이 Pi에 있으면 복사한 파일로 교체됩니다.

```cmd
scp "%USERPROFILE%\Documents\ChatGPT\현장안전모니터링\camera_monitor.py" min4379@%PI_IP%:~/camera_monitor.py
scp "%USERPROFILE%\Documents\ChatGPT\현장안전모니터링\best.pt" min4379@%PI_IP%:~/best.pt
```

## 2. 같은 CMD 창에서 SSH 접속과 8080 포트 연결

```cmd
ssh -o ExitOnForwardFailure=yes -L 127.0.0.1:8080:127.0.0.1:8080 min4379@%PI_IP%
```

처음 접속하면 SSH 서버의 지문을 확인하는 메시지가 나타날 수 있습니다. 본인의 Pi 지문과 일치하면 `yes`를 입력하세요. 비밀번호 방식이면 `min4379` 계정 비밀번호를 입력하고 `Enter`를 누르세요. 입력 중에는 글자가 표시되지 않습니다.

**접속 확인** — 창의 프롬프트가 `min4379@min4379:~ $`처럼 바뀌면, 이제 이 창에 입력하는 명령은 Pi에서 실행됩니다. `-L`은 PC의 `127.0.0.1:8080`으로 들어온 요청을 SSH 연결을 통해 Pi의 `127.0.0.1:8080`으로 전달합니다.

## 3. Pi에서 가상환경 활성화 후 카메라 실행

**SSH로 접속한 창 1**에서 다음 명령을 순서대로 실행하세요.

```bash
cd ~
source ~/venv/bin/activate
which python
ls -lh ~/camera_monitor.py ~/best.pt
python ~/camera_monitor.py
```

`which python`의 예상 결과는 `/home/min4379/venv/bin/python`입니다. `ls -lh` 결과에 두 파일이 모두 있고 크기가 0보다 큰지 확인하세요. 두 파일은 같은 폴더에 두며, 프로그램 실행 옵션은 없습니다.

**서버 시작 확인** — 터미널에 `카메라 모니터 http://127.0.0.1:8080/`와 성능 로그 경로가 표시됩니다. 처음에는 모델을 불러오는 동안 `YOLO loading`이 보일 수 있습니다. 영상을 보는 동안 이 창을 열어 두세요.

## 4. Windows PC에서 브라우저 열기

PC의 크롬 또는 엣지 주소창에 **`http://127.0.0.1:8080/`**를 입력하세요. 명령으로 열려면 Windows에서 **새 CMD 창 2**를 열고 아래 한 줄을 실행하세요.

```cmd
start "" "http://127.0.0.1:8080/"
```

| 브라우저 화면 | 확인할 내용 |
|---|---|
| PiCam · YOLO | 카메라 앞에서 움직이면 영상이 갱신됩니다. `best.pt`가 학습한 대상이 검출되면 박스, 클래스명, 신뢰도가 표시됩니다. |
| MLX90640 · 열화상 | 센서 앞에 손을 가까이하면 온도 분포, 최고 온도와 해당 위치의 원 표시가 갱신됩니다. |

두 영상 중 하나만 확인하려면 PC 브라우저에서 `/picam.mjpg` 또는 `/thermal.mjpg`를 사용하세요. 예를 들어 열화상 주소는 `http://127.0.0.1:8080/thermal.mjpg`입니다.

## 5. 종료와 다음 실행

1. PC 브라우저의 영상 탭을 닫습니다.
2. **창 1**에서 `Ctrl+C`를 한 번 누르고 Pi 프롬프트가 돌아올 때까지 기다립니다.
3. 아래 두 줄로 가상환경과 SSH 연결을 차례로 종료합니다.

```bash
deactivate
exit
```

다음 실행 때는 1단계의 IP 입력 → 2단계 SSH 접속 → 3단계 가상환경 활성화 및 실행 → 4단계 브라우저 열기 순서입니다. 파일 복사는 코드나 모델을 교체할 때만 하면 됩니다.

## 연결이 안 될 때

**`channel … open failed: connect failed: Connection refused`** — 먼저 창 1에서 카메라 프로그램이 실행 중인지, 오류를 내고 Pi 프롬프트로 돌아왔는지 확인하세요. 진단이 필요하면 별도 Windows CMD에서 `ssh min4379@실제_Pi_IP`로 접속한 뒤 다음 두 줄을 **Pi에서** 실행합니다. 이 진단 창은 포트 포워딩 없이 접속합니다.

```bash
ss -ltn 'sport = :8080'
curl -sS --max-time 3 -o /dev/null -w 'HTTP %{http_code}\n' http://127.0.0.1:8080/
```

`LISTEN`과 `HTTP 200`이면 Pi의 웹 페이지가 응답한 것입니다. `HTTP 000`이면 창 1의 프로그램 시작 오류를 먼저 확인하세요. `HTTP 200`인데 한 영상만 멈췄다면 창 1에서 해당 카메라나 YOLO의 오류 메시지를 확인합니다.

**Windows에서 `Address already in use`가 뜨면** — 기존 8080 터널이 있으면 그 창을 사용하세요. PC의 8080을 다른 프로그램이 사용 중이면 2단계 명령의 **PC 쪽 포트만 18080**으로 바꿔 접속합니다. Pi 프로그램은 그대로 실행하고 PC 브라우저에서는 `http://127.0.0.1:18080/`을 여세요.

```cmd
ssh -o ExitOnForwardFailure=yes -L 127.0.0.1:18080:127.0.0.1:8080 min4379@%PI_IP%
```

**실행 후 성능을 확인하려면** — Pi 홈 폴더에서 위 절차로 실행했을 때 로그 위치는 `~/monitor_logs/monitor_*.jsonl`입니다. 별도 SSH 창에서 아래 명령으로 최근 실행의 CPU 온도, 카메라·YOLO FPS, 영상 전송량을 10초마다 확인할 수 있습니다. `Ctrl+C`를 누르면 이 창의 로그 보기만 끝납니다.

```bash
tail -f "$(ls -t ~/monitor_logs/monitor_*.jsonl | head -n 1)"
```
