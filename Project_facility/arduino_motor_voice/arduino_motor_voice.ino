/*
 * 파이(Fire_safety_facilities.py, Pi 에서는 new_match4.py)의 신호를 받아 DC 모터(L293D)와 음성 스피커를 구동한다.  보드: Arduino UNO R4 Minima
 *
 *   'M'  상태 0, 1   모터 동작 (약 1초 동안 서서히 속도를 올림)
 *   'S'  상태 2      모터 정지 (상태 2 는 설비 해제 RUN 이 올 때까지 유지)
 *   'V'  상태 2 에 들어갈 때, 사람이 위험구역에 들어올 때   경고 음성 1회 (재생 중이면 무시)
 *
 *   안전용: 2초 동안 'M'/'S' 신호가 없으면 모터 정지
 *   음성만 시험: 시리얼 모니터(115200)에 V 를 입력
 *
 * 배선(모터): D9 -> L293D 1번(EN1),  1번 - 10k옴 - GND
 *             D7 -> 2번(IN1),  7번(IN2) -> GND
 *             5V -> 16번(VCC1),  외부 5V(+) -> 8번(VCC2)
 *             4,5,12,13번(GND) -> 아두이노 GND + 외부 5V(-)
 *             3번(OUT1), 6번(OUT2) -> 모터
 * 배선(스피커 모듈): SIG -> A0(DAC),  VCC -> 아두이노 5V,  GND -> GND
 */
#include <FspTimer.h>
#include "voice_data.h"

const int EN_PIN = 9;                  // PWM 핀
const int IN_PIN = 7;

const int START_PWM = 110;             // 시작 세기. 처음에 모터가 안 돌고 웅 소리만 나면 키운다 (0~255)
const int MAX_PWM = 255;
const unsigned long STEP_MS = 7;       // 이 간격마다 세기를 1 올림 (110 -> 255 약 1초)

const int DAC_MID = 2048;              // 12비트 DAC 의 가운데 값
const int DAC_GAIN = 6;                // 음성 세기. 크기는 모듈의 파란 다이얼로 먼저 조절

bool motor = false;
int pwm = 0;
unsigned long lastSignal = 0;
unsigned long lastStep = 0;

FspTimer voiceTimer;
volatile bool playing = false;
volatile uint32_t voicePos = 0;
bool audioReady = false;
bool wasPlaying = false;

// 1초에 11025번 불려서 음성 값을 하나씩 DAC 로 내보낸다
void voiceTick(timer_callback_args_t *) {
  if (!playing) return;
  if (voicePos >= VOICE_LEN) {
    R_DAC->DADR[0] = DAC_MID;
    playing = false;
    return;
  }
  R_DAC->DADR[0] = DAC_MID + ((int)VOICE_DATA[voicePos++] - 128) * DAC_GAIN;
}

bool startAudio() {
  analogWrite(A0, 128);                // DAC 를 켠다
  R_DAC->DADR[0] = DAC_MID;
  uint8_t type;
  int8_t ch = FspTimer::get_available_timer(type);
  if (ch < 0) return false;
  if (!voiceTimer.begin(TIMER_MODE_PERIODIC, type, ch, (float)VOICE_RATE, 0.0f, voiceTick)) return false;
  return voiceTimer.setup_overflow_irq() && voiceTimer.open() && voiceTimer.start();
}

void playVoice() {
  if (!audioReady) {
    Serial.println("voice ERROR");
    return;
  }
  if (playing) return;
  voicePos = 0;
  playing = true;
  wasPlaying = true;
  Serial.println("voice START");
}

void setMotor(bool on) {
  if (on == motor) return;
  motor = on;
  if (on) {
    digitalWrite(IN_PIN, HIGH);
    pwm = START_PWM;
    analogWrite(EN_PIN, pwm);
    lastStep = millis();
  } else {
    pwm = 0;
    analogWrite(EN_PIN, 0);
    digitalWrite(IN_PIN, LOW);
  }
  Serial.println(on ? "motor ON" : "motor OFF");
}

void setup() {
  pinMode(IN_PIN, OUTPUT);
  digitalWrite(IN_PIN, LOW);
  pinMode(EN_PIN, OUTPUT);
  analogWrite(EN_PIN, 0);
  Serial.begin(115200);
  audioReady = startAudio();           // 모터 PWM 을 먼저 잡은 뒤 남는 타이머를 쓴다
}

void loop() {
  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == 'M') {
      lastSignal = millis();
      setMotor(true);
    } else if (c == 'S') {
      lastSignal = millis();
      setMotor(false);
    } else if (c == 'V') {
      playVoice();
    }
  }
  if (motor && millis() - lastSignal > 2000) setMotor(false);
  if (motor && pwm < MAX_PWM && millis() - lastStep >= STEP_MS) {
    lastStep = millis();
    analogWrite(EN_PIN, ++pwm);
  }
  if (wasPlaying && !playing) {
    wasPlaying = false;
    Serial.println("voice END");
  }
}
