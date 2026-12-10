// ============================================
// ① 입구 문 - 키오스크 연결 버전 (3번 파이 ppe_kiosk_pi.py 와 USB로 연결)
// - 사람 위치와 보호구 판정은 파이(카메라 + YOLO)가 한다 -> 입구 초음파 센서 없음
// - 아두이노는 파이 신호대로 LED/부저/문을 움직이고, 센서 2로 통과를 알린다
//
// [파이 -> 아두이노]  R : 빨강 (가이드 밖 / 검사 전 / 실패)
//                    G : 초록 + 삑 (가이드에 맞춰 검사 시작)
//                    1 : 통과 -> 문 열기
// [아두이노 -> 파이]  READY  : 켜짐
//                    OPENED : 문 열림
//                    PASSED : 센서 2에서 사람이 지나감 -> 바로 닫기 시작
//                    CLOSED : 문 닫힘 (10초 동안 아무도 안 지나가도 닫힘)
//
// 시리얼 115200bps / 노트북 시리얼 모니터에서 R, G, 1 을 입력해도 테스트할 수 있다
// 주의: 전원을 켤 때 문은 "닫힌 위치"에 있어야 한다
// ============================================

// ---------- 핀 ----------
const int TRIG_B = 5, ECHO_B = 4;           // 센서 2: 통과 감지
const int MOTOR_PINS[4] = {8, 9, 10, 11};   // ULN2003 IN1~IN4
const int RED_PIN = 2;                      // 빨강 LED (220Ω 저항 거쳐서)
const int GREEN_PIN = 3;                    // 초록 LED (220Ω 저항 거쳐서)
const int BUZZER_PIN = 12;                  // 부저 +

// ---------- 기준 (모형에 맞게 조정) ----------
const int DETECT_B = 40;                    // 센서 2: 이 거리(cm) 안에 있으면 사람 있음
const unsigned long OPEN_TIMEOUT = 10000;   // 열고 아무도 안 지나가면 10초 뒤 닫기
const int OPEN_STEPS = 512;                 // 90도 (2048스텝 = 360도)

const byte SEQ[4][4] = {{1,1,0,0},{0,1,1,0},{0,0,1,1},{1,0,0,1}};
int motorPos = 0;
bool greenOn = false;                       // 지금 초록인지 (삑은 빨강 -> 초록 바뀔 때만)

// ---------- 초음파 ----------
int readOnce(int trig, int echo) {
  digitalWrite(trig, LOW);  delayMicroseconds(2);
  digitalWrite(trig, HIGH); delayMicroseconds(10);
  digitalWrite(trig, LOW);
  unsigned long us = pulseIn(echo, HIGH, 20000);
  if (us == 0) return -1;              // 측정 실패
  return us / 58;
}

// 3번 재서 가운데 값 (튀는 값 무시)
int readDistance(int trig, int echo) {
  int a = readOnce(trig, echo); delay(10);
  int b = readOnce(trig, echo); delay(10);
  int c = readOnce(trig, echo);
  if (a > b) { int t = a; a = b; b = t; }
  if (b > c) { int t = b; b = c; c = t; }
  if (a > b) { int t = a; a = b; b = t; }
  return b;
}

bool personAt(int dist, int limit) {
  return dist > 2 && dist <= limit;    // 2cm 이하는 센서 오류로 본다
}

// ---------- LED / 부저 ----------
void beep() {
  tone(BUZZER_PIN, 2000);     // 2000Hz 소리
  delay(120);
  noTone(BUZZER_PIN);
}

void setGreen(bool on) {
  digitalWrite(GREEN_PIN, on ? HIGH : LOW);
  digitalWrite(RED_PIN, on ? LOW : HIGH);
  if (on && !greenOn) beep();          // 빨강 -> 초록으로 바뀔 때만 삑
  greenOn = on;
}

// ---------- 모터 ----------
void moveDoor(int targetPos) {
  int dir = (targetPos > motorPos) ? 1 : -1;
  while (motorPos != targetPos) {
    motorPos += dir;
    for (int i = 0; i < 4; i++) digitalWrite(MOTOR_PINS[i], SEQ[motorPos & 3][i]);
    delay(2);
  }
  for (int i = 0; i < 4; i++) digitalWrite(MOTOR_PINS[i], LOW);  // 멈추면 전기 끊기
}

// ---------- 문 열고 -> 통과 확인 -> 닫기 ----------
void doorCycle() {
  setGreen(true);
  moveDoor(OPEN_STEPS);
  Serial.println("OPENED");

  unsigned long openedAt = millis();
  while (true) {
    int b = readDistance(TRIG_B, ECHO_B);
    if (personAt(b, DETECT_B)) {
      Serial.println("PASSED");              // 파이야, 사람이 지나갔어
      break;
    }
    if (millis() - openedAt >= OPEN_TIMEOUT) break;   // 10초 동안 아무도 안 지나감
    delay(70);
  }

  moveDoor(0);
  Serial.println("CLOSED");
  while (Serial.available() > 0) Serial.read();      // 문 움직이는 동안 쌓인 신호는 버린다
  setGreen(false);                                   // 닫히면 빨강
  delay(1000);
}

// ---------- 시작 ----------
void setup() {
  Serial.begin(115200);
  pinMode(TRIG_B, OUTPUT); pinMode(ECHO_B, INPUT);
  for (int i = 0; i < 4; i++) pinMode(MOTOR_PINS[i], OUTPUT);
  pinMode(RED_PIN, OUTPUT); pinMode(GREEN_PIN, OUTPUT); pinMode(BUZZER_PIN, OUTPUT);
  setGreen(false);                     // 시작은 빨강
  Serial.println("READY");
}

// ---------- 반복: 파이 신호를 기다린다 ----------
void loop() {
  if (Serial.available() > 0) {
    char c = Serial.read();            // 줄바꿈 같은 다른 글자는 무시된다
    if (c == 'R') setGreen(false);
    else if (c == 'G') setGreen(true);
    else if (c == '1') doorCycle();
  }
}