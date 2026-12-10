# 키오스크 테스트: 화면 없이(offscreen) + 가짜 카메라로 실행해서
#   1) 화면 갱신 속도(update_frame 호출 수/초, 1회 걸린 시간)
#   2) 판정 흐름 (POSITIONING → CHECKING → SUCCESS/FAILED)
# 을 확인한다.   사용: python test_kiosk.py <키오스크파일.py> <실행 초>
import os, sys, time, importlib.util
os.environ["QT_QPA_PLATFORM"] = "offscreen"
import cv2, numpy as np

path, seconds = sys.argv[1], float(sys.argv[2])
spec = importlib.util.spec_from_file_location("kiosk_mod", path)
k = importlib.util.module_from_spec(spec)
spec.loader.exec_module(k)

SUBJ = [cv2.imread(f"subj{i}.png") for i in range(4)]
BLANK = np.full((420, 440, 3), 90, np.uint8)
SEQ = []                                          # (끝나는 시각, 프레임, 이름)
t = 0
for i, f in enumerate(SUBJ):
    t += 7; SEQ.append((t, f, f"subj{i}"))
    t += 2; SEQ.append((t, BLANK, "blank"))


class FakeCam:
    def __init__(self):
        self.t0 = time.monotonic()
    def read(self):
        el = time.monotonic() - self.t0
        for end, f, _ in SEQ:
            if el < end:
                return True, f.copy()
        return True, BLANK.copy()
    def release(self):
        pass


k.Camera = FakeCam
k.CAMERA_ROTATE = 0
k.FULLSCREEN = False
k.SAVE_RESULTS_JSON = False

ticks, durs = [], []
orig = k.Kiosk.update_frame
def timed(self):
    t0 = time.monotonic()
    orig(self)
    durs.append((time.monotonic() - t0) * 1000)
    ticks.append(time.monotonic())
k.Kiosk.update_frame = timed

seen = []
orig_paint = k.Kiosk.paint_label
def paint(self, label, text, color, size=18):
    if label is getattr(self, "status", None) and (not seen or seen[-1][1] != text):
        cam = self.cap
        el = time.monotonic() - cam.t0 if hasattr(cam, "t0") else 0
        seen.append((round(el, 1), text))
    orig_paint(self, label, text, color, size)
k.Kiosk.paint_label = paint

app = k.QApplication(sys.argv)
w = k.Kiosk(); w.show()
k.QTimer.singleShot(int(seconds * 1000), app.quit)
app.exec_()
if hasattr(w, "detector"):
    w.detector.stop()

tk = np.array(ticks)
print(f"\n=== {os.path.basename(path)} ===")
print(f"화면 갱신: {len(tk) / (tk[-1] - tk[0]):.1f} 회/초 (목표 30) | 1회 평균 {np.mean(durs):.0f}ms, 최대 {np.max(durs):.0f}ms")
print("상태 변화 (초, 상태):")
for el, s in seen:
    print(f"   {el:5.1f}s  {s}")
