"""
실습 3단계: CPU로 첫 학습 돌려보기

처음엔 EPOCHS를 작게(3) 두고, 한 epoch에 시간이 얼마나 걸리는지 먼저 확인하세요.
감이 잡히면 EPOCHS를 늘려서 다시 돌리면 돼요.

사용법:
    python step3_train.py
"""
from ultralytics import YOLO

# ── 학습 설정 (팀원 설정을 기준으로, CPU에 맞게 조정) ─────────────────
DATA    = "datasets/construction-ppe-5class/data.yaml"
MODEL   = "yolo26n.pt"   # 사전학습된 모델에서 시작 (전이학습, 1강). 처음 실행 시 자동 다운로드
EPOCHS  = 3              # 처음엔 짧게! (팀원은 100)
IMGSZ   = 416            # 팀원과 동일
BATCH   = 8              # 팀원과 동일. 메모리 부족 오류가 나면 4로 줄이기
WORKERS = 2              # 데이터를 읽는 보조 프로세스 수. 오류가 나면 0으로
NAME    = "first_try"    # 결과가 저장될 폴더 이름 (보통 runs/detect/first_try)


def main():
    model = YOLO(MODEL)
    model.train(
        data=DATA,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device="cpu",
        workers=WORKERS,
        name=NAME,
        exist_ok=True,      # 같은 이름으로 다시 돌리면 덮어쓰기
        plots=True,         # results.png, confusion_matrix.png 등 그래프 저장
    )
    print(f"\n학습 끝! 결과 폴더: {model.trainer.save_dir}")
    print("  weights/best.pt  ← val 점수가 가장 좋았던 모델")
    print("  weights/last.pt  ← 마지막 epoch 모델")
    print("  results.png      ← epoch별 loss / mAP 그래프")


# 윈도우에서는 이 줄이 꼭 있어야 해요.
# workers가 보조 프로세스를 만들 때 이 파일을 다시 읽는데,
# 이 줄이 없으면 학습이 무한히 다시 시작되는 문제가 생겨요.
if __name__ == "__main__":
    main()
