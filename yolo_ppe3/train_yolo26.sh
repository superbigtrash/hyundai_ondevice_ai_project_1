#!/usr/bin/env bash
# 오늘 밤 실험 (RTX 4060 기준 약 4~5시간)
#   1. PPE  YOLO26n  (E와 같은 설정: 640px, 50 epochs, batch 32, head x3)  → runs/v2_640_os3_e50_y26  (README F)
#   2. PPE  YOLO11n  (같은 설정)                                          → runs/v2_640_os3_e50_y11  (README G)
#   3. 불꽃 YOLO26n  (D-Fire, 640px, 50 epochs)                            → runs/fire_y26_640
#   4. 평가 · 맞힘/놓침/오탐 · NCNN 변환 · CPU 속도 → runs/overnight_summary.md
#
# 실행 (Git Bash):
#   cd /c/hyundaiProject && bash train_yolo26.sh > train_yolo26.log 2>&1
# 아침에:  runs/overnight_summary.md 를 먼저 보고, 문제가 있으면 train_yolo26.log 확인
#
# set -e 를 쓰지 않음: 한 단계가 실패해도 다음 단계는 계속 진행한다.

cd "$(dirname "$0")" || exit 1
export PYTHONUTF8=1                       # 한글 Windows(cp949) 인코딩 오류 방지
PY="py -3.12"
T0=$(date +%s)

step() { echo; echo "===== [$(date '+%m-%d %H:%M:%S')] $* ====="; }

# batch 32로 학습하다 메모리 부족 등으로 실패하면 batch 16으로 한 번 더 시도
train_ppe() {   # $1 = 모델 이름, $2 = 실행 이름
    step "PPE 학습 시작: $1 → runs/$2"
    $PY ppe3_train_v2.py --mode train --model "$1" --imgsz 640 --batch 32 --epochs 50 \
        --oversample-head 3 --name "$2" \
    || { step "batch 32 실패 → batch 16으로 재시도"
         $PY ppe3_train_v2.py --mode train --model "$1" --imgsz 640 --batch 16 --epochs 50 \
             --oversample-head 3 --name "$2"; }
}

# 1~2. PPE 모델 비교
train_ppe yolo26n v2_640_os3_e50_y26
train_ppe yolo11n v2_640_os3_e50_y11

# 3. 불꽃
step "불꽃 학습 시작: D-Fire → runs/fire_y26_640"
$PY train_yolo26_post.py train-fire --batch 32 \
|| { step "batch 32 실패 → batch 16으로 재시도"; $PY train_yolo26_post.py train-fire --batch 16; }

# 4-1. PPE test 평가 (E는 이미 있음)
for run in v2_640_os3_e50_y26 v2_640_os3_e50_y11; do
    for px in 480 640; do
        step "PPE 평가: $run @ ${px}px"
        $PY ppe3_train_v2.py --mode evaluate --name "$run" --imgsz "$px" --split test
    done
done

# 4-2. 배포 기준(480px, conf 0.35) 맞힘/놓침/오탐 — E와 같이 비교
step "맞힘/놓침/오탐 집계"
W=""
for run in v2_640_os3_e50 v2_640_os3_e50_y26 v2_640_os3_e50_y11; do
    [ -f "runs/$run/weights/best.pt" ] && W="$W runs/$run/weights/best.pt"
done
$PY head_at_conf.py $W 2>&1 | grep -v -i warn | tee runs/overnight_head_at_conf.txt

# 4-3. 불꽃 평가, NCNN 변환, CPU 속도, 요약표
step "정리: 평가 · NCNN 변환 · 속도 · 요약표"
$PY train_yolo26_post.py post

step "전체 완료: $(( ($(date +%s) - T0) / 60 ))분 걸림"
