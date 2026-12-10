"""
실습 1단계: 데이터셋 점검
- 사진/라벨 개수, 클래스별 박스 수, 박스 크기 분포를 출력
- 박스를 그린 확인용 이미지를 check_vis/ 폴더에 저장

사용법:
    python step1_check_data.py                       # datasets/construction-ppe 자동 탐색
    python step1_check_data.py D:/datasets/construction-ppe   # 경로 직접 지정
"""
import sys
import random
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import yaml

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TRAIN_SIZE = 416          # 팀원이 학습한 입력 크기
N_VIS = 6                 # 확인용으로 그려볼 사진 수


# ── 0. 데이터셋 폴더 찾기 ─────────────────────────────────────────
def find_dataset_dir():
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    candidates = [Path("datasets/construction-ppe"), Path("construction-ppe")]
    try:  # Ultralytics가 자동 다운로드한 위치
        from ultralytics.utils import SETTINGS
        candidates.insert(0, Path(SETTINGS["datasets_dir"]) / "construction-ppe")
    except Exception:
        pass
    for c in candidates:
        if (c / "data.yaml").exists():
            return c
    sys.exit("데이터셋 폴더를 못 찾았어요. 경로를 인자로 넣어주세요:\n"
             "  python step1_check_data.py <construction-ppe 폴더 경로>")


# 한글 경로에서도 열리도록 (윈도우에서 cv2.imread는 한글 경로를 못 읽음)
def imread(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def imwrite(p, img):
    cv2.imencode(Path(p).suffix, img)[1].tofile(str(p))


def read_labels(txt):
    rows = []
    if txt.exists():
        for line in txt.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 5:
                c, x, y, w, h = parts
                rows.append((int(c), float(x), float(y), float(w), float(h)))
    return rows


def main():
    root = find_dataset_dir()
    cfg = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    names = cfg["names"]
    print(f"데이터셋: {root.resolve()}")
    print(f"클래스 {len(names)}개: {list(names.values())}\n")

    all_rows = {}
    for split in ("train", "val"):
        img_dir, lbl_dir = root / "images" / split, root / "labels" / split
        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
        missing = [p.name for p in imgs if not (lbl_dir / f"{p.stem}.txt").exists()]

        box_cnt, img_cnt = Counter(), Counter()
        rows_split = []
        for p in imgs:
            rows = read_labels(lbl_dir / f"{p.stem}.txt")
            rows_split += rows
            box_cnt.update(r[0] for r in rows)
            img_cnt.update({r[0] for r in rows})
        all_rows[split] = (imgs, rows_split)

        # ── 1. 개수 ──
        print(f"===== {split} =====")
        print(f"사진 {len(imgs)}장 / 박스 {len(rows_split)}개 "
              f"(사진당 평균 {len(rows_split) / max(len(imgs), 1):.1f}개)")
        if missing:
            print(f"  ⚠ 라벨 파일이 없는 사진 {len(missing)}장 (예: {missing[:3]})")

        # ── 2. 클래스별 분포 ──
        print(f"{'ID':>3} {'클래스':<11} {'박스 수':>7} {'등장 사진 수':>10}")
        for cid, cname in names.items():
            bar = "█" * (box_cnt[cid] * 40 // max(max(box_cnt.values()), 1))
            print(f"{cid:>3} {cname:<11} {box_cnt[cid]:>7} {img_cnt[cid]:>10}  {bar}")
        print()

    # ── 3. 박스 크기: 416으로 줄였을 때 몇 픽셀이 되나 ──
    print(f"===== 박스 크기 (사진을 {TRAIN_SIZE}px로 줄였을 때 기준) =====")
    _, rows = all_rows["train"]
    print(f"{'클래스':<11} {'중간 크기(px)':>12} {'8px 미만 비율':>12}")
    for cid, cname in names.items():
        # 긴 변을 TRAIN_SIZE로 맞춘다고 가정한 대략적인 크기
        sizes = [max(w, h) * TRAIN_SIZE for c, _, _, w, h in rows if c == cid]
        if sizes:
            tiny = sum(s < 8 for s in sizes) / len(sizes) * 100
            print(f"{cname:<11} {np.median(sizes):>12.1f} {tiny:>11.0f}%")
    print("→ 8px 미만인 박스는 모델이 거의 알아보기 어려워요 (2강의 Recall 이야기와 연결)\n")

    # ── 4. 박스를 그린 확인용 이미지 저장 ──
    out = Path("check_vis")
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    colors = {cid: tuple(int(v) for v in rng.integers(60, 255, 3)) for cid in names}
    imgs, _ = all_rows["train"]
    random.seed(0)
    for p in random.sample(imgs, min(N_VIS, len(imgs))):
        img = imread(p)
        H, W = img.shape[:2]
        t = max(2, max(H, W) // 500)            # 큰 사진에서도 잘 보이게 선 굵기 조절
        fs = t * 0.4
        for c, x, y, w, h in read_labels(root / "labels" / "train" / f"{p.stem}.txt"):
            x1, y1 = int((x - w / 2) * W), int((y - h / 2) * H)
            x2, y2 = int((x + w / 2) * W), int((y + h / 2) * H)
            cv2.rectangle(img, (x1, y1), (x2, y2), colors[c], t)
            cv2.putText(img, names[c], (x1, max(y1 - 4, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, fs, colors[c], t, cv2.LINE_AA)
        imwrite(out / p.name, img)
    print(f"박스를 그린 사진 {N_VIS}장을 {out.resolve()} 에 저장했어요. 열어서 라벨이 맞는지 눈으로 확인해 보세요.")


if __name__ == "__main__":
    main()
