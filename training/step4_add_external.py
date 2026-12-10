"""
실습 4단계: 외부 데이터(Hard Hat Workers) 추가해서 새 데이터셋 만들기

[무엇을 하나요]
1. 외부 데이터에서 'head'(맨머리)가 있는 사진을 N_ADD장 골라요.
2. 사람이 친 라벨 중 helmet, head만 가져와요.
     helmet → 0 helmet,   head → 1 no_helmet
   (person 라벨은 빠진 게 많아서 버려요)
3. 외부 데이터엔 조끼/사람 라벨이 없어서, 팀원 모델로 자동 라벨을 채워요 (pseudo-label).
     vest(2), no_vest(3), person(4)
4. 기존 5클래스 train + 추가 사진 = 새 train,  val은 기존 그대로 (공정한 비교를 위해!)
   → datasets/ppe-5class-plus/

[준비]
Roboflow에서 Hard Hat Workers를 YOLOv8 형식으로 받아서
datasets/hard-hat-workers/ 에 풀어두세요. (안에 data.yaml이 있어야 해요)

사용법:
    python step4_add_external.py
"""
import os
import random
import shutil
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

# ── 설정 ─────────────────────────────────────────────────────────
BASE   = Path("datasets/construction-ppe-5class")   # 2단계에서 만든 데이터
EXT    = Path("datasets/hard-hat-workers")          # Roboflow에서 받은 외부 데이터
DST    = Path("datasets/ppe-5class-plus")           # 새로 만들 데이터
PSEUDO_MODEL = "team_best.pt"   # 팀원 best.pt를 이 이름으로 ai_study 폴더에 복사해 두세요

N_ADD       = 800     # 추가할 사진 수 (많을수록 학습이 느려져요. CPU라 800부터)
PSEUDO_CONF = 0.5     # 자동 라벨은 이 점수 이상만 사용 (높을수록 정확하지만 놓치는 게 많아짐)
PSEUDO_IMGSZ = 640
SEED = 0

# 외부 데이터 클래스 이름 → 우리 클래스 번호 (이름으로 맞추니 순서가 달라도 OK)
EXT_NAME_MAP = {"helmet": 0, "head": 1}
PSEUDO_CLASSES = {2, 3, 4}          # 팀원 모델에서 가져올 클래스: vest, no_vest, person
NAMES = ["helmet", "no_helmet", "vest", "no_vest", "person"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def imread(p):  # 한글 경로 대응
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def imwrite(p, img):
    cv2.imencode(Path(p).suffix, img)[1].tofile(str(p))


def link_or_copy(src, dst):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def find_image(lbl_path):
    """labels/xxx.txt 와 짝이 되는 images/xxx.* 찾기"""
    img_dir = lbl_path.parent.parent / "images"
    for ext in IMG_EXTS:
        p = img_dir / f"{lbl_path.stem}{ext}"
        if p.exists():
            return p
    return None


def load_external():
    cfg = yaml.safe_load((EXT / "data.yaml").read_text(encoding="utf-8"))
    names = cfg["names"]
    names = names if isinstance(names, dict) else dict(enumerate(names))
    ext_to_ours = {}
    for i, n in names.items():
        if n.lower().strip() in EXT_NAME_MAP:
            ext_to_ours[int(i)] = EXT_NAME_MAP[n.lower().strip()]
    print(f"외부 데이터 클래스: {list(names.values())}")
    print(f"사용할 매핑: " + ", ".join(f"{names[k]}→{NAMES[v]}" for k, v in ext_to_ours.items()))
    if 1 not in ext_to_ours.values():
        raise SystemExit("외부 데이터에 'head' 클래스가 없어요. data.yaml의 names를 확인해 주세요.")

    samples = []   # (이미지 경로, [사람이 친 라벨 줄])
    for lbl in EXT.rglob("labels/*.txt"):
        img = find_image(lbl)
        if img is None:
            continue
        rows = []
        for line in lbl.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) == 5 and int(p[0]) in ext_to_ours:
                rows.append([ext_to_ours[int(p[0])]] + [float(v) for v in p[1:]])
        if any(r[0] == 1 for r in rows):          # 맨머리(no_helmet)가 있는 사진만
            samples.append((img, rows))
    print(f"맨머리가 있는 외부 사진: {len(samples)}장\n")
    return samples


def main():
    for p in (BASE / "data.yaml", EXT / "data.yaml"):
        if not p.exists():
            raise SystemExit(f"{p.resolve()} 가 없어요. 경로를 확인해 주세요.")
    if not Path(PSEUDO_MODEL).exists():
        raise SystemExit(f"{PSEUDO_MODEL} 이 없어요. 팀원 best.pt를 이 이름으로 복사해 주세요.")

    # ── 1. 기존 데이터 연결 (train, val 모두) ──
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            (DST / sub / split).mkdir(parents=True, exist_ok=True)
            for f in (BASE / sub / split).iterdir():
                if f.suffix != ".cache":
                    link_or_copy(f, DST / sub / split / f.name)

    # ── 2. 외부 사진 고르기 ──
    samples = load_external()
    random.seed(SEED)
    picked = random.sample(samples, min(N_ADD, len(samples)))

    # ── 3. 팀원 모델로 vest / no_vest / person 자동 라벨 ──
    model = YOLO(PSEUDO_MODEL)
    cnt_human, cnt_pseudo = Counter(), Counter()
    vis = []
    for k, (img_path, rows) in enumerate(picked, 1):
        new_name = f"hhw_{img_path.stem}"            # 이름 겹침 방지용 접두사
        r = model.predict(str(img_path), imgsz=PSEUDO_IMGSZ, conf=PSEUDO_CONF,
                          device="cpu", verbose=False)[0]
        pseudo = []
        for c, xywhn in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist()):
            if int(c) in PSEUDO_CLASSES:
                pseudo.append([int(c)] + xywhn)

        lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in rows + pseudo]
        shutil.copy2(img_path, DST / "images" / "train" / f"{new_name}{img_path.suffix}")
        (DST / "labels" / "train" / f"{new_name}.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8")

        cnt_human.update(r_[0] for r_ in rows)
        cnt_pseudo.update(p_[0] for p_ in pseudo)
        if len(vis) < 8:
            vis.append((img_path, rows, pseudo))
        if k % 100 == 0 or k == len(picked):
            print(f"  자동 라벨링 {k}/{len(picked)}")

    # ── 4. data.yaml ──
    (DST / "data.yaml").write_text(
        f"path: {DST.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)), encoding="utf-8")
    for c in (DST / "labels").glob("*.cache"):
        c.unlink()

    # ── 5. 요약 ──
    n_train = len(list((DST / "images" / "train").iterdir()))
    print(f"\n새 train: {n_train}장 (기존 800 + 추가 {len(picked)}),  val: 기존 200장 그대로")
    print(f"{'클래스':<10} {'사람 라벨':>8} {'자동 라벨':>8}")
    for i, n in enumerate(NAMES):
        print(f"{n:<10} {cnt_human[i]:>8} {cnt_pseudo[i]:>8}")

    # ── 6. 확인용 그림: 실선=사람 라벨, 이름 뒤 * = 자동 라벨 ──
    out = Path("check_vis_plus")
    out.mkdir(exist_ok=True)
    colors = [(0, 200, 255), (0, 0, 255), (0, 255, 0), (255, 0, 255), (255, 200, 0)]
    for img_path, rows, pseudo in vis:
        img = imread(img_path)
        H, W = img.shape[:2]
        t = max(1, max(H, W) // 400)
        for (c, x, y, w, h), mark in [(r_, "") for r_ in rows] + [(p_, "*") for p_ in pseudo]:
            x1, y1, x2, y2 = int((x - w/2)*W), int((y - h/2)*H), int((x + w/2)*W), int((y + h/2)*H)
            cv2.rectangle(img, (x1, y1), (x2, y2), colors[c], t)
            cv2.putText(img, NAMES[c] + mark, (x1, max(y1 - 3, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.25 * t + 0.15, colors[c], max(1, t // 2), cv2.LINE_AA)
        imwrite(out / f"hhw_{img_path.name}", img)
    print(f"\n확인용 사진 → {out.resolve()}  (이름 뒤 * 는 자동 라벨)")
    print(f"완료! → {(DST / 'data.yaml').resolve()}")


if __name__ == "__main__":
    main()
