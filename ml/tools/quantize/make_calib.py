"""
ncnn INT8 보정용 사진 만들기

train 사진 N장을 골라서, 실제 추론과 똑같이 letterbox(정사각형, 회색 114 테두리)한
PNG로 저장하고, ncnn2table에 넣을 목록 파일(calib.txt)을 만든다.

⚠ 반드시 train 사진을 쓴다. val 사진으로 보정하면 채점 점수가 부풀려진다.

사용법:
    python make_calib.py <train 이미지 폴더> <크기> [장수]
    python make_calib.py datasets/construction-ppe-5class/images/train 416 300
→ calib_416/ 폴더와 calib_416.txt 생성
"""
import sys
import random
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def letterbox(img, size):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = round(w * r), round(h * r)
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[top:top + nh, left:left + nw] = img
    return out


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    src, size = Path(sys.argv[1]), int(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    if "val" in src.parts:
        sys.exit("val 폴더예요. 보정에는 train 사진을 쓰세요.")

    imgs = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXTS)
    random.seed(0)
    picked = random.sample(imgs, min(n, len(imgs)))

    out_dir = Path(f"calib_{size}")
    out_dir.mkdir(exist_ok=True)
    lines = []
    for p in picked:
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)   # 한글 경로 대응
        if img is None:
            continue
        dst = out_dir / (p.stem + ".png")
        cv2.imencode(".png", letterbox(img, size))[1].tofile(str(dst))
        lines.append(str(dst.resolve()))
    Path(f"calib_{size}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(lines)}장 → {out_dir}/, 목록 → calib_{size}.txt")


if __name__ == "__main__":
    main()
