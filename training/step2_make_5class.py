"""
실습 2단계: 12개 클래스 → 5개 클래스 데이터셋 만들기 (팀원과 같은 구성)

원본 (12클래스)                          새 데이터셋 (5클래스)
 0 helmet     ─────────────────────────▶  0 helmet
 6 no_helmet  ─────────────────────────▶  1 no_helmet
 2 vest       ─────────────────────────▶  2 vest
11 no_vest    ─────────────────────────▶  3 no_vest
 5 Person     ─────────────────────────▶  4 person
 나머지 (gloves, boots, goggles, forklift …) → 버림

- 원본 폴더는 건드리지 않고 datasets/construction-ppe-5class 를 새로 만들어요.
- 사진은 '하드링크'로 연결해서 디스크 용량을 거의 쓰지 않아요 (안 되면 복사).
- 남는 박스가 하나도 없는 사진도 '배경 사진'으로 그대로 둬요 (오탐을 줄이는 데 도움).

사용법:
    python step2_make_5class.py
"""
import os
import shutil
from pathlib import Path
from collections import Counter

SRC = Path("datasets/construction-ppe")
DST = Path("datasets/construction-ppe-5class")

# 원본 클래스 번호 → 새 클래스 번호
CLASS_MAP = {0: 0, 6: 1, 2: 2, 11: 3, 5: 4}
NEW_NAMES = ["helmet", "no_helmet", "vest", "no_vest", "person"]


def link_or_copy(src: Path, dst: Path):
    if dst.exists():
        return
    try:
        os.link(src, dst)        # 하드링크: 같은 파일을 두 곳에서 가리킴 (용량 0)
    except OSError:
        shutil.copy2(src, dst)   # 다른 드라이브 등 하드링크가 안 되면 복사


def main():
    if not (SRC / "data.yaml").exists():
        raise SystemExit(f"{SRC.resolve()} 에 data.yaml이 없어요. 1단계 위치부터 확인해 주세요.")

    for split in ("train", "val"):
        (DST / "images" / split).mkdir(parents=True, exist_ok=True)
        (DST / "labels" / split).mkdir(parents=True, exist_ok=True)

        kept, dropped, empty_imgs, n_imgs = Counter(), 0, 0, 0
        for img in sorted((SRC / "images" / split).iterdir()):
            n_imgs += 1
            link_or_copy(img, DST / "images" / split / img.name)

            src_lbl = SRC / "labels" / split / f"{img.stem}.txt"
            new_lines = []
            if src_lbl.exists():
                for line in src_lbl.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) != 5:
                        continue
                    old = int(parts[0])
                    if old in CLASS_MAP:
                        new_lines.append(" ".join([str(CLASS_MAP[old])] + parts[1:]))
                        kept[CLASS_MAP[old]] += 1
                    else:
                        dropped += 1

            if not new_lines:
                empty_imgs += 1
            (DST / "labels" / split / f"{img.stem}.txt").write_text(
                "\n".join(new_lines) + ("\n" if new_lines else ""), encoding="utf-8")

        print(f"===== {split} =====")
        print(f"사진 {n_imgs}장 (그중 남은 박스가 없는 배경 사진 {empty_imgs}장)")
        print(f"남긴 박스 {sum(kept.values())}개 / 버린 박스 {dropped}개")
        for i, n in enumerate(NEW_NAMES):
            print(f"  {i} {n:<10} {kept[i]:>6}")
        print()

    # data.yaml 작성 — path는 절대경로로 적어서 어디서 실행해도 찾게 함
    yaml_text = (
        f"path: {DST.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NEW_NAMES))
    )
    (DST / "data.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"완료! → {(DST / 'data.yaml').resolve()}")
    print(yaml_text)

    # Ultralytics가 만든 캐시가 있으면 지워서 새 라벨을 확실히 읽게 함
    for c in (DST / "labels").glob("*.cache"):
        c.unlink()


if __name__ == "__main__":
    main()
