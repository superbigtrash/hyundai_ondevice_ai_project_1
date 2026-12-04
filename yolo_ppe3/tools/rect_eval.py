"""16:9(480x288) 입력 모델을 16:9 test 세트로 평가 (PC에서 실행)

왜 필요한가
  파이용 모델은 480x288 고정 입력이라 정사각형 입력으로 공정하게 평가하기 어려움.
  → test 사진을 가로 480으로 맞추고 가운데를 288줄만 남겨(16:9, 파이캠과 같은 비율) 라벨도 같이 잘라 새 test 세트를 만든다.
  박스가 잘리면 테두리에 맞춰 자르고, 원래 면적의 50% 미만만 남으면 버림.
  (ppe3는 정사각형 사진이라 위아래가 많이 잘림. D-Fire는 대부분 16:9라 거의 안 잘림)
  ※ 같은 표 안의 모델끼리만 비교할 것. 정사각형 test 숫자와는 직접 비교하면 안 됨.

사용법 (C:\\hyundaiProject 에서)
    py -3.12 rect_eval.py deploy/C640e50_y26_480x288_ncnn_model deploy/C640e50_y26_480x288_int8_ncnn_model
    py -3.12 rect_eval.py --task fire deploy/fire_y26_480x288_ncnn_model deploy/fire_y26_480x288_int8_ncnn_model
결과: 모델별 표 + runs/_quant/<task>/rect_eval.json
"""

import argparse
import json
from pathlib import Path

import cv2

from quant_common import ROOT, cfg, evaluate, print_table

W, H = 480, 288


def build(c):
    dst = c["work"] / "test_16x9"
    yaml = dst / "data.yaml"
    if yaml.exists():
        return yaml
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    kept = dropped = 0
    src = c["test"]
    for p in sorted((src / "images").iterdir()):
        img = cv2.imread(str(p))
        if img is None:
            continue
        ih, iw = img.shape[:2]
        r = max(W / iw, H / ih)
        nw, nh = round(iw * r), round(ih * r)
        x0, y0 = (nw - W) // 2, (nh - H) // 2
        crop = cv2.resize(img, (nw, nh))[y0:y0 + H, x0:x0 + W]
        cv2.imwrite(str(dst / "images" / (p.stem + ".jpg")), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])

        lines = []
        lbl = src / "labels" / (p.stem + ".txt")
        for line in (lbl.read_text().splitlines() if lbl.exists() else []):
            if len(line.split()) < 5:
                continue
            k, cx, cy, bw, bh = line.split()[:5]
            cx, cy, bw, bh = (float(v) for v in (cx, cy, bw, bh))
            x1, x2 = (cx - bw / 2) * nw - x0, (cx + bw / 2) * nw - x0
            y1, y2 = (cy - bh / 2) * nh - y0, (cy + bh / 2) * nh - y0
            area = (x2 - x1) * (y2 - y1)
            x1, x2, y1, y2 = max(x1, 0), min(x2, W), max(y1, 0), min(y2, H)
            if x2 <= x1 or y2 <= y1 or (x2 - x1) * (y2 - y1) < 0.5 * area:
                dropped += 1
                continue
            kept += 1
            lines.append(f"{k} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        (dst / "labels" / (p.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))

    from ultralytics.utils import YAML
    names = YAML.load(c["data"])["names"]
    names = names if isinstance(names, list) else [names[i] for i in sorted(names)]
    yaml.write_text(f"path: {dst.as_posix()}\ntrain: images\nval: images\ntest: images\nnc: {len(names)}\n"
                    "names:\n" + "".join(f"- {n}\n" for n in names))
    print(f"16:9 test 세트 생성: 박스 {kept}개 유지, {dropped}개 제외(잘려서 절반 미만)")
    return yaml


def main(args):
    c = cfg(args.task)
    data = build(c)
    res = {Path(m).name: evaluate(m, data, c["work"], "rect", imgsz=W) for m in args.models}
    print()
    print_table(res, width=45)
    out = c["work"] / "rect_eval.json"
    old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    out.write_text(json.dumps({**old, **res}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"저장: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="ppe", choices=["ppe", "fire"])
    p.add_argument("models", nargs="+")
    main(p.parse_args())
