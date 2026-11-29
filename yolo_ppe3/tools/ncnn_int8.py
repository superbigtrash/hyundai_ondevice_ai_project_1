"""NCNN INT8 양자화 + 정확도 비교 (PC에서 실행)

ultralytics 8.4는 NCNN INT8 export를 지원하지 않아서 ncnn 공식 도구로 직접 한다.
  ncnn2table : 보정(calibration) 이미지를 모델에 흘려 층마다 값의 범위를 재고 → .table 파일
  ncnn2int8  : FP32 모델 + .table → INT8 모델 (Convolution 계열 층만 INT8로 바뀜)

하는 일
  1) 보정 이미지 준비 : train에서 N장 (데이터가 적은 클래스가 있는 사진을 일부러 섞음)
                       ultralytics와 똑같이 레터박스(비율 유지 + 회색 114 여백)로 미리 맞춰 저장
  2) 변환            : 평가용(480x480)과 파이용(480x288)
  3) 평가            : test 세트로 정사각형 FP32 vs INT8 비교

파이용 480x288 모델의 보정 방식 (--pi-calib, 기본은 작업별 quant_common.TASKS)
  square-table : 정사각형 모델의 보정표를 그대로 사용 (두 모델은 층 이름·가중치가 같고 입력 크기만 다름)
  rect         : 480x288로 레터박스한 이미지로 따로 보정
  ※ ppe3(안전모)는 사진이 전부 정사각형이라 rect로 보정하면 가로 40%가 회색 여백이 되어 모델이 무너졌음
     (16:9 test mAP50 0.88 → 0.68, head 재현율 0.83 → 0.53). 그래서 ppe는 square-table.
     D-Fire(불꽃)는 사진 대부분이 16:9라 반대로 rect가 자연스러움.

사용법 (C:\\hyundaiProject 에서, 먼저 ncnn_quant.py로 평가용 FP32 모델을 만들어 둘 것)
    set PYTHONUTF8=1
    py -3.12 ncnn_int8.py --tools <ncnn 릴리스의 x64\\bin 폴더>                 # 안전모
    py -3.12 ncnn_int8.py --tools ... --task fire                               # 불꽃
    py -3.12 ncnn_int8.py --tools ... --method aciq                             # 보정 방식 바꿔 보기 (기본 kl)

결과
  - deploy/<모델>_int8_ncnn_model   (파이용)
  - runs/_quant/<task>/int8_480_<method>_ncnn_model, quant_eval_int8.json
  - 파이용 모델 정확도는 rect_eval.py로 확인
"""

import argparse
import json
import random
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from quant_common import DEPLOY, ROOT, cfg, evaluate, print_table


def letterbox(img, w, h):
    """비율을 유지해 줄이고 남는 곳을 114 회색으로 채움 (ultralytics 전처리와 같은 방식)."""
    ih, iw = img.shape[:2]
    r = min(w / iw, h / ih)
    nw, nh = round(iw * r), round(ih * r)
    out = np.full((h, w, 3), 114, np.uint8)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out


def crop_fill(img, w, h):
    """여백 없이 화면을 꽉 채우도록 키운 뒤 가운데를 잘라냄."""
    ih, iw = img.shape[:2]
    r = max(w / iw, h / ih)
    nw, nh = round(iw * r), round(ih * r)
    big = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x0, y0 = (nw - w) // 2, (nh - h) // 2
    return big[y0:y0 + h, x0:x0 + w]


def pick_calib_images(c, n, focus_ratio, seed=0):
    img_dir, lbl_dir = c["train"] / "images", c["train"] / "labels"
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    focus, others = [], []
    for p in imgs:
        lbl = lbl_dir / (p.stem + ".txt")
        has = lbl.exists() and any(l.split()[:1] == [str(c["focus"])] for l in lbl.read_text().splitlines())
        (focus if has else others).append(p)
    rnd = random.Random(seed)
    k = min(len(focus), int(n * focus_ratio))
    chosen = rnd.sample(focus, k) + rnd.sample(others, n - k)
    print(f"  보정 이미지 {n}장 (클래스 {c['focus']} 포함 {k}장) / train {len(imgs)}장 중 해당 사진 {len(focus)}장")
    return chosen


def make_calib_set(work, paths, w, h, fit="letterbox"):
    d = work / f"calib_{w}x{h}_{fit}"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    fn = letterbox if fit == "letterbox" else crop_fill
    for i, p in enumerate(paths):
        cv2.imwrite(str(d / f"{i:04d}.jpg"), fn(cv2.imread(str(p)), w, h), [cv2.IMWRITE_JPEG_QUALITY, 95])
    lst = d / "list.txt"
    lst.write_text("\n".join(str(x) for x in sorted(d.glob("*.jpg"))) + "\n")
    return lst


def run(cmd):
    r = subprocess.run([str(x) for x in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:])
        raise SystemExit(f"실패: {Path(cmd[0]).name}")
    return r.stdout + r.stderr


def make_table(tools, src, lst, table, w, h, method):
    run([tools / "ncnn2table.exe", src / "model.ncnn.param", src / "model.ncnn.bin", lst, table,
         "mean=[0,0,0]", "norm=[0.003921569,0.003921569,0.003921569]",   # 0~255 → 0~1 (ultralytics와 동일)
         f"shape=[{w},{h},3]", "pixel=RGB", "thread=8", f"method={method}"])


def apply_table(tools, src, dst, table):
    """src(FP32 NCNN 폴더) + 보정표 → dst(INT8 NCNN 폴더). metadata.yaml도 복사해서 ultralytics가 읽게 함."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    run([tools / "ncnn2int8.exe", src / "model.ncnn.param", src / "model.ncnn.bin",
         dst / "model.ncnn.param", dst / "model.ncnn.bin", table])
    shutil.copy2(src / "metadata.yaml", dst / "metadata.yaml")
    shutil.copy2(table, dst / "model.table")
    mb = lambda p: p.stat().st_size / 1e6
    print(f"  → {dst.relative_to(ROOT)}  bin {mb(src / 'model.ncnn.bin'):.1f} MB → {mb(dst / 'model.ncnn.bin'):.1f} MB")


def main(args):
    c = cfg(args.task)
    work, tools = c["work"], Path(args.tools)
    fp32_sq = work / "fp32_480_ncnn_model"
    fp32_pi = DEPLOY / f"{c['deploy']}_ncnn_model"
    if not fp32_sq.exists():
        raise SystemExit(f"{fp32_sq.relative_to(ROOT)} 없음 → 먼저 py -3.12 ncnn_quant.py --task {args.task} --skip-eval")
    pi_calib = args.pi_calib or c["pi_calib"]
    args.method = args.method or c.get("method", "kl")

    print(f"[1] 보정 이미지 ({args.task})")
    paths = pick_calib_images(c, args.n, args.focus_ratio)

    print(f"[2] INT8 변환 (method={args.method})")
    int8_sq = work / f"int8_480_{args.method}_ncnn_model"
    table_sq = work / f"square_{args.method}.table"
    make_table(tools, fp32_sq, make_calib_set(work, paths, 480, 480), table_sq, 480, 480, args.method)
    apply_table(tools, fp32_sq, int8_sq, table_sq)

    print(f"  파이용 480x288 보정 방식: {pi_calib}")
    if pi_calib == "square-table":
        table_pi = table_sq
    else:
        table_pi = work / f"rect_{args.method}.table"
        make_table(tools, fp32_pi, make_calib_set(work, paths, 480, 288), table_pi, 480, 288, args.method)
    apply_table(tools, fp32_pi, DEPLOY / f"{c['deploy']}_int8_ncnn_model", table_pi)

    if args.skip_eval:
        return
    print("[3] test 평가 (정사각형 480, CPU)")
    res = {}
    prev = work / "quant_eval.json"
    if prev.exists():
        res.update(json.loads(prev.read_text(encoding="utf-8")))
    res[f"INT8 ({args.method})"] = evaluate(int8_sq, c["data"], work, f"int8_{args.method}")
    print()
    print_table(res)
    out = work / "quant_eval_int8.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n저장: {out.relative_to(ROOT)}  (파이용 480x288 모델은 rect_eval.py로 확인)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tools", required=True, help="ncnn2table.exe, ncnn2int8.exe가 있는 폴더")
    p.add_argument("--task", default="ppe", choices=["ppe", "fire"])
    p.add_argument("--n", type=int, default=400, help="보정 이미지 수")
    p.add_argument("--focus-ratio", type=float, default=0.3, help="보정 이미지 중 focus 클래스가 있는 사진 비율")
    p.add_argument("--method", choices=["kl", "aciq", "eq", "percentile"],
                   help="보정 방식. 기본값은 작업별 설정 (ppe: kl, fire: percentile)")
    p.add_argument("--pi-calib", choices=["square-table", "rect"], help="기본값은 작업별 설정")
    p.add_argument("--skip-eval", action="store_true")
    main(p.parse_args())
