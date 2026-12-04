"""NCNN 양자화(FP16) 변환 + 정확도 비교 (PC에서 실행)

하는 일
  1) export : best.pt → NCNN 변환. FP32(기본)와 FP16(quantize=16) 두 가지
       - 평가용   : 정사각형 480   (학습 때 eval_test_480.json과 같은 조건으로 비교하려고)
       - 배포용   : 480x288 직사각형 FP16 (deploy/ 에 저장)
  2) eval   : test 세트로 FP32 vs FP16 정확도 비교

사용법 (C:\\hyundaiProject 에서)
    set PYTHONUTF8=1      (한글 Windows에서 ncnn/pnnx 출력 인코딩 오류 방지)
    py -3.12 ncnn_quant.py                    # 안전모 (기본 --task ppe)
    py -3.12 ncnn_quant.py --task fire        # 불꽃
    py -3.12 ncnn_quant.py --skip-eval        # 변환만

결과
  - deploy/<모델>_fp16_ncnn_model      (파이용 FP16)
  - runs/_quant/<task>/  평가용 모델, quant_eval.json

참고
  - ultralytics 8.4는 NCNN에 FP16(quantize=16)까지만 지원. INT8은 ncnn_int8.py (ncnn 공식 도구 사용)
  - FP16은 가중치를 16비트로 저장 → 파일 크기 절반. 라파4(Cortex-A72)는 FP16 계산을 못 해서 속도는 그대로였음
"""

import argparse
import json
import shutil
from pathlib import Path

from quant_common import DEPLOY, RECT, ROOT, SQUARE, cfg, evaluate, load_record, print_table


def export(src_pt, imgsz, fp16, dst, work):
    """src_pt를 NCNN으로 변환해서 dst 폴더로 옮긴다 (dst 이름은 _ncnn_model로 끝나야 함)."""
    from ultralytics import YOLO

    tmp = work / "tmp_export"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    pt = tmp / "best.pt"
    shutil.copy2(src_pt, pt)                     # 원본 runs/ 폴더 옆에 결과가 생기지 않게 복사본에서 변환

    kw = dict(format="ncnn", imgsz=imgsz, verbose=False)
    if fp16:
        kw["quantize"] = 16
    out = Path(YOLO(str(pt)).export(**kw))
    if dst.exists():
        shutil.rmtree(dst)
    shutil.move(str(out), str(dst))
    shutil.rmtree(tmp)
    print(f"  → {dst.relative_to(ROOT)}  ({(dst / 'model.ncnn.bin').stat().st_size / 1e6:.1f} MB)")
    return dst


def main(args):
    c = cfg(args.task)
    work = c["work"]
    print(f"[1] 변환 ({args.task}, 이미 있으면 건너뜀, 다시 하려면 --force)")
    jobs = [("평가용 FP32 (480x480)", SQUARE, False, work / "fp32_480_ncnn_model"),
            ("평가용 FP16 (480x480)", SQUARE, True, work / "fp16_480_ncnn_model"),
            ("배포용 FP16 (480x288)", RECT, True, DEPLOY / f"{c['deploy']}_fp16_ncnn_model")]
    for title, imgsz, fp16, dst in jobs:
        if dst.exists() and not args.force:
            print(f" {title}: 있음 → {dst.relative_to(ROOT)}")
        else:
            print(f" {title}")
            export(c["weights"], imgsz, fp16, dst, work)

    if args.skip_eval:
        return

    print("\n[2] test 세트 평가 (CPU, 이미지 한 장씩)")
    results = {}
    for label, path in [("FP32", jobs[0][3]), ("FP16", jobs[1][3])]:
        print(f" {label} 평가 중...")
        results[label] = evaluate(path, c["data"], work, label)
    rec = load_record(c)
    if rec:
        results["PyTorch(학습 때 기록)"] = rec

    print()
    print_table(results)
    out = work / "quant_eval.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n저장: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="ppe", choices=["ppe", "fire"])
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--force", action="store_true", help="이미 있는 모델도 다시 변환")
    main(p.parse_args())
