"""
ncnn 모델 추론 속도 측정 (전처리/후처리 제외, 순수 모델 계산 시간)

사용법:
    python bench_ncnn.py C_640_ncnn 640
    python bench_ncnn.py C_640_ncnn 640 --threads 4
"""
import sys
import time
import argparse
import numpy as np
import ncnn


def bench(model_dir, imgsz, threads=2, warmup=10, runs=50):
    x = np.random.rand(3, imgsz, imgsz).astype(np.float32)   # [채널, 세로, 가로]
    times, out_shape = [], None
    # with 블록: net이 사라지기 전에 extractor와 결과가 먼저 정리되게 함 (순서가 틀리면 프로그램이 죽어요)
    with ncnn.Net() as net:
        net.opt.num_threads = threads
        net.opt.use_vulkan_compute = False          # CPU만 사용
        net.load_param(f"{model_dir}/model.ncnn.param")
        net.load_model(f"{model_dir}/model.ncnn.bin")
        for i in range(warmup + runs):
            t0 = time.perf_counter()
            with net.create_extractor() as ex:
                ex.input("in0", ncnn.Mat(x).clone())
                _, out = ex.extract("out0")
                out_np = np.array(out)              # 결과를 numpy로 복사해 둠
            dt = (time.perf_counter() - t0) * 1000
            del out
            if i >= warmup:                          # 처음 몇 번은 준비 시간이 섞여서 버림
                times.append(dt)
            out_shape = out_np.shape
    return float(np.median(times)), float(np.percentile(times, 90)), out_shape


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("imgsz", type=int)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    med, p90, shape = bench(a.model_dir, a.imgsz, a.threads)
    print(f"{a.model_dir}: 중간값 {med:.1f}ms, 느린 10% {p90:.1f}ms, 출력 {shape}, 약 {1000/med:.1f} FPS")
