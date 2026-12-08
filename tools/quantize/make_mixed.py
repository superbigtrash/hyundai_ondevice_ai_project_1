# 표(table)에서 지정한 층의 항목을 빼면, ncnn2int8이 그 층을 FP32로 남겨요 (혼합 정밀도)
import sys, re
src, dst, mode = sys.argv[1], sys.argv[2], sys.argv[3]
final = {"conv_81","conv_84","conv_87","conv_90","conv_93","conv_96"}
head = final | {f"conv_{i}" for i in range(79, 97)} | {f"convdw_{i}" for i in range(211, 217)}
skip = {"final": final, "head": head, "head+first": head | {"conv_3"}}[mode]
keep = [l for l in open(src) if re.sub(r"_param_0$", "", l.split()[0]) not in skip]
open(dst, "w").writelines(keep)
print(f"{mode}: FP32로 남긴 층 {len(skip)}개")
