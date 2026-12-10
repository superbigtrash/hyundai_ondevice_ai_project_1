# ncnn INT8 양자화 (혼합 정밀도)

YOLO26n 탐지 모델을 ncnn INT8로 바꾸는 방법. **기본 방식(KL)으로 하면 정확도가 크게 떨어져서**
(mAP50 0.766 → 0.671) 아래 방법을 씀 → 0.765 (FP32와 거의 같음). 자세한 기록은 `docs/experiments/EXP-07`.

1. 보정 방식은 **ACIQ**
2. 탐지 헤드(마지막 24개 층)는 **FP32로 남김** (`make_mixed.py`가 table에서 그 층을 빼줌)

## 준비
ncnn 소스를 받아 도구만 빌드 (리눅스):
```bash
git clone --depth 1 https://github.com/Tencent/ncnn.git && cd ncnn && mkdir build && cd build
cmake .. -DNCNN_VULKAN=OFF -DNCNN_BUILD_TOOLS=ON -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_BUILD_BENCHMARK=OFF -DNCNN_PYTHON=OFF -DNCNN_SIMPLEOCV=ON
make -j4 ncnnoptimize ncnn2table ncnn2int8
```

## 순서 (예: 512)
```bash
# 0) FP32 ncnn 모델 만들기
yolo export model=best.pt format=ncnn imgsz=512

# 1) 정리
ncnnoptimize model.ncnn.param model.ncnn.bin opt.param opt.bin 0

# 2) 보정 사진: train 사진 300장을 letterbox(512x512, 회색 114 테두리)한 PNG + 목록 파일
#    (val 사진으로 보정하면 채점 점수가 부풀려지니 반드시 train 사진)
python make_calib.py datasets/construction-ppe-5class/images/train 512 300   # → calib_512.txt
ncnn2table opt.param opt.bin calib_512.txt aciq.table mean=[0,0,0] norm=[0.0039216,0.0039216,0.0039216] shape=[512,512,3] pixel=RGB thread=4 method=aciq

# 3) 탐지 헤드를 FP32로 남기도록 table 정리
python make_mixed.py aciq.table mixed.table head

# 4) INT8 모델 생성
ncnn2int8 opt.param opt.bin model.ncnn.param model.ncnn.bin mixed.table
# metadata.yaml 은 FP32 모델 폴더에서 복사
```

## 주의
- `make_mixed.py`의 층 이름(conv_79~96, convdw_211~216)은 **YOLO26n 탐지 모델(pnnx 변환)** 기준.
  다른 모델(예: pose)은 층 이름이 달라서 그대로 쓰면 안 됨.
- 변환 후 반드시 같은 val로 채점: `yolo val model=폴더 data=data.yaml imgsz=512`
- **라즈베리파이 4(Cortex-A72)는 INT8 가속 명령이 없어서 INT8이 FP32보다 느릴 수 있음.** 실제 기기에서 `bench.py`로 비교.
