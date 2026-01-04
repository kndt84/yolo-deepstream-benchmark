# deepstream-yolo-tracker

High-performance multi-stream object detection and tracking using NVIDIA DeepStream SDK with YOLO models (YOLO11, YOLOv9) and TensorRT FP16 inference.

## Features

- 🚀 **High Performance**: TensorRT FP16 inference with up to 300+ FPS per stream
- 📹 **Multi-stream Processing**: Support for 1-16+ concurrent video streams
- 🎯 **Multiple YOLO Models**: YOLO11m, YOLO11l, YOLOv9m, YOLOv9c
- 🔄 **Advanced Tracking**: NvSORT (fast) and NvDCF (accurate) trackers
- 🐳 **Dockerized**: Easy deployment with Docker Compose
- 📊 **Benchmarking**: Built-in performance measurement tools

## Directory Structure

```
.
├── docker-compose.yml              # Docker Compose configuration
├── Dockerfile                      # Docker image definition
├── README.md                       # This file
├── .gitignore                      # Git ignore rules
├── configs/                        # Configuration files
│   ├── config_pgie_yolo11m.txt         # YOLO11m inference config
│   ├── config_pgie_yolo11l.txt         # YOLO11l inference config
│   ├── config_pgie_yolov9m.txt         # YOLOv9m inference config
│   ├── config_pgie_yolov9c.txt         # YOLOv9c inference config
│   ├── config_tracker_nvdcf.yml        # NvDCF tracker config
│   └── labels.txt                      # COCO class labels (80 classes)
├── scripts/                        # Python scripts
│   ├── benchmark.py                    # Benchmark script
│   ├── run_tracking.py                 # Tracking execution script
│   └── export_yolov9_torch.py          # YOLOv9 ONNX export (no Ultralytics)
├── docs/                           # Documentation
│   └── BENCHMARK_REPORT.md             # Detailed benchmark report
├── input/                          # Input video files (user-provided)
│   └── .gitkeep
├── output/                         # Output video files (generated)
│   └── .gitkeep
├── logs/                           # Log files (auto-generated)
│   └── .gitkeep
└── models/                         # Model files (user-provided)
    └── .gitkeep
```

**Note**: Model files (`.pt`, `.onnx`, `.engine`), input/output videos, and log files are excluded from version control via `.gitignore`.

## Setup

### Prerequisites

- Docker
- NVIDIA GPU (CUDA-capable)
- NVIDIA Container Toolkit

### Build Docker Image

```bash
docker compose build
```

## Model Preparation

This section explains how to prepare model files for inference.

### Step 1: Download PyTorch Weights

#### YOLO11 Models

Download from [Ultralytics releases](https://github.com/ultralytics/assets/releases):

```bash
cd models
wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt
wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11l.pt
```

#### YOLOv9 Models

Download from [WongKinYiu/yolov9 releases](https://github.com/WongKinYiu/yolov9/releases):

```bash
cd models
wget -O yolov9m.pt https://github.com/WongKinYiu/yolov9/releases/download/v0.1/yolov9-m-converted.pt
wget -O yolov9c.pt https://github.com/WongKinYiu/yolov9/releases/download/v0.1/yolov9-c-converted.pt
```

### Step 2: Export to ONNX

#### YOLO11 Models (using Ultralytics CLI)

```bash
# Export YOLO11m to ONNX
docker compose run --rm deepstream bash -c "
pip install ultralytics &&
yolo export model=/app/models/yolo11m.pt format=onnx imgsz=640 simplify=True
"

# Export YOLO11l to ONNX
docker compose run --rm deepstream bash -c "
pip install ultralytics &&
yolo export model=/app/models/yolo11l.pt format=onnx imgsz=640 simplify=True
"
```

#### YOLOv9 Models (using pure PyTorch)

Use the provided export script (no Ultralytics dependency):

```bash
docker compose run --rm deepstream python3 /app/scripts/export_yolov9_torch.py
```

Or export manually:

```bash
docker compose run --rm deepstream python3 -c "
import torch

# Export YOLOv9m
ckpt = torch.load('/app/models/yolov9m.pt', map_location='cpu')
model = ckpt['model'].float().eval()
dummy = torch.zeros(1, 3, 640, 640)
torch.onnx.export(model, dummy, '/app/models/yolov9m.onnx',
                  opset_version=12,
                  input_names=['images'],
                  output_names=['output'])
print('YOLOv9m exported!')

# Export YOLOv9c
ckpt = torch.load('/app/models/yolov9c.pt', map_location='cpu')
model = ckpt['model'].float().eval()
torch.onnx.export(model, dummy, '/app/models/yolov9c.onnx',
                  opset_version=12,
                  input_names=['images'],
                  output_names=['output'])
print('YOLOv9c exported!')
"
```

### Step 3: TensorRT Engine Generation

TensorRT engines (`.engine` files) are **automatically generated** on first inference run. DeepStream reads the ONNX file and creates a TensorRT engine with FP16 precision.

**Manual conversion** (optional):

```bash
docker compose run --rm deepstream /usr/src/tensorrt/bin/trtexec \
    --onnx=/app/models/yolo11m.onnx \
    --saveEngine=/app/models/yolo11m.onnx_b1_gpu0_fp16.engine \
    --fp16 \
    --workspace=4096
```

### Model Conversion Summary

| Step | Input | Output | Tool |
|------|-------|--------|------|
| 1. Download | - | `.pt` | wget |
| 2. Export | `.pt` | `.onnx` | PyTorch / Ultralytics CLI |
| 3. Build Engine | `.onnx` | `.engine` | TensorRT (auto on first run) |

**Important**: TensorRT engines are GPU-architecture specific. Delete `.engine` files when changing GPUs.

## Usage

### Run Tracking

```bash
docker compose run --rm deepstream python3 /app/scripts/run_tracking.py \
    --input /app/input/sample_720p.mp4 \
    --output /app/output/result.mp4
```

### Run Benchmark

```bash
# YOLO11m + NvDCF + 10 streams
docker compose run --rm deepstream python3 /app/scripts/benchmark.py \
    --model yolo11m --streams 10 --tracker nvdcf

# YOLOv9m + NvSORT + 1 stream
docker compose run --rm deepstream python3 /app/scripts/benchmark.py \
    --model yolov9m --streams 1 --tracker nvsort
```

### Command Options

| Option | Description | Values |
|--------|-------------|--------|
| `--model` | Model selection | `yolo11m`, `yolo11l`, `yolov9m`, `yolov9c` |
| `--streams` | Number of streams | 1-16 |
| `--tracker` | Tracker type | `nvdcf`, `nvsort` |
| `--log-dir` | Log output directory | `/app/logs` (default) |

## Benchmark Results

**Environment**: NVIDIA L4 GPU + DeepStream 7.0 + TensorRT FP16

### 10-Stream NvDCF Benchmark

| Model | Parameters | Total FPS | FPS/Stream |
|-------|-----------|-----------|------------|
| **YOLO11m** | 20.0M | **257.0** | **25.7** |
| YOLOv9m | 20.0M | 222.1 | 22.2 |
| YOLO11l | 25.3M | 219.3 | 21.9 |
| YOLOv9c | 25.4M | 217.2 | 21.7 |

For detailed benchmark results, see [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md).

## Technical Specifications

### Supported Models

| Model | Parameters | GFLOPs | Use Case |
|-------|-----------|--------|----------|
| YOLO11m | 20.0M | 68.0 | Balanced (Recommended) |
| YOLO11l | 25.3M | 86.9 | High Accuracy |
| YOLOv9m | 20.0M | 76.8 | Balanced |
| YOLOv9c | 25.4M | 102.7 | High Accuracy |

### Trackers

| Tracker | Features | Speed | Accuracy |
|---------|----------|-------|----------|
| **NvSORT** | Kalman filter-based | Fast | Standard |
| **NvDCF** | DCF correlation filter + HOG/ColorNames | Medium | High |

### Common Settings

- **Input Resolution**: 640×640
- **Inference Precision**: FP16 (TensorRT)
- **Detection Classes**: 80 (COCO)
- **Confidence Threshold**: 0.25
- **NMS IoU Threshold**: 0.45

## License

This repository's code (scripts, configurations, Dockerfile) is licensed under the **MIT License**. See [LICENSE](LICENSE) for details.

### Third-Party Licenses

Pre-trained model weights are **not included** in this repository and have their own licenses:

| Component | License | Notes |
|-----------|---------|-------|
| **YOLO11 Models** | [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) | Commercial use requires [Ultralytics Enterprise License](https://ultralytics.com/license) |
| **YOLOv9 Models** | [GPL-3.0](https://github.com/WongKinYiu/yolov9/blob/main/LICENSE.md) | Copyleft license |
| **DeepStream SDK** | [NVIDIA EULA](https://developer.nvidia.com/deepstream-eula) | Proprietary |
| **DeepStream-Yolo** | [MIT](https://github.com/marcoslucianops/DeepStream-Yolo/blob/master/LICENSE) | Custom parser library |
| **NvDCF/NvSORT Tracker** | NVIDIA proprietary | Included in DeepStream SDK |

**Important**: This project does not use the Ultralytics library for inference. Inference is performed using only ONNX models and TensorRT engines. However, if you use YOLO11 model weights, you must comply with the Ultralytics AGPL-3.0 license.
