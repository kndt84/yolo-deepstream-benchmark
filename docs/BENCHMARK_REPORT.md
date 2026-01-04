# DeepStream + YOLO Benchmark Report

## Overview

This report summarizes the real-time object detection and tracking performance benchmark results for YOLO models (YOLO11m, YOLO11l, YOLOv9m, YOLOv9c) using NVIDIA DeepStream SDK 7.0.

**Measurement Date**: January 3, 2026

---

## 1. Test Environment and Prerequisites

### 1.1 Hardware Specifications

| Item | Details |
|------|---------|
| **CPU** | AMD EPYC 7R13 Processor (2 cores/4 threads) |
| **Memory** | 15.0 GB DDR4 |
| **GPU** | NVIDIA L4 (Ada Lovelace Architecture) |
| **GPU Memory** | 23,034 MiB GDDR6 |
| **GPU TDP** | 72W |
| **Storage** | NVMe SSD 492GB (26% used) |
| **Platform** | AWS EC2 (KVM virtualization) |

### 1.2 Software Environment

| Item | Version |
|------|---------|
| **OS** | Ubuntu 24.04.3 LTS (Noble Numbat) |
| **Kernel** | 6.14.0-1018-aws |
| **NVIDIA Driver** | 580.105.08 |
| **CUDA Version** | 13.0 |
| **Docker** | 29.1.3 |
| **DeepStream SDK** | 7.0.0 |
| **Triton Server** | 2.39.0 |
| **TensorRT** | Built-in (FP16 precision) |
| **Base Image** | nvcr.io/nvidia/deepstream:7.0-gc-triton-devel |

### 1.3 YOLO Model Configuration

| Model | Parameters | GFLOPs | ONNX Size | TensorRT Engine Size |
|-------|------------|--------|-----------|---------------------|
| **YOLO11m** | 20.0M | 68.0 | 80.7 MB | 44.9 MB |
| **YOLO11l** | 25.3M | 86.9 | 101.7 MB | 56.5 MB |
| **YOLOv9m** | 20.0M | 76.8 | 80.6 MB | 46.2 MB |
| **YOLOv9c** | 25.4M | 102.7 | 101.9 MB | 55.8 MB |

#### Common Settings

- **Input Resolution**: 640×640
- **Batch Size**: 1
- **Inference Precision**: FP16 (TensorRT)
- **Number of Detection Classes**: 80 (COCO)
- **Confidence Threshold**: 0.25
- **NMS IoU Threshold**: 0.45
- **TopK**: 300

---

## 2. Benchmark Conditions

### 2.1 Test Video

| Item | Details |
|------|---------|
| **Filename** | sample_720p.mp4 |
| **File Size** | 87.0 MB |
| **Resolution** | 1280×720 (720p) |
| **Frame Count** | 9,184 frames/stream |

### 2.2 Tracker Settings

#### NvSORT (Kalman Filter-based)

Uses DeepStream's standard NvSORT tracker. Achieves lightweight and fast tracking.

- **Type**: Kalman filter-based
- **Features**: IoU-based association
- **Computational Cost**: Low

#### NvDCF (DCF Correlation Filter-based)

High-accuracy tracker utilizing visual features.

| Parameter | Setting |
|-----------|---------|
| **Max Targets per Stream** | 150 |
| **Min IoU Difference (New Target)** | 0.2 |
| **Min Tracking Confidence** | 0.2 |
| **Probation Period Frames** | 3 |
| **Max Shadow Tracking Duration** | 30 |
| **Visual Tracker Type** | DCF (1) |
| **Color Names Usage** | Enabled |
| **HOG Usage** | Enabled |
| **GPU Usage (Visual Tracking)** | Enabled |
| **Feature Image Size Level** | 3 |

### 2.3 Stream Configuration

- **1 Stream**: Maximum performance measurement with single source
- **10 Streams**: Scalability evaluation for multi-stream processing

---

## 3. Detailed Measurement Results

### 3.1 1-Stream Benchmark Results

#### NvSORT Tracker

| Model | Total FPS | Processing Time |
|-------|-----------|-----------------|
| **YOLOv9m** | 248.2 | 37.0 sec |
| **YOLOv9c** | 235.5 | 39.0 sec |

#### NvDCF Tracker

| Model | Total FPS | Processing Time |
|-------|-----------|-----------------|
| **YOLOv9m** | 208.6 | 44.0 sec |
| **YOLOv9c** | 195.5 | 47.0 sec |

### 3.2 10-Stream Benchmark Results (NvDCF)

| Model | Total FPS | FPS/Stream | Processing Time | Total Frames |
|-------|-----------|------------|-----------------|--------------|
| **YOLO11m** | **257.0** | **25.7** | 357.3 sec | 91,840 |
| **YOLOv9m** | 222.1 | 22.2 | 413.5 sec | 91,840 |
| **YOLO11l** | 219.3 | 21.9 | 418.9 sec | 91,840 |
| **YOLOv9c** | 217.2 | 21.7 | 422.8 sec | 91,840 |

### 3.3 Results Summary Table

| Model | Parameters | 1st NvSORT | 1st NvDCF | 10st NvDCF Total | 10st NvDCF /Stream |
|-------|------------|------------|-----------|------------------|-------------------|
| **YOLO11m** | 20.0M | N/A | N/A | **257.0** | **25.7** |
| **YOLOv9m** | 20.0M | 248.2 | 208.6 | 222.1 | 22.2 |
| **YOLO11l** | 25.3M | N/A | N/A | 219.3 | 21.9 |
| **YOLOv9c** | 25.4M | 235.5 | 195.5 | 217.2 | 21.7 |

---

## 4. Analysis and Discussion

### 4.1 Performance Comparison Between Models

#### YOLO11 vs YOLOv9 (Medium Class: 20M Parameters)

```
YOLO11m: 257.0 FPS (10-stream NvDCF)
YOLOv9m: 222.1 FPS (10-stream NvDCF)
Difference: +34.9 FPS (+15.7%)
```

**Analysis**: Despite having similar parameter counts, YOLO11m is approximately 16% faster than YOLOv9m. This is likely due to YOLO11's architecture optimizations (C3k2 blocks, SPPF module) enabling more efficient inference on TensorRT.

#### YOLO11 vs YOLOv9 (Large Class: 25M Parameters)

```
YOLO11l: 219.3 FPS (10-stream NvDCF)
YOLOv9c: 217.2 FPS (10-stream NvDCF)
Difference: +2.1 FPS (+1.0%)
```

**Analysis**: For the Large class, the performance difference is minimal. This is likely because as model size increases, GPU computation becomes the bottleneck, reducing the impact of architectural differences.

### 4.2 Performance Differences by Tracker

#### NvSORT vs NvDCF (1-stream, YOLOv9m)

```
NvSORT: 248.2 FPS
NvDCF:  208.6 FPS
Overhead: -39.6 FPS (-16.0%)
```

#### NvSORT vs NvDCF (1-stream, YOLOv9c)

```
NvSORT: 235.5 FPS
NvDCF:  195.5 FPS
Overhead: -40.0 FPS (-17.0%)
```

**Analysis**: The NvDCF tracker incurs approximately 16-17% performance overhead compared to NvSORT. This is because visual feature-based tracking processing (HOG, Color Names) using DCF correlation filter consumes GPU resources. However, NvDCF provides superior occlusion resistance and tracking accuracy.

### 4.3 Scalability Evaluation

#### 1-Stream → 10-Stream Efficiency (NvDCF)

| Model | 1st FPS | 10st Total FPS | Theoretical Max (×10) | Efficiency |
|-------|---------|----------------|----------------------|------------|
| **YOLOv9m** | 208.6 | 222.1 | 2,086 | 10.6% |
| **YOLOv9c** | 195.5 | 217.2 | 1,955 | 11.1% |

**Analysis**: The fact that 10-stream total FPS is roughly equal to 1-stream FPS indicates that GPU resources are saturated during multi-stream processing. The NVIDIA L4 (72W TDP) is a power-efficient GPU, and during 10-stream simultaneous processing, GPU utilization is estimated to be near 100%.

#### FPS per Stream (10-stream)

```
YOLO11m: 25.7 FPS/stream → Real-time (>24fps) achieved
YOLOv9m: 22.2 FPS/stream → Near real-time
YOLO11l: 21.9 FPS/stream → Near real-time
YOLOv9c: 21.7 FPS/stream → Near real-time
```

All models achieve near real-time (20+ FPS) during 10-stream simultaneous processing.

---

## 5. Conclusions and Recommendations

### 5.1 Conclusions

1. **Fastest Model**: YOLO11m achieved 257.0 FPS (25.7 FPS/stream) with 10-stream NvDCF, recording the highest throughput

2. **Architecture Comparison**: YOLO11 series is approximately 16% faster than YOLOv9 series at the same parameter count (Medium class)

3. **Tracker Impact**: NvDCF tracker has approximately 16-17% overhead compared to NvSORT, but enables high-accuracy tracking

4. **Scalability**: With NVIDIA L4 GPU processing 10 streams simultaneously, all models maintain 20+ FPS/stream

### 5.2 Use Case Recommendations

| Use Case | Recommended Model | Recommended Tracker | Reason |
|----------|-------------------|---------------------|--------|
| **Maximum Speed Priority** | YOLO11m | NvSORT | Minimum latency |
| **High-Accuracy Tracking** | YOLO11m | NvDCF | Balance of speed and accuracy |
| **Large-Scale Detection** | YOLOv9c/YOLO11l | NvDCF | Improved detection accuracy with more parameters |
| **Power Efficient/Edge** | YOLO11m | NvSORT | Minimum GPU load |
| **Multi-Stream (10+)** | YOLO11m | NvDCF | Highest throughput |

### 5.3 Future Considerations

1. **INT8 Quantization**: Evaluation with INT8 precision for further acceleration
2. **Batch Size Optimization**: Verification of throughput improvement with increased batch size
3. **Higher Resolution Input**: Performance evaluation with 1080p/4K input
4. **Larger Models**: Evaluation with YOLO11x, YOLOv9e

---

## Appendix

### A. Benchmark Log Files

- `logs/benchmark/benchmark_yolov9m_nvdcf_10stream.log` - YOLOv9m + NvDCF 10-stream
- `logs/benchmark/benchmark_yolov9c_nvdcf_10stream.log` - YOLOv9c + NvDCF 10-stream
- `logs/benchmark/benchmark_yolo11m_nvdcf_10stream.log` - YOLO11m + NvDCF 10-stream
- `logs/benchmark/benchmark_yolo11l_nvdcf_10stream.log` - YOLO11l + NvDCF 10-stream

### B. Configuration Files

- `configs/config_pgie.txt` - YOLO11m inference configuration
- `configs/config_pgie_yolo11l.txt` - YOLO11l inference configuration
- `configs/config_pgie_yolov9m.txt` - YOLOv9m inference configuration
- `configs/config_pgie_yolov9c.txt` - YOLOv9c inference configuration
- `configs/config_tracker_nvdcf.yml` - NvDCF tracker configuration

### C. Benchmark Execution Commands

```bash
# 10-stream NvDCF Benchmark
docker compose run --rm deepstream python3 /app/scripts/benchmark.py --model yolo11m --streams 10 --tracker nvdcf
docker compose run --rm deepstream python3 /app/scripts/benchmark.py --model yolo11l --streams 10 --tracker nvdcf
docker compose run --rm deepstream python3 /app/scripts/benchmark.py --model yolov9m --streams 10 --tracker nvdcf
docker compose run --rm deepstream python3 /app/scripts/benchmark.py --model yolov9c --streams 10 --tracker nvdcf
```

---

*Report Created: January 3, 2026*
