#!/usr/bin/env python3
"""Export YOLOv9 models to ONNX format using PyTorch directly"""

import torch
import os
import sys

# Add yolov9 repo to path
sys.path.insert(0, '/tmp/yolov9')

os.chdir('/app/models')

print('Loading YOLOv9-m...')
ckpt_m = torch.load('yolov9-m-converted.pt', map_location='cpu', weights_only=False)
model_m = ckpt_m['model'].float()
model_m.eval()

print('Exporting YOLOv9-m to ONNX...')
dummy = torch.zeros(1, 3, 640, 640)
torch.onnx.export(model_m, dummy, 'yolov9-m-converted.onnx', opset_version=12, input_names=['images'], output_names=['output'])
print('YOLOv9-m exported!')

print('Loading YOLOv9-c...')
ckpt_c = torch.load('yolov9-c-converted.pt', map_location='cpu', weights_only=False)
model_c = ckpt_c['model'].float()
model_c.eval()

print('Exporting YOLOv9-c to ONNX...')
torch.onnx.export(model_c, dummy, 'yolov9-c-converted.onnx', opset_version=12, input_names=['images'], output_names=['output'])
print('YOLOv9-c exported!')

print('All exports completed!')
