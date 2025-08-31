# YOLOv7 DeepStream Quick Setup Guide

This project demonstrates how to run YOLOv7 with NVIDIA DeepStream for real-time object detection. Follow these simple steps to get started.

## Prerequisites
- NVIDIA GPU with Compute Capability 7.0+ (RTX 20xx series or newer)
- CUDA 12.6 or compatible with your DeepStream version
- DeepStream 7.1+
- Python 3.x

## Quick Setup Steps

### 1. Clone Repositories
```bash
# Clone DeepStream-Yolo repository
git clone https://github.com/marcoslucianops/DeepStream-Yolo.git
cd DeepStream-Yolo

# Clone YOLOv7 repository
git clone https://github.com/WongKinYiu/yolov7.git
```

### 2. Setup Python Environment
```bash
cd yolov7
python3 -m venv dsenv
source dsenv/bin/activate
pip install -r requirements.txt
pip install onnx onnxslim onnxruntime
```

### 3. Get Export Script and Model
```bash
# Copy export script
cp ../DeepStream-Yolo/utils/export_yoloV7.py .

# Download YOLOv7 weights
wget https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7.pt
```

### 4. Export Model to ONNX
```bash
python3 export_yoloV7.py -w yolov7.pt --dynamic --simplify
```

### 5. Copy Files to DeepStream-Yolo
```bash
cp yolov7.onnx labels.txt ../DeepStream-Yolo/
cd ../DeepStream-Yolo
```

### 6. Compile YOLO Parser (Critical Step)
```bash
export CUDA_VER=12.6  # Set according to your CUDA version
make -C nvdsinfer_custom_impl_Yolo clean
make -C nvdsinfer_custom_impl_Yolo
```

**Why this step is required:** The parser converts raw YOLO tensor output into structured bounding box objects that DeepStream can use for tracking, display, and analytics. Without it, you'll get no object detections.

### 7. Run YOLOv7 with DeepStream

#### Single Video File
```bash
# Create basic config file
deepstream-app -c deepstream_app_config.txt
```

#### Custom Video File
Modify the config file to point to your video:
```ini
[source0]
enable=1
type=3
uri=file:///path/to/your/video.mp4
```

#### Live Camera Feed
```ini
[source0]
enable=1
type=1
uri=/dev/video0  # USB camera
```

#### RTSP Stream
```ini
[source0]
enable=1
type=4
uri=rtsp://your.camera.ip:554/stream
```

## Basic Configuration Options

### Precision Modes
In your inference config file:
```ini
network-mode=0  # FP32 - Maximum accuracy
network-mode=2  # FP16 - 2x faster, minimal accuracy loss  
network-mode=1  # INT8 - 3x faster, requires calibration
```

### Performance vs Accuracy
```ini
interval=0   # Every frame (highest accuracy, lowest speed)
interval=3   # Every 4th frame (balanced)
interval=6   # Every 7th frame (highest speed, lower accuracy)
```

### Resolution Options
```ini
width=640    # Maximum accuracy
height=640

width=416    # Balanced
height=416

width=320    # Maximum speed
height=320
```

## Running Different Scenarios

### Single Camera - Maximum Accuracy
```bash
deepstream-app -c configs/baseline_deepstream_app_config.txt
```

### Dual Camera - Balanced Performance
```bash
deepstream-app -c configs/dual_video_config.txt
```

### Multi-Camera - Production Optimized
```bash
deepstream-app -c configs/production_multi_camera_config.txt
```

## Important Notes

1. **First Run**: TensorRT engine building takes 10-30 minutes on first run. Subsequent runs start immediately.

2. **Engine Files**: Automatically generated and cached:
   - FP32: `model_b1_gpu0_fp32.engine`
   - FP16: `model_b1_gpu0_fp16.engine`
   - INT8: `model_b1_gpu0_int8.engine`

3. **Navigation**: 
   - Left-click to expand single stream
   - Right-click to return to tiled view
   - Press 'q' to quit

## Common Issues

- **"No objects detected"**: Ensure parser library compiled successfully
- **"Engine build failed"**: Check GPU memory and CUDA compatibility
- **"Color format mismatch"**: Retry command, usually works on second attempt

## Advanced Configuration

For detailed configuration options, precision modes, and optimization strategies, see:
`Complete_YOLOv7_DeepStream_Integration_Guide.md`

## File Structure
```
project_directory/
├── README.md                           # This file
├── Complete_YOLOv7_DeepStream_Integration_Guide.md  # Comprehensive guide
├── configs/                           # Configuration files
├── DeepStream-Yolo/                   # Main DeepStream integration
├── yolov7/                            # YOLOv7 model and export
└── videos/                            # Test videos
```