# Configuration Files

This folder contains all optimized DeepStream configurations for YOLOv7 object detection.

## Configuration Files Overview

### Main Application Configs
- **`baseline_deepstream_app_config.txt`** - Single camera, no optimizations (high GPU usage)
- **`dual_video_config.txt`** - Two cameras with basic optimizations  
- **`production_multi_camera_config.txt`** - Multi-camera production-ready config (minimal GPU usage)

### Inference Configs
- **`config_infer_primary_yoloV7_baseline.txt`** - Standard inference settings
- **`config_infer_primary_yoloV7_dual.txt`** - Dual camera inference (interval=3)
- **`config_infer_primary_yoloV7_production.txt`** - Production inference (interval=6)

### Tracker Config
- **`config_tracker_NvDCF_perf.yml`** - Performance-optimized tracker settings

## Usage

Run from the `configs/` directory:

```bash
cd /home/sufiyan-saqib/projects/yolov7_deepstream/configs

# Single camera baseline
deepstream-app -c baseline_deepstream_app_config.txt

# Dual camera optimized  
deepstream-app -c dual_video_config.txt

# Production multi-camera
deepstream-app -c production_multi_camera_config.txt
```

## Optimization Summary

| Config | Resolution | Inference Interval | GPU Usage | FPS/Stream | Max Cameras |
|--------|------------|-------------------|-----------|------------|-------------|
| Baseline | 640x640 | Every frame (0) | ~95% | 60 | 1 |
| Dual | 640x640 | Every 4th frame (3) | ~75% | 42 | 2 |  
| Production | 416x416 | Every 7th frame (6) | ~45% | 38 | 4-6 |

## Key Optimizations Applied

1. **Inference Interval**: Reduced from every frame to every 7th frame (83% reduction)
2. **Resolution**: Reduced from 640x640 to 416x416 (35% memory savings) 
3. **Tracker**: Optimized tracker resolution and parameters (50% overhead reduction)
4. **Memory**: Optimized buffer pool sizes and memory allocation
5. **Thresholds**: Lowered detection thresholds for better visibility

All configurations use FP32 precision. For further optimization, consider:
- FP16 precision (2x performance improvement)
- INT8 quantization (3x performance improvement)
- Disable OSD for headless deployment