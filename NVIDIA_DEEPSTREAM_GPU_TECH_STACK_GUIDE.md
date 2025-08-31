# NVIDIA GPU Tech Stack Installation Guide for DeepStream

## Overview
Complete guide for installing the NVIDIA GPU software stack for DeepStream 7.1 on Ubuntu systems with RTX GPUs.

## System Requirements

### Hardware
- **GPU**: NVIDIA RTX 4060 or newer (8GB+ VRAM recommended)
- **RAM**: 16GB+ system memory
- **Storage**: 20GB+ free space

### Software
- **OS**: Ubuntu 22.04 LTS (officially supported) or Ubuntu 24.04 (tested working)
- **Kernel**: 6.x series
- **Internet**: Required for package downloads

## Official Compatibility Matrix

According to NVIDIA DeepStream 7.1 documentation:

| Component | Version Required | Purpose |
|-----------|-----------------|---------|
| **CUDA Toolkit** | 12.6 | GPU computing platform |
| **TensorRT** | 10.3.0.26+ | Deep learning inference optimizer |
| **NVIDIA Driver** | R560.35.03+ (RTX GPUs) | GPU driver |
| **DeepStream SDK** | 7.1.0 | Video analytics framework |
| **GStreamer** | 1.20.3 | Multimedia framework |

## Step-by-Step Installation

### Step 1: NVIDIA Driver Installation
```bash
# Add graphics drivers PPA
sudo add-apt-repository ppa:graphics-drivers/ppa -y
sudo apt update

# Install driver (560+ required, 570+ recommended)
sudo apt install -y nvidia-driver-570

# Reboot required
sudo reboot

# Verify installation
nvidia-smi
```

### Step 2: CUDA 12.6 Installation
```bash
# Download CUDA repository key
cd /tmp
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update

# Install CUDA 12.6 toolkit
sudo apt install -y cuda-toolkit-12-6

# Prevent automatic upgrades
sudo apt-mark hold cuda-toolkit-12-6

# Set environment variables
echo 'export PATH=/usr/local/cuda-12.6/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
echo 'export CUDA_HOME=/usr/local/cuda-12.6' >> ~/.bashrc
source ~/.bashrc

# Create symlink
sudo ln -sf /usr/local/cuda-12.6 /usr/local/cuda

# Verify installation
nvcc --version
```

### Step 3: TensorRT 10.3.0.26 Installation
```bash
# Install exact TensorRT version for DeepStream 7.1
version="10.3.0.26-1+cuda12.5"
sudo apt install -y --allow-downgrades \
  libnvinfer-dev=${version} \
  libnvinfer-dispatch-dev=${version} \
  libnvinfer-dispatch10=${version} \
  libnvinfer-headers-dev=${version} \
  libnvinfer-headers-plugin-dev=${version} \
  libnvinfer-lean-dev=${version} \
  libnvinfer-lean10=${version} \
  libnvinfer-plugin-dev=${version} \
  libnvinfer-plugin10=${version} \
  libnvinfer-vc-plugin-dev=${version} \
  libnvinfer-vc-plugin10=${version} \
  libnvinfer10=${version} \
  libnvonnxparsers-dev=${version} \
  libnvonnxparsers10=${version} \
  tensorrt-dev=${version}

# Hold TensorRT packages
sudo apt-mark hold libnvinfer* tensorrt*

# Verify installation
dpkg -l | grep libnvinfer10
```

### Step 4: DeepStream 7.1 Installation
```bash
# Download DeepStream 7.1 from NVIDIA NGC
wget --content-disposition 'https://api.ngc.nvidia.com/v2/resources/nvidia/deepstream/versions/7.1/files/deepstream-7.1_7.1.0-1_amd64.deb'

# Install DeepStream
sudo dpkg -i deepstream-7.1_7.1.0-1_amd64.deb
sudo apt install -f -y

# Verify installation
deepstream-app --version
```

### Step 5: System Optimization
```bash
# Enable GPU persistence mode
sudo nvidia-smi -pm 1

# Set maximum performance clocks (RTX 4060)
sudo nvidia-smi -ac 7001,1755

# Set CPU governor to performance
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
```

## Verification Tests

### Basic System Test
```bash
# Check driver
nvidia-smi

# Check CUDA
nvcc --version

# Check TensorRT
dpkg -l | grep tensorrt

# Check DeepStream
deepstream-app --version
```

### Performance Test
```bash
# Set CUDA environment
export PATH=/usr/local/cuda-12.6/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64:$LD_LIBRARY_PATH
export CUDA_HOME=/usr/local/cuda-12.6

# Test with sample video
deepstream-app -c /opt/nvidia/deepstream/deepstream-7.1/samples/configs/deepstream-app/source1_usb_dec_infer_resnet_int8.txt
```

## Custom Video Configuration

### Create Config for Your Video
```bash
# Copy sample configuration
cp /opt/nvidia/deepstream/deepstream-7.1/samples/configs/deepstream-app/source1_usb_dec_infer_resnet_int8.txt my_video_config.txt

# Edit configuration for file input:
sed -i 's/type=1/type=3/' my_video_config.txt
sed -i 's/live-source=1/live-source=0/' my_video_config.txt
sed -i 's|uri=.*|uri=file:///path/to/your/video.mp4|' my_video_config.txt

# Run with your video
deepstream-app -c my_video_config.txt
```

## Troubleshooting

### Common Issues and Solutions

#### CUDA Initialization Error 35
**Problem**: `CUDA initialization failure with error: 35`
**Solution**: Environment variables not set properly
```bash
export PATH=/usr/local/cuda-12.6/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64:$LD_LIBRARY_PATH
export CUDA_HOME=/usr/local/cuda-12.6
```

#### TensorRT Engine Build Failure
**Problem**: Engine deserialization fails
**Solution**: Delete old engines, let DeepStream rebuild automatically
```bash
sudo rm -f /opt/nvidia/deepstream/deepstream-7.1/samples/models/Primary_Detector/*.engine
```

#### GStreamer Plugin Conflicts
**Problem**: "cannot register existing type 'GstNvJpegEnc'"
**Solution**: Backup conflicting system plugin
```bash
sudo mv /usr/lib/x86_64-linux-gnu/gstreamer-1.0/libgstnvcodec.so /usr/lib/x86_64-linux-gnu/gstreamer-1.0/libgstnvcodec.so.backup
```

#### Missing Libraries
**Problem**: Various shared library not found errors
**Solution**: Install development packages
```bash
sudo apt install -y cuda-cudart-dev-12-6 libnpp-dev-12-6
```

### Performance Optimization

#### GPU Settings
```bash
# Maximize GPU performance
sudo nvidia-smi -pm 1                    # Persistence mode
sudo nvidia-smi -ac 7001,1755           # Max clocks (RTX 4060)
sudo nvidia-smi -pl 55                  # Max power limit
```

#### System Settings
```bash
# CPU performance mode
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor

# Disable swap for consistent performance
sudo swapoff -a
```

## Expected Performance Metrics

### RTX 4060 Performance
- **Inference Speed**: 60+ FPS @ 1280x720
- **Memory Usage**: 2-3GB VRAM
- **Latency**: <20ms end-to-end
- **Power Consumption**: ~45W under load

### Memory Requirements
- **System RAM**: 4-6GB during operation
- **GPU VRAM**: 2-4GB depending on model and batch size
- **Storage**: 2GB for TensorRT engines

## Production Deployment

### Environment Setup Script
```bash
#!/bin/bash
# production_env.sh - Set CUDA environment for production

export PATH=/usr/local/cuda-12.6/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64:$LD_LIBRARY_PATH
export CUDA_HOME=/usr/local/cuda-12.6

# GPU optimization
sudo nvidia-smi -pm 1
sudo nvidia-smi -ac 7001,1755

echo "NVIDIA GPU stack ready for production"
```

### Maintenance Commands
```bash
# Check system health
nvidia-smi
deepstream-app --version

# Monitor performance
watch -n1 nvidia-smi

# Clear TensorRT cache (if needed)
sudo rm -rf ~/.cache/gstreamer-1.0/
```

---

## Current Working System Status

Your system is successfully configured with:

- ✅ **Driver**: 570.172.08 (supports RTX 4060)
- ✅ **CUDA**: 12.6.85 (compatible with DeepStream 7.1)
- ✅ **TensorRT**: 10.3.0.26 (exact version for DeepStream 7.1)
- ✅ **DeepStream**: 7.1.0 (working at 60 FPS)

### What's Working
- DeepStream successfully processes videos at 60 FPS
- TensorRT engines build automatically from ONNX models
- Vehicle detection working with ResNet18 Traffic Camera model

### Quick Test Commands

```bash
# Test DeepStream version
deepstream-app --version

# Test with sample (set CUDA environment first)
export PATH=/usr/local/cuda-12.6/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64:$LD_LIBRARY_PATH
export CUDA_HOME=/usr/local/cuda-12.6

deepstream-app -c /opt/nvidia/deepstream/deepstream-7.1/samples/configs/deepstream-app/source1_usb_dec_infer_resnet_int8.txt
```

### Performance Expectations
- 60 FPS at 1280x720 resolution
- Vehicle detection with bounding boxes
- Real-time processing on RTX 4060

**Your system is ready for production use!**

---

## Support and Resources

### Official Documentation
- [NVIDIA DeepStream Installation Guide](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_Installation.html)
- [CUDA Installation Guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)
- [TensorRT Installation Guide](https://docs.nvidia.com/deeplearning/tensorrt/install-guide/)

### Community Resources
- [NVIDIA Developer Forums](https://forums.developer.nvidia.com/)
- [DeepStream SDK GitHub](https://github.com/NVIDIA-AI-IOT/deepstream_reference_apps)
- [CUDA Samples](https://github.com/NVIDIA/cuda-samples)

---
*Guide tested on Ubuntu 24.04 with RTX 4060 - August 2025*