# Custom YOLO Implementation

This notebook demonstrates the implementation of custom layers in YOLO architecture using PyTorch and Ultralytics framework.

## Overview

The project showcases the integration of Squeeze-and-Excitation (SE) attention mechanisms into YOLO's C2f blocks, creating an enhanced object detection model with improved feature representation capabilities.

## Features

- Custom SE (Squeeze-and-Excitation) attention block implementation
- Enhanced C2f layer with integrated attention mechanism
- Proper registration with Ultralytics YOLO framework
- Custom YAML model configuration
- Model validation and testing pipeline

## Technical Implementation

### SE Block
The SE block implements channel-wise attention through global average pooling followed by two fully connected layers with ReLU and Sigmoid activations. This mechanism allows the model to recalibrate feature responses by explicitly modeling channel interdependencies.

### Enhanced C2f Layer
The C2f_SE layer extends the standard C2f block by incorporating SE attention at the output stage. This enhancement improves feature discrimination while maintaining the efficient architecture of the original C2f design.

### Framework Integration
Custom modules are properly registered with the Ultralytics framework through namespace manipulation and module attribute setting, ensuring seamless integration with existing YOLO infrastructure.

## Model Architecture

The custom YOLO model replaces standard C2f blocks with C2f_SE blocks throughout both backbone and head components:

- Backbone: 4 C2f_SE blocks at different scales (128, 256, 512, 1024 channels)
- Head: 4 C2f_SE blocks for feature fusion and detection

## Usage

1. Install required dependencies: `pip install ultralytics torch`
2. Run the notebook cells sequentially
3. The model will be created and validated automatically

## Requirements

- Python 3.7+
- PyTorch 1.8+
- Ultralytics YOLO
- CUDA (optional, for GPU acceleration)

## Output

The notebook generates:
- Custom model configuration file (`models/custom_yolo_se.yaml`)
- Model parameter count and size analysis
- Forward pass validation results

## Technical Skills Demonstrated

- PyTorch custom module development
- Attention mechanism implementation
- Deep learning framework integration
- Model architecture design
- YAML configuration management

This implementation serves as a foundation for further customization and demonstrates proficiency in modern deep learning frameworks and computer vision architectures.
