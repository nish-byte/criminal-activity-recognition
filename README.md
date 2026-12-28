
# Video-Based Criminal Activity Recognition

An academic computer vision prototype exploring video-based activity recognition through YOLOv8 object detection, spatial-temporal scene graph components and relationship-based reasoning.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLO-v8-111111)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?logo=flask&logoColor=white)

## Overview

This academic project explores the application of computer vision and relationship-based scene analysis to video activity recognition.

The implementation combines YOLOv8 object detection, OpenCV video processing, experimental relationship reasoning and components derived from the Spatial-Temporal Transformer (STTran) architecture.

A Flask-based interface provides an experimental video processing workflow.

## Objectives

- Extract and process frames from video sequences.
- Detect people and objects using YOLOv8.
- Explore spatial and temporal relationships between detected entities.
- Experiment with rule-based role classification.
- Generate annotated frames and output videos.
- Investigate scene graph generation for activity recognition.

## System Architecture

```mermaid
flowchart TD
    A[Input Video] --> B[OpenCV Frame Extraction]
    B --> C[YOLOv8 Object Detection]
    C --> D[Relationship and Role Reasoning]
    E[Experimental STTran Components] -.-> D
    D --> F[Frame Annotation]
    F --> G[Output Video]
    H[Flask Interface] --> A
    G --> I[Processed Results]
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| PyTorch | Deep learning and tensor operations |
| YOLOv8 | Object detection |
| OpenCV | Frame extraction and video processing |
| STTran | Experimental scene graph components |
| GloVe | Semantic word embeddings |
| NumPy | Numerical operations |
| Flask | Experimental web interface |
| HTML | User interface |

## Project Structure

```text
criminal-activity-recognition/
├── app.py
├── train.py
├── test.py
├── demo/
│   ├── step1_extract_frames.py
│   ├── step2_detect_and_reason.py
│   ├── step3_visualize_roles.py
│   ├── step4_make_video.py
│   ├── final.py
│   ├── final_all_in_one_demo.py
│   └── all_in_one_demo_relations.py
├── lib/
│   ├── sttran.py
│   ├── transformer.py
│   ├── object_detector.py
│   ├── evaluation_recall.py
│   ├── word_vectors.py
│   └── supporting research modules
├── templates/
│   └── index.html
├── requirements.txt
└── README.md
```

## Processing Pipeline

### 1. Frame Extraction

Video sequences are decomposed into individual frames using OpenCV.

### 2. Object Detection

YOLOv8x is used to identify objects and people within video frames.

### 3. Relationship Reasoning

Experimental spatial relationships and rule-based reasoning are used to explore interactions between detected entities.

### 4. Visualization

Detected entities and inferred roles are visualized using bounding boxes and annotations.

### 5. Video Generation

Processed frames are combined into an annotated output video.

## Development Environment

The original project was developed using Python and Conda environments.

One recorded development environment contained:

| Component | Version |
|---|---|
| Python | 3.9.23 |
| PyTorch | 2.8.0 |
| Torchvision | 0.23.0 |
| Ultralytics | 8.4.11 |
| OpenCV | 4.12.0.88 |
| NumPy | 1.23.5 |
| Flask | 3.1.3 |

These versions describe an existing environment and are not a verified compatibility specification.

## Setup

Clone the repository:

```bash
git clone https://github.com/nish-byte/criminal-activity-recognition.git
cd criminal-activity-recognition
```

Create an isolated Python environment:

```bash
conda create -n criminal-activity python=3.9
conda activate criminal-activity
pip install -r requirements.txt
```

Additional configuration and dependency adjustments may be required.

The original implementation uses local paths that must be configured for the target environment.

## External Resources

Large datasets, model weights, extracted frames, embeddings and generated videos are excluded from version control.

External resources used by the original project include:

- YOLOv8x pretrained weights
- GloVe word embeddings
- Action Genome-related research resources
- Project-specific video data

The original STTran training and evaluation scripts require additional dataset loaders, detector components and compiled extensions that are not included in this repository.

## Limitations

- This is an experimental academic prototype.
- Relationship and role classification include heuristic reasoning.
- The complete STTran training pipeline is not reproducible from this repository alone.
- End-to-end trained STTran inference has not been independently verified.
- No validated criminal activity recognition accuracy is claimed.
- Object detection and inferred relationships cannot establish criminal intent.
- The Flask interface is intended for local experimentation and is not suitable for public deployment.

## Research References

- Spatial-Temporal Transformer for Dynamic Scene Graph Generation (STTran), ICCV 2021.
- Ultralytics YOLOv8.
- Action Genome: Actions as Compositions of Spatio-temporal Scene Graphs, CVPR 2020.
- GloVe: Global Vectors for Word Representation.

This project incorporates and experiments with existing research implementations. Credit belongs to the respective original authors and project contributors.

## Project Status

Preserved academic implementation for educational and portfolio purposes.

Not intended for operational surveillance, law enforcement decisions or production deployment.

## Upstream Source and Attribution

This academic project incorporates components from:

- STTran: https://github.com/yrcong/STTran
- Faster R-CNN: https://github.com/jwyang/faster-rcnn.pytorch
- Neural Motifs: https://github.com/rowanz/neural-motifs

Original STTran authors:
Yuren Cong, Wentong Liao, Hanno Ackermann,
Bodo Rosenhahn and Michael Ying Yang.

The original STTran license is preserved in LICENSE-STTran.
Third-party components remain subject to their respective licenses.
