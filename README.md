# Visual Memory AI

### A Vision-Based Episodic Memory System for Long-Term Video Understanding and Temporal Event Retrieval

<p align="center">

**YOLOv8 · ByteTrack · OpenCLIP · ChromaDB · RAG · Llama 3.2 · Streamlit**

</p>

---

## 1. Project Overview

Visual Memory AI is a vision-based episodic memory system designed to detect, track, store, and retrieve object-related information from video recordings.

The system processes videos using YOLOv8 and ByteTrack, generates structured episodic memory events, creates visual embeddings using OpenCLIP, and stores the memories in ChromaDB. Users can then ask natural-language questions about stored video memories through a Retrieval-Augmented Generation (RAG) pipeline powered by Llama 3.2.

An interactive Streamlit dashboard provides video uploading, processing, object analysis, memory visualization, statistical analysis, and AI-based question answering.

The interface caption shown on the live dashboard is:

> A vision-based episodic memory system for long-term video understanding and temporal event retrieval.

### Main Objective

To develop an integrated system that transforms video observations into searchable episodic memories and allows users to retrieve meaningful information through natural-language queries.

## 2. Application Screenshots

The `pictures/` folder contains live captures of the Streamlit dashboard. The figures below follow the same order as the application menu.

### 2.1 Project Overview

The home page reports demo and upload counts, then lists the seven-step system architecture.

| Dashboard metric       | Value shown in the screenshot | Meaning                                                    |
| ---------------------- | ----------------------------: | ---------------------------------------------------------- |
| Demo Videos            |                             2 | Preloaded research videos (`room_01`, `room_02`)           |
| Uploaded Videos        |                             1 | User-provided videos                                       |
| Demo Detection Records |                           605 | Existing demo detections (excluding the uploaded video)    |
| Demo Memory Events     |                            43 | Existing demo memory events (excluding the uploaded video) |

<p align="center">
  <img src="pictures/Screenshot%202026-11-24%20081453.png" alt="Project Overview dashboard with demo counts and system architecture" width="900"/>
</p>

### 2.2 Upload & Process Video

Users can upload a video and run detection, tracking, episodic memory generation, and vector indexing.

- Supported formats: **MP4, AVI, MOV, MKV**
- Maximum size: **200 MB** per file
- Step 01: Upload and validate
- Step 02: Uploaded video history

<p align="center">
  <img src="pictures/Screenshot%202026-11-24%20081609.png" alt="Upload and Process Video page" width="900"/>
</p>

### 2.3 Video Analysis

The Video Analysis page compares the original recording with the annotated tracking output and shows video-level statistics.

<p align="center">
  <img src="pictures/Screenshot%202026-11-24%20081820.png" alt="Video Analysis with original and tracked video for room_01" width="900"/>
</p>

Tracked frames show object IDs, class labels, and detection confidence. The example below is **frame 123** of `room_01` at **00:00:04.145**, with **book (id:11, 0.33)** and **laptop (id:1, 0.84)**.

<p align="center">
  <img src="pictures/Screenshot%202026-11-25%20224550.png" alt="Tracked frame 123 with book and laptop bounding boxes" width="900"/>
</p>

### 2.4 Object Detection

For `room_01`, the Object Detection page reports:

| Measure                  |                Value |
| ------------------------ | -------------------: |
| Detection records        |                  184 |
| Object categories        | 2 (`book`, `laptop`) |
| Track/class combinations |                    3 |

<p align="center">
  <img src="pictures/Screenshot%202026-11-24%20081719.png" alt="Object category distribution for room_01" width="900"/>
</p>

### 2.5 Episodic Memory Timeline

The Memory Explorer shows `first_seen`, `position_change_observed`, and `last_seen` events. For `room_01`:

| Measure             | Value |
| ------------------- | ----: |
| Total memory events |    12 |
| Object categories   |     2 |
| Event types         |     3 |

<p align="center">
  <img src="pictures/Screenshot%202026-11-24%20081851.png" alt="Episodic Memory Timeline for room_01" width="900"/>
</p>

Ask AI returns retrieved memory rows with event type, timestamp, image zone, video ID, and object category:

<p align="center">
  <img src="pictures/Screenshot%202026-11-24%20081929.png" alt="Descriptive Statistical Analysis overview and retrieved memories table" width="900"/>
</p>

<p align="center">
  <img src="pictures/Screenshot%202026-11-24%20082012.png" alt="Episodic memory metrics and object-category frequency chart" width="900"/>
</p>

### 2.6 Descriptive Statistical Analysis

Task 10 in the dashboard summarizes video metadata, detection records, object categories, tracking observations, and episodic-memory events.

When **All available videos** is selected (2 demo videos + 1 uploaded video):

| Measure           | Value |
| ----------------- | ----: |
| Videos            |     3 |
| Detection records |   789 |
| Categories        |     5 |
| Track/class pairs |    21 |
| Memory events     |    55 |

**Tracking and visibility summary**

| video_id            | track/class combinations |
| ------------------- | -----------------------: |
| `room_01`           |                        3 |
| `room_02`           |                       15 |
| `upload_5cfdc401e2` |                        3 |

<p align="center">
  <img src="pictures/Screenshot%202026-11-24%20133346.png" alt="Tracking and visibility summary by video" width="900"/>
</p>

**Object-category frequency**

| object_category | detection_records | percentage |
| --------------- | ----------------: | ---------: |
| laptop          |               495 |     62.74% |
| book            |               118 |     14.96% |
| cell phone      |               116 |     14.70% |
| mouse           |                58 |      7.35% |
| suitcase        |                 2 |      0.25% |
| **Total**       |           **789** |   **100%** |

<p align="center">
  <img src="pictures/Screenshot%202026-11-24%20133411.png" alt="Object-category frequency and percentages chart" width="900"/>
</p>

**Episodic-memory event distribution**

| event_type                 | memory_events |
| -------------------------- | ------------: |
| `first_seen`               |            21 |
| `last_seen`                |            21 |
| `position_change_observed` |            13 |
| **Total**                  |        **55** |

<p align="center">
  <img src="pictures/Screenshot%202026-11-24%20133327.png" alt="Episodic-memory event distribution" width="900"/>
</p>

**Numeric statistics grouped by object category** (selected confidence means from the dashboard):

| object_category |   n | mean confidence |
| --------------- | --: | --------------: |
| book            | 118 |          0.3596 |
| cell phone      | 116 |          0.5511 |
| laptop          | 495 |          0.7857 |

The same table also reports bounding-box area in pixels, bounding-box area as a percentage of the frame, and visibility duration in seconds.

<p align="center">
  <img src="pictures/Screenshot%202026-11-24%20133357.png" alt="Numeric statistics grouped by object category" width="900"/>
</p>

**Detection confidence box plot**

The overall detection-confidence distribution spans roughly **0.25 to 0.95**, with the median near **0.68**.

<p align="center">
  <img src="pictures/Screenshot%202026-11-25%20210208.png" alt="Box plot of detection confidence" width="900"/>
</p>

**Image / frame quality characteristics**

Up to **12 frames per video** are sampled uniformly (36 sampled frames across 3 videos). Brightness and contrast are grayscale intensity descriptors; sharpness is approximated using Laplacian variance.

| variable                     |   n |   mean | median |
| ---------------------------- | --: | -----: | -----: |
| brightness_mean              |  36 | 116.11 | 122.02 |
| contrast_std                 |  36 |  63.12 |  61.80 |
| sharpness_laplacian_variance |  36 | 116.68 | 105.13 |

<p align="center">
  <img src="pictures/Screenshot%202026-11-24%20133627.png" alt="Sampled frame brightness, contrast, and sharpness" width="900"/>
</p>

## 3. Key Features

- **Object Detection:** Detects supported objects in video frames using YOLOv8n.
- **Object Tracking:** Uses ByteTrack to associate detections across video frames. Tracked frames display track ID, class name, and confidence.
- **Episodic Memory Generation:** Generates structured events such as `first_seen`, `position_change_observed`, and `last_seen`.
- **Visual Embeddings:** Uses OpenCLIP ViT-B-32 to generate visual representations of object-memory crops.
- **Vector Storage:** Stores visual embeddings and associated metadata in ChromaDB.
- **Semantic Retrieval:** Retrieves relevant visual memories using semantic and metadata-based search.
- **AI Question Answering:** Uses RAG and Llama 3.2:3b to generate answers based on retrieved memories.
- **Video Uploading:** Supports uploading additional videos (MP4, AVI, MOV, MKV, up to 200 MB).
- **Original vs Tracked Comparison:** Shows the source video beside the annotated tracking output.
- **Descriptive Statistical Analysis:** Provides dataset overviews, category frequencies, event distributions, grouped numeric statistics, frame-quality descriptors, histograms, and box plots.
- **Interactive Dashboard:** Provides a Streamlit interface for video analysis and memory exploration.

## 4. System Architecture

The dashboard presents the following workflow:

```text
01  Video Input
    Upload a video or select an existing demo video.

02  YOLOv8 Detection
    Identify supported objects in video frames.

03  ByteTrack Tracking
    Associate detections across video frames.

04  Episodic Memory
    Create first-seen, position-change-observed and last-seen events.

05  OpenCLIP Embeddings
    Convert visual memory crops into vector representations.

06  ChromaDB
    Store and retrieve video-specific visual memory embeddings.

07  RAG + LLM
    Generate answers grounded in retrieved video memories.
```

## 5. Technologies Used

| Technology          | Purpose                                  |
| ------------------- | ---------------------------------------- |
| Python              | Main programming language                |
| YOLOv8n             | Object detection                         |
| ByteTrack           | Multi-object tracking                    |
| OpenCLIP ViT-B-32   | Visual embedding generation              |
| ChromaDB            | Vector database                          |
| Llama 3.2:3b        | Natural-language answer generation       |
| Ollama              | Local language model runtime             |
| Streamlit           | Interactive web application              |
| Pandas              | Data processing and statistical analysis |
| OpenCV              | Video processing                         |
| Matplotlib / Altair | Data visualization                       |

The sidebar technology stack lists: YOLOv8, ByteTrack, OpenCLIP, ChromaDB, Retrieval-Augmented Generation, and Llama 3.2.

## 6. Supported Object Categories

The current video demonstration system supports the following object categories:

- Laptop
- Book
- Cell Phone
- Mouse
- Suitcase

The detected categories depend on the configured YOLOv8 classes and the objects visible in the input videos.

## 7. Episodic Memory Representation

The system converts tracked object observations into structured memory records.

### Event Types

| Event                      | Description                                               | Count in the 3-video snapshot |
| -------------------------- | --------------------------------------------------------- | ----------------------------: |
| `first_seen`               | Records the first observed appearance of an object track  |                            21 |
| `last_seen`                | Records the final observed appearance of an object track  |                            21 |
| `position_change_observed` | Records an observed change in the object's image position |                            13 |

### Memory Metadata

Each retrieved memory row in Ask AI can contain:

- Event type
- Timestamp (seconds)
- Image zone (for example `middle_center`, `top_center`, `top_right`)
- Video ID
- Natural-language memory document
- Object category

**Important:** A position change does not necessarily prove that an object was picked up, placed, or physically moved by a person. The system records visual observations rather than confirmed human actions.

## 8. Dataset Information

### 8.1 Video Demonstration Dataset

The later descriptive-analysis snapshot uses three videos:

| Video               | Role     | Track/class combinations |
| ------------------- | -------- | -----------------------: |
| `room_01`           | Demo     |                        3 |
| `room_02`           | Demo     |                       15 |
| `upload_5cfdc401e2` | Uploaded |                        3 |

| Video          |      Duration | Frames | Resolution |
| -------------- | ------------: | -----: | ---------- |
| room_01        | 5.237 seconds |    156 | 848 × 478  |
| room_02        | 4.992 seconds |    148 | 848 × 478  |
| Uploaded video | 5.257 seconds |    156 | 848 × 478  |

### 8.2 Dashboard vs Combined Snapshot

The Project Overview cards count **demo videos only**. Descriptive Statistical Analysis can include uploaded videos as well.

| Snapshot                                                | Videos | Detection records | Memory events |
| ------------------------------------------------------- | -----: | ----------------: | ------------: |
| Demo only (Project Overview)                            |      2 |               605 |            43 |
| All available videos (Descriptive Statistical Analysis) |      3 |               789 |            55 |

### 8.3 Object Distribution

These are frame-level detection records, not counts of unique physical objects.

### 8.4 Additional Event Metadata Dataset

The project also includes a separate 575-row event metadata dataset.

| Attribute         | Value |
| ----------------- | ----: |
| Event records     |   575 |
| Unique video IDs  |    58 |
| Object categories |     7 |
| Event types       |     6 |

Object categories:

- Book
- Bottle
- Phone
- Bag
- Keyboard
- Laptop
- Mouse

Event labels:

- appeared
- moved
- picked_up
- placed
- removed
- returned

The event metadata dataset is used for event-data validation, descriptive summaries, and keyword-based event searching. It is separate from the YOLOv8 video-processing dataset and was not used to train YOLOv8.

## 9. Descriptive Statistical Analysis

The dashboard module **Descriptive Statistical Analysis** provides:

- Dataset overview (videos, detections, categories, track/class pairs, memory events)
- Tracking and visibility summary by video
- Object-category frequencies and percentages
- Episodic-memory event distribution
- Numeric statistics grouped by object category (mean, median, mode, min, quartiles, IQR)
- Detection confidence box plots
- Sampled frame brightness, contrast, and sharpness (up to 12 frames per video)
- Histograms and related charts

These statistics describe the processed data and its distributions. They do not independently establish model accuracy.

## 10. Project Folder Structure

```text
visual_memory_ai_vscode/
│
├── app.py
│
├── src/
│   ├── detect_track.py
│   ├── build_memory.py
│   ├── build_embeddings.py
│   ├── retrieve_memory.py
│   ├── rag_pipeline.py
│   ├── evaluate_system.py
│   ├── evaluate_rag.py
│   ├── evaluate_llm.py
│   └── descriptive_analysis.py
│
├── data/
│   ├── raw_videos/
│   │   ├── room_01.mp4
│   │   └── room_02.mp4
│   │
│   ├── uploads/
│   │
│   └── events/
│       └── visual_memory_demo_events_575.csv
│
├── outputs/
│   ├── object_crops/
│   ├── chroma_db/
│   ├── uploads/
│   ├── object_evaluation.csv
│   └── memory/
│
├── pictures/                          # dashboard screenshots used in this README
│   ├── Screenshot 2026-11-24 081453.png
│   ├── Screenshot 2026-11-24 081609.png
│   ├── Screenshot 2026-11-24 081719.png
│   ├── Screenshot 2026-11-24 081820.png
│   ├── Screenshot 2026-11-24 081851.png
│   ├── Screenshot 2026-11-24 081929.png
│   ├── Screenshot 2026-11-24 082012.png
│   ├── Screenshot 2026-11-24 133327.png
│   ├── Screenshot 2026-11-24 133346.png
│   ├── Screenshot 2026-11-24 133357.png
│   ├── Screenshot 2026-11-24 133411.png
│   ├── Screenshot 2026-11-24 133627.png
│   ├── Screenshot 2026-11-25 210208.png
│   └── Screenshot 2026-11-25 224550.png
│
├── yolov8n.pt
├── requirements.txt
└── README.md
```

_Note: The exact folder contents may vary depending on the downloaded project package and generated outputs._

## 11. Installation and Setup

### System Requirements

Recommended environment:

- Windows 10 or Windows 11
- Python 3.10–3.13 compatible with the installed dependencies
- Visual Studio Code
- Internet connection for initial package and model downloads
- Sufficient disk space for video files, model weights, embeddings, and vector storage

The project has previously been tested in a Windows environment using Python 3.13.1.

### Step 1: Download the Project

Download or clone the repository:

```bash
git clone https://github.com/kushal15-neub/Visual-Memory-Ai.git```

Alternatively, extract the provided ZIP file.

Navigate to the project directory:

```powershell
cd visual_memory_ai_vscode
```

### Step 2: Create a Virtual Environment

```powershell
python -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Then activate the environment again:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```powershell
python -m pip install --upgrade pip
```

Install the project dependencies:

```powershell
pip install -r requirements.txt
```

If a requirements file is not included, install the packages required by the project modules and verify their compatibility with your Python environment.

### Step 4: Install and Configure Ollama

Download Ollama:

https://ollama.com/download

After installation, open PowerShell and download the language model:

```powershell
ollama pull llama3.2:3b
```

Start the Ollama service:

```powershell
ollama serve
```

If Ollama is already running as a background service, you do not need to start another server.

Verify the model:

```powershell
ollama list
```

The project uses:

```text
Model: llama3.2:3b
API: http://localhost:11434/api/generate
```

### Step 5: Verify the YOLOv8 Model

Make sure the YOLOv8 model file is available:

```text
yolov8n.pt
```

If it is not included, Ultralytics can download the model weights when the detection module first runs, provided internet access is available.

## 12. Running the Project

### Start the Application

Activate the virtual environment:

```powershell
.venv\Scripts\Activate.ps1
```

Run Streamlit:

```powershell
streamlit run app.py
```

The application will normally open in your browser at:

```text
http://localhost:8501
```

### Available Application Sections

The Streamlit sidebar **MAIN MENU** provides:

1. Project Overview
2. Upload & Process Video
3. Video Analysis
4. Object Detection
5. Episodic Memory
6. Ask AI
7. Descriptive Statistical Analysis
8. Evaluation Results

## 13. Video Processing Workflow

For a new video, the processing pipeline follows these stages:

1. Upload or select a video (MP4, AVI, MOV, or MKV, maximum 200 MB).
2. Validate the video file.
3. Detect objects using YOLOv8.
4. Track detected objects using ByteTrack.
5. Generate episodic memory records.
6. Extract object crops.
7. Generate OpenCLIP visual embeddings.
8. Store embeddings and metadata in ChromaDB.
9. Retrieve relevant memories through the retrieval module.
10. Ask questions using the RAG pipeline.

The Streamlit upload workflow is designed to automate these operations.

## 14. Demo Questions for AI

Use the following questions in the **Ask AI** section.

### Room 01 Questions

1. Which objects were detected in room_01?
2. How many memory records are available in room_01?
3. Find all memories related to the laptop in room_01.
4. When was the book first seen in room_01?
5. Show the timeline of the laptop.
6. Summarize the visual memories from room_01.

### Room 02 Questions

1. Which objects were detected in room_02?
2. Find all memories related to the mouse.
3. When was the cell phone first seen?
4. Show the memory timeline of the book.
5. Summarize all stored memories from room_02.

### Comparative Questions

1. Compare the detected object categories in room_01 and room_02.
2. Which object categories are common between the two videos?
3. Which video contains more stored visual memories?
4. Summarize the differences between the two rooms.

### General Questions

1. What is episodic memory in this project?
2. How does the system retrieve visual memories?
3. What is the role of OpenCLIP?
4. Why is ChromaDB used?
5. How does RAG generate answers?

The quality of answers depends on the memories available in the database and the retrieval results.

## 15. Evaluation and Limitations

The current implementation demonstrates the integration and functional operation of the video-to-memory-to-question-answering pipeline.

### Current Evaluation

- Object detection and tracking outputs, including per-frame bounding boxes with track IDs and confidence scores.
- Number of generated memory events.
- Object category distributions.
- Detection confidence distributions.
- Statistical summaries of processed data.
- Semantic and metadata-based memory retrieval.
- Demonstration of RAG-based question answering.

### Limitations

- The current demonstration dataset is relatively small.
- Detection confidence is not equivalent to detection accuracy.
- No manually annotated ground truth has been established for the reported video experiments.
- Standard detection metrics such as precision, recall, F1-score, and mAP cannot be claimed without appropriate ground-truth annotations.
- Tracker IDs do not guarantee persistent physical object identities across videos.
- Coarse image zones do not establish exact real-world locations.
- Position changes do not confirm human actions such as pickup or placement.
- Numerical superiority over other research systems has not been established.

## 16. Future Work

Potential improvements include:

1. Expanding the video dataset with more environments and object categories.
2. Creating manually annotated ground-truth object and event records.
3. Evaluating object detection using precision, recall, F1-score, and mAP.
4. Evaluating tracking using suitable multi-object tracking metrics.
5. Evaluating retrieval using Precision@K, Recall@K, and Mean Reciprocal Rank (MRR).
6. Evaluating AI answer quality using manually verified questions and answers.
7. Improving temporal reasoning and event understanding.
8. Exploring persistent object identity across multiple videos.
9. Comparing different visual embedding and language models.

## 17. Research Contribution

The main contribution of this project is the implementation of an integrated vision-based episodic memory workflow.

It combines:

- Video-based object detection.
- Multi-object tracking.
- Object-centric episodic memory generation.
- Visual embedding and vector storage.
- Semantic and metadata-based retrieval.
- Retrieval-Augmented Generation.
- Interactive video-memory exploration.

The project focuses on system-level integration and practical implementation using existing technologies rather than proposing a new object detection or tracking algorithm.

## 18. Team Members

**Project Title:** Visual Memory AI

**Presented By:**

- Kushal Panthadas
- Abu Bokor

**Supervisor:**

Md. Jahidul Islam  
Teaching Assistant  
Department of CSE  
North East University Bangladesh

**Course:** CSE-06134018

## 19. Acknowledgement

We would like to express our sincere gratitude to our supervisor, Md. Jahidul Islam, for his guidance and support throughout the development of this project.

We also acknowledge the developers and research communities behind YOLO, ByteTrack, OpenCLIP, ChromaDB, Ollama, and Streamlit, whose tools and technologies helped us implement this system.

---

<p align="center">

**Visual Memory AI**

_Turning Video Observations into Searchable Memories._

</p>
