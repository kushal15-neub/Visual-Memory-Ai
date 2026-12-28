# Visual Memory AI

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:111827,50:1D4ED8,100:7C3AED&height=190&section=header&text=Visual%20Memory%20AI&fontSize=52&fontColor=FFFFFF&animation=fadeIn&fontAlignY=38&desc=Turning%20video%20observations%20into%20searchable%20memories&descSize=18&descAlignY=62"/>

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](#installation-and-setup)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](#running-the-project)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-111827?style=for-the-badge&logo=yolo&logoColor=white)](#technology-stack)
[![Llama](https://img.shields.io/badge/Llama_3.2-46A2D7?style=for-the-badge&logo=meta&logoColor=white)](#technology-stack)
[![License](https://img.shields.io/badge/Education-Visual_Memory_AI-7C3AED?style=for-the-badge)](#project-team)

**A vision-based episodic memory system for long-term video understanding and temporal event retrieval.**

<br>

<img src="pictures/project_demo.gif" alt="Animated demonstration of the Visual Memory AI dashboard" width="92%"/>

<br>

[Explore the Dashboard](#dashboard-tour) · [View the Architecture](#system-architecture) · [Run the Project](#running-the-project) · [Ask AI](#example-ai-questions)

</div>

---

## Project at a Glance

Visual Memory AI converts raw video recordings into structured, searchable episodic memories. It detects and tracks objects, records when objects first appear or change position, generates visual embeddings, and stores them for semantic retrieval through a local RAG pipeline.

<div align="center">

| Detect | Track | Remember | Retrieve | Explain |
|:---:|:---:|:---:|:---:|:---:|
| **YOLOv8** | **ByteTrack** | **Episodic Events** | **OpenCLIP + ChromaDB** | **Llama 3.2** |
| Supported objects | Persistent track IDs | First, change, last | Visual memory search | Grounded answers |

</div>

> **Live demonstration snapshot**
>
> `2` demo videos · `605` demo detections · `43` demo memory events
>
> Combined dashboard snapshot: `3` videos · `789` detection records · `55` memory events

---

## Dashboard Tour

### 01 — Project Overview

The overview presents demo and uploaded video counts, detection and memory totals, and the complete seven-stage system workflow.

<p align="center">
  <img src="pictures/Screenshot%202026-11-24%20081453.png" alt="Visual Memory AI project overview" width="920"/>
</p>

### 02 — Upload and Process

Upload a video and process it through validation, detection, tracking, memory generation, object-crop extraction, embedding generation, and vector indexing.

<p align="center">
  <img src="pictures/Screenshot%202026-11-24%20081609.png" alt="Upload and process video interface" width="920"/>
</p>

**Supported uploads:** MP4, AVI, MOV, and MKV · **Maximum size:** 200 MB

### 03 — Video Analysis

Compare the original recording with tracked output and inspect video-level statistics, frame details, object IDs, labels, and confidence scores.

<p align="center">
  <img src="pictures/Screenshot%202026-11-24%20081820.png" alt="Video analysis original and tracked comparison" width="920"/>
</p>

<p align="center">
  <img src="pictures/Screenshot%202026-11-25%20224550.png" alt="Tracked laptop and book detections" width="920"/>
</p>

### 04 — Object Detection

Review category distributions and track/class combinations for each video.

<p align="center">
  <img src="pictures/Screenshot%202026-11-24%20081719.png" alt="Object category distribution" width="920"/>
</p>

For `room_01`:

| Measure | Value |
|---|---:|
| Detection records | 184 |
| Object categories | 2 — `book`, `laptop` |
| Track/class combinations | 3 |

### 05 — Episodic Memory Timeline

Explore `first_seen`, `position_change_observed`, and `last_seen` events in a timeline and retrieve the associated memory metadata.

<p align="center">
  <img src="pictures/Screenshot%202026-11-24%20081851.png" alt="Episodic memory timeline" width="920"/>
</p>

For `room_01`:

| Measure | Value |
|---|---:|
| Memory events | 12 |
| Object categories | 2 |
| Event types | 3 |

### 06 — Ask AI

Ask natural-language questions and receive answers grounded in retrieved event records and visual memory metadata.

<p align="center">
  <img src="pictures/Screenshot%202026-11-24%20081929.png" alt="AI memory retrieval and results" width="920"/>
</p>

### 07 — Descriptive Analysis

Inspect category frequencies, memory-event distributions, confidence statistics, and frame-quality descriptors.

<table>
  <tr>
    <td><img src="pictures/Screenshot%202026-11-24%20133411.png" alt="Object-category frequencies"/></td>
    <td><img src="pictures/Screenshot%202026-11-24%20133327.png" alt="Memory-event distribution"/></td>
  </tr>
  <tr>
    <td><img src="pictures/Screenshot%202026-11-25%20210208.png" alt="Detection confidence box plot"/></td>
    <td><img src="pictures/Screenshot%202026-11-24%20133627.png" alt="Frame quality analysis"/></td>
  </tr>
</table>

### 08 — Tracking and Visibility

<p align="center">
  <img src="pictures/Screenshot%202026-11-24%20133346.png" alt="Tracking and visibility summary" width="920"/>
</p>

---

## System Architecture

```mermaid
flowchart LR
    A[🎥 Video Input] --> B[🧿 YOLOv8 Detection]
    B --> C[🔗 ByteTrack Tracking]
    C --> D[🧠 Episodic Memory]
    D --> E[🖼️ OpenCLIP Embeddings]
    E --> F[(🗄️ ChromaDB)]
    F --> G[🔎 Semantic Retrieval]
    G --> H[🦙 Llama 3.2 RAG]
    H --> I[💬 Natural-language Answer]
```

| Stage | Responsibility |
|---|---|
| Video input | Upload or select an existing demo video |
| YOLOv8 detection | Identify supported objects in video frames |
| ByteTrack | Associate detections across frames |
| Episodic memory | Record first seen, position change, and last seen events |
| OpenCLIP | Convert object-memory crops into visual vectors |
| ChromaDB | Store and retrieve visual embeddings and metadata |
| RAG + LLM | Generate answers grounded in retrieved memories |

---

## Core Features

<div align="center">

| Vision | Memory | Intelligence | Interface |
|---|---|---|---|
| YOLOv8 object detection | Structured event records | Semantic visual retrieval | Interactive Streamlit dashboard |
| ByteTrack multi-object tracking | Timeline-based exploration | OpenCLIP embeddings | Video upload and history |
| Annotated original/tracked comparison | Object-crop extraction | ChromaDB vector search | Statistical visualizations |
| Frame and confidence details | Temporal metadata | Local RAG with Llama 3.2 | Evaluation results |

</div>

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Primary implementation language |
| Streamlit | Interactive web dashboard |
| YOLOv8n | Object detection |
| ByteTrack | Multi-object tracking |
| OpenCLIP ViT-B-32 | Visual embedding generation |
| ChromaDB | Vector storage and retrieval |
| Ollama | Local Llama model runtime |
| Llama 3.2:3b | Natural-language answer generation |
| OpenCV | Video and frame processing |
| Pandas / NumPy | Data processing |
| Matplotlib / Altair | Statistical visualization |

---

## Supported Objects

The current demonstrations support object categories detectable by the configured YOLOv8 model:

`Laptop` · `Book` · `Cell Phone` · `Mouse` · `Suitcase`

The event metadata dataset contains additional categories and labels:

- **Object categories:** Book, Bottle, Phone, Bag, Keyboard, Laptop, Mouse
- **Event labels:** appeared, moved, picked_up, placed, removed, returned

---

## Episodic Memory Format

Every retrieved memory can include:

- Event type
- Timestamp in seconds
- Image zone, for example `middle_center` or `top_right`
- Video identifier
- Object category
- Natural-language memory document

| Event | Meaning |
|---|---|
| `first_seen` | The object's track was first observed |
| `position_change_observed` | A change in the object's image position was observed |
| `last_seen` | The object's track was last observed |

> A position change records visual observation. It does not prove that a person picked up or placed the object.

---

## Installation and Setup

### 1. Clone the Repository

```powershell
git clone https://github.com/kushal15-neub/Visual-Memory-Ai.git
cd Visual-Memory-Ai
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Additional modules may require package installation according to the imports used by the scripts.

### 4. Install Ollama and the Language Model

Download Ollama from https://ollama.com/download, then run:

```powershell
ollama pull llama3.2:3b
ollama serve
ollama list
```

The project expects:

```text
Model: llama3.2:3b
API: http://localhost:11434/api/generate
```

### 5. Verify the Model Weight

Ensure `yolov8n.pt` exists in the project root. Ultralytics may download it automatically if it is not present and internet access is available.

---

## Running the Project

Activate the environment and start Streamlit:

```powershell
.venv\Scripts\Activate.ps1
streamlit run app.py
```

Open `http://localhost:8501`.

### Application Sections

1. Project Overview
2. Upload and Process Video
3. Video Analysis
4. Object Detection
5. Episodic Memory
6. Ask AI
7. Descriptive Statistical Analysis
8. Evaluation Results

---

## Video Processing Workflow

1. Upload or select a video.
2. Validate format and size.
3. Detect objects with YOLOv8.
4. Track objects with ByteTrack.
5. Generate episodic memory events.
6. Extract object crops.
7. Generate OpenCLIP visual embeddings.
8. Store embeddings in ChromaDB.
9. Retrieve relevant memories.
10. Generate answers with RAG and Llama 3.2.

---

## Example AI Questions

### Room 01

- Which objects were detected in `room_01`?
- When was the book first seen?
- Show the complete laptop timeline.
- Summarize the visual memories from `room_01`.

### Room 02

- Which objects were detected in `room_02`?
- Find all memories related to the mouse.
- When was the cell phone first seen?
- Summarize all stored memories from `room_02`.

### Comparative Questions

- Compare the detected categories in `room_01` and `room_02`.
- Which object categories are common between the rooms?
- Which video contains more stored visual memories?

Answer quality depends on retrieval accuracy and the memories available in the database.

---

## Evaluation and Limitations

The project demonstrates detection, tracking, memory generation, visual retrieval, and RAG integration.

### Current Evidence

- Per-frame bounding boxes, track IDs, class labels, and confidence scores
- Episodic memory event counts
- Object-category distributions
- Detection-confidence distributions
- Semantic and metadata-based retrieval
- RAG-based question answering

### Important Limitations

- The demonstration dataset is relatively small.
- Detection confidence is not detection accuracy.
- No complete manually annotated ground-truth video dataset is established.
- Precision, recall, F1, and mAP cannot be claimed without annotation-based evaluation.
- Tracking IDs do not guarantee persistent physical identity across videos.
- Image zones are coarse and do not establish exact real-world locations.
- Position changes do not confirm pickup or placement actions.
- Numerical superiority over other systems has not been established.

---

## Project Structure

```text
Visual-Memory-Ai/
├── app.py
├── README.md
├── requirements.txt
├── yolov8n.pt
├── src/
│   ├── detect_track.py
│   ├── build_memory.py
│   ├── build_embeddings.py
│   ├── retrieve_memory.py
│   ├── rag_pipeline.py
│   ├── evaluate_system.py
│   ├── evaluate_rag.py
│   └── descriptive_analysis.py
├── data/
│   ├── raw_videos/
│   ├── uploads/
│   └── events/
├── outputs/
│   ├── chroma_db/
│   ├── object_crops/
│   ├── uploads/
│   └── evaluation/
└── pictures/
    ├── project_demo.gif
    └── dashboard screenshots
```

---

## Future Work

- Expand the video and object-category dataset.
- Create manually annotated ground-truth records.
- Add precision, recall, F1, and mAP evaluation.
- Add multi-object tracking metrics.
- Evaluate retrieval with Precision@K, Recall@K, and MRR.
- Build a verified question-and-answer benchmark for RAG quality.
- Improve temporal reasoning and event understanding.
- Study persistent object identity across videos and rooms.
- Compare alternative embedding and language models.

---

<<<<<<< HEAD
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
=======
## Project Team
>>>>>>> a3ab5a4 (Update README with animated project showcase)

**Project Title:** Visual Memory AI

**Presented by**

- Kushal Panthadas
- Abu Bokor

**Supervisor**

Md. Jahidul Islam  
Teaching Assistant, Department of CSE  
North East University Bangladesh

**Course:** CSE-06134018

---

## Acknowledgement

We sincerely thank our supervisor, Md. Jahidul Islam, for guidance and support throughout the project.

We also acknowledge the developers and communities behind YOLO, ByteTrack, OpenCLIP, ChromaDB, Ollama, and Streamlit.

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:7C3AED,50:1D4ED8,100:111827&height=120&section=footer"/>

**Visual Memory AI**

*Turning Video Observations into Searchable Memories.*

</div>
