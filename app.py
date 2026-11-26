from pathlib import Path
import subprocess
import sys
import uuid

import numpy as np
import pandas as pd
import streamlit as st

# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
RAW_VIDEO_DIR = DATA_DIR / "raw_videos"
UPLOAD_DIR = DATA_DIR / "uploads"
UPLOAD_OUTPUT_DIR = OUTPUT_DIR / "uploads"
DB_DIR = OUTPUT_DIR / "chroma_db"

DEMO_VIDEOS = ["room_01", "room_02"]
MAX_UPLOAD_SIZE_MB = 200
ALLOWED_EXTENSIONS = ["mp4", "avi", "mov", "mkv"]
APP_NAME = "Visual Memory AI"

for folder in [DATA_DIR, OUTPUT_DIR, UPLOAD_DIR, UPLOAD_OUTPUT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title=APP_NAME,
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# 2. PROFESSIONAL UI / CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    :root {
        --bg:#0b1220; --sidebar:#0e1626; --surface:#131c2e;
        --surface2:#18233a; --border:#22304a; --border2:#31456b;
        --text:#e6ebf5; --muted:#9aa8c0; --faint:#6b7a96;
        --accent:#4f7cff; --accent2:#6a91ff;
    }
    html, body, [class*="css"] {
        font-family:'Inter',-apple-system,'Segoe UI',sans-serif;
        -webkit-font-smoothing:antialiased;
    }
    .stApp {background:var(--bg);color:var(--text);}
    [data-testid="stHeader"] {
        background:rgba(11,18,32,.85);backdrop-filter:blur(8px);
        border-bottom:1px solid var(--border);
    }
    [data-testid="stMainBlockContainer"] {
        padding-top:2.25rem;padding-bottom:3rem;max-width:1280px;
    }
    h1,h2,h3,h4 {color:var(--text)!important;font-weight:650!important;}
    h2 {font-size:22px!important;} h3 {font-size:17px!important;}
    p,li,label,.stMarkdown {color:var(--muted);line-height:1.65;}
    [data-testid="stCaptionContainer"] {color:var(--faint)!important;}
    hr {border-color:var(--border)!important;margin:1.5rem 0!important;}
    [data-testid="stSidebar"] {background:var(--sidebar);border-right:1px solid var(--border);}
    [data-testid="stSidebar"]>div:first-child {padding-top:1.25rem;}
    .sidebar-brand {
        padding:16px;margin-bottom:22px;border:1px solid var(--border);
        border-left:3px solid var(--accent);border-radius:12px;background:var(--surface);
    }
    .sidebar-brand-title {font-size:17px;font-weight:700;color:#fff;}
    .sidebar-brand-subtitle {font-size:12px;color:var(--muted);margin-top:6px;line-height:1.5;}
    [data-testid="stSidebar"] .stRadio label {
        width:100%;padding:8px 10px;border-radius:8px;
        color:var(--muted)!important;font-weight:500;font-size:14px;
    }
    [data-testid="stSidebar"] .stRadio label>div:first-child {display:none;}
    [data-testid="stSidebar"] .stRadio label:has(input:checked) {
        background:rgba(79,124,255,.14);color:#fff!important;
    }
    .hero {
        padding:28px 32px;margin-bottom:26px;border:1px solid var(--border);
        border-left:4px solid var(--accent);border-radius:16px;
        background:linear-gradient(120deg,#16213a 0%,#131c2e 100%);
    }
    .hero-eyebrow {color:var(--accent2);font-size:12px;font-weight:600;margin-bottom:9px;}
    .hero h1 {color:#fff!important;font-size:30px!important;margin:0 0 9px;}
    .hero p {font-size:15px;max-width:780px;margin:0;}
    .metric-card {
        min-height:112px;padding:17px 19px;border-radius:12px;
        border:1px solid var(--border);background:var(--surface);
    }
    .metric-label {color:var(--muted);font-size:13px;font-weight:500;}
    .metric-value {color:#fff;font-size:28px;font-weight:700;margin-top:9px;}
    .metric-caption {color:var(--faint);font-size:12px;margin-top:4px;}
    .section-card {
        display:grid;grid-template-columns:36px 1fr;gap:12px;
        padding:15px 18px;margin-bottom:10px;border:1px solid var(--border);
        border-radius:12px;background:var(--surface);
    }
    .workflow-number {
        width:32px;height:32px;display:flex;align-items:center;justify-content:center;
        border-radius:50%;background:rgba(79,124,255,.14);
        border:1px solid rgba(79,124,255,.35);color:var(--accent2);
        font-size:12px;font-weight:700;
    }
    .section-card-title {color:var(--text);font-size:15px;font-weight:600;}
    .section-card-description {font-size:13px;margin:3px 0 0;}
    .small-muted {color:var(--muted);font-size:13px;line-height:1.9;}
    .stButton>button,.stDownloadButton>button,.stFormSubmitButton>button {
        min-height:42px;border-radius:8px;border:1px solid var(--border2);
        background:var(--surface2);color:var(--text);font-weight:600;
    }
    .stButton>button[kind="primary"],.stFormSubmitButton>button[kind="primary"] {
        background:var(--accent);border-color:var(--accent);color:#fff;
    }
    .stTextInput input,.stNumberInput input {
        background:var(--surface)!important;color:var(--text)!important;
        border:1px solid var(--border)!important;
    }
    [data-testid="stFileUploader"] section {
        background:var(--surface);border:1px dashed var(--border2);border-radius:12px;
    }
    [data-testid="stMetric"] {
        background:var(--surface);border:1px solid var(--border);
        border-radius:12px;padding:12px 14px;
    }
    [data-testid="stMetricLabel"] {color:var(--muted)!important;}
    [data-testid="stMetricValue"] {color:#fff!important;font-weight:700;}
    [data-testid="stDataFrame"] {border:1px solid var(--border);border-radius:10px;overflow:hidden;}
    .app-footer {
        text-align:center;padding:22px 10px 6px;margin-top:38px;
        border-top:1px solid var(--border);color:var(--faint);font-size:12px;line-height:1.8;
    }
    @media(max-width:768px) {
        .hero {padding:21px;} .hero h1 {font-size:24px!important;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# 3. REUSABLE UI AND DATA HELPERS
# =========================================================


def show_hero(title, description, eyebrow="VISUAL MEMORY AI"):
    st.markdown(
        f"""<div class="hero"><div class="hero-eyebrow">{eyebrow}</div>
        <h1>{title}</h1><p>{description}</p></div>""",
        unsafe_allow_html=True,
    )


def show_metric(label, value, caption=""):
    st.markdown(
        f"""<div class="metric-card"><div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-caption">{caption}</div></div>""",
        unsafe_allow_html=True,
    )


def show_section_card(number, title, description):
    st.markdown(
        f"""<div class="section-card"><div class="workflow-number">{number}</div>
        <div><div class="section-card-title">{title}</div>
        <p class="section-card-description">{description}</p></div></div>""",
        unsafe_allow_html=True,
    )


def show_footer():
    st.markdown(
        """<div class="app-footer"><b>VISUAL MEMORY AI</b><br>
        A Vision-Based Episodic Memory System<br>
        YOLOv8 · ByteTrack · OpenCLIP · ChromaDB · RAG</div>""",
        unsafe_allow_html=True,
    )


def load_csv(path):
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception as error:
        st.warning(f"Could not read {path.name}: {error}")
        return pd.DataFrame()


def run_python_module(module_name, arguments, step_name):
    command = [sys.executable, "-m", module_name] + [str(x) for x in arguments]
    result = subprocess.run(
        command,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"{step_name} failed.\n\nCOMMAND: {' '.join(command)}\n\n"
            f"STDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}"
        )
    return result


# =========================================================
# 4. VIDEO VALIDATION, UPLOAD AND HISTORY
# =========================================================


def validate_video_file(video_path):
    try:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return False, "OpenCV could not open this video.", None
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if frame_count <= 0:
            return False, "No readable video frames were found.", None
        if width <= 0 or height <= 0:
            return False, "Could not read video dimensions.", None
        duration = frame_count / fps if fps > 0 else None
        return (
            True,
            "Video is readable.",
            {
                "fps": fps,
                "frame_count": frame_count,
                "width": width,
                "height": height,
                "duration": duration,
            },
        )
    except Exception as error:
        return False, f"Video validation failed: {error}", None


def save_uploaded_video(uploaded_file):
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix.lstrip(".") not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported video format.")
    if uploaded_file.size <= 0:
        raise ValueError("The uploaded file is empty.")
    if uploaded_file.size > MAX_UPLOAD_SIZE_MB * 1024 * 1024:
        raise ValueError(f"File exceeds the {MAX_UPLOAD_SIZE_MB} MB upload limit.")
    video_id = "upload_" + uuid.uuid4().hex[:10]
    video_folder = UPLOAD_DIR / video_id
    video_folder.mkdir(parents=True, exist_ok=True)
    video_path = video_folder / f"{video_id}{suffix}"
    video_path.write_bytes(uploaded_file.getvalue())
    valid, message, information = validate_video_file(video_path)
    if not valid:
        video_path.unlink(missing_ok=True)
        raise ValueError(message)
    return video_id, video_path, information


# =========================================================
# 5. CHROMADB EMBEDDING CHECK
# =========================================================


def get_embedding_count(video_id):
    try:
        import chromadb

        if not DB_DIR.exists():
            return 0
        client = chromadb.PersistentClient(path=str(DB_DIR))
        collection = client.get_collection(name="visual_memories")
        result = collection.get(
            where={"video_id": str(video_id)}, include=["metadatas"]
        )
        return len(result.get("ids", []))
    except Exception:
        return 0


# =========================================================
# 6. VIDEO RECORDS
# =========================================================


def get_uploaded_video_records():
    records = []
    if not UPLOAD_DIR.exists():
        return records
    for video_folder in sorted(UPLOAD_DIR.iterdir(), reverse=True):
        if not video_folder.is_dir():
            continue
        video_id = video_folder.name
        candidates = [
            p
            for p in video_folder.iterdir()
            if p.is_file() and p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}
        ]
        if not candidates:
            continue
        video_path = candidates[0]
        output_folder = UPLOAD_OUTPUT_DIR / video_id
        tracks_path = output_folder / f"{video_id}_detections_tracks.csv"
        memory_path = output_folder / f"{video_id}_memory.csv"
        tracked_path = output_folder / f"{video_id}_tracked.mp4"
        embeddings = get_embedding_count(video_id)
        records.append(
            {
                "video_id": video_id,
                "name": video_path.name,
                "video_path": video_path,
                "output_folder": output_folder,
                "tracks_path": tracks_path,
                "memory_path": memory_path,
                "tracked_video_path": tracked_path,
                "embedding_count": embeddings,
                "processed": tracks_path.exists()
                and memory_path.exists()
                and tracked_path.exists()
                and embeddings > 0,
                "type": "Uploaded",
            }
        )
    return records


def get_demo_video_records():
    records = []
    for video_id in DEMO_VIDEOS:
        video_path = RAW_VIDEO_DIR / f"{video_id}.mp4"
        if not video_path.exists():
            continue
        tracks_path = OUTPUT_DIR / f"{video_id}_detections_tracks.csv"
        memory_path = OUTPUT_DIR / f"{video_id}_memory.csv"
        tracked_path = OUTPUT_DIR / f"{video_id}_tracked.mp4"
        records.append(
            {
                "video_id": video_id,
                "name": video_path.name,
                "video_path": video_path,
                "output_folder": OUTPUT_DIR,
                "tracks_path": tracks_path,
                "memory_path": memory_path,
                "tracked_video_path": tracked_path,
                "embedding_count": get_embedding_count(video_id),
                "processed": tracks_path.exists() and memory_path.exists(),
                "type": "Demo",
            }
        )
    return records


def get_all_video_records():
    return get_demo_video_records() + get_uploaded_video_records()


def get_video_record(video_id):
    for record in get_all_video_records():
        if record["video_id"] == video_id:
            return record
    return None


# =========================================================
# 7. COMPLETE UPLOADED-VIDEO PROCESSING PIPELINE
# =========================================================


def process_uploaded_video(record, progress_callback=None):
    video_id = record["video_id"]
    video_path = Path(record["video_path"])
    output_folder = UPLOAD_OUTPUT_DIR / video_id
    output_folder.mkdir(parents=True, exist_ok=True)
    tracks_path = output_folder / f"{video_id}_detections_tracks.csv"
    tracked_video_path = output_folder / f"{video_id}_tracked.mp4"
    generated_memory_path = output_folder / "generated_memory_timeline.csv"
    memory_path = output_folder / f"{video_id}_memory.csv"

    if progress_callback:
        progress_callback(0.05, "Step 1/3: Running YOLOv8 and ByteTrack...")
    detection = run_python_module(
        "src.detect_track",
        ["--source", video_path, "--out", output_folder],
        "YOLOv8 + ByteTrack",
    )
    if not tracks_path.exists():
        raise RuntimeError(f"Detection CSV is missing: {tracks_path}")
    if not tracked_video_path.exists():
        raise RuntimeError(f"Tracked video is missing: {tracked_video_path}")

    if progress_callback:
        progress_callback(0.45, "Step 2/3: Building episodic memory events...")
    memory_result = run_python_module(
        "src.build_memory",
        ["--tracks", tracks_path, "--out", output_folder],
        "Episodic memory generation",
    )
    if not generated_memory_path.exists():
        raise RuntimeError(f"Generated memory CSV is missing: {generated_memory_path}")
    memory_path.write_bytes(generated_memory_path.read_bytes())

    if progress_callback:
        progress_callback(0.70, "Step 3/3: Generating OpenCLIP embeddings...")
    embedding_result = run_python_module(
        "src.build_embeddings",
        [
            "--video",
            video_path,
            "--tracks",
            tracks_path,
            "--memory",
            memory_path,
            "--video-id",
            video_id,
            "--out",
            output_folder,
        ],
        "OpenCLIP embedding generation",
    )
    embedding_count = get_embedding_count(video_id)
    memory_df = load_csv(memory_path)
    if not memory_df.empty and embedding_count <= 0:
        raise RuntimeError(
            "Embedding command completed but no ChromaDB records were found.\n"
            f"{embedding_result.stdout}\n{embedding_result.stderr}"
        )
    if progress_callback:
        progress_callback(1.0, "Processing completed.")
    return {
        "tracks_path": tracks_path,
        "memory_path": memory_path,
        "tracked_video_path": tracked_video_path,
        "detection_log": detection.stdout,
        "memory_log": memory_result.stdout,
        "embedding_log": embedding_result.stdout,
        "embedding_count": embedding_count,
    }


# =========================================================
# 8. LOAD EXISTING DEMO EVALUATION DATA
# =========================================================

room01_detections = load_csv(OUTPUT_DIR / "room_01_detections_tracks.csv")
room02_detections = load_csv(OUTPUT_DIR / "room_02_detections_tracks.csv")
room01_memory = load_csv(OUTPUT_DIR / "room_01_memory.csv")
room02_memory = load_csv(OUTPUT_DIR / "room_02_memory.csv")

all_detections = pd.concat([room01_detections, room02_detections], ignore_index=True)
all_memories = pd.concat([room01_memory, room02_memory], ignore_index=True)

evaluation_summary = load_csv(OUTPUT_DIR / "evaluation_summary.csv")
object_evaluation = load_csv(OUTPUT_DIR / "object_evaluation.csv")
rag_evaluation = load_csv(OUTPUT_DIR / "retrieval_rag_evaluation.csv")
llm_evaluation = load_csv(OUTPUT_DIR / "llm_evaluation.csv")


# =========================================================
# 9. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:
    st.markdown(
        """<div class="sidebar-brand">
        <div class="sidebar-brand-title">🧠 Visual Memory AI</div>
        <div class="sidebar-brand-subtitle">
        Vision-based episodic memory<br>and intelligent video retrieval
        </div></div>""",
        unsafe_allow_html=True,
    )
    st.caption("MAIN MENU")
    navigation = {
        "🏠  Project Overview": "Project Overview",
        "📤  Upload & Process Video": "Upload & Process Video",
        "🎞️  Video Analysis": "Video Analysis",
        "🎯  Object Detection": "Object Detection",
        "🧠  Episodic Memory": "Episodic Memory",
        "💬  Ask AI": "Ask AI",
        "📈  Descriptive Statistical Analysis": "Descriptive Statistical Analysis",
        "📊  Evaluation Results": "Evaluation Results",
    }
    selected_navigation = st.radio(
        "Navigation", list(navigation.keys()), label_visibility="collapsed"
    )
    page = navigation[selected_navigation]
    st.divider()
    st.caption("TECHNOLOGY STACK")
    st.markdown(
        """<div class="small-muted">
        • YOLOv8<br>• ByteTrack<br>• OpenCLIP<br>• ChromaDB<br>
        • Retrieval-Augmented Generation<br>• Llama 3.2
        </div>""",
        unsafe_allow_html=True,
    )
    st.divider()
    st.caption("Research Prototype · 2026")


# =========================================================
# 10. PROJECT OVERVIEW
# =========================================================

if page == "Project Overview":
    show_hero(
        "Visual Memory AI",
        "A vision-based episodic memory system for long-term video understanding and temporal event retrieval.",
        "PROJECT DASHBOARD",
    )
    records = get_all_video_records()
    uploaded_records = get_uploaded_video_records()
    demo_records = get_demo_video_records()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        show_metric("Demo Videos", len(demo_records), "Preloaded research videos")
    with c2:
        show_metric("Uploaded Videos", len(uploaded_records), "User-provided videos")
    with c3:
        show_metric(
            "Demo Detection Records", len(all_detections), "Existing demo detections"
        )
    with c4:
        show_metric(
            "Demo Memory Events", len(all_memories), "Existing demo memory events"
        )
    st.divider()
    st.subheader("System Architecture")
    workflow = [
        ("01", "Video Input", "Upload a video or select an existing demo video."),
        ("02", "YOLOv8 Detection", "Identify supported objects in video frames."),
        ("03", "ByteTrack Tracking", "Associate detections across video frames."),
        (
            "04",
            "Episodic Memory",
            "Create first-seen, position-change-observed and last-seen events.",
        ),
        (
            "05",
            "OpenCLIP Embeddings",
            "Convert visual memory crops into vector representations.",
        ),
        (
            "06",
            "ChromaDB",
            "Store and retrieve video-specific visual memory embeddings.",
        ),
        ("07", "RAG + LLM", "Generate answers grounded in retrieved video memories."),
    ]
    for number, title, description in workflow:
        show_section_card(number, title, description)
    st.divider()
    st.subheader("Processing status")
    if uploaded_records:
        processed = sum(item["processed"] for item in uploaded_records)
        st.metric(
            "Fully processed uploaded videos", f"{processed}/{len(uploaded_records)}"
        )
    else:
        st.info("No uploaded videos yet. Open Upload & Process Video to begin.")


# =========================================================
# 11. UPLOAD & PROCESS VIDEO
# =========================================================

elif page == "Upload & Process Video":
    show_hero(
        "Upload & Process Video",
        "Upload a video and run detection, tracking, episodic memory and vector indexing.",
        "VIDEO INGESTION",
    )
    st.subheader("01 · Upload and validate")
    st.caption(
        f"Supported formats: MP4, AVI, MOV, MKV · Maximum size: {MAX_UPLOAD_SIZE_MB} MB"
    )
    with st.form("video_upload_form", clear_on_submit=True):
        uploaded_file = st.file_uploader("Choose your video", type=ALLOWED_EXTENSIONS)
        upload_submitted = st.form_submit_button(
            "Upload and Validate Video", type="primary", use_container_width=True
        )
    if upload_submitted:
        if uploaded_file is None:
            st.error("Please select a video first.")
        else:
            try:
                video_id, video_path, info = save_uploaded_video(uploaded_file)
                st.session_state["selected_video_id"] = video_id
                st.success(f"Video uploaded and validated: {video_id}")
                a, b, c, d = st.columns(4)
                a.metric("Resolution", f"{info['width']} × {info['height']}")
                b.metric("Frames", f"{info['frame_count']:,}")
                c.metric("FPS", f"{info['fps']:.2f}")
                d.metric(
                    "Duration",
                    (
                        f"{info['duration']:.2f} sec"
                        if info["duration"] is not None
                        else "Unknown"
                    ),
                )
                st.video(str(video_path))
            except Exception as error:
                st.error(str(error))

    st.divider()
    st.subheader("02 · Uploaded video history")
    uploaded_records = get_uploaded_video_records()
    if not uploaded_records:
        st.info("No uploaded videos are available. Upload a video above.")
    else:
        labels = {
            f"{r['video_id']} — {r['name']}": r["video_id"] for r in uploaded_records
        }
        ids = list(labels.values())
        previous = st.session_state.get("selected_video_id")
        selected_index = ids.index(previous) if previous in ids else 0
        selected_label = st.selectbox(
            "Select an uploaded video", list(labels.keys()), index=selected_index
        )
        selected_video_id = labels[selected_label]
        st.session_state["selected_video_id"] = selected_video_id
        record = get_video_record(selected_video_id)
        if record:
            st.write(f"**Video ID:** `{record['video_id']}`")
            st.write(f"**Saved file:** `{record['video_path']}`")
            st.video(str(record["video_path"]))
            st.divider()
            st.subheader("03 · Run complete processing pipeline")
            st.markdown(
                "1. YOLOv8 detection and ByteTrack tracking\n"
                "2. Episodic memory CSV generation\n"
                "3. OpenCLIP embeddings and ChromaDB storage"
            )
            st.warning(
                "Processing may take time, especially on CPU. Keep this page open."
            )
            if st.button(
                "▶ Run Complete Video Processing",
                type="primary",
                use_container_width=True,
                key=f"process_{selected_video_id}",
            ):
                progress = st.progress(0)
                status = st.empty()

                def update_progress(value, message):
                    progress.progress(min(max(float(value), 0.0), 1.0))
                    status.info(message)

                try:
                    with st.spinner("Processing video. Please wait..."):
                        result = process_uploaded_video(record, update_progress)
                    st.success(
                        "Complete pipeline finished. ChromaDB records: "
                        f"{result['embedding_count']}."
                    )
                    with st.expander("YOLOv8 + ByteTrack log"):
                        st.code(result["detection_log"] or "No additional output.")
                    with st.expander("Episodic memory log"):
                        st.code(result["memory_log"] or "No additional output.")
                    with st.expander("OpenCLIP + ChromaDB log"):
                        st.code(result["embedding_log"] or "No additional output.")
                    st.rerun()
                except Exception as error:
                    st.error(f"Processing failed:\n{error}")

            refreshed = get_video_record(selected_video_id)
            if refreshed:
                st.divider()
                st.subheader("04 · Processing outputs")
                x, y, z, w = st.columns(4)
                x.metric(
                    "Detection CSV",
                    "Ready" if refreshed["tracks_path"].exists() else "Missing",
                )
                y.metric(
                    "Tracked video",
                    "Ready" if refreshed["tracked_video_path"].exists() else "Missing",
                )
                z.metric(
                    "Memory CSV",
                    "Ready" if refreshed["memory_path"].exists() else "Missing",
                )
                w.metric("Vector records", refreshed["embedding_count"])
                if refreshed["processed"]:
                    st.success("This uploaded video is indexed and ready for Ask AI.")
                else:
                    st.info(
                        "Run the complete processing pipeline to make this video queryable."
                    )
                if refreshed["tracks_path"].exists():
                    with st.expander("Preview detection CSV"):
                        st.dataframe(
                            load_csv(refreshed["tracks_path"]),
                            use_container_width=True,
                            hide_index=True,
                        )
                if refreshed["memory_path"].exists():
                    with st.expander("Preview memory CSV"):
                        st.dataframe(
                            load_csv(refreshed["memory_path"]),
                            use_container_width=True,
                            hide_index=True,
                        )


# =========================================================
# 12. VIDEO ANALYSIS
# =========================================================

elif page == "Video Analysis":
    show_hero(
        "Video Analysis",
        "Compare original videos with annotated tracking outputs and inspect video-level statistics.",
        "VIDEO EXPLORER",
    )
    records = get_all_video_records()
    if not records:
        st.warning("No videos are available.")
    else:
        options = {f"{r['video_id']} ({r['type']})": r["video_id"] for r in records}
        selected = options[st.selectbox("Select a video", list(options.keys()))]
        record = get_video_record(selected)
        left, right = st.columns(2)
        with left:
            st.subheader("Original Video")
            st.video(str(record["video_path"]))
        with right:
            st.subheader("Tracked Video")
            if record["tracked_video_path"].exists():
                st.video(str(record["tracked_video_path"]))
            else:
                st.info("Tracked output is not available. Process this video first.")
        tracks = load_csv(record["tracks_path"])
        if not tracks.empty:
            st.divider()
            st.subheader("Detection Summary")
            a, b, c = st.columns(3)
            a.metric("Detection Records", len(tracks))
            b.metric(
                "Object Categories",
                tracks["class_name"].nunique() if "class_name" in tracks else "N/A",
            )
            pair_count = (
                tracks[["track_id", "class_name"]].drop_duplicates().shape[0]
                if {"track_id", "class_name"}.issubset(tracks.columns)
                else 0
            )
            c.metric("Track/Class Combinations", pair_count)
            if "class_name" in tracks:
                st.subheader("Detected Object Distribution")
                st.bar_chart(tracks["class_name"].value_counts())
        else:
            st.info("No detection CSV is available for this video.")


# =========================================================
# 13. OBJECT DETECTION
# =========================================================

elif page == "Object Detection":
    show_hero(
        "Object Detection",
        "Explore YOLOv8 detection records and ByteTrack tracking information.",
        "DETECTION EXPLORER",
    )
    records = get_all_video_records()
    available = [r["video_id"] for r in records if r["tracks_path"].exists()]
    if not available:
        st.warning("No detection CSV files are available. Process a video first.")
    else:
        selected = st.selectbox("Choose a video", available)
        record = get_video_record(selected)
        detections = load_csv(record["tracks_path"])
        if not detections.empty:
            a, b, c = st.columns(3)
            a.metric("Detection Records", len(detections))
            b.metric(
                "Object Categories",
                (
                    detections["class_name"].nunique()
                    if "class_name" in detections
                    else "N/A"
                ),
            )
            cols = [x for x in ["track_id", "class_name"] if x in detections.columns]
            c.metric(
                "Track/Class Combinations",
                detections[cols].drop_duplicates().shape[0] if cols else 0,
            )
            st.divider()
            if "class_name" in detections:
                st.subheader("Object Category Distribution")
                st.bar_chart(detections["class_name"].value_counts())
            st.subheader("Detection Records")
            st.dataframe(detections, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇ Download Detection CSV",
                data=detections.to_csv(index=False).encode("utf-8"),
                file_name=f"{selected}_detections.csv",
                mime="text/csv",
            )
        else:
            st.info("No detection records found.")


# =========================================================
# 14. EPISODIC MEMORY
# =========================================================

elif page == "Episodic Memory":
    show_hero(
        "Episodic Memory Timeline",
        "Explore first-seen, position-change-observed and last-seen events.",
        "MEMORY EXPLORER",
    )
    records = get_all_video_records()
    available = [r["video_id"] for r in records if r["memory_path"].exists()]
    if not available:
        st.warning("No memory timeline CSV files are available. Process a video first.")
    else:
        selected = st.selectbox("Select a video", available)
        record = get_video_record(selected)
        memories = load_csv(record["memory_path"])
        if not memories.empty:
            a, b, c = st.columns(3)
            a.metric("Total Memory Events", len(memories))
            b.metric(
                "Object Categories",
                memories["object"].nunique() if "object" in memories else "N/A",
            )
            c.metric(
                "Event Types",
                memories["event"].nunique() if "event" in memories else "N/A",
            )
            st.divider()
            if "event" in memories:
                st.subheader("Event Distribution")
                st.bar_chart(memories["event"].value_counts())
            st.subheader("Memory Timeline")
            if "timestamp_seconds" in memories:
                memories = memories.sort_values("timestamp_seconds")
            display_cols = [
                col
                for col in [
                    "video_id",
                    "object",
                    "track_id",
                    "event",
                    "timestamp",
                    "timestamp_seconds",
                    "zone",
                    "details",
                ]
                if col in memories.columns
            ]
            st.dataframe(
                memories[display_cols], use_container_width=True, hide_index=True
            )
            st.download_button(
                "⬇ Download Memory CSV",
                data=memories.to_csv(index=False).encode("utf-8"),
                file_name=f"{selected}_memory.csv",
                mime="text/csv",
            )
            st.caption(
                "Image zones are approximate frame regions. A position-change-observed "
                "event does not prove that an object was physically picked up or placed."
            )
        else:
            st.info("No memory events were found for this video.")


# =========================================================
# 15. ASK AI
# =========================================================

elif page == "Ask AI":
    show_hero(
        "Ask Visual Memory AI",
        "Ask natural-language questions about a selected video using memory retrieval and RAG.",
        "INTELLIGENT VIDEO QUERY",
    )
    records = get_all_video_records()
    if not records:
        st.warning("No videos are available.")
    else:
        all_options = {f"{r['video_id']} ({r['type']})": r["video_id"] for r in records}
        selected_label = st.selectbox(
            "Choose a video to query", list(all_options.keys())
        )
        selected_video_id = all_options[selected_label]
        embedding_count = get_embedding_count(selected_video_id)
        a, b = st.columns(2)
        a.metric("Stored Visual Memories", embedding_count)
        with b:
            if embedding_count:
                st.success("Vector records available")
            else:
                st.warning("No vector records found")
        if embedding_count == 0:
            st.info(
                "This video is not indexed in ChromaDB. Process an uploaded video "
                "or build embeddings for the demo video first."
            )
        st.divider()
        st.subheader("Ask a question")
        question = st.text_input(
            "Your question",
            placeholder="Example: Which objects were seen in this video?",
            key="rag_question",
        )
        if st.button(
            "✦ Ask Visual Memory AI", type="primary", use_container_width=True
        ):
            if not question.strip():
                st.warning("Please enter a question.")
            elif embedding_count == 0:
                st.error("No embeddings are available for the selected video.")
            else:
                try:
                    with st.spinner("Retrieving memories and generating an answer..."):
                        from src.retrieve_memory import retrieve_memories
                        from src.rag_pipeline import generate_answer

                        memories = retrieve_memories(
                            question, top_k=10, video_id=selected_video_id
                        )
                        answer = generate_answer(question, memories)
                    st.divider()
                    st.subheader("AI Answer")
                    st.markdown(answer)
                    st.divider()
                    st.subheader(f"Retrieved Memories ({len(memories)})")
                    if memories:
                        rows = []
                        for memory in memories:
                            metadata = memory.get("metadata", {}) or {}
                            rows.append(
                                {
                                    "Object": metadata.get("object"),
                                    "Event": metadata.get("event"),
                                    "Timestamp (seconds)": metadata.get(
                                        "timestamp_seconds"
                                    ),
                                    "Zone": metadata.get("zone"),
                                    "Video ID": metadata.get("video_id"),
                                    "Document": memory.get("document"),
                                }
                            )
                        st.dataframe(
                            pd.DataFrame(rows),
                            use_container_width=True,
                            hide_index=True,
                        )
                    else:
                        st.info("No matching memories were retrieved.")
                except Exception as error:
                    st.error(f"Could not run the RAG pipeline: {error}")


# =========================================================
# 16. DESCRIPTIVE STATISTICAL ANALYSIS — TASK 10
# =========================================================

elif page == "Descriptive Statistical Analysis":
    show_hero(
        "Descriptive Statistical Analysis",
        "Summarize video metadata, detection records, object categories, tracking observations and episodic-memory events.",
        "TASK 10 · DATASET CHARACTERIZATION",
    )
    try:
        from src.descriptive_analysis import build_analysis_bundle
    except Exception as error:
        st.error(
            "Could not import src.descriptive_analysis.build_analysis_bundle. "
            "Check that src/descriptive_analysis.py exists and defines this function.\n\n"
            f"Details: {error}"
        )
        st.stop()

    records = get_all_video_records()
    if not records:
        st.warning("No demo or uploaded videos were found.")
    else:
        choices = {"All available videos": None}
        for item in records:
            choices[f"{item['video_id']} ({item['type']})"] = item["video_id"]
        selected_label = st.selectbox("Analysis scope", list(choices.keys()))
        selected_id = choices[selected_label]
        selected_records = (
            records
            if selected_id is None
            else [r for r in records if r["video_id"] == selected_id]
        )
        try:
            bundle = build_analysis_bundle(selected_records)
        except Exception as error:
            st.error(f"Could not build the descriptive analysis: {error}")
            st.stop()

        videos_df = bundle.get("videos", pd.DataFrame())
        detections_df = bundle.get("detections", pd.DataFrame())
        memories_df = bundle.get("memories", pd.DataFrame())
        quality_df = bundle.get("frame_quality", pd.DataFrame())

        st.subheader("1. Dataset overview")
        dataset_summary = bundle.get("dataset_summary", pd.DataFrame())
        if not dataset_summary.empty:
            metric_values = dict(
                zip(dataset_summary["measure"], dataset_summary["value"])
            )
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Videos", int(metric_values.get("Videos included", 0)))
            m2.metric(
                "Detection records",
                int(metric_values.get("Frame-level detection records", 0)),
            )
            m3.metric(
                "Categories", int(metric_values.get("Distinct object categories", 0))
            )
            m4.metric(
                "Track/class pairs",
                int(metric_values.get("Track/class combinations", 0)),
            )
            m5.metric(
                "Memory events", int(metric_values.get("Episodic memory events", 0))
            )
            st.dataframe(dataset_summary, use_container_width=True, hide_index=True)
        else:
            st.info("No dataset summary is available.")

        st.subheader("2. Video characteristics")
        if not videos_df.empty:
            video_display = videos_df.copy()
            for col in ["duration_seconds", "fps"]:
                if col in video_display.columns:
                    video_display[col] = pd.to_numeric(
                        video_display[col], errors="coerce"
                    ).round(3)
            st.dataframe(video_display, use_container_width=True, hide_index=True)
            if len(video_display) > 1 and "duration_seconds" in video_display.columns:
                chart_data = video_display.set_index("video_id")[
                    ["duration_seconds"]
                ].dropna()
                if not chart_data.empty:
                    st.caption("Video duration by clip (seconds)")
                    st.bar_chart(chart_data)
        else:
            st.info("Video metadata is unavailable.")

        st.subheader("3. Image / frame quality characteristics")
        if not quality_df.empty:
            st.caption(
                "Up to 12 frames per video are sampled uniformly. Brightness and contrast "
                "are grayscale intensity descriptors; sharpness is approximated using "
                "Laplacian variance."
            )
            quality_summary = bundle.get("numeric_summary", pd.DataFrame())
            if not quality_summary.empty and "variable" in quality_summary.columns:
                quality_summary = quality_summary[
                    quality_summary["variable"].isin(
                        [
                            "brightness_mean",
                            "contrast_std",
                            "sharpness_laplacian_variance",
                        ]
                    )
                ]
                st.dataframe(
                    quality_summary.round(4), use_container_width=True, hide_index=True
                )
            with st.expander("Sampled frame quality measurements"):
                st.dataframe(
                    quality_df.round(3), use_container_width=True, hide_index=True
                )
        else:
            st.info(
                "Frame-quality sampling is unavailable; other statistics can still be analyzed."
            )

        st.subheader("4. Core descriptive statistics")
        numeric_summary = bundle.get("numeric_summary", pd.DataFrame())
        if not numeric_summary.empty:
            st.caption(
                "Statistics are calculated from available numeric observations. "
                "Variance and standard deviation use the sample formula (ddof=1)."
            )
            st.dataframe(
                numeric_summary.round(4), use_container_width=True, hide_index=True
            )
            st.download_button(
                "⬇ Download numerical statistics CSV",
                data=numeric_summary.to_csv(index=False).encode("utf-8"),
                file_name="descriptive_numeric_statistics.csv",
                mime="text/csv",
            )
        else:
            st.info("No numeric measurements are available yet.")

        st.subheader("5. Object-category frequency and percentages")
        class_counts = bundle.get("class_counts", pd.DataFrame())
        if not class_counts.empty:
            if {"object_category", "detection_records"}.issubset(class_counts.columns):
                class_chart = class_counts.set_index("object_category")[
                    ["detection_records"]
                ]
                st.bar_chart(class_chart)
            st.dataframe(
                class_counts.round(2), use_container_width=True, hide_index=True
            )
            st.download_button(
                "⬇ Download object-category summary CSV",
                data=class_counts.to_csv(index=False).encode("utf-8"),
                file_name="object_category_frequency.csv",
                mime="text/csv",
            )
            per_video_class = bundle.get("per_video_class", pd.DataFrame())
            if not per_video_class.empty:
                with st.expander("Class-wise counts by video"):
                    st.dataframe(
                        per_video_class, use_container_width=True, hide_index=True
                    )
            class_numeric = bundle.get("class_numeric_summary", pd.DataFrame())
            if not class_numeric.empty:
                with st.expander("Numeric statistics grouped by object category"):
                    st.dataframe(
                        class_numeric.round(4),
                        use_container_width=True,
                        hide_index=True,
                    )
        else:
            st.info("No detection categories are available.")

        st.subheader("6. Tracking and visibility summary")
        tracks_per_video = bundle.get("tracks_per_video", pd.DataFrame())
        if not tracks_per_video.empty:
            st.dataframe(tracks_per_video, use_container_width=True, hide_index=True)
            st.caption(
                "A track/class combination is a tracker observation group, not a "
                "guaranteed unique real-world physical object."
            )
        else:
            st.info("Track information is unavailable.")

        st.subheader("7. Episodic-memory event distribution")
        event_counts = bundle.get("event_counts", pd.DataFrame())
        if not event_counts.empty:
            if {"event_type", "memory_events"}.issubset(event_counts.columns):
                st.bar_chart(event_counts.set_index("event_type")[["memory_events"]])
            st.dataframe(event_counts, use_container_width=True, hide_index=True)
            events_by_object = bundle.get("events_by_object", pd.DataFrame())
            if not events_by_object.empty:
                with st.expander("Memory events grouped by object category"):
                    st.dataframe(
                        events_by_object, use_container_width=True, hide_index=True
                    )
        else:
            st.info("No episodic-memory events are available for this selection.")

        # Distribution plots: interval labels are converted to strings before charting.
        st.subheader("8. Distribution plots")
        plot_options = {
            "Detection confidence": (detections_df, "confidence"),
            "Bounding-box area (pixels)": (detections_df, "bbox_area_pixels"),
            "Bounding-box area (% of frame)": (
                detections_df,
                "bbox_area_percent_frame",
            ),
            "Track visibility duration (seconds)": (
                detections_df,
                "visibility_duration_seconds",
            ),
            "Video duration (seconds)": (videos_df, "duration_seconds"),
            "Frame brightness": (quality_df, "brightness_mean"),
            "Frame contrast": (quality_df, "contrast_std"),
            "Frame sharpness": (quality_df, "sharpness_laplacian_variance"),
        }
        available_plots = [
            name
            for name, (frame, col) in plot_options.items()
            if not frame.empty
            and col in frame.columns
            and pd.to_numeric(frame[col], errors="coerce").notna().any()
        ]
        if available_plots:
            selected_plot = st.selectbox("Choose a numeric variable", available_plots)
            plot_frame, plot_column = plot_options[selected_plot]
            values = pd.to_numeric(plot_frame[plot_column], errors="coerce").dropna()
            if not values.empty:
                bins = min(20, max(5, int(np.sqrt(len(values)))))
                hist_counts = (
                    pd.cut(values, bins=bins, include_lowest=True)
                    .value_counts()
                    .sort_index()
                )
                histogram_df = hist_counts.rename_axis("value_range").reset_index(
                    name="frequency"
                )
                histogram_df["value_range"] = histogram_df["value_range"].astype(str)
                st.caption(f"Distribution of {selected_plot}")
                st.bar_chart(
                    histogram_df,
                    x="value_range",
                    y="frequency",
                    x_label="Value range",
                    y_label="Frequency",
                )
                try:
                    import matplotlib.pyplot as plt

                    fig, ax = plt.subplots(figsize=(8, 2.8))
                    ax.boxplot(values.to_numpy(), vert=False, showmeans=True)
                    ax.set_xlabel(selected_plot)
                    ax.set_yticks([])
                    ax.set_title(f"Box plot — {selected_plot}")
                    fig.tight_layout()
                    st.pyplot(fig, clear_figure=True)
                    plt.close(fig)
                except Exception as plot_error:
                    st.caption(f"Box plot could not be rendered: {plot_error}")
        else:
            st.info("No numeric distributions are available to plot.")

        st.subheader("9. Export analysis data")
        left, right = st.columns(2)
        with left:
            st.download_button(
                "⬇ Download detection analysis CSV",
                data=(
                    detections_df.to_csv(index=False).encode("utf-8")
                    if not detections_df.empty
                    else b""
                ),
                file_name="descriptive_detection_records.csv",
                mime="text/csv",
                disabled=detections_df.empty,
            )
        with right:
            st.download_button(
                "⬇ Download memory analysis CSV",
                data=(
                    memories_df.to_csv(index=False).encode("utf-8")
                    if not memories_df.empty
                    else b""
                ),
                file_name="descriptive_memory_records.csv",
                mime="text/csv",
                disabled=memories_df.empty,
            )
        st.info(
            "Detection records are frame-level observations and may repeat the same tracked "
            "object across frames. Track/class combinations are not guaranteed physical "
            "identities. Precision, recall, F1, AP/mAP, IDF1 and HOTA require suitable "
            "ground-truth annotations and are not calculated by this descriptive analysis."
        )


# =========================================================
# 17. EVALUATION RESULTS
# =========================================================

elif page == "Evaluation Results":
    show_hero(
        "Evaluation Results",
        "Review saved experiments for detection, episodic memory, retrieval, RAG and LLM generation.",
        "RESEARCH EVALUATION",
    )
    st.info(
        "These reports represent existing saved experiments. New uploaded videos "
        "are not automatically included in these evaluation CSVs."
    )
    st.subheader("Detection and Memory Evaluation")
    if not evaluation_summary.empty:
        st.dataframe(evaluation_summary, use_container_width=True, hide_index=True)
    else:
        st.warning("evaluation_summary.csv was not found.")
    st.divider()
    st.subheader("Object-Level Evaluation")
    if not object_evaluation.empty:
        st.dataframe(object_evaluation, use_container_width=True, hide_index=True)
    else:
        st.warning("object_evaluation.csv was not found.")
    st.divider()
    st.subheader("Retrieval and RAG Evaluation")
    if not rag_evaluation.empty:
        st.dataframe(rag_evaluation, use_container_width=True, hide_index=True)
    else:
        st.warning("retrieval_rag_evaluation.csv was not found.")
    st.divider()
    st.subheader("LLM Evaluation")
    if not llm_evaluation.empty:
        st.dataframe(llm_evaluation, use_container_width=True, hide_index=True)
    else:
        st.warning("llm_evaluation.csv was not found.")


# =========================================================
# 18. FOOTER
# =========================================================

show_footer()
