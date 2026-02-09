"""
Studio Toolkit — AI Object Detection & Cutout Web Interface
"""

import gradio as gr
import numpy as np
import zipfile
import uuid
import shutil
import time
from pathlib import Path
from PIL import Image

from core.detector import ObjectDetector

# --- Setup ---
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

detector = ObjectDetector(models_dir="models")


def cleanup_old_sessions(max_age_hours: int = 1):
    """Remove output session dirs older than max_age_hours."""
    now = time.time()
    for d in OUTPUT_DIR.iterdir():
        if d.is_dir() and (now - d.stat().st_mtime) > max_age_hours * 3600:
            shutil.rmtree(d, ignore_errors=True)


def process_image(input_image, padding, mode, detection_mode):
    if input_image is None:
        return None, [], None, "Upload an image to get started."

    cleanup_old_sessions()

    # Run detection
    if detection_mode == "Smart Detect (YOLO)":
        result = detector.detect_yolo(input_image)
    elif detection_mode == "Detect All (FastSAM)":
        result = detector.detect_fastsam(input_image)
    else:
        result = detector.detect_smart(input_image)

    if not result.detections:
        original = Image.fromarray(input_image)
        return original, [], None, "No objects detected. Try a different detection mode or lower confidence."

    # Annotated preview
    annotated = detector.draw_annotated(input_image, result.detections)

    # Generate cutouts
    cutouts = detector.generate_cutouts(input_image, result.detections,
                                        padding=padding, mode=mode)

    # Save to session dir
    session_dir = OUTPUT_DIR / str(uuid.uuid4())
    session_dir.mkdir(parents=True, exist_ok=True)

    gallery_items = []
    cutout_paths = []

    for img, label in cutouts:
        safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in label)
        path = session_dir / f"{safe}.png"
        img.save(path, "PNG")
        cutout_paths.append(path)
        gallery_items.append((str(path), label))

    # Create ZIP
    zip_path = None
    if cutout_paths:
        zip_file = session_dir / "cutouts.zip"
        with zipfile.ZipFile(zip_file, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in cutout_paths:
                zf.write(p, p.name)
        zip_path = str(zip_file)

    # Status
    names = [d.class_name for d in result.detections]
    status = (
        f"Detected {len(result.detections)} objects in "
        f"{result.inference_time_ms:.0f}ms: {', '.join(names)}"
    )

    return annotated, gallery_items, zip_path, status


# --- CSS ---
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');

body { font-family: 'Outfit', sans-serif; background-color: #f0f2f5; }
.container { max-width: 1400px; margin: auto; padding: 2rem; }

.header-container {
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    padding: 2.5rem 2rem; border-radius: 20px; color: white;
    box-shadow: 0 20px 40px -10px rgba(0,0,0,0.3);
    margin-bottom: 2rem; text-align: center;
    position: relative; overflow: hidden;
}
.header-container::before {
    content: ''; position: absolute; top: -50%; left: -50%;
    width: 200%; height: 200%;
    background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 60%);
    animation: rotate 20s linear infinite;
}
@keyframes rotate { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }

.header-title {
    font-size: 3rem; font-weight: 800; margin: 0;
    background: linear-gradient(to right, #60a5fa, #c084fc);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    position: relative; z-index: 1;
}
.header-subtitle {
    font-size: 1.1rem; margin-top: 0.8rem; color: #94a3b8;
    font-weight: 300; position: relative; z-index: 1;
}

.panel {
    background: white; padding: 2rem; border-radius: 20px;
    box-shadow: 0 10px 15px -3px rgba(0,0,0,0.05);
    border: 1px solid #f1f5f9; height: 100%;
}
.panel-header {
    font-size: 1.5rem; font-weight: 600; color: #1e293b;
    margin-bottom: 1.5rem; border-bottom: 2px solid #f1f5f9;
    padding-bottom: 0.5rem;
}

.gr-button-primary {
    background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%) !important;
    border: none !important; color: white !important;
    font-weight: 600 !important; padding: 0.8rem 1.5rem !important;
    border-radius: 12px !important; transition: all 0.3s ease !important;
    box-shadow: 0 4px 6px -1px rgba(59, 130, 246, 0.5);
}
.gr-button-primary:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 15px -3px rgba(59, 130, 246, 0.6);
}

.gallery-container { margin-top: 2rem; }
"""

# --- UI ---
with gr.Blocks(title="Studio Toolkit") as demo:
    with gr.Column(elem_classes="container"):

        with gr.Group(elem_classes="header-container"):
            gr.HTML("""
            <h1 class="header-title">Studio Toolkit</h1>
            <p class="header-subtitle">AI-Powered Object Detection & Cutout System</p>
            """)

        with gr.Tabs():
            with gr.TabItem("Object Detection Cutout"):
                with gr.Row(equal_height=True):
                    # Left: Controls
                    with gr.Column(scale=1, elem_classes="panel"):
                        gr.Markdown("### Input & Settings", elem_classes="panel-header")

                        input_img = gr.Image(
                            type="numpy", label="Upload Image",
                            height=350, show_label=False,
                        )

                        detection_mode = gr.Radio(
                            ["Smart Detect (YOLO)", "Detect All (FastSAM)",
                             "Smart + Fallback"],
                            value="Smart Detect (YOLO)",
                            label="Detection Mode",
                            info="YOLO: fast & labeled | FastSAM: any object | Smart: both combined",
                        )

                        with gr.Row():
                            mode = gr.Radio(
                                ["crop", "mask"], value="crop",
                                label="Output Mode",
                                info="Crop: box with background | Mask: transparent",
                            )
                            padding = gr.Slider(
                                0, 200, value=50,
                                label="Padding (px)",
                                info="Space around each object",
                            )

                        run_btn = gr.Button("Process Image", variant="primary", size="lg")

                    # Right: Preview
                    with gr.Column(scale=1, elem_classes="panel"):
                        gr.Markdown("### Detection Preview", elem_classes="panel-header")
                        annotated_result = gr.Image(
                            label="Detections", interactive=False,
                            height=450, show_label=False,
                        )
                        status_text = gr.Textbox(
                            label="Status", interactive=False, lines=1,
                        )

                # Gallery
                with gr.Group(elem_classes="panel gallery-container"):
                    gr.Markdown("### Detected Objects", elem_classes="panel-header")
                    gallery = gr.Gallery(
                        label="Individual Cutouts", show_label=False,
                        columns=[5], object_fit="contain", height="auto",
                    )
                    with gr.Row():
                        download_btn = gr.File(
                            label="Download All (ZIP)", interactive=False,
                        )

    run_btn.click(
        fn=process_image,
        inputs=[input_img, padding, mode, detection_mode],
        outputs=[annotated_result, gallery, download_btn, status_text],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7861, share=False, css=custom_css)
