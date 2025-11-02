import os
import sys
import urllib.request
from typing import Optional
import cv2
import numpy as np
import gradio as gr


def oil_painting_pipeline(img: np.ndarray, brush=7, dyn_ratio=15) -> np.ndarray:


    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    try:
        oil = cv2.xphoto.oilPainting(bgr, size=int(brush), dynRatio=int(dyn_ratio))
    except Exception as e:
        print(f"[warn] xphoto.oilPainting unavailable, using edgePreservingFilter: {e}", file=sys.stderr)
        oil = cv2.edgePreservingFilter(bgr, sigma_s=60, sigma_r=0.4)
    rgb = cv2.cvtColor(oil, cv2.COLOR_BGR2RGB)
    return rgb



def run_pipeline(img, o_brush, o_dyn):
    if img is None:
        raise gr.Error("No image received. Please upload or use the webcam.")

    return oil_painting_pipeline(img, brush=o_brush, dyn_ratio=o_dyn)



# ==============================
# Gradio UI
# ==============================
with gr.Blocks(title="Photo → Art Styles (AI-Upgraded)") as demo:


    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="numpy", sources=["upload", "webcam"], label="Input")
            with gr.Accordion("Oil Painting Controls", open=True):
                o_brush  = gr.Slider(3, 15, value=7, step=1, label="Brush size (classic)")
                o_dyn    = gr.Slider(5, 50, value=15, step=1, label="Dynamics ratio (classic)")


            btn = gr.Button("Transform")

        with gr.Column(scale=1):
            out = gr.Image(type="numpy", label="Output")
            gr.Markdown(
                "**Tips**  \n"
                "- For portraits, **Color Pencil** with *AI subject-aware ON* keeps skin clean.  \n"
                "- Try **Oil → neural (mosaic/udnie)** for painterly canvas looks.  \n"
                "- **Cartoon** uses bright ink overlay; adjust *Line thickness* for bolder lines."
            )

    inputs = [inp, o_brush, o_dyn]

    btn.click(run_pipeline, inputs=inputs, outputs=out)
    for w in inputs:
        w.change(run_pipeline, inputs=inputs, outputs=out)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0",server_port=7860)
