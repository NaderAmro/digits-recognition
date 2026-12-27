"""DigitLab — local, inference-only Gradio entry point."""
import base64
import io
import os
from pathlib import Path
from secrets import randbelow

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

from performance import render_performance

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "ui"
MODEL_PATH = ROOT / "models" / "digitlab.keras"
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
LAYERS = ("conv1", "conv2")
activations = tf.keras.Model(
    inputs=model.inputs[0], outputs=[model.get_layer(name).output for name in LAYERS]
)
with np.load(ROOT / "data" / "mnist_test.npz", allow_pickle=False) as data:
    test_images, test_labels = data["x_test"], data["y_test"]


def png(pixels: np.ndarray) -> str:
    """Lossless 8-bit image for the browser. Enlargement is by nearest pixel."""
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def read_composite(canvas: dict | None) -> Image.Image | None:
    """Accept an editor composite as an RGBA PNG, PIL image or Gradio uint8 array."""
    composite = (canvas or {}).get("composite")
    if composite is None:
        return None
    if isinstance(composite, str):
        prefix = "data:image/png;base64,"
        if not composite.startswith(prefix) or len(composite) > 2_000_000:
            raise ValueError("Invalid canvas PNG")
        raw = base64.b64decode(composite[len(prefix):], validate=True)
        composite = Image.open(io.BytesIO(raw), formats=["PNG"])
        if max(composite.size) > 1024:
            raise ValueError("Canvas is too large")
    elif isinstance(composite, np.ndarray):
        composite = Image.fromarray(composite)
    rgba = composite.convert("RGBA")
    white = Image.new("RGBA", rgba.size, "white")
    return Image.alpha_composite(white, rgba).convert("L")


def preprocess_canvas(canvas: dict | None) -> np.ndarray | None:
    """Tight crop, 20-pixel fit and center of mass. Return unnormalized MNIST bytes."""
    gray = read_composite(canvas)
    if gray is None:
        return None
    ink = ImageOps.invert(gray)
    bounds = ink.getbbox()
    if bounds is None:
        return None
    ink = ink.crop(bounds)
    scale = 20 / max(ink.size)
    w, h = (max(1, round(n * scale)) for n in ink.size)
    small = np.asarray(ink.resize((w, h), Image.Resampling.LANCZOS))
    mass = small.sum(dtype=np.float64)
    if not mass:
        return None
    cx = np.dot(small.sum(axis=0), np.arange(w)) / mass
    cy = np.dot(small.sum(axis=1), np.arange(h)) / mass
    # Use the nearest whole-pixel shift without clipping an unusually skewed stroke.
    left = max(0, min(28 - w, round(13.5 - cx)))
    top = max(0, min(28 - h, round(13.5 - cy)))
    pixels = np.zeros((28, 28), dtype=np.uint8)
    pixels[top:top + h, left:left + w] = small
    return pixels


def to_tensor(pixels: np.ndarray) -> np.ndarray:
    return pixels.astype(np.float32)[None, :, :, None] / np.float32(255)


def feature_maps(x: np.ndarray) -> dict:
    """Show the four strongest channels per layer, using one scale per layer."""
    result = {}
    for name, output in zip(LAYERS, activations(x, training=False)):
        maps = output.numpy()[0]
        channels = np.argsort(-maps.mean(axis=(0, 1)), kind="stable")[:4]
        peak = max(float(maps.max()), 1e-8)
        result[name] = [
            {"channel": int(c), "image": png(np.rint(maps[:, :, c] / peak * 255).astype("uint8"))}
            for c in channels
        ]
    return result


def random_test_digit(previous=None) -> dict:
    """Return a black-on-white display copy. Labels stay in Python until guessing."""
    n = len(test_images)
    if isinstance(previous, int) and 0 <= previous < n:
        index = (previous + 1 + randbelow(n - 1)) % n
    else:
        index = randbelow(n)
    return {"index": index, "display": png(255 - test_images[index])}


def guess(canvas: dict) -> dict:
    index = canvas.get("index") if canvas else None
    label = None
    if index is not None:
        if type(index) is not int or not 0 <= index < len(test_images):
            raise ValueError("Unknown test image")
        pixels = test_images[index]
        label = int(test_labels[index])
    else:
        pixels = preprocess_canvas(canvas)
        if pixels is None:
            return {"message": "Please draw a digit first."}

    x = to_tensor(pixels)
    scores = model(x, training=False).numpy()[0]
    return {
        "digit": int(np.argmax(scores)),
        "confidence": float(scores.max()) * 100,
        "scores": scores.tolist(),
        "label": label,
        "preview": png(np.rint(x[0, :, :, 0] * 255).astype("uint8")),
        "maps": feature_maps(x),
    }


def build_app() -> gr.Blocks:
    template = (STATIC / "lab.html").read_text(encoding="utf-8")
    for drawing in ("mark", "mascot"):
        svg = (STATIC / f"{drawing}.svg").read_text(encoding="utf-8")
        template = template.replace(f"<!--{drawing}-->", svg)
    rows = "".join(
        f'<li><b>{i}</b><span class="track"><span></span></span><output>—</output></li>'
        for i in range(10)
    )
    page = template.replace("<!--scores-->", rows).replace(
        "<!--performance-->", render_performance(ROOT / "evaluation")
    )
    with gr.Blocks(title="DigitLab · Handwritten digit recognition", analytics_enabled=False) as demo:
        # Gradio's custom HTML component keeps strokes local until the user guesses.
        gr.HTML(
            value=page,
            elem_id="digitlab",
            apply_default_css=False,
            js_on_load=(STATIC / "canvas.js").read_text(encoding="utf-8"),
            server_functions=[guess, random_test_digit],
        )
    return demo


if __name__ == "__main__":
    build_app().launch(
        server_name="127.0.0.1",
        share=False,
        theme=gr.themes.Base(font=["Segoe UI", "Arial", "sans-serif"]),
        css_paths=[STATIC / "style.css"],
        favicon_path=STATIC / "mark.svg",
        footer_links=[],
        ssr_mode=False,
    )
