"""
Image Recognition Demo - Streamlit App
Recognises handwritten digits (MNIST) and clothing items (Fashion-MNIST) with CNN models.
Author: Elaf Bahaa Aldein
"""

import re
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage
from tensorflow import keras

APP_DIR = Path(__file__).resolve().parent
st.set_page_config(page_title="AI Image Recognition", page_icon="🖼️", layout="centered")

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
TASKS = {
    "digits": {
        "model": "models/mnist_cnn.keras",
        "samples": "samples/digits",
        "classes": [str(i) for i in range(10)],
        "icons": [""] * 10,
    },
    "fashion": {
        "model": "models/fashion_cnn.keras",
        "samples": "samples/fashion",
        "classes": ["T-shirt / Top", "Trouser", "Pullover", "Dress", "Coat",
                    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"],
        "icons": ["👕", "👖", "🧥", "👗", "🧥", "🩴", "👔", "👟", "👜", "🥾"],
    },
}
CONFIDENT = 0.60   # below this we tell the user the model is not sure


# ---------------------------------------------------------------
# Loading (cached, so it happens only once)
# ---------------------------------------------------------------
def find_file(name):
    """Look for a file next to app.py first, then in any sub-folder."""
    direct = APP_DIR / name
    if direct.exists():
        return direct
    for f in APP_DIR.rglob(name):
        if ".venv" not in f.parts:
            return f
    return None


def build_digits_cnn():
    L = keras.layers
    return keras.Sequential([
        keras.Input((28, 28, 1)),
        L.Conv2D(32, 3, activation="relu"), L.BatchNormalization(),
        L.MaxPooling2D(), L.Dropout(0.20),
        L.Conv2D(64, 3, activation="relu"), L.BatchNormalization(),
        L.MaxPooling2D(), L.Dropout(0.25),
        L.Flatten(), L.Dense(128, activation="relu"), L.Dropout(0.45),
        L.Dense(10, activation="softmax")])


def build_fashion_cnn():
    L = keras.layers
    return keras.Sequential([
        keras.Input((28, 28, 1)),
        L.Conv2D(32, 3, activation="relu"), L.MaxPooling2D(),
        L.Conv2D(64, 3, activation="relu"), L.MaxPooling2D(),
        L.Flatten(), L.Dense(64, activation="relu"),
        L.Dense(10, activation="softmax")])


BUILDERS = {"models/mnist_cnn.keras": build_digits_cnn, "models/fashion_cnn.keras": build_fashion_cnn}


@st.cache_resource(show_spinner="Starting the AI model…")
def load_model(path):
    full = find_file(Path(path).name)       # works whether the file is in models/ or at the top level
    if full is None:
        print(f"[app] model file not found: {Path(path).name}")
        return None
    try:
        model = keras.models.load_model(full, compile=False)
    except Exception as err:
        # A model saved with a different Keras version may not load directly.
        # Rebuild the same architecture in code and load only the trained weights.
        print(f"[app] load_model failed ({type(err).__name__}); loading weights instead")
        try:
            model = BUILDERS[path]()
            model.load_weights(full)
        except Exception as err2:
            print(f"[app] could not load {full}: {err2}")
            return None
    model.predict(np.zeros((1, 28, 28, 1), "float32"), verbose=0)   # warm-up: first real prediction is instant
    return model


SAMPLE_PATTERNS = {
    "samples/digits": re.compile(r"^\d$"),               # 0.png … 9.png
    "samples/fashion": re.compile(r"^\d_[a-z_]+$"),      # 0_tshirt.png … 9_ankle_boot.png
}


@st.cache_data
def load_samples(folder):
    """Find the example images in samples/… or anywhere in the repo, by their file names."""
    pattern = SAMPLE_PATTERNS[folder]
    files = {}
    for f in APP_DIR.rglob("*"):
        if f.suffix.lower() == ".png" and pattern.match(f.stem.lower()) and ".venv" not in f.parts:
            files.setdefault(f.stem.lower(), f)
    out = []
    for stem in sorted(files):
        try:
            img = Image.open(files[stem]).convert("L").resize((28, 28))
            out.append((stem, np.array(img, "float32") / 255.0))
        except Exception:
            pass
    return out


# ---------------------------------------------------------------
# Turning a real photo into the same style as the training images
# ---------------------------------------------------------------
def prepare_digit_photo(img):
    img = ImageOps.exif_transpose(img).convert("L")
    img.thumbnail((400, 400))
    background = img.filter(ImageFilter.GaussianBlur(40))
    arr = np.clip(np.array(background, "float32") - np.array(img, "float32"), 0, 255)
    if arr.max() < 10:                       # light digit on a dark background
        arr = np.clip(np.array(img, "float32") - np.array(background, "float32"), 0, 255)
    if arr.max() < 10:
        raise ValueError
    arr = (arr > arr.max() * 0.3).astype("uint8")

    labels, n = ndimage.label(arr)
    if n == 0:
        raise ValueError
    sizes = ndimage.sum(arr, labels, range(1, n + 1))
    arr = (labels == (np.argmax(sizes) + 1)).astype("uint8") * 255
    ys, xs = np.where(arr > 0)
    arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    grow = max(0, round(max(arr.shape) / 28))          # thicken thin pen strokes
    if grow:
        arr = np.pad(arr, grow)
        arr = ndimage.binary_dilation(arr > 0, iterations=grow).astype("uint8") * 255

    digit = Image.fromarray(arr)
    scale = 20 / max(digit.size)
    digit = digit.resize((max(1, round(digit.width * scale)), max(1, round(digit.height * scale))),
                         Image.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(digit, ((28 - digit.width) // 2, (28 - digit.height) // 2))
    out = np.array(canvas, "float32")
    cy, cx = ndimage.center_of_mass(out)
    return ndimage.shift(out, (14 - cy, 14 - cx), order=0) / 255.0


def prepare_fashion_photo(img):
    gray = np.array(ImageOps.exif_transpose(img).convert("L"), "float32")
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    bg = np.median(border)
    if bg > 127:                              # light background: invert to light-on-black
        gray, bg = 255 - gray, 255 - bg
    obj = np.clip(gray - bg, 0, 255)
    if obj.max() < 10:
        raise ValueError
    mask = obj > obj.max() * 0.15
    labels, n = ndimage.label(mask)
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    ys, xs = np.where(labels == (np.argmax(sizes) + 1))
    obj = obj[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    side = max(obj.shape)
    square = np.zeros((side, side), "float32")
    y0, x0 = (side - obj.shape[0]) // 2, (side - obj.shape[1]) // 2
    square[y0:y0 + obj.shape[0], x0:x0 + obj.shape[1]] = obj
    small = np.array(Image.fromarray(square).resize((28, 28), Image.LANCZOS), "float32")
    return np.clip(small / max(small.max(), 1), 0, 1)


PREPARE = {"digits": prepare_digit_photo, "fashion": prepare_fashion_photo}


# ---------------------------------------------------------------
# Showing the result
# ---------------------------------------------------------------
def show_result(task, img28, preview=None):
    cfg = TASKS[task]
    model = load_model(cfg["model"])
    if model is None:
        st.warning("This demo is being updated. Please try again later.")
        return

    probs = model.predict(img28.reshape(1, 28, 28, 1), verbose=0)[0]
    top = int(np.argmax(probs))
    name, icon, conf = cfg["classes"][top], cfg["icons"][top], float(probs[top])

    col_img, col_res = st.columns([1, 2])
    with col_img:
        st.image(preview if preview is not None else np.uint8(img28 * 255), width=170)
    with col_res:
        if conf >= CONFIDENT:
            st.markdown(f"<p style='font-size:1.1rem;margin:0'>The AI says this is:</p>"
                        f"<p style='font-size:3rem;font-weight:700;margin:0'>{icon} {name}</p>",
                        unsafe_allow_html=True)
            st.progress(conf, text=f"{conf:.0%} confident")
        else:
            st.markdown(f"<p style='font-size:1.1rem;margin:0'>Best guess:</p>"
                        f"<p style='font-size:2.2rem;font-weight:700;margin:0'>{icon} {name}</p>",
                        unsafe_allow_html=True)
            st.progress(conf, text=f"Only {conf:.0%} sure. Try a clearer photo.")


def demo(task, intro, upload_tip):
    st.write(intro)

    # 1. Built-in examples: one click, instant result
    samples = load_samples(TASKS[task]["samples"])
    if samples:
        with st.expander("🖼️ Try an example", expanded=False):
            st.caption("Click **Try** under any image.")
            per_row = 5
            for start in range(0, len(samples), per_row):
                cols = st.columns(per_row)
                for col, (label, arr) in zip(cols, samples[start:start + per_row]):
                    big = Image.fromarray(np.uint8(arr * 255)).resize((84, 84), Image.NEAREST)
                    col.image(big)
                    if col.button("Try", key=f"{task}_{label}"):
                        st.session_state[f"pick_{task}"] = label
                        st.session_state[f"last_{task}"] = "sample"

    # 2. Your own photo
    with st.expander("📷 Use your own photo", expanded=not samples):
        st.caption(upload_tip)
        file = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"], key=f"up_{task}",
                                on_change=lambda: st.session_state.update({f"last_{task}": "upload"}))
        shot = st.camera_input("Or take a picture", key=f"cam_{task}",
                               on_change=lambda: st.session_state.update({f"last_{task}": "camera"}))

    st.divider()
    last = st.session_state.get(f"last_{task}")
    photo = file if last == "upload" else shot if last == "camera" else None

    if photo is not None:
        try:
            original = Image.open(photo)
            show_result(task, PREPARE[task](original), preview=ImageOps.exif_transpose(original))
        except Exception:
            st.info("🙂 We couldn't read that photo. " + upload_tip)
    elif f"pick_{task}" in st.session_state:
        picked = dict(samples).get(st.session_state[f"pick_{task}"])
        if picked is not None:
            show_result(task, picked)
    else:
        st.caption("👆 Open **Try an example** or **Use your own photo** to see the result here.")


# ---------------------------------------------------------------
# Page
# ---------------------------------------------------------------
st.title("🖼️ AI Image Recognition")
st.write("Show the AI an image and it tells you what it sees, in about a second.")

for t in TASKS:                     # load both models up front, so the first click is fast
    load_model(TASKS[t]["model"])

with st.sidebar:
    st.header("Choose a demo")
    page = st.radio("Choose a demo", ["✍️ Handwritten Numbers", "👕 Clothes & Shoes"],
                    label_visibility="collapsed")

if page.startswith("✍️"):
    st.subheader("✍️ Handwritten Numbers")
    demo("digits",
         "The AI reads a handwritten number from 0 to 9.",
         "Write one number on white paper with a dark pen, then take a clear photo of it.")
else:
    st.subheader("👕 Clothes & Shoes")
    demo("fashion",
         "The AI recognises 10 kinds of clothes, shoes and bags.",
         "Use a photo of one item (T-shirt, trousers, dress, coat, shoe, bag…) on a plain background.")

st.markdown("---")
st.caption("Developed by **Elaf Bahaa Aldein**")
