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
st.set_page_config(page_title="AI Image Recognition", page_icon="✨", layout="centered")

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
CONFIDENT = {"digits": 0.60, "fashion": 0.80}   # below this we tell the user the model is not sure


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


def build_fashion_cnn_v2():
    """Stronger clothes model (trained with augmentation) – better on real photos."""
    L = keras.layers
    return keras.Sequential([
        keras.Input((28, 28, 1)),
        L.Conv2D(32, 3, padding="same", activation="relu"), L.BatchNormalization(),
        L.Conv2D(32, 3, padding="same", activation="relu"), L.MaxPooling2D(), L.Dropout(0.2),
        L.Conv2D(64, 3, padding="same", activation="relu"), L.BatchNormalization(),
        L.Conv2D(64, 3, padding="same", activation="relu"), L.MaxPooling2D(), L.Dropout(0.3),
        L.Flatten(), L.Dense(128, activation="relu"), L.Dropout(0.4),
        L.Dense(10, activation="softmax")])


# Possible architectures for each file (the first one that matches the saved weights is used)
BUILDERS = {"models/mnist_cnn.keras": [build_digits_cnn],
            "models/fashion_cnn.keras": [build_fashion_cnn_v2, build_fashion_cnn]}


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
        model = None
        for build in BUILDERS[path]:
            try:
                candidate = build()
                candidate.load_weights(full)
                model = candidate
                break
            except Exception as err2:
                print(f"[app] {build.__name__} did not match: {type(err2).__name__}")
        if model is None:
            print(f"[app] could not load {full}")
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
    h, w = gray.shape
    b = max(2, int(min(h, w) * 0.04))
    edge = np.concatenate([gray[:b].ravel(), gray[-b:].ravel(), gray[:, :b].ravel(), gray[:, -b:].ravel()])
    hist = np.histogram(edge, bins=32, range=(0, 256))[0]
    bg = (np.argmax(hist) + 0.5) * 8                    # most common colour around the edge = background
    plain_share = np.mean(np.abs(edge - bg) <= 22)      # how much of the edge is that plain background
    if plain_share < 0.55:
        # Busy background (a room, a hand, furniture): the model would only guess, so we don't.
        raise ValueError("busy background")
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
# Look & feel (same style family as the Emotion Recognition app, in blue)
# ---------------------------------------------------------------
BLUE, BLUE_DARK = "#3B82F6", "#1D4ED8"

st.markdown(f"""
<style>
.block-container {{ max-width: 760px; padding-top: 3.5rem; }}
.hero {{
    background: linear-gradient(180deg, #DBEAFE 0%, #EFF6FF 100%);
    border-radius: 18px; padding: 22px 20px 18px; text-align: center; margin-bottom: 1.2rem;
}}
.hero h1 {{ color: #0F172A; font-size: 2.1rem; margin: 0; padding: 0; font-weight: 800; }}
.hero h3 {{ color: #1E293B; font-size: 1.15rem; margin: 6px 0 16px; font-weight: 500; }}
.hero .icons {{ display: flex; justify-content: center; gap: 34px; }}
.hero .icons div {{ font-size: 2.1rem; line-height: 1.1; }}
.hero .icons span {{ display: block; font-size: .72rem; color: #475569; margin-top: 6px; }}
.hero .tag {{ display: flex; justify-content: space-between; font-size: .62rem;
              font-weight: 700; letter-spacing: .18em; color: {BLUE_DARK}; margin: -8px 0 4px; }}
.stButton > button[kind="primary"] {{ background: {BLUE}; border-color: {BLUE}; color: #fff; }}
.stButton > button[kind="primary"]:hover {{ background: {BLUE_DARK}; border-color: {BLUE_DARK}; }}
.result {{
    background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 16px;
    padding: 18px 20px; text-align: center; color: #0F172A;
}}
.result .label {{ font-size: .95rem; color: #475569; margin: 0; }}
.result .answer {{ font-size: 2.6rem; font-weight: 800; margin: 2px 0 10px; }}
.result .bar {{ background: #DBEAFE; border-radius: 99px; height: 12px; overflow: hidden; }}
.result .fill {{ height: 100%; border-radius: 99px; }}
.result .conf {{ font-size: .85rem; color: #475569; margin-top: 6px; }}
.guess {{ display: grid; grid-template-columns: 8.5rem 1fr 3rem; align-items: center; gap: .7rem;
          margin: .55rem 0; text-align: left; }}
.guess span {{ font-weight: 600; white-space: nowrap; }} .guess.first span {{ font-weight: 800; font-size: 1.1rem; }}
.guess i {{ display: block; height: 10px; border-radius: 99px; background: #DBEAFE; overflow: hidden; }}
.guess u {{ display: block; height: 100%; border-radius: 99px; background: #F59E0B; }}
.guess.first u {{ background: {BLUE}; }} .guess b {{ color: #475569; text-align: right; }}
.footer {{ text-align: center; font-size: .8rem; color: #94A3B8; margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid #E2E8F0; }}
.footer b {{ color: {BLUE_DARK}; }}
</style>
""", unsafe_allow_html=True)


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
    sure = conf >= CONFIDENT[task]
    color = BLUE if sure else "#F59E0B"
    what = "number" if task == "digits" else "item"
    label = f"The AI reads this {what} as:" if sure else f"Best guess for this {what}:"
    note = f"{conf:.0%} confident" if sure else f"Only {conf:.0%} sure. Try a clearer photo."

    col_img, col_res = st.columns([1, 2])
    with col_img:
        st.image(preview if preview is not None else np.uint8(img28 * 255), width=170)
    if not sure and task == "fashion":
        # not sure: show the three closest answers, so visitors see how the model is torn
        rows = "".join(
            f'<div class="guess{" first" if n == 0 else ""}"><span>{cfg["icons"][i]} {cfg["classes"][i]}</span>'
            f'<i><u style="width:{probs[i]:.0%}"></u></i><b>{probs[i]:.0%}</b></div>'
            for n, i in enumerate(np.argsort(probs)[::-1][:3])
        )
        col_res.markdown(f'<div class="result"><p class="label">Not sure. Its top 3 guesses:</p>{rows}</div>',
                         unsafe_allow_html=True)
        return
    with col_res:
        st.markdown(f"""
        <div class="result">
          <p class="label">{label}</p>
          <p class="answer">{icon} {name}</p>
          <div class="bar"><div class="fill" style="width:{conf * 100:.0f}%;background:{color}"></div></div>
          <p class="conf">{note}</p>
        </div>""", unsafe_allow_html=True)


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

    # 2. Your own photo (camera only starts when the visitor asks for it)
    shot = None
    with st.expander("📷 Use your own photo", expanded=not samples):
        st.caption(upload_tip)
        file = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"], key=f"up_{task}",
                                on_change=lambda: st.session_state.update({f"last_{task}": "upload"}))
        if st.checkbox("📷 Use my camera instead", key=f"usecam_{task}"):
            if task == "fashion":
                st.caption("Hold the item in front of a **plain wall** so it fills most of the picture.")
            shot = st.camera_input("Take a picture", key=f"cam_{task}",
                                   on_change=lambda: st.session_state.update({f"last_{task}": "camera"}))

    st.divider()
    last = st.session_state.get(f"last_{task}")
    photo = file if last == "upload" else shot if last == "camera" else None

    if photo is not None:
        try:
            original = Image.open(photo)
            show_result(task, PREPARE[task](original), preview=ImageOps.exif_transpose(original))
            if task == "digits":
                st.caption("📌 This demo reads **handwritten numbers**. "
                           "For a photo of clothes, shoes or a bag, choose **👕 Clothes & Shoes** above.")
        except ValueError as err:
            if "busy" in str(err):
                st.info("🙂 This photo has a busy background (a room, a hand, furniture), so the AI "
                        "can't see the item clearly. Try **one item on a plain, light background**, "
                        "like a photo from an online shop.")
            else:
                st.info("🙂 We couldn't read that photo. " + upload_tip)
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
st.markdown("""
<div class="hero">
  <div class="tag"><span>AI DEMO</span><span>AI DEMO</span></div>
  <h1>AI Image Recognition</h1>
  <h3>Using Deep Learning</h3>
  <div class="icons">
    <div>✍️<span>Numbers</span></div>
    <div>👕<span>Clothes</span></div>
    <div>👟<span>Shoes</span></div>
    <div>👜<span>Bags</span></div>
  </div>
</div>
""", unsafe_allow_html=True)

for t in TASKS:                     # load both models up front, so the first click is fast
    load_model(TASKS[t]["model"])

def wide_button(container, label, **kw):
    """Full-width button on any Streamlit version."""
    try:
        return container.button(label, width="stretch", **kw)
    except TypeError:
        return container.button(label, use_container_width=True, **kw)


if "page" not in st.session_state:
    st.session_state.page = "digits"
b1, b2 = st.columns(2)
if wide_button(b1, "✍️ Handwritten Numbers",
             type="primary" if st.session_state.page == "digits" else "secondary"):
    st.session_state.page = "digits"
    st.rerun()
if wide_button(b2, "👕 Clothes & Shoes",
             type="primary" if st.session_state.page == "fashion" else "secondary"):
    st.session_state.page = "fashion"
    st.rerun()

st.write("")
if st.session_state.page == "digits":
    demo("digits",
         "The AI reads a handwritten number from 0 to 9.",
         "Write one number on white paper with a dark pen, then take a clear photo of it.")
else:
    demo("fashion",
         "The AI recognises these 10 items: 👕 T-shirt · 👖 Trouser · 🧥 Pullover · 👗 Dress · 🧥 Coat · "
         "🩴 Sandal · 👔 Shirt · 👟 Sneaker · 👜 Bag · 🥾 Ankle boot",
         "Works best with **one item on a plain, light background**, like a photo from an online shop.")

st.markdown("""
<div class="footer">
  Developed by <b>Elaf Bahaa Aldein</b> 💙<br>
  AI Image Recognition | Using Deep Learning
</div>
""", unsafe_allow_html=True)
