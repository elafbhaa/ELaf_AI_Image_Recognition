# 🖼️ AI Image Recognition

A simple web app that recognises **handwritten numbers** and **clothing items** from an image,
in about a second. Built with deep learning (Convolutional Neural Networks) and Streamlit.

🔗 **Live demo:** [add your Streamlit link here]

## Demos
Choose a demo from the menu on the left:

| Demo | What it recognises | Test accuracy |
|---|---|---|
| ✍️ Handwritten Numbers | digits 0–9 | **98.6%** |
| 👕 Clothes & Shoes | T-shirt/top, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag, ankle boot | **88.3%** |

## How to use
- **🖼️ Try an example**: open it and click **Try** under any image for an instant result.
- **📷 Use your own photo**: upload a photo or take one with the camera.
  - Numbers: write one digit on white paper with a dark pen.
  - Clothes: one item on a plain background (product photos work best).

The app shows the answer in large text with a confidence bar. If the model is less than 60% sure,
it shows its "best guess" and asks for a clearer photo.

## How it works
1. **Photo cleaning**: the app removes the background, crops and centres the object, and resizes it
   to 28×28 pixels, so a real photo looks like the images the model was trained on.
   Thin pen strokes are thickened to match the MNIST writing style.
2. **Prediction**: a CNN returns a probability for each class, and the app shows the top answer.

## Models
| Model | Dataset | Architecture |
|---|---|---|
| Digits CNN | MNIST (60,000 train / 10,000 test) | 2 × (Conv2D → BatchNorm → MaxPool → Dropout) → Dense(128) → Dropout → Dense(10, Softmax) |
| Fashion CNN | Fashion-MNIST (60,000 train / 10,000 test) | 2 × (Conv2D → BatchNorm → Conv2D → MaxPool → Dropout) → Dense(128) → Dropout → Dense(10, Softmax), trained with augmentation (shift, zoom, rotation, contrast, brightness) so it copes better with real photos |

Both were trained with TensorFlow/Keras (Adam optimizer, sparse categorical cross-entropy).

## Notebooks
The full training process, with results and charts, is in these notebooks:

| Notebook | What it shows |
|---|---|
| [`Digit_Recognition_MNIST.ipynb`](Digit_Recognition_MNIST.ipynb) | Data exploration, CNN training, evaluation, mistakes analysis, and cleaning a real phone photo of a digit |
| [`Fashion_MNIST_Classification.ipynb`](Fashion_MNIST_Classification.ipynb) | Dense network (ANN) vs CNN comparison on clothing images |

## Reliability
- Models are loaded and warmed up once when the app starts, so the first click is fast.
- Example images are stored in the repo, so nothing is downloaded during a demo.
- If a model was saved with a different Keras version, the app rebuilds the architecture in code
  and loads the trained weights instead.
- Unreadable photos show a friendly message instead of an error.

## Project structure
```
playground-app/
├── app.py
├── requirements.txt
├── README.md
├── Digit_Recognition_MNIST.ipynb
├── Fashion_MNIST_Classification.ipynb
├── Generate model and samples.txt   # Colab code that trains the models and picks the examples
├── models/
│   ├── mnist_cnn.keras
│   └── fashion_cnn.keras
└── samples/
    ├── digits/     # 10 example images (0–9)
    └── fashion/    # 10 example images, one per item
```

The example images are the test images that each model classifies correctly with the highest confidence.

## Run locally
```bash
python -m pip install streamlit tensorflow numpy pillow scipy
python -m streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repository (do not upload `.venv/`).
2. On [share.streamlit.io](https://share.streamlit.io), click **Create app**, select the repo,
   and set the main file to `app.py`.
3. In **Advanced settings**, choose Python 3.11 or 3.12.

---

Developed by **Elaf Bahaa Aldein**
