# DigitLab · Handwritten digit recognition

Draw a single digit from **0 to 9** in your browser. DigitLab predicts the digit, shows how much probability it assigned to each class and lets you inspect the 28 × 28 image that reached the convolutional neural network (CNN).

This pattern recognition project uses **Python, Gradio and TensorFlow/Keras**. The saved CNN achieved **99.17% accuracy** on 10,000 held-out MNIST images. The repository includes the trained model, test images and evaluation results, so the demo runs offline after setup.

[Run locally](#run-locally) · [Features](#features) · [Training notebook](MNIST_CNN_Training.ipynb) · [Model performance](#model-performance) · [Tests](#tests)

![DigitLab recognizing a handwritten 7, with confidence scores, the processed image and activation maps](docs/recognizer.png)

## Run locally

Use **64-bit Python 3.13** and a modern browser. The app was tested on Windows with Python 3.13.5. A CPU is sufficient.

Clone the repository and enter the project folder.

```bash
git clone https://github.com/NaderAmro/digits-recognition.git
cd digits-recognition
```

You can also choose **Code → Download ZIP** on GitHub, extract the archive and open a terminal in the folder containing `app.py`.

### Windows PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

If you use Anaconda, open Anaconda Prompt with Python 3.13 and replace the first command with `python -m venv .venv`.

### macOS or Linux

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

Open the URL Gradio prints in the terminal, usually [http://127.0.0.1:7860](http://127.0.0.1:7860). Keep the terminal open while using the app. Press **Ctrl+C** to stop it. For later sessions, run only the last command for your system.

## Features

- **Draw and edit.** Use a mouse, stylus or touch screen. Adjust the brush size, undo a stroke or clear the board. Editing the drawing clears the previous result.
- **Guess the Number.** See the predicted digit, its confidence and the probabilities for all ten classes. The highest score is highlighted.
- **What the CNN sees.** Inspect the exact grayscale input. Expand **Activation maps** to compare four channels from each of the two convolutional layers.
- **Random Test Digit.** Load a held-out MNIST image. Select **Guess the Number** to reveal the prediction and true label together.
- **Model Performance.** Explore the saved confusion matrix, per-digit precision and recall, F1 scores, and training and validation curves.

**Try an experiment.** Draw a small 7 in one corner, make a prediction, then draw a larger 7 in the center. Compare the two input previews to see how cropping, scaling and centering affect the digit.

## How recognition works

1. The app places the drawing over white, converts it to grayscale and inverts the image so the strokes appear bright on black.
2. It trims empty margins, scales the longer side to 20 pixels while preserving aspect ratio, and centers the strokes by intensity on a 28 × 28 image.
3. It divides pixel values by 255 once and creates a `float32` tensor with shape `(1, 28, 28, 1)`. Untouched MNIST examples already have the correct size and polarity, so they skip the drawing transformations.
4. The CNN returns ten softmax probabilities in digit order. The largest probability determines the predicted digit and its confidence percentage.

The CNN has **225,034 parameters**. Its first convolution uses 32 filters and its second uses 64. Each convolution is followed by max pooling. A 128-unit dense layer and dropout precede the ten-class output. The app loads the saved model once at startup and disables dropout during prediction.

## Training notebook

The [original notebook](MNIST_CNN_Training.ipynb) documents the split of 60,000 MNIST training examples into 54,000 training and 6,000 validation images. The best checkpoint came from epoch 7 of 10, selected by validation loss.

To explore the experiment in Jupyter, open the notebook from the repository root using a kernel with the packages in `requirements.txt`. Keep `TRAIN_AGAIN = False` to reuse the saved checkpoint and history. The notebook may download the full MNIST dataset and refresh the weights and evaluation files. Running `app.py` alone leaves these files unchanged.

## Model performance

The saved CNN correctly classified **9,917 of 10,000** held-out MNIST digits.

| Metric | Test result |
| --- | ---: |
| Accuracy | 99.17% |
| Macro F1 | 0.99164 |
| Cross-entropy loss | 0.02395 |

[Confusion matrix](evaluation/confusion_matrix.png) · [Training curves](evaluation/training_curves.png) · [All metrics](evaluation/metrics.json)

These scores describe the MNIST test split. Mouse and touch drawings can differ in stroke width and shape. The CNN always chooses a digit for a nonblank input, so letters, multiple digits and scribbles can also produce confident guesses.

## Repository layout

| Path | Purpose |
| --- | --- |
| `app.py` | Gradio entry point, image processing, prediction and activation maps |
| `performance.py` | Renders the saved evaluation results |
| `MNIST_CNN_Training.ipynb` | Training, model export and test-set evaluation |
| `ui/` | Drawing controls, page layout, styles and SVG graphics |
| `models/` | Full model used by the app and a separate weights export |
| `data/mnist_test.npz` | Original images and labels from the Keras MNIST test split |
| `evaluation/` | Saved metrics, confusion matrix, training history and curves |
| `tests/` | Python tests and optional browser checks |
| `docs/` | Screenshot of the running app |
| `requirements.txt` | Pinned dependencies for the app and training code |

## Tests

From the project folder, use the virtual environment's Python to run the tests. They check empty input, transparency, centering, normalization and agreement with an independent load of the saved CNN.

```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

```bash
# macOS or Linux
.venv/bin/python -m unittest discover -s tests -v
```

For an optional end-to-end check, start the app and open a second terminal with the same environment activated. With Google Chrome installed, run the commands below using the URL printed by Gradio.

```bash
python -m pip install playwright==1.66.1
python tests/browser_smoke.py http://127.0.0.1:7860
```
