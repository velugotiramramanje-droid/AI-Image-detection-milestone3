# Milestone 3 — CIFAKE MobileNetV2 Image Authenticity Checker

A local CPU Flask web application for the trained MobileNetV2 model from Milestone 2.
This project is **not ready to make real predictions until you copy in your trained weights and configuration**. No fake weights or invented results are included.

## Architecture

Browser (JPG/PNG) → Flask (`app.py`) → `ImagePredictor` (`inference.py`) →
MobileNetV2 (`models/best_mobilenetv2.pt`) → REAL/FAKE + probabilities → Browser.

`model_config.json` supplies the exact model labels, resize, normalisation and threshold from Milestone 2.

## Step 1 — Export your Milestone 2 model

Run **all** Milestone 2 notebook cells, including its final export cell, and download:

- `milestone2_artifacts/best_mobilenetv2.pt`
- `milestone2_artifacts/model_config.json`

Place **both** files inside this project's `models/` directory. Do not substitute
ImageNet weights or use `torchvision`'s default 224×224 preprocessing.

Expected layout:

```text
Milestone3_CIFAKE_Flask_Starter/
├── app.py
├── inference.py
├── requirements.txt
├── README.md
├── models/
│   ├── best_mobilenetv2.pt       # YOU provide after training
│   └── model_config.json         # YOU provide after training
├── templates/index.html
├── static/style.css
├── scripts/
│   ├── notebook_parity_cell.py
│   ├── verify_parity.py
│   ├── benchmark_cpu.py
│   └── test_unseen.py
├── tests/test_app.py
├── samples/                      # your test images, not uploaded by default
└── evidence/                     # your actual test results, not fabricated
```

## Step 2 — Install

Use Python 3.10 or newer and a compatible PyTorch/Torchvision pair.

### Windows PowerShell

```powershell
cd Milestone3_CIFAKE_Flask_Starter
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use `.venv\Scripts\python.exe` in place of `python` rather than changing system security settings.

### macOS/Linux

```bash
cd Milestone3_CIFAKE_Flask_Starter
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If standard installation of torch is unsuitable for your CPU/OS, choose the CPU command from https://pytorch.org/get-started/locally/ and then install the other packages.

## Step 3 — Run

```bash
python app.py
```

Visit http://127.0.0.1:5000 in your browser. Upload a JPG/PNG and capture:
(1) the input screen and (2) a completed result showing label, model score, both
class probabilities, and a limitation statement.

To stop the development server, press Ctrl+C in the terminal.

## Step 4 — Test the application

### Automated route and invalid-input tests

```bash
python -m pytest -q
```

These use a stub predictor to test Flask behaviour; the real model is separately
verified through the parity and unseen-image checks below.

### Three unseen images

Use at least three images **not present in CIFAKE** and record their origin,
licence/permission if needed, actual known class (if independently established),
app prediction, and P(FAKE). Put your test images in `samples/` (names should be
unique) and then run:

```bash
python scripts/test_unseen.py --images samples
```

This creates `evidence/unseen_results.json`. You must supply the actual images;
no fake test results are included. Screenshots should show your real predictions.

### Notebook-to-Flask parity (3 images)

1. Keep **exactly three** unchanged JPG/PNG images in a Colab folder
   `/content/parity_samples/` and in this project's `samples/` directory. The
   image **bytes and filenames must match** between notebook and app.
2. Paste the contents of `scripts/notebook_parity_cell.py` as a new code cell at
   the bottom of Milestone 2, after the export cell. Run it in the same notebook.
   This saves `milestone2_artifacts/notebook_parity.json`.
3. Download the JSON into this project's `evidence/` directory.
4. Execute:

```bash
python scripts/verify_parity.py --reference evidence/notebook_parity.json --images samples --decimals 3
```

The script submits each of those images to the **actual Flask JSON route** and
compares the FAKE probability against the notebook output. It prints both raw
six-decimal values, absolute difference and pass/fail. Pass requires the values to be equal
when rounded to three decimal places; screenshot or save the results. If you choose exactly three
unseen images, they can also serve as your three external tests, but parity and
unseen-image tests still answer different questions.

**Important:** A different Torch/torchvision or CPU implementation may cause a
small floating-point difference. If the check fails, first ensure the weights,
image bytes, preprocessing and package versions match; do not silently relax
the tolerance or replace your notebook reference with an app-generated value.

### Measure local CPU speed

```bash
python scripts/benchmark_cpu.py --image samples/YOUR_SAMPLE.jpg --runs 25
```

Change `YOUR_SAMPLE.jpg` to an existing filename. The script performs warm-up
iterations, measures 25 runs on your own laptop CPU, then records the mean and
median milliseconds in `evidence/cpu_benchmark.json`. It times RGB transforms
and forward-pass computation but **not** upload and image-decoding latency. Note
this distinction in your report. The initial model load is also excluded.

## Step 5 — GitHub repository

Create a GitHub repo and upload your source code, templates, stylesheet,
requirements, README, test scripts, and screenshots/evidence you want to share.
Store a distributable copy of the actual trained model/checkpoint if licensing
and repository limits permit. Model files are generally much larger than normal
code files. Do not upload private images or private configuration values.

A standard Git workflow, after creating an empty repo, is:

```bash
git init
git add .
git commit -m "Milestone 3 Flask application and testing"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPO.git
git push -u origin main
```

Replace the placeholder GitHub URL with the repository URL you created.
Ensure someone cloning the repo can follow the README and obtain the model
weights. Include a direct link to the weights or an explicit download step if
they are not stored in GitHub.

## Step 6 — Moodle submission

Submit a **3–5 page PDF** summarising:

1. Export artifacts and code from Milestone 2.
2. Design diagram and file responsibilities.
3. Input and result screenshots (prediction, model score, limitations).
4. Parity for three images, three unseen images, one invalid input, laptop CPU
   timing; use actual evidence and concise tables.
5. Run commands (same as this README) and GitHub repository link.


## Limitations and safety

The model is trained on 32×32 CIFAKE images and resized to 96×96 at inference.
A softmax score is **not a calibrated probability of authenticity**. External
images can differ in resolution, content and source distribution. This system
should not be presented as proof that a specific image is synthetic or real.

Uploads are handled in memory (not written to disk). The server restricts file
size, file types, and decompressed pixel count. The built-in Flask development
server is for local assessment, not production hosting.
