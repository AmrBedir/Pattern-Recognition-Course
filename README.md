<p align="center">
  <img src="assets/banner.png" alt="Pattern Recognition Course" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Flask-Web%20App-000000?logo=flask&logoColor=white" alt="Flask">
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/OpenCV-Vision-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
  <a href="https://github.com/AmrBedir/Pattern-Recognition-Course/releases/tag/v1.0"><img src="https://img.shields.io/badge/Release-v1.0%20Pre--trained%20Models-2a78d6" alt="Release v1.0"></a>
  <img src="https://img.shields.io/github/license/AmrBedir/Pattern-Recognition-Course?color=1baf7a" alt="License">
</p>

# Pattern Recognition Course 👁️🎙️🤖

This repository brings together everything we built for our **4th-year Pattern Recognition** college course — the **Arabic Sign Language (ArASL) Recognition** final project (built jointly by **Amr Bedir Taher** and **Karoline Rushdy Makary**), along with the **Gender Recognition** and **Quran Reciter Audio Recognition** section labs, cleaned up and organized in one place.

We're sharing this openly so fellow students taking the course after us can explore real end-to-end Pattern Recognition pipelines (classical computer vision with HOG features, audio MFCC classification, and Flask deployment), run the pre-trained models immediately, and build on top of our work. 💙

<div dir="rtl">

### 🤍 كلمة قبل ما تبدأ

الريبو دي بتجمع شغلنا في مادة **Pattern Recognition** في **سنة رابعة** في الكلية: مشروع المادة النهائي للتعرف على **لغة الإشارة العربية (ArASL)** — واللي اشتغلنا عليه ودرّبنا موديلاته سوا أنا وزميلتي **كارولين رشدي مكاري** — بالإضافة لسكاشن **التعرف على الجنس من ملامح الوجه (Gender Recognition)** و**تصنيف قراء القرآن الكريم من الصوت (Audio Recognition)**.

نشرنا الشغل ده **كمساهمة منّا لزمايلنا الطلبة** وأي حد هياخد المادة بعدنا، عشان يلاقي مرجع عملي ومرتب يقدر يشغّل منه الموديلات الجاهزة على طول أو يتعلّم منه خطوات استخراج الميزات وتدريب الموديلات وبناء واجهة ويب.

ونيتنا إن الريبو دي تكون **أثر طيب وصدقة جارية** عننا. لو استفدت منها، متنساش تدعيلنا دعوة حلوة 🤲

</div>

---

## 🙏 Acknowledgment / شكر وتقدير

Special thanks and appreciation to **Dr. Sara Emara**, our Pattern Recognition course instructor, for her guidance, clear lectures, and continuous support throughout the semester. This work is a direct result of what we learned in her course.

<div dir="rtl">

كل الشكر والتقدير لـ **د. سارة عمارة (Dr. Sara Emara)**، دكتورة المادة، على شرحها الواضح ومجهودها ودعمها لينا طول الترم. كل الشغل اللي في الريبو ده ثمرة اللي اتعلمناه معاها — جزاها الله عنا كل خير. 🌹

</div>

---

## 👥 Project Team / فريق العمل

| Name | Role | Focus |
|------|------|-------|
| **Amr Bedir Taher** ([@AmrBedir](https://github.com/AmrBedir)) | Co-Author & Developer | ArASL Project (SVM, k-NN, Random Forest), Flask UI, Sections & Repo Setup |
| **Karoline Rushdy Makary** | Co-Author & Project Partner | ArASL Project Partner, Model Training & Evaluation |

---

## 📑 Table of Contents

- [Repository Structure](#-repository-structure)
- [Final Project: Arabic Sign Language Recognition (ArASL)](#-final-project-arabic-sign-language-recognition-arasl)
  - [Dataset & HOG Features](#dataset--hog-features)
  - [Model Comparison](#model-comparison)
  - [Web Interface & Live Predictions](#web-interface--live-predictions)
- [Course Sections](#-course-sections)
  - [1. Gender Recognition (Computer Vision)](#-1-gender-recognition-computer-vision)
  - [2. Audio Recognition (Quran Reciter Classification)](#-2-audio-recognition-quran-reciter-classification)
- [Pre-trained Models (v1.0 Release)](#-pre-trained-models-v10-release)
- [Getting Started](#️-getting-started)
- [Datasets](#-datasets)
- [Contributing](#-contributing)
- [License](#-license)

---

## 📁 Repository Structure

```text
Pattern-Recognition-Course/
├── project-arasl/                      # Final Project: Arabic Sign Language Recognition
│   ├── app_svm.py                      # Flask app using SVM (RBF, C=10) — 96.74% accuracy
│   ├── app_knn.py                      # Flask app using k-NN (k=5, Euclidean) — 96.01% accuracy
│   ├── app_randomforest.py             # Flask app using Random Forest (150 trees) — 94.21% accuracy
│   ├── templates/                      # HTML dashboards (index.html, index2.html, index3.html)
│   ├── static/                         # CSS styling (style.css)
│   ├── sample_data/                    # 96 sample images (3 per class across all 32 ArASL letters)
│   ├── test_data/                      # 5 test images (3 in-domain + 2 internet photos)
│   └── requirements.txt                # Dependencies for running the Flask apps
├── sections/
│   ├── gender-recognition/             # Face Gender Classification labs
│   │   ├── 00_gender_recognition_tutorial.ipynb
│   │   ├── 01_gender_recognition_optimized.ipynb
│   │   ├── 02_gender_recognition_optimized_v2.ipynb
│   │   ├── haarcascade_frontalface_default.xml
│   │   ├── models/                     # Lightweight scaler & tutorial model (.pkl)
│   │   └── requirements.txt
│   └── audio-recognition/              # Quran Reciter Audio Classification pipeline
│       ├── standalone_converter_splitter.py
│       ├── complete_dataset_pipeline.py
│       ├── ml_training_script.py
│       ├── model_prediction_script.py
│       ├── test_model_saving.py
│       └── requirements.txt
├── assets/                             # Figures & UI screenshots used in this README
├── scripts/
│   └── make_figures.py                 # Reproduces the charts & figures in assets/
├── requirements.txt                    # Combined dependencies
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
└── LICENSE
```

---

## 🤟 Final Project: Arabic Sign Language Recognition (ArASL)

An end-to-end **Arabic Sign Language (ArASL)** recognition system that classifies hand gesture images across **32 Arabic letters** using **Histogram of Oriented Gradients (HOG)** descriptors and classical Machine Learning classifiers, wrapped in an interactive **Flask** web dashboard.

<p align="center">
  <img src="assets/pipeline.png" alt="ArASL Recognition Pipeline" width="100%">
</p>

### Dataset & HOG Features

The models were trained on the **ArASL** dataset (**54,049** grayscale hand-sign images across **32** classes). Every image is converted to grayscale, resized to **64×64**, and transformed into a **1,764-dimensional HOG feature vector** (`orientations=9`, `pixels_per_cell=(8, 8)`, `cells_per_block=(2, 2)`, `block_norm="L2-Hys"`), capturing hand edges and contour shapes rather than raw pixel intensities.

<p align="center">
  <img src="assets/arasl_classes_grid.png" alt="The 32 classes of the ArASL dataset" width="95%">
</p>

<p align="center">
  <img src="assets/hog_visualization.png" alt="HOG feature visualization" width="90%">
</p>

### Model Comparison

We trained and compared three classifiers on an 80/20 train/test split (`random_state=42`):

| App Script | Classifier | Training Setup | Samples Processed | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|---|---|---|
| [`app_svm.py`](project-arasl/app_svm.py) | **SVM** (`RBF`, `C=10.0`, `gamma='scale'`) | Up to 1,200 images/class | 38,400 | **96.74%** | **96.78%** | **96.74%** | **96.75%** |
| [`app_knn.py`](project-arasl/app_knn.py) | **k-NN** (`k=5`, Euclidean distance) | Up to 1,000/class + horizontal flip | 64,000 | **96.01%** | **96.05%** | **96.01%** | **96.01%** |
| [`app_randomforest.py`](project-arasl/app_randomforest.py) | **Random Forest** (`n_estimators=150`) | Full dataset + horizontal flip | 108,098 | **94.21%** | **94.31%** | **94.21%** | **94.23%** |

<p align="center">
  <img src="assets/model_comparison.png" alt="SVM, k-NN and Random Forest Comparison" width="90%">
</p>

<details>
<summary>📊 View Confusion Matrices & Class Distribution</summary>

<p align="center">
  <img src="assets/svm_confusion_matrix.png" alt="SVM Confusion Matrix" width="48%">
  <img src="assets/knn_confusion_matrix.png" alt="k-NN Confusion Matrix" width="48%">
</p>
<p align="center">
  <img src="assets/rf_confusion_matrix.png" alt="Random Forest Confusion Matrix" width="48%">
  <img src="assets/svm_class_distribution.png" alt="SVM Training Class Distribution" width="48%">
</p>

</details>

### Web Interface & Live Predictions

Each model has its own Flask app (`http://127.0.0.1:5000`) displaying evaluation metrics, confusion matrix, class distribution, and a drag-and-drop translator returning the predicted Arabic sign and top-3 class probabilities.

<p align="center">
  <img src="assets/app_svm_home.png" alt="ArASL Flask Web UI" width="90%">
</p>

<p align="center">
  <img src="assets/prediction_demo.png" alt="SVM Top-3 Predictions on Test Images" width="85%">
</p>

> **Why do the last two images fail?** `AIN-test.jpg`, `Aleff-test.JPG`, and `DAL-test.JPG` match the ArASL studio background style and achieve **98.0%–99.4%** confidence. `alef.png` and `jeem.webp` are out-of-distribution photos downloaded from the internet with different backgrounds and lighting — a great real-world demonstration of domain shift when using raw HOG features without background segmentation.

<details>
<summary>🖥️ View Full Dashboard Screenshot</summary>
<p align="center">
  <img src="assets/app_svm_full.png" alt="Full ArASL SVM Dashboard" width="85%">
</p>
</details>

---

## 🧪 Course Sections

### 👤 1. Gender Recognition (Computer Vision)

Located in [`sections/gender-recognition/`](sections/gender-recognition/), progressing from a beginner tutorial to an optimized parallel pipeline with real-time webcam inference:

| File | Description |
|---|---|
| [`00_gender_recognition_tutorial.ipynb`](sections/gender-recognition/00_gender_recognition_tutorial.ipynb) | Step-by-step tutorial: HOG feature extraction, `StandardScaler`, training SVM (`RBF`), Random Forest & Gradient Boosting, `GridSearchCV` hyperparameter tuning, and batch evaluation |
| [`01_gender_recognition_optimized.ipynb`](sections/gender-recognition/01_gender_recognition_optimized.ipynb) | Optimized student version with configurable speed modes (`LEARNING`, `MEDIUM`, `FULL`), parallel/cached feature extraction, Haar Cascade face detection, and live webcam prediction |
| [`02_gender_recognition_optimized_v2.ipynb`](sections/gender-recognition/02_gender_recognition_optimized_v2.ipynb) | Refined optimized pipeline configured to pair with the high-accuracy pre-trained `modelSVC.pkl` and `models/feature_scaler2.pkl` |
| [`haarcascade_frontalface_default.xml`](sections/gender-recognition/haarcascade_frontalface_default.xml) | OpenCV Haar Cascade classifier for face localization |
| [`models/`](sections/gender-recognition/models/) | Lightweight saved artifacts (`modelG.pkl`, `feature_scaler.pkl`, `feature_scaler2.pkl`) |

---

### 🎙️ 2. Audio Recognition (Quran Reciter Classification)

Located in [`sections/audio-recognition/`](sections/audio-recognition/), providing a complete audio ML workflow for identifying Quran reciters from MP3 recordings:

| Script | Purpose |
|---|---|
| [`standalone_converter_splitter.py`](sections/audio-recognition/standalone_converter_splitter.py) | Standalone utility to convert MP3/M4A/FLAC to 16 kHz mono WAV, trim silence, split into overlapping 10s chunks, and organize into `train`/`val`/`test` splits |
| [`complete_dataset_pipeline.py`](sections/audio-recognition/complete_dataset_pipeline.py) | End-to-end pipeline from raw MP3 files to chunked WAVs, extracted audio features (MFCCs, spectral features), and dataset distribution plots |
| [`ml_training_script.py`](sections/audio-recognition/ml_training_script.py) | Trains and compares 8 ML models (Random Forest, SVM, Gradient Boosting, KNN, Logistic Regression, Decision Tree, Naive Bayes, MLP) |
| [`model_prediction_script.py`](sections/audio-recognition/model_prediction_script.py) | Loads trained model, `LabelEncoder`, and `StandardScaler` for single-file, batch, and test-set evaluation |
| [`test_model_saving.py`](sections/audio-recognition/test_model_saving.py) | Quick diagnostic script to verify `joblib` serialization and write permissions |

---

## 📦 Pre-trained Models (`v1.0` Release)

Because the trained `.pkl` and `.joblib` model files exceed GitHub's 100 MB per-file Git limit, we host all pre-trained models trained by **Amr & Karoline** in the **[`v1.0` GitHub Release](https://github.com/AmrBedir/Pattern-Recognition-Course/releases/tag/v1.0)**:

| Model File | Size | Target Location in Repo | Used By |
|---|---|---|---|
| `arasl_svm_model.pkl` | ~332.5 MB | `project-arasl/arasl_svm_model.pkl` | `project-arasl/app_svm.py` & `scripts/make_figures.py --svm` |
| `arasl_knn_model.joblib` | ~689.8 MB | `project-arasl/arasl_knn_model.joblib` | `project-arasl/app_knn.py` |
| `arasl_randomforest_model.joblib` | ~1.61 GB | `project-arasl/arasl_randomforest_model.joblib` | `project-arasl/app_randomforest.py` |
| `modelSVC.pkl` | ~420.6 MB | `sections/gender-recognition/modelSVC.pkl` | `02_gender_recognition_optimized_v2.ipynb` (with `models/feature_scaler2.pkl`) |

> If you prefer to retrain from scratch instead of downloading the release models, simply place the dataset (`ArASL_Database/` inside `project-arasl/` or `archive/` inside `sections/gender-recognition/`) and run the script or notebook — it will train and save the model automatically.

---

## ⚙️ Getting Started

**1. Clone the repository**

```bash
git clone https://github.com/AmrBedir/Pattern-Recognition-Course.git
cd Pattern-Recognition-Course
```

**2. Create a virtual environment & install dependencies**

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r project-arasl/requirements.txt
```

*(For audio recognition scripts, install `pip install -r sections/audio-recognition/requirements.txt`; for gender recognition notebooks, install `pip install -r sections/gender-recognition/requirements.txt`.)*

**3. Run the Arabic Sign Language Web App**

Download `arasl_svm_model.pkl` (or the k-NN / Random Forest model) from the [`v1.0` Release](https://github.com/AmrBedir/Pattern-Recognition-Course/releases/tag/v1.0) into `project-arasl/`, then run:

```bash
cd project-arasl
python app_svm.py
# Or: python app_knn.py
# Or: python app_randomforest.py
```

Open **`http://127.0.0.1:5000`** in your browser and test with images from `project-arasl/test_data/` or `project-arasl/sample_data/`.

**4. Regenerate README Figures (Optional)**

```bash
python scripts/make_figures.py
# Include the live SVM prediction demo figure:
python scripts/make_figures.py --svm project-arasl/arasl_svm_model.pkl
```

---

## 📚 Datasets

| Dataset | Used In | Source |
|---|---|---|
| **ArASL (Arabic Sign Language)** (54,049 images, 32 classes) | `project-arasl/` | [Mendeley Data — ArASL](https://data.mendeley.com/datasets/y7pckrw6z2/1) (96 sample images included in `project-arasl/sample_data/`) |
| **Gender Recognition Dataset** (`Train` / `Validation` / `Test`) | `sections/gender-recognition/` | [Kaggle — Gender Recognition Dataset](https://www.kaggle.com/datasets/rashikrahmanpritom/gender-recognition-dataset) |
| **Quran Reciter Audio** | `sections/audio-recognition/` | Custom MP3 recordings prepared via `standalone_converter_splitter.py` |

Datasets belong to their respective authors and are referenced strictly for educational use.

---

## 🤝 Contributing

Found a bug, a clearer explanation, or a better feature/hyperparameter setup? Contributions from fellow students are always welcome — check out [CONTRIBUTING.md](CONTRIBUTING.md).

If this repository helped you in your studies or project, give it a ⭐ so more students can find it!

## 📄 License

This project is released under the [MIT License](LICENSE). Datasets retain their original licenses.

---

<p align="center">
  Made with 💙 by <a href="https://github.com/AmrBedir">Amr Bedir Taher</a> &amp; Karoline Rushdy Makary — for every student who comes after.
</p>
