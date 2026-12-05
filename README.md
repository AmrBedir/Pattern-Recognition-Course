<p align="center">
  <img src="assets/banner.png" alt="Pattern Recognition Course" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Flask-Web%20App-000000?logo=flask&logoColor=white" alt="Flask">
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/OpenCV-Vision-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
  <img src="https://img.shields.io/github/license/AmrBedir/Pattern-Recognition-Course?color=1baf7a" alt="License">
</p>

# Pattern Recognition Course 👁️🎙️🤖

This repository brings together everything we built for our **4th-year Pattern Recognition** college course — the **Arabic Sign Language (ArASL) Recognition** final project (built jointly by **Amr Bedir Taher** and **Karoline Rushdy Makary**), along with the **Gender Recognition** and **Quran Reciter Audio Recognition** section labs, cleaned up and organized in one place.

We're sharing this openly so fellow students taking the course after us can explore real end-to-end Pattern Recognition pipelines (classical computer vision with HOG features, audio MFCC classification, and Flask deployment), train every model locally from scratch, and build on top of our work. 💙

<div dir="rtl">

### 🤍 كلمة قبل ما تبدأ

الريبو دي بتجمع شغلنا في مادة **Pattern Recognition** في **سنة رابعة** في الكلية: مشروع المادة النهائي للتعرف على **لغة الإشارة العربية (ArASL)** — واللي اشتغلنا عليه ودرّبنا موديلاته سوا أنا وزميلتي **كارولين رشدي مكاري** — بالإضافة لسكاشن **التعرف على الجنس من ملامح الوجه (Gender Recognition)** و**تصنيف قراء القرآن الكريم من الصوت (Audio Recognition)**.

نشرنا الشغل ده **كمساهمة منّا لزمايلنا الطلبة** وأي حد هياخد المادة بعدنا، عشان يلاقي مرجع عملي ومرتب يقدر يدرّب منه الموديلات بنفسه خطوة بخطوة، ويتعلّم استخراج الميزات وتقييم الموديلات وبناء واجهة ويب.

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
- [Datasets](#-datasets)
- [Getting Started & How to Train Everything Yourself](#️-getting-started--how-to-train-everything-yourself)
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
| [`02_gender_recognition_optimized_v2.ipynb`](sections/gender-recognition/02_gender_recognition_optimized_v2.ipynb) | Refined version of the optimized pipeline (cleaner config, `Your Path` placeholders, extra classifiers to try) |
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

## 📚 Datasets

The full datasets and large trained model binaries (`.pkl` / `.joblib`) are excluded from Git so the repository stays lightweight (**~3.8 MB**). Download the datasets below and place them in the exact folders shown — every script and notebook trains and saves its model automatically on the first run.

| Dataset | Size / Scope | Used In | Download Link | Target Local Path |
|---|---|---|---|---|
| **ArASL (Arabic Sign Language)** | 54,049 images · 32 classes (~58 MB) | `project-arasl/` | [Mendeley Data — ArASL (ArSL2018)](https://data.mendeley.com/datasets/y7pckrw6z2/1) *(or [Kaggle mirrors](https://www.kaggle.com/search?q=Arabic+Sign+Language+ArASL))* | `project-arasl/ArASL_Database/<class_name>/` |
| **Gender Recognition Dataset** | `Train` / `Validation` / `Test` splits (~220 MB) | `sections/gender-recognition/` | [Kaggle — Gender Recognition Dataset](https://www.kaggle.com/datasets/rashikrahmanpritom/gender-recognition-dataset) | `sections/gender-recognition/archive/` |
| **Quran Reciter Audio** | Custom MP3 recordings per reciter | `sections/audio-recognition/` | Prepare your own MP3 recitations (e.g. [MP3Quran](https://mp3quran.net/)) | Pass file paths in `complete_dataset_pipeline.py` |

> **Note:** A lightweight preview (`project-arasl/sample_data/` with 96 images, 3 per class) and small tutorial scaler/model files (`sections/gender-recognition/models/`) are already included in the repository. Datasets belong to their respective authors and are referenced strictly for educational use.

### 📖 Citing the ArASL dataset

The ArASL dataset (and the 96 sample images in `project-arasl/sample_data/`) is published under the [Creative Commons Attribution 4.0 (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license. If you use it, please cite the original authors:

> G. Latif, N. Mohammad, J. Alghazo, R. AlKhalaf, and R. AlKhalaf, "ArASL: Arabic Alphabets Sign Language Dataset," *Data in Brief*, vol. 23, p. 103777, 2019. doi: [10.1016/j.dib.2019.103777](https://doi.org/10.1016/j.dib.2019.103777)
>
> Dataset: [doi:10.17632/y7pckrw6z2.1](https://doi.org/10.17632/y7pckrw6z2.1) (Mendeley Data)

<details>
<summary>BibTeX</summary>

```bibtex
@article{latif2019arasl,
  title   = {ArASL: Arabic Alphabets Sign Language Dataset},
  author  = {Latif, Ghazanfar and Mohammad, Nazeeruddin and Alghazo, Jaafar and AlKhalaf, Roaa and AlKhalaf, Rawan},
  journal = {Data in Brief},
  volume  = {23},
  pages   = {103777},
  year    = {2019},
  doi     = {10.1016/j.dib.2019.103777}
}
```

</details>

---

## ⚙️ Getting Started & How to Train Everything Yourself

### Step 1: Clone & Install Dependencies

```bash
git clone https://github.com/AmrBedir/Pattern-Recognition-Course.git
cd Pattern-Recognition-Course

# Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate
```

Install the dependencies for the part you want to run (or `pip install -r requirements.txt` for all core packages):

```bash
# 1. ArASL Project
pip install -r project-arasl/requirements.txt

# 2. Gender Recognition Notebooks
pip install -r sections/gender-recognition/requirements.txt

# 3. Audio Recognition Pipeline
pip install -r sections/audio-recognition/requirements.txt
```

---

### Step 2: Train & Run the ArASL Sign Language Project (`project-arasl/`)

1. Download the **ArASL** dataset from [Mendeley Data](https://data.mendeley.com/datasets/y7pckrw6z2/1) and extract the 32 class folders (`ain`, `al`, `aleff`, ..., `zay`) into **`project-arasl/ArASL_Database/`**:
   ```text
   project-arasl/
   └── ArASL_Database/
       ├── ain/
       ├── al/
       ├── aleff/
       └── ... (32 folders total)
   ```
2. Run any of the three Flask apps from inside `project-arasl/`:
   ```bash
   cd project-arasl

   # Best accuracy (96.74%) — SVM (RBF, C=10)
   python app_svm.py

   # Or k-NN (k=5, 96.01%)
   python app_knn.py

   # Or Random Forest (150 trees, 94.21%)
   python app_randomforest.py
   ```
3. **What happens automatically on the first run:**
   - The script checks for a saved model file (`arasl_svm_model.pkl`, `arasl_knn_model.joblib`, or `arasl_randomforest_model.joblib`).
   - When it doesn't exist yet, it reads `ArASL_Database/`, extracts 1,764-dim HOG features, runs an 80/20 split, trains and evaluates the classifier, generates the confusion matrix & distribution charts, and **saves the trained model to disk** so subsequent launches load in seconds!
4. Open **`http://127.0.0.1:5000`** in your browser and test with images from `project-arasl/test_data/` or `project-arasl/sample_data/`.
   *(In `app_svm.py`, visiting `/force_retrain` deletes the cached model and retrains from scratch.)*

---

### Step 3: Train Gender Recognition (`sections/gender-recognition/`)

1. Download the [Gender Recognition Dataset](https://www.kaggle.com/datasets/rashikrahmanpritom/gender-recognition-dataset) from Kaggle and extract it into **`sections/gender-recognition/archive/`** so it contains `Train/Train/`, `Validation/Validation/`, and `Test/Test/`.
2. Open any notebook in Jupyter / VS Code / Google Colab:
   - [`00_gender_recognition_tutorial.ipynb`](sections/gender-recognition/00_gender_recognition_tutorial.ipynb) — start here if you want to learn step by step (remember to set `DATASET_PATH = r'archive'`).
   - [`01_gender_recognition_optimized.ipynb`](sections/gender-recognition/01_gender_recognition_optimized.ipynb) or [`02_gender_recognition_optimized_v2.ipynb`](sections/gender-recognition/02_gender_recognition_optimized_v2.ipynb) — faster parallel & cached HOG extraction.
3. Choose your speed `MODE` in Step 3 of the optimized notebook:
   - `'LEARNING'` (500 images/class, ~2–3 min, ~87% accuracy)
   - `'MEDIUM'` (2,000 images/class, ~8–10 min, ~91% accuracy)
   - `'FULL'` (all images, ~10–15 min, ~93% accuracy)
4. Run all cells — the notebook trains **SVM (RBF)** and **Gradient Boosting** (and optionally Random Forest / k-NN), compares them, saves the best model + `StandardScaler` as `gender_classifier.pkl` and `scaler.pkl`, and the testing cells then load those two files so you can test on images or live webcam using `haarcascade_frontalface_default.xml`.

> ⏱️ **Training time depends on the model and dataset size.** The SVM (with `probability=True`) and the Random Forest on the full datasets can take a long time on a laptop. Start with a smaller sample (`LEARNING` mode in the notebooks, or fewer images per class in the apps) while you experiment.

---

### Step 4: Train Quran Reciter Audio Recognition (`sections/audio-recognition/`)

1. Gather MP3 recordings for each reciter you want to classify (e.g., 3+ reciters) and update `reciter_files` inside [`complete_dataset_pipeline.py`](sections/audio-recognition/complete_dataset_pipeline.py):
   ```python
   reciter_files = {
       'Reciter_1': 'path/to/reciter1.mp3',
       'Reciter_2': 'path/to/reciter2.mp3',
       'Reciter_3': 'path/to/reciter3.mp3',
   }
   ```
2. **Build the dataset & extract features** (converts MP3 → 16 kHz mono WAV, splits into 10-second chunks, extracts MFCC & spectral features into `quran_reciter_dataset/`):
   ```bash
   cd sections/audio-recognition
   python complete_dataset_pipeline.py
   ```
   *(Or use `python standalone_converter_splitter.py` if you only want to convert/split audio files interactively.)*
3. **Train & compare 8 ML models** (saves the best model, `label_encoder.pkl`, and `scaler.pkl` to `training_results/models/`):
   ```bash
   python ml_training_script.py
   ```
4. **Run predictions on new audio files:**
   ```bash
   python model_prediction_script.py
   ```

---

### Step 5: Regenerate README Figures (Optional)

```bash
python scripts/make_figures.py
# Include the live SVM prediction demo once arasl_svm_model.pkl is trained:
python scripts/make_figures.py --svm project-arasl/arasl_svm_model.pkl
```

<div dir="rtl">

### 💡 ملخص سريع للتدريب والتشغيل بالعربي

1. **مشروع لغة الإشارة (ArASL):** حمّل داتاسيت ArASL من Mendeley وفكها جوه `project-arasl/ArASL_Database/`، وبعدها شغّل `python app_svm.py` (أو `app_knn.py` / `app_randomforest.py`). السكريبت هيدرّب الموديل ويحفظه تلقائيًا في أول مرة ويفتحلك الواجهة على `http://127.0.0.1:5000`.
2. **تحديد الجنس (Gender Recognition):** حمّل الداتاسيت من Kaggle وفكها جوه `sections/gender-recognition/archive/`، واختار `MODE` (`LEARNING` أو `MEDIUM` أو `FULL`) وشغّل النوتبوك.
3. **التعرف على القراء (Audio Recognition):** حط ملفات الـ MP3 في `complete_dataset_pipeline.py` وشغّله لتجهيز الداتاسيت والميزات، وبعدها `ml_training_script.py` لتدريب ومقارنة 8 موديلات، وبعدها `model_prediction_script.py` للاختبار.

</div>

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
