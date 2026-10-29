<div align="center">

# Breast Thermography CNN

### Transfer learning for thermal image classification.

A notebook-based study of Healthy vs Sick classification on the DMR dataset.<br>
From patient-folder ingestion to VGG16 training, evaluation curves, and prediction exports.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/Framework-TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![VGG16](https://img.shields.io/badge/Backbone-VGG16-7C3AED)
![License](https://img.shields.io/badge/License-Apache%202.0-0891B2)

[Explore the notebook](thermal-image-classification-pipeline-using-cnns.ipynb) · [Results](#recorded-results) · [Pipeline](#the-pipeline) · [Run it](#run-it-yourself)

</div>

---

## The project

How far can an ImageNet-pretrained CNN go on a small, imbalanced thermal-image dataset?

This project builds a binary classifier using breast thermography images from the **DMR (Database for Mastology Research)** dataset. A frozen VGG16 backbone extracts visual features, while a regularized classification head learns to distinguish the dataset's **Healthy** and **Sick** labels.

The notebook covers the full experiment: image loading, preprocessing, stratified image splits, class-weighted training, early stopping, threshold-based metrics, ranking curves, and CSV exports.

> **Research baseline.** The recorded results use image-level splits, which can share patients across train, validation, and test sets. They do not establish performance on unseen patients or clinical diagnostic accuracy.

## Recorded results

Results below come from the notebook's saved output for **one VGG16 run**, using an NVIDIA Tesla T4. Training was not rerun for this README.

| Metric | Train | Test |
| :--- | ---: | ---: |
| **AUROC** | **0.9702** | **0.8759** |
| Accuracy | 89.29% | 76.27% |
| F1 score | n/a | 0.8250 |
| Precision | n/a | 0.7857 |
| Recall: Healthy | n/a | 0.8684 |
| Recall: Sick | n/a | 0.5714 |

**How to read these numbers:** `Healthy = 1` is the positive class. The sigmoid score estimates the Healthy class, and predictions use a `0.5` threshold. F1, precision, and the notebook's printed sensitivity therefore refer to Healthy. Its printed specificity corresponds to recall for Sick.

The difference between the two class recalls is meaningful: the model identifies Healthy images more consistently than Sick images at this threshold. AUROC describes score ranking across thresholds; it does not remove the patient-overlap limitation.

## The pipeline

```mermaid
flowchart LR
    A[DMR patient folders] --> B[Static images or dynamic fallback]
    B --> C[RGB conversion and resize]
    C --> D[Pad to 640 x 640]
    D --> E[Stratified image splits]
    E --> F[Frozen VGG16 and classifier head]
    F --> G[Metrics and evaluation curves]
    G --> H[Prediction and history CSVs]
```

### 1. Load thermal images

The loader traverses Healthy and Sick patient directories, retaining patient IDs alongside image labels. It prefers static thermography images and falls back to dynamic frames when static images are unavailable. A custom loader handles patient `p247` using five named view prefixes.

The saved run reports **389 loaded images**. Its directory traversal covers **238 patient folders**, including folders that contribute no images. This is not a count of 238 patients represented in the final sample.

### 2. Prepare model inputs

- Convert JPEG images to RGB.
- Resize each image to **640 × 480**.
- Add 80 pixels of padding above and below to produce **640 × 640 × 3** inputs.
- Split images with label stratification and `random_state=42`.

The first split reserves 15% for testing. The second reserves 15% of the remaining data for validation:

| Partition | Images | Share of loaded images |
| :--- | ---: | ---: |
| Training | 280 | 72.0% |
| Validation | 50 | 12.9% |
| Test | 59 | 15.2% |

Patient IDs travel with the images, but they are **not used to enforce disjoint patient groups**. The notebook applies no active data augmentation or VGG16-specific `preprocess_input` transformation.

### 3. Train with transfer learning

```text
Input: 640 × 640 × 3
        │
VGG16 · ImageNet weights · frozen · no classification top
        │
GlobalAveragePooling2D
        │
Dense(128, ReLU) · L2 = 0.001
        │
Dropout(0.5)
        │
Dense(1, sigmoid) · L2 = 0.001
        │
Score for Healthy
```

| Training setting | Configuration |
| :--- | :--- |
| Optimizer | Adam with Keras defaults |
| Loss | Binary cross-entropy |
| Batch size | 32 |
| Maximum epochs | 200 |
| Early stopping | Validation loss, patience 20, restore best weights |
| Class imbalance | Balanced class weights computed from the final training labels |
| Backbone updates | Frozen; only the classifier head is trained |

MobileNetV2 is imported but not trained in the active experiment. SHAP exploration appears as commented code, not a completed explainability result.

### 4. Evaluate and export

The evaluation function produces:

| Output | What it shows |
| :--- | :--- |
| Confusion matrix | Test predictions by class |
| Loss and accuracy curves | Training and validation behavior across epochs |
| ROC curve and AUROC | Ranking performance across classification thresholds |
| Precision-recall curve | Precision and recall for the Healthy class |
| Cumulative-gain chart | Concentration of Healthy images among the highest scores |
| `vgg16_predictions.csv` | Test patient IDs, true labels, probability scores, and predicted labels |
| `vgg16_training_history.csv` | Per-epoch training and validation metrics |

Plots are available in the [saved notebook outputs](thermal-image-classification-pipeline-using-cnns.ipynb). CSVs are generated in the runtime's working directory when the experiment runs; they are not committed to this repository. The notebook does not export trained model weights.

## Run it yourself

### Dataset

Obtain the dataset through the [DMR project page](http://visual.ic.uff.br/dmi/) and follow its access and usage conditions. Images are not redistributed here.

The first notebook cell expects this Kaggle directory layout:

```text
/kaggle/input/dmr-data/
└── DMR - Database For Mastology Research - Visual Lab, UFF, Niterói, Brazil/
    ├── Healthy/
    │   └── <patient>/visit_01/images/thermography/...
    └── Sick/
        └── <patient>/visit_01/images/thermography/...
```

### Option A: Kaggle

1. Import [`thermal-image-classification-pipeline-using-cnns.ipynb`](thermal-image-classification-pipeline-using-cnns.ipynb) into Kaggle.
2. Attach your DMR dataset and update `healthy_base_directory` and `sick_base_directory` to match its mounted paths.
3. Enable a GPU. The saved run used a Tesla T4.
4. Enable internet access for the initial ImageNet-weight download, or make those weights available locally.
5. Run the notebook from top to bottom in a fresh session.

### Option B: Local Jupyter

The saved notebook records **Python 3.11.13**. Dependency versions are not pinned, so exact reproduction across environments is not guaranteed.

```bash
git clone https://github.com/Arnavsmayan/breast-thermography-cnn.git
cd breast-thermography-cnn
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install dependencies and launch Jupyter:

```bash
python -m pip install tensorflow scikit-learn numpy pillow tqdm pandas matplotlib seaborn jupyterlab
jupyter lab
```

Open the notebook, set the two dataset directories in the first cell, and run all cells. GPU support depends on your TensorFlow platform and installation. The full image array is loaded into memory; 640 × 640 inputs also make VGG16 computationally demanding.

## Experiment limits and next steps

The most useful next experiment is a **patient-disjoint split**, followed by reporting uncertainty across repeated runs. Before interpreting this baseline more broadly, address these implementation details:

- **Patient overlap.** Replace image-level random splitting with patient-grouped splitting and explicitly check that patient sets do not intersect.
- **Loader consistency.** Dynamic-frame prefix tracking is shared across patients. The exclusion list uses unprefixed IDs while the saved output shows `p`-prefixed folder names. Audit both behaviors before treating the loaded sample as a validated cohort.
- **Preprocessing.** Compare the current input handling with VGG16's intended preprocessing, then rerun evaluation.
- **Screening-oriented metrics.** If studying Sick-class detection, use the corresponding scores and labels consistently, select thresholds on validation data, and report both class recalls.
- **Reproducibility.** Pin dependencies and seed model initialization and training. The split seed alone does not make training deterministic.
- **Plot interpretation.** The precision-recall chart currently draws a 0.5 reference line; a prevalence baseline should use the positive-class proportion.

These are proposed improvements, not implemented features. The repository contains a single-dataset research experiment, with no external validation or clinical deployment evaluation.

## Repository

```text
.
├── thermal-image-classification-pipeline-using-cnns.ipynb
├── README.md
└── LICENSE
```

## License

Code is licensed under [Apache 2.0](LICENSE). Dataset access and usage remain subject to the dataset provider's terms.
