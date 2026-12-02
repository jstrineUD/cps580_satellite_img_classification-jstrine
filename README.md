# Satellite Image Classification Using ConvNeXt

CPS 580 — Artificial Intelligence Final Project

## Overview

This project investigates the classification performance and computational efficiency of ConvNeXt using satellite imagery from the EuroSAT RGB dataset.

The project explores two primary objectives:

- Improve computational efficiency by optimizing input image resolution and training batch size.
- Improve classification performance through image preprocessing and data augmentation.

All experiments utilize a pretrained ConvNeXt-Tiny model without modifying its underlying architecture.

### Key Findings

- Achieved a 63.77% reduction in training time through input resolution and batch size optimization.
- Achieved a 2.76× training speedup with a classification accuracy reduction of only 0.1667 percentage points.
- Achieved 98.9877% validation accuracy using combined Gaussian denoising and CLAHE.
- Reduced classification errors by 14.58% compared with the preprocessing control.
- Maintained the original model parameter count of 27,827,818.

## Dataset

The EuroSAT RGB dataset contains 27,000 satellite images across 10 land-use and land-cover classifications. Each original image has a resolution of 64 × 64 pixels.

Dataset repository: https://github.com/phelber/EuroSAT

### Classification Categories

- AnnualCrop
- Forest
- HerbaceousVegetation
- Highway
- Industrial
- Pasture
- PermanentCrop
- Residential
- River
- SeaLake

### Dataset Splitting

| Experiment Group | Training | Validation | Testing |
|---|---:|---:|---:|
| Baseline and efficiency | 80% | — | 20% |
| Preprocessing | 70% | 15% | 15% |

The baseline and efficiency experiments use a stratified 80/20 split containing 21,600 training images and 5,400 evaluation images.

The preprocessing experiments use a shared stratified split containing:

- 18,900 training images.
- 4,050 validation images.
- 4,050 reserved testing images.

The preprocessing split is stored in `data/processed/splits.json`. All preprocessing experiments reference this file to ensure consistent image assignments across the original and processed datasets.

The shared split manifest is included in the repository and should not be regenerated.

Baseline and preprocessing results should be compared within their respective experimental groups because they utilize different dataset splits.

## Repository Structure

```text
.
├── baseline_colab.ipynb
├── preprocessing.ipynb
├── preprocessing_experiments.ipynb
├── visualization.ipynb
├── package_project.py
├── requirements.txt
├── README.md
├── AGENTS.md
├── .gitignore
├── data/
│   ├── EuroSAT_RGB/
│   └── processed/
│       ├── splits.json
│       ├── clahe_1_4x4/
│       ├── clahe_2_4x4/
│       ├── sharpen_1/
│       ├── denoise_3x3_05/
│       └── combined_denoise_clahe/
├── runs/
└── report_figures/
```

The original dataset, generated processed datasets, model weights, virtual environments, generated report figures, and project ZIP archives are excluded from version control.

The shared split manifest, experiment metrics, and historical experiment figures are included in the repository.

## Dependencies

The project utilizes the following Python libraries:

- PyTorch
- Torchvision
- PyTorch Image Models (timm)
- NumPy
- OpenCV
- Pillow
- scikit-learn
- Matplotlib
- Pandas
- Seaborn

Dependencies are listed in `requirements.txt`.

A CUDA-compatible GPU is recommended for training.

## Local Environment Setup

### 1. Obtain the Repository

Clone the repository or download and extract the repository ZIP archive.

Open a terminal in the project root.

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

Install a CUDA-compatible version of PyTorch and Torchvision appropriate for your hardware using the instructions at https://pytorch.org/get-started/locally/.

Install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install jupyterlab
```

Verify CUDA availability:

```python
import torch

print(torch.__version__)
print(torch.cuda.is_available())

if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
```

### 4. Obtain the Dataset

Download the EuroSAT RGB dataset from the official dataset repository.

Extract the dataset into:

```text
data/EuroSAT_RGB/
```

The dataset directory should contain the 10 classification directories directly:

```text
data/EuroSAT_RGB/
├── AnnualCrop/
├── Forest/
├── HerbaceousVegetation/
├── Highway/
├── Industrial/
├── Pasture/
├── PermanentCrop/
├── Residential/
├── River/
└── SeaLake/
```

The repository already contains the shared preprocessing split manifest:

```text
data/processed/splits.json
```

### 5. Launch JupyterLab

From the project root, execute:

```bash
python -m jupyterlab
```

The notebooks use the current working directory as the local project root. Launching JupyterLab from the project root ensures that relative paths resolve correctly.

## Packaging the Project

The repository includes `package_project.py`, a utility script that creates a portable ZIP archive containing the project source files, shared split manifest, and historical experiment results.

Run the following command from the project root:

```bash
python package_project.py
```

The script generates:

```text
project6.zip
```

The archive includes:

- All four project notebooks.
- README.md.
- AGENTS.md.
- requirements.txt.
- .gitignore.
- The shared `splits.json` manifest.
- Historical experiment metrics.
- Training history files, where available.
- Training convergence and confusion matrix PDFs.

The archive excludes:

- Original EuroSAT images.
- Generated processed images.
- Trained model weights.
- Virtual environments.
- IDE configuration files.
- Generated report figures.
- Existing ZIP archives.

The script verifies archive integrity and reports the number of included files, experiment records, and final archive size.

The project files are stored directly at the archive root, avoiding unnecessary nested project directories.

Running the script again overwrites the existing `project6.zip` without modifying the project source files.

The packaging script itself should be retained in the submitted repository, even though it is not required inside the generated execution archive.

## Google Colab Setup

The notebooks include environment-specific configuration intended to support execution in Google Colab.

The reported experiments and integrated notebooks were exercised locally. The final Colab configuration has not been execution-tested.

### 1. Package and Upload the Project

Generate the project archive:

```bash
python package_project.py
```

Upload the generated project archive and the original EuroSAT RGB dataset archive to Google Drive.

The expected Google Drive structure is:

```text
MyDrive/
├── project6.zip
└── EuroSAT_RGB.zip
```

The dataset archive should contain the `EuroSAT_RGB` directory with its 10 classification directories.

### 2. Create a Colab Notebook

Navigate to https://colab.research.google.com/.

Create a new notebook named `setup_colab.ipynb`.

Enable GPU acceleration through:

Runtime → Change runtime type → GPU

### 3. Mount Google Drive

Execute the following cell:

```python
from google.colab import drive
from pathlib import Path
import zipfile

drive.mount("/content/drive")

DRIVE_ROOT = Path("/content/drive/MyDrive")
PROJECT_ROOT = Path("/content/project6")
DATA_DIR = Path("/content/EuroSAT_RGB")
```

### 4. Extract the Project

```python
PROJECT_ROOT.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(
    DRIVE_ROOT / "project6.zip"
) as archive:
    archive.extractall(PROJECT_ROOT)

%cd /content/project6

!ls -la
```

Verify that the four notebooks, requirements file, `data` directory, and `runs` directory are directly inside `/content/project6/`.

If using a GitHub-generated archive instead of the packaging script, account for any additional enclosing directory.

### 5. Install Dependencies

```python
%pip install -q timm opencv-python-headless scikit-learn matplotlib numpy pandas seaborn Pillow
```

Colab's existing CUDA-compatible PyTorch and Torchvision installations should be preserved unless a compatibility issue requires changing them.

### 6. Extract the Original Dataset

```python
if not DATA_DIR.exists():
    with zipfile.ZipFile(
        DRIVE_ROOT / "EuroSAT_RGB.zip"
    ) as archive:
        archive.extractall("/content")

print("Dataset exists:", DATA_DIR.is_dir())
```

### 7. Verify the Environment

```python
import torch
import torchvision
import timm

SPLITS_PATH = PROJECT_ROOT / "data/processed/splits.json"
RUNS_DIR = PROJECT_ROOT / "runs"

assert PROJECT_ROOT.is_dir()
assert DATA_DIR.is_dir()
assert SPLITS_PATH.is_file()
assert RUNS_DIR.is_dir()

print("Project:", PROJECT_ROOT)
print("Dataset:", DATA_DIR)
print("Split manifest:", SPLITS_PATH)
print("Historical results:", RUNS_DIR)

print("\nPyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("timm:", timm.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print(
    "\nHistorical experiment records:",
    len(list(RUNS_DIR.rglob("metrics.json")))
)
```

The project should contain 14 full experimental results. Additional smoke test records may also be present.

### 8. Colab Directory Configuration

| Resource | Location |
|---|---|
| Project source | `/content/project6/` |
| Original dataset | `/content/EuroSAT_RGB/` |
| Processed datasets | `/content/processed/` |
| Shared split manifest | `/content/project6/data/processed/splits.json` |
| Historical experiment results | `/content/project6/runs/` |
| Newly generated experiment results | `/content/drive/MyDrive/cps580/project6/runs/` |
| Generated report figures | `/content/drive/MyDrive/cps580/project6/report_figures/` |

The training notebooks save newly generated experiment results to Google Drive when `SAVE_TO_DRIVE` is enabled.

The visualization notebook reads the historical experiment results included in the project archive. This prevents newly generated Colab results from unintentionally replacing the reported experimental measurements.

### 9. Execute the Project Notebooks

The notebooks can be executed individually in Colab, provided the required project files and datasets are available in their runtime.

Alternatively, the notebook files can be executed from the setup notebook using IPython's `%run` command.

For example:

```python
%run /content/project6/baseline_colab.ipynb
```

To generate processed datasets and execute a preprocessing experiment within the same runtime:

```python
%run /content/project6/preprocessing.ipynb
%run /content/project6/preprocessing_experiments.ipynb
```

To generate report figures:

```python
%run /content/project6/visualization.ipynb
```

Configure the desired experiment and smoke test settings in each notebook before executing it.

This programmatic execution workflow is provided as a proposed Colab workflow and has not been verified against a live Colab runtime.

### Colab Runtime Considerations

Colab runtime storage is temporary. Files stored under `/content/` may be deleted when the runtime disconnects or resets.

Opening separate notebooks does not guarantee that they share the same runtime.

If a new runtime is created, repeat the setup instructions and regenerate or restore any required processed datasets.

Files saved to Google Drive persist between runtime sessions.

## Notebook Execution Order

### 1. baseline_colab.ipynb

Trains and evaluates the baseline ConvNeXt-Tiny model while investigating the effects of input resolution and batch size on computational efficiency.

Select the desired experiment using the `EXPERIMENT` variable in the configuration cell.

| Experiment | Input Resolution | Batch Size |
|---|---:|---:|
| baseline_original | 224 × 224 | 64 |
| baseline | 224 × 224 | 16 |
| baseline_batch_size32 | 224 × 224 | 32 |
| baseline_batch_size32_img_size128 | 128 × 128 | 32 |
| baseline_img_size128 | 128 × 128 | 16 |
| baseline_img_size64 | 64 × 64 | 16 |

The `baseline_original` configuration preserves the original project's batch size of 64. It is not included in the reported experimental results.

The reported baseline uses a batch size of 16.

### 2. preprocessing.ipynb

Generates and validates preprocessed versions of the EuroSAT dataset.

The implemented preprocessing techniques include:

- Contrast Limited Adaptive Histogram Equalization (CLAHE).
- Image sharpening using unsharp masking.
- Gaussian denoising.
- Combined Gaussian denoising and CLAHE.

| Dataset Directory | Configuration |
|---|---|
| clahe_2_4x4 | CLAHE, clip limit 2.0, 4 × 4 tile grid |
| clahe_1_4x4 | CLAHE, clip limit 1.0, 4 × 4 tile grid |
| sharpen_1 | Unsharp masking, amount 1.0, sigma 1.0 |
| denoise_3x3_05 | Gaussian blur, 3 × 3 kernel, sigma 0.5 |
| combined_denoise_clahe | Gaussian denoising followed by CLAHE, clip limit 1.0 |

CLAHE is applied to the luminance channel in LAB color space to improve local contrast.

Each processed dataset contains 27,000 images and preserves the original class structure and image identities.

Running the complete notebook generates 135,000 processed PNG images.

The notebook also performs dataset integrity checks, class distribution analysis, split verification, and visual comparisons.

If processed datasets already exist, generation cells may be skipped provided the corresponding dataset directory variables are initialized.

### 3. preprocessing_experiments.ipynb

Evaluates the effects of image preprocessing and rotation augmentation on ConvNeXt classification performance.

All preprocessing experiments use an input resolution of 128 × 128 and a batch size of 32.

| Experiment | Preprocessing | Rotation |
|---|---|---|
| preprocessing_control | None | No |
| preprocessing_clahe_2_4x4 | CLAHE 2.0 | No |
| preprocessing_clahe_1_4x4 | CLAHE 1.0 | No |
| preprocessing_sharpen_1 | Sharpening | No |
| preprocessing_denoise_3x3_05 | Denoising | No |
| preprocessing_rotation | None | Yes |
| preprocessing_combined | Denoising + CLAHE | Yes |
| preprocessing_denoise_rotation | Denoising | Yes |
| preprocessing_denoise_clahe | Denoising + CLAHE | No |

Select the desired experiment using the `EXPERIMENT` variable.

Run `preprocessing.ipynb` before executing experiments that require processed imagery.

The original images and processed images are matched using their relative paths without file extensions. This allows all preprocessing experiments to utilize the same split manifest despite differences between JPEG and PNG file formats.

### 4. visualization.ipynb

Loads saved experiment metrics and generates comparative visualizations and statistical summaries.

The notebook generates:

- Training time comparisons.
- Classification accuracy comparisons.
- Accuracy versus training time comparisons.
- Precision, recall, and macro F1-score comparisons.
- Classification error comparisons.
- Per-class F1-score heatmaps.
- Per-class performance improvements.
- Confusion matrices.
- Preprocessing image comparisons.
- Training convergence curves.
- CSV summaries.

The historical experimental results included in the repository allow most visualizations to be generated without retraining any models.

The preprocessing image comparison requires access to both the original and processed datasets. This cell may be skipped if the datasets are unavailable.

## Model Configuration

| Parameter | Value |
|---|---|
| Architecture | ConvNeXt-Tiny |
| Model identifier | convnext_tiny.fb_in1k |
| Pretrained weights | ImageNet-1K |
| Model parameters | 27,827,818 |
| Number of classes | 10 |
| Training epochs | 10 |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.05 |
| Learning rate scheduler | Cosine annealing |
| Loss function | Cross-entropy |
| Random seed | 42 |
| Mixed precision | Enabled with CUDA |
| Image normalization | ImageNet mean and standard deviation |
| Image resizing | Bilinear interpolation |

Standard training augmentation includes random horizontal and vertical flips.

Selected preprocessing experiments additionally utilize random 90-degree rotations.

Random augmentation is applied exclusively during training.

## Smoke Testing

Both training notebooks support smoke testing through their configuration dictionaries.

```python
SMOKE_TEST=True
```

Smoke testing limits training to one epoch and three training batches. Evaluation is also limited to three batches.

This allows users to verify dataset loading, model initialization, training, evaluation, and result generation without completing a full experiment.

To execute a complete experiment, change the configuration to:

```python
SMOKE_TEST=False
```

Smoke test results are saved separately using the `_smoke` suffix and are excluded from the full experimental comparisons.

## Reproducing the Experimental Results

To reproduce the reported experiments:

1. Configure the local or Colab environment.
2. Obtain and extract the original EuroSAT RGB dataset.
3. Verify that the shared split manifest exists.
4. Execute each of the five reported efficiency configurations using `baseline_colab.ipynb`.
5. Execute `preprocessing.ipynb` to generate the processed datasets.
6. Execute each of the nine preprocessing configurations using `preprocessing_experiments.ipynb`.
7. Execute `visualization.ipynb` to generate the comparative figures and statistical summaries.

Disable smoke testing when reproducing full experiments.

Running a full experiment using an existing experiment name may overwrite its previous results in the selected output directory. Preserve historical results before rerunning experiments.

Exact numerical reproducibility is not guaranteed across different hardware, software versions, or nondeterministic GPU operations.

## Experiment Outputs

Each completed experiment using the integrated training notebooks generates:

```text
runs/<experiment_name>/
├── metrics.json
├── history.json
├── model.pt
├── curves.pdf
└── confusion_matrix.pdf
```

| File | Description |
|---|---|
| metrics.json | Experiment configuration, evaluation metrics, training time, model parameters, per-class metrics, and confusion matrix |
| history.json | Numerical training and evaluation history |
| model.pt | Trained model weights |
| curves.pdf | Training and evaluation convergence curves |
| confusion_matrix.pdf | Classification confusion matrix |

Historical experiments may not contain `history.json` because numerical training history was added during project integration.

Model weights are generated during training but excluded from version control and the portable project archive due to their size.

## Experimental Results

### Computational Efficiency

| Input Resolution | Batch Size | Accuracy | Macro F1 | Training Time |
|---|---:|---:|---:|---:|
| 224 × 224 | 16 | 98.963% | 98.940% | 11.13 min |
| 224 × 224 | 32 | 99.000% | 98.975% | 10.50 min |
| 128 × 128 | 32 | 98.796% | 98.765% | 4.03 min |
| 128 × 128 | 16 | 98.963% | 98.933% | 6.76 min |
| 64 × 64 | 16 | 98.759% | 98.729% | 6.31 min |

Reducing the input resolution from 224 × 224 to 128 × 128 and increasing the batch size from 16 to 32 substantially improved computational efficiency while maintaining comparable classification accuracy.

| Metric | Result |
|---|---:|
| Baseline accuracy | 98.9630% |
| Optimized accuracy | 98.7963% |
| Accuracy change | −0.1667 percentage points |
| Baseline training time | 11.13 min |
| Optimized training time | 4.03 min |
| Training time reduction | 63.77% |
| Training speedup | 2.76× |

The optimized configuration was selected for the subsequent preprocessing experiments.

The 128 × 128 configuration with a batch size of 16 also achieved the same observed accuracy as the baseline while reducing training time.

### Preprocessing Performance

| Preprocessing | Accuracy | Macro F1 | Classification Errors |
|---|---:|---:|---:|
| Control | 98.815% | 98.771% | 48 |
| CLAHE 2.0 | 98.815% | 98.791% | 48 |
| CLAHE 1.0 | 98.889% | 98.852% | 45 |
| Sharpening | 98.840% | 98.821% | 47 |
| Denoising | 98.988% | 98.946% | 41 |
| Rotation | 98.889% | 98.864% | 45 |
| Denoising + CLAHE + Rotation | 98.988% | 98.954% | 41 |
| Denoising + Rotation | 98.889% | 98.853% | 45 |
| Denoising + CLAHE | 98.988% | 98.955% | 41 |

Combined Gaussian denoising and CLAHE achieved the highest observed macro F1-score.

Three preprocessing configurations achieved the same highest observed accuracy.

| Metric | Result |
|---|---:|
| Control accuracy | 98.8148% |
| Optimized accuracy | 98.9877% |
| Accuracy improvement | +0.1728 percentage points |
| Macro F1 improvement | +0.1847 percentage points |
| Control classification errors | 48 |
| Optimized classification errors | 41 |
| Relative error reduction | 14.58% |

These results suggest that image preprocessing can provide modest classification improvements without modifying the underlying model architecture.

## Evaluation Metrics

The project utilizes the following evaluation metrics:

- Classification accuracy.
- Macro-averaged precision.
- Macro-averaged recall.
- Macro-averaged F1-score.
- Per-class classification performance.
- Confusion matrices.
- Total classification errors.
- Training time.
- Model parameter count.

Macro-averaged metrics assign equal importance to each classification category.

Historical preprocessing metrics may identify the evaluation sample count using the `n_test` field. These measurements were obtained from the validation partition rather than the reserved testing partition.

## Experimental Environment

The reported efficiency and preprocessing experiments were conducted using the following local environment:

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU |
| GPU memory | 8 GB |
| PyTorch | 2.14.1+cu130 |
| Torchvision | 0.29.1+cu130 |
| timm | 1.0.31 |
| CUDA build | 13.0 |
| Execution environment | JupyterLab |
| Operating system | Windows |

Training times may vary depending on hardware, software versions, and runtime configuration.

## Generated Visualizations

The visualization notebook exports figures in both PNG and PDF formats to `report_figures/`.

It also generates the following CSV summaries:

```text
report_figures/
├── efficiency_results.csv
├── preprocessing_results.csv
├── per_class_f1_results.csv
├── per_class_f1_improvements.csv
└── training_curves/
```

The generated figures and CSV summaries are intended for use in the accompanying project report.

## Verification Status

The following functionality was exercised locally:

- Baseline model training and evaluation.
- All five reported computational efficiency experiments.
- Generation and validation of the processed datasets.
- All nine reported preprocessing experiments.
- Integrated baseline training smoke test.
- Integrated preprocessing training smoke test.
- Historical experiment loading.
- Visualization and statistical summary generation.

The final environment-specific path adjustments were made after the integrated local tests. Google Colab execution was not independently verified.

All reported experimental measurements originate from completed local experiments.

## Experimental Limitations

- The experiments were conducted using a single random seed. Additional repeated trials are required to determine statistical significance.
- Baseline and preprocessing experiments utilize different dataset splits and should not be directly compared.
- The baseline evaluation partition was used during training to monitor performance rather than serving exclusively as an independent final test set.
- Preprocessing results are based on the validation partition. The reserved test partition has not been used for final preprocessing evaluation.
- The reserved preprocessing test partition may overlap with images previously evaluated during baseline experimentation.
- Reported training times exclude offline preprocessing and evaluation time.
- The observed preprocessing improvements are relatively small and may be influenced by training variability.
- The experiments investigate input resolution, batch size, preprocessing, and augmentation without modifying the ConvNeXt architecture.
- Google Colab compatibility is implemented at the configuration level but has not been execution-tested.

## Future Work

Potential extensions of this project include:

- Implementing a resolution-aware ConvNeXt stem to better preserve spatial information in low-resolution satellite imagery.
- Evaluating the optimized preprocessing configuration on an independent testing partition.
- Repeating experiments across multiple random seeds.
- Evaluating statistical significance and confidence intervals.
- Investigating additional preprocessing and augmentation techniques.
- Comparing the optimized model against alternative image classification architectures.

## Conclusion

The experimental results demonstrate that ConvNeXt-Tiny can achieve high classification accuracy on the EuroSAT RGB dataset while benefiting from computational efficiency improvements.

Adjusting input resolution and batch size reduced measured training time by 63.77%, with a relatively small reduction in classification accuracy.

Combined Gaussian denoising and CLAHE produced the highest observed macro F1-score and reduced validation classification errors by 14.58% compared with the preprocessing control.

These findings suggest that training configuration optimization and image preprocessing are promising approaches for improving satellite image classification efficiency and performance without increasing model complexity.

## References

- ConvNeXt: A ConvNet for the 2020s — https://arxiv.org/abs/2201.03545
- ConvNeXt Repository — https://github.com/facebookresearch/ConvNeXt
- EuroSAT Dataset — https://github.com/phelber/EuroSAT
- PyTorch — https://pytorch.org/
- PyTorch Image Models (timm) — https://github.com/huggingface/pytorch-image-models
- OpenCV — https://opencv.org/
- Google Colab — https://colab.research.google.com/