from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_FILE = PROJECT_ROOT / "project6.zip"

INCLUDE_FILES = [
    "baseline_colab.ipynb",
    "preprocessing.ipynb",
    "preprocessing_experiments.ipynb",
    "visualization.ipynb",
    "requirements.txt",
    "README.md",
    "AGENTS.md",
    ".gitignore",
    "data/processed/splits.json",
]

RUNS_DIR = PROJECT_ROOT / "runs"

ALLOWED_RUN_FILES = {
    "metrics.json",
    "history.json",
    "curves.pdf",
    "confusion_matrix.pdf",
}

files_to_include = []

# Collect required project files
for filename in INCLUDE_FILES:
    path = PROJECT_ROOT / filename

    if not path.is_file():
        raise FileNotFoundError(f"Required file missing: {path}")

    files_to_include.append(path)

# Collect saved experiment results
if not RUNS_DIR.is_dir():
    raise FileNotFoundError(f"Runs directory missing: {RUNS_DIR}")

for path in sorted(RUNS_DIR.rglob("*")):
    if path.is_file() and path.name in ALLOWED_RUN_FILES:
        files_to_include.append(path)

# Create ZIP archive
with ZipFile(OUTPUT_FILE, "w", ZIP_DEFLATED) as archive:
    for path in files_to_include:
        relative_path = path.relative_to(PROJECT_ROOT)

        archive.write(path, relative_path.as_posix())

        print(f"Added: {relative_path}")

# Verify archive
with ZipFile(OUTPUT_FILE, "r") as archive:
    if archive.testzip() is not None:
        raise RuntimeError("ZIP archive verification failed.")

    file_count = len(archive.namelist())

    experiment_count = sum(
        name.endswith("/metrics.json")
        for name in archive.namelist()
    )

size_mb = OUTPUT_FILE.stat().st_size / (1024 ** 2)

print("\n" + "=" * 50)
print("PROJECT PACKAGED SUCCESSFULLY")
print("=" * 50)
print(f"Output: {OUTPUT_FILE}")
print(f"Files included: {file_count}")
print(f"Experiment records: {experiment_count}")
print(f"Archive size: {size_mb:.2f} MB")