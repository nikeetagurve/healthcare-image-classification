"""Generate a reproducible inspection report for the brain tumor dataset."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/raw/brain_tumor_dataset"

CLASS_NAMES = {
    1: "Meningioma",
    2: "Glioma",
    3: "Pituitary Tumor",
}


def inspect_file(path):
    """Inspect one MATLAB v7.3 MRI file."""
    try:
        with h5py.File(path, "r") as handle:
            if "cjdata" not in handle:
                raise ValueError("Missing cjdata")

            sample = handle["cjdata"]

            for field in ("image", "label", "PID", "tumorMask"):
                if field not in sample:
                    raise ValueError(f"Missing field: {field}")

            image = np.asarray(sample["image"])
            label = int(np.asarray(sample["label"]).squeeze())
            pid = np.asarray(sample["PID"]).flatten()
            mask = np.asarray(sample["tumorMask"])

            if label not in CLASS_NAMES:
                raise ValueError(f"Invalid label: {label}")
            if image.ndim != 2 or image.size == 0:
                raise ValueError("Invalid or empty image")
            if not np.isfinite(image).all():
                raise ValueError("Non-finite image pixels")
            if mask.ndim != 2 or mask.shape != image.shape:
                raise ValueError("Invalid tumor mask dimensions")
            if not pid.size:
                raise ValueError("Empty patient ID")

            return {
                "file": str(path.relative_to(DEFAULT_DATA)),
                "format": path.suffix.lower(),
                "dimensions": f"{image.shape[0]}x{image.shape[1]}",
                "width": image.shape[1],
                "height": image.shape[0],
                "dtype": str(image.dtype),
                "label": label,
                "class_name": CLASS_NAMES[label],
                "constant": bool(np.min(image) == np.max(image)),
                "status": "valid",
            }

    except Exception as exc:
        return {
            "file": str(path.relative_to(DEFAULT_DATA)),
            "format": path.suffix.lower(),
            "dimensions": "unknown",
            "width": "",
            "height": "",
            "dtype": "unknown",
            "label": "",
            "class_name": "unknown",
            "constant": "",
            "status": f"corrupt: {exc}",
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    if not data_dir.is_dir():
        raise SystemExit(f"Dataset directory not found: {data_dir}")

    files = sorted(
        path for path in data_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".mat" and path.name.lower() != "cvind.mat"
    )

    if not files:
        raise SystemExit("No dataset files found")

    records = [inspect_file(path) for path in files]
    valid = [r for r in records if r["status"] == "valid"]
    corrupt = [r for r in records if r["status"] != "valid"]

    class_counts = Counter(r["class_name"] for r in valid)
    dimensions = Counter(r["dimensions"] for r in valid)
    formats = Counter(r["format"] for r in records)
    dtypes = Counter(r["dtype"] for r in valid)

    reports = ROOT / "reports"
    figures = reports / "figures"
    reports.mkdir(exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    # Save per-file inspection results.
    with (reports / "dataset_inspection_details.csv").open(
        "w", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    # Save class-count table.
    with (reports / "class_distribution.csv").open(
        "w", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["class_name", "label", "image_count", "percentage"])
        for label, name in CLASS_NAMES.items():
            count = class_counts[name]
            percentage = count / len(valid) * 100 if valid else 0
            writer.writerow([name, label, count, f"{percentage:.2f}"])

    # Generate visualizations.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(CLASS_NAMES.values())
    counts = [class_counts[name] for name in names]

    plt.figure(figsize=(8, 5))
    plt.bar(names, counts)
    plt.title("Brain Tumor Dataset: Class Distribution")
    plt.xlabel("Tumor Class")
    plt.ylabel("Number of Images")
    plt.tight_layout()
    plt.savefig(figures / "inspected_class_distribution.png", dpi=150)
    plt.close()

    dimension_names = list(dimensions.keys())
    dimension_counts = list(dimensions.values())

    plt.figure(figsize=(8, 5))
    plt.bar(dimension_names, dimension_counts)
    plt.title("MRI Image Dimensions")
    plt.xlabel("Image Dimensions")
    plt.ylabel("Number of Images")
    plt.tight_layout()
    plt.savefig(figures / "inspected_image_dimensions.png", dpi=150)
    plt.close()

    # Generate Markdown report.
    lines = [
        "# Dataset Inspection Report",
        "",
        "## 1. Overview",
        f"- Dataset directory: `{data_dir}`",
        f"- Total files inspected: {len(records)}",
        f"- Valid MRI files: {len(valid)}",
        f"- Corrupt or invalid files: {len(corrupt)}",
        "",
        "## 2. File Formats",
        "| Format | Count |",
        "|---|---:|",
    ]

    lines += [f"| {fmt} | {count} |" for fmt, count in formats.items()]
    lines += [
        "",
        "## 3. Image Data Types",
        "| Data type | Count |",
        "|---|---:|",
    ]
    lines += [f"| {dtype} | {count} |" for dtype, count in dtypes.items()]

    lines += [
        "",
        "## 4. Class Distribution",
        "| Class | Label | Images | Percentage |",
        "|---|---:|---:|---:|",
    ]

    for label, name in CLASS_NAMES.items():
        count = class_counts[name]
        pct = count / len(valid) * 100 if valid else 0
        lines.append(f"| {name} | {label} | {count} | {pct:.2f}% |")

    lines += [
        f"| **Total** | | **{len(valid)}** | **100%** |",
        "",
        "![Class distribution](figures/inspected_class_distribution.png)",
        "",
        "## 5. Image Dimensions",
        "| Dimensions | Images |",
        "|---|---:|",
    ]

    lines += [
        f"| {dim} | {count} |"
        for dim, count in sorted(dimensions.items())
    ]

    lines += [
        "",
        "![Image dimensions](figures/inspected_image_dimensions.png)",
        "",
        "## 6. Data Quality",
        f"- Corrupt/unreadable files: {len(corrupt)}",
        f"- Constant images: {sum(r['constant'] is True for r in valid)}",
        "- Required fields checked: image, label, PID, tumorMask",
        "- Image dimensionality: 2D",
        "- Image pixel finiteness: checked",
        "- Tumor mask dimensions: checked against image dimensions",
        "",
        "## 7. Invalid Files",
    ]

    if corrupt:
        lines += [f"- `{r['file']}`: {r['status']}" for r in corrupt]
    else:
        lines.append("No corrupt or structurally invalid files detected.")

    lines += [
        "",
        "## 8. Notes",
        "- This report inspects MATLAB v7.3 files.",
        "- `cvind.mat` is excluded because it contains CV indices.",
        "- Raw dataset files are not modified.",
        "- Patient-level duplicate and split-leakage checks are handled separately.",
        "",
    ]

    (reports / "dataset_inspection_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    print("\nDATASET INSPECTION COMPLETE")
    print(f"Total files: {len(records)}")
    print(f"Valid files: {len(valid)}")
    print(f"Invalid files: {len(corrupt)}")
    print("\nClass counts:")
    for name in names:
        print(f"{name}: {class_counts[name]}")
    print("\nReports saved in:", reports)


if __name__ == "__main__":
    main()
