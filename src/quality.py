
import cv2
import numpy as np
import csv
from pathlib import Path

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_FOLDER = BASE_DIR / "data" / "field" / "raw"
OUTPUT_FOLDER = BASE_DIR / "outputs" / "quality_reports"

# Initial quality thresholds (to be tuned later)
MIN_WIDTH = 640
MIN_HEIGHT = 480
BLUR_THRESHOLD = 100
MIN_BRIGHTNESS = 50
MAX_BRIGHTNESS = 220
MIN_CONTRAST = 20

SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def analyze_image(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        return {
            "filename": image_path.name,
            "status": "Unreadable",
            "width": 0,
            "height": 0,
            "blur_score": 0,
            "brightness": 0,
            "contrast": 0,
            "issues": "Unable to read image"
        }

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    height, width = gray.shape

    # Blur detection using Laplacian variance
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Brightness using mean pixel intensity
    brightness = np.mean(gray)

    # Contrast using standard deviation
    contrast = np.std(gray)

    issues = []

    if blur_score < BLUR_THRESHOLD:
        issues.append("Blurry image")

    if brightness < MIN_BRIGHTNESS:
        issues.append("Too dark")

    elif brightness > MAX_BRIGHTNESS:
        issues.append("Too bright")

    if contrast < MIN_CONTRAST:
        issues.append("Low contrast")

    if width < MIN_WIDTH or height < MIN_HEIGHT:
        issues.append("Low resolution")

    status = "Pass" if not issues else "Check"

    return {
        "filename": image_path.name,
        "status": status,
        "width": width,
        "height": height,
        "blur_score": round(blur_score, 2),
        "brightness": round(float(brightness), 2),
        "contrast": round(float(contrast), 2),
        "issues": "; ".join(issues) if issues else "None"
    }


def analyze_folder(folder_path):
    folder_path = Path(folder_path)

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    images = [
        path for path in folder_path.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_FORMATS
    ]

    if not images:
        print("No images found in:", folder_path)
        return

    results = []

    for image_path in images:
        result = analyze_image(image_path)
        results.append(result)

        print(
            f"{result['filename']} -> "
            f"{result['status']} | {result['issues']}"
        )

    report_path = OUTPUT_FOLDER / "quality_report.csv"

    with open(report_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print("\nQuality analysis completed!")
    print("Total images:", len(results))
    print("Report saved at:", report_path)


if __name__ == "__main__":
    analyze_folder(IMAGE_FOLDER)
