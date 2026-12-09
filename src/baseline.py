
import cv2
import numpy as np
from pathlib import Path
from skimage.filters import frangi

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Input folder
IMAGE_FOLDER = BASE_DIR / "data" / "field" / "raw"

# Output folders
OUTPUT_FOLDER = BASE_DIR / "outputs" / "baseline_results"

OTSU_FOLDER = OUTPUT_FOLDER / "otsu"
CANNY_FOLDER = OUTPUT_FOLDER / "canny"
FRANGI_FOLDER = OUTPUT_FOLDER / "frangi"

SUPPORTED_FORMATS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}

def create_folders():
    OTSU_FOLDER.mkdir(parents=True, exist_ok=True)
    CANNY_FOLDER.mkdir(parents=True, exist_ok=True)
    FRANGI_FOLDER.mkdir(parents=True, exist_ok=True)

def otsu_detection(gray, filename):
    # Smooth image to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Automatic thresholding
    _, result = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    output_path = OTSU_FOLDER / f"{filename}_otsu.png"
    cv2.imwrite(str(output_path), result)

    return result

def canny_detection(gray, filename):
    # Detect edges
    result = cv2.Canny(gray, 50, 150)

    output_path = CANNY_FOLDER / f"{filename}_canny.png"
    cv2.imwrite(str(output_path), result)

    return result

def frangi_detection(gray, filename):
    # Convert image into normalized float format
    normalized = gray.astype(np.float32) / 255.0

    # Detect dark, elongated ridge-like structures
    result = frangi(
        normalized,
        sigmas=range(1, 5),
        black_ridges=True
    )

    # Convert result into 8-bit image
    result = np.nan_to_num(result)
    result = cv2.normalize(
        result,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    result = result.astype(np.uint8)

    output_path = FRANGI_FOLDER / f"{filename}_frangi.png"
    cv2.imwrite(str(output_path), result)

    return result

def process_image(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not read:", image_path.name)
        return

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    filename = image_path.stem

    otsu_detection(gray, filename)
    canny_detection(gray, filename)
    frangi_detection(gray, filename)

    print("Processed:", image_path.name)

def process_folder():
    create_folders()

    images = [
        path for path in IMAGE_FOLDER.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_FORMATS
    ]

    if not images:
        print("No images found in:", IMAGE_FOLDER)
        return

    for image_path in images:
        process_image(image_path)

    print("\nBaseline processing completed!")
    print("Total images processed:", len(images))
    print("Results saved in:", OUTPUT_FOLDER)

if __name__ == "__main__":
    process_folder()