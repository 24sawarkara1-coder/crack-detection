
import csv
from pathlib import Path
from datetime import datetime
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Measurement CSV location
MEASUREMENT_FOLDER = BASE_DIR / "data" / "measurements"
CSV_FILE = MEASUREMENT_FOLDER / "crack_measurements.csv"

# CSV columns
FIELDNAMES = [
    "crack_id",
    "image_filename",
    "crack_length_mm",
    "max_width_mm",
    "average_width_mm",
    "measurement_method",
    "measurement_date",
    "notes"
]


def create_measurement_file():
    """Create the measurement folder and CSV if they don't exist."""

    MEASUREMENT_FOLDER.mkdir(parents=True, exist_ok=True)

    if not CSV_FILE.exists():
        with open(CSV_FILE, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
            writer.writeheader()

        print("Measurement CSV created:", CSV_FILE)


def get_positive_number(prompt):
    """Accept only positive numeric measurements."""

    while True:
        try:
            value = float(input(prompt))

            if value <= 0:
                print("Please enter a value greater than zero.")
                continue

            return value

        except ValueError:
            print("Invalid input. Please enter a number.")


def add_measurement():
    """Collect one crack measurement and save it."""

    print("\n--- Add Crack Measurement ---")

    crack_id = input("Enter crack ID (example: C001): ").strip()
    image_filename = input("Enter image filename: ").strip()

    if not crack_id or not image_filename:
        print("Crack ID and image filename cannot be empty.")
        return

    length = get_positive_number("Enter crack length (mm): ")
    max_width = get_positive_number("Enter maximum width (mm): ")
    average_width = get_positive_number("Enter average width (mm): ")

    if average_width > max_width:
        print("Average width cannot exceed maximum width.")
        return

    method = input(
        "Measurement method (ruler/calibrated_image): "
    ).strip()

    notes = input("Enter notes (optional): ").strip()

    record = {
        "crack_id": crack_id,
        "image_filename": image_filename,
        "crack_length_mm": length,
        "max_width_mm": max_width,
        "average_width_mm": average_width,
        "measurement_method": method,
        "measurement_date": datetime.now().strftime("%Y-%m-%d"),
        "notes": notes
    }

    with open(CSV_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writerow(record)

    print("\nMeasurement saved successfully!")


def view_measurements():
    """Display all saved measurements."""

    if not CSV_FILE.exists():
        print("No measurement file found.")
        return

    with open(CSV_FILE, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        records = list(reader)

    if not records:
        print("No measurements recorded yet.")
        return

    print("\n--- Saved Crack Measurements ---")

    for record in records:
        print(
            f"{record['crack_id']} | "
            f"{record['image_filename']} | "
            f"Length: {record['crack_length_mm']} mm | "
            f"Max width: {record['max_width_mm']} mm | "
            f"Average width: {record['average_width_mm']} mm"
        )

    print("\nTotal measurements:", len(records))


def analyze_crack_mask(mask_path, pixel_size_mm):
    """
    Estimate crack length and width from a binary segmentation mask.

    pixel_size_mm: physical size represented by one image pixel.
    """

    if pixel_size_mm <= 0:
        raise ValueError("Pixel size must be positive.")

    # Load binary mask
    image = Image.open(mask_path).convert("L")
    mask = np.asarray(image) > 0

    if mask.ndim != 2:
        raise ValueError("Mask must be a 2D image.")

    if not np.any(mask):
        raise ValueError("Mask contains no crack pixels.")

    # Generate crack skeleton
    skeleton = skeletonize(mask)

    # Calculate distance from crack pixels to background
    distance = distance_transform_edt(mask)

    # Width at skeleton points
    widths_px = 2 * distance[skeleton]

    # Calculate skeleton length, including diagonal connections
    length_px = 0.0

    length_px += np.sum(
        skeleton[:, :-1] & skeleton[:, 1:]
    )

    length_px += np.sum(
        skeleton[:-1, :] & skeleton[1:, :]
    )

    length_px += np.sqrt(2) * np.sum(
        skeleton[:-1, :-1] & skeleton[1:, 1:]
    )

    length_px += np.sqrt(2) * np.sum(
        skeleton[:-1, 1:] & skeleton[1:, :-1]
    )

    # Convert pixel measurements into millimetres
    length_mm = length_px * pixel_size_mm
    max_width_mm = np.max(widths_px) * pixel_size_mm
    average_width_mm = np.mean(widths_px) * pixel_size_mm

    results = {
        "crack_length_mm": round(float(length_mm), 3),
        "max_width_mm": round(float(max_width_mm), 3),
        "average_width_mm": round(float(average_width_mm), 3),
        "crack_area_pixels": int(np.sum(mask)),
    }

    return results



def main():
    create_measurement_file()

    while True:
        print("\n========== CRACK MEASUREMENT SYSTEM ==========")
        print("1. Add a measurement")
        print("2. View all measurements")
        print("3. Exit")

        choice = input("Enter your choice: ").strip()

        if choice == "1":
            add_measurement()

        elif choice == "2":
            view_measurements()

        elif choice == "3":
            print("Exiting measurement system.")
            break

        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()
