"""Evaluate the digit classifiers or predict labels for new pixel rows."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from render_report import write_report

ROOT = Path(__file__).resolve().parent
LABELS = list(range(10))
SEED = 561
# Fixed 5-by-3 glyphs designed independently of the benchmark records.
GLYPHS = (
    ("111", "101", "101", "101", "111"),
    ("010", "110", "010", "010", "111"),
    ("111", "001", "111", "100", "111"),
    ("111", "001", "111", "001", "111"),
    ("101", "101", "111", "001", "001"),
    ("111", "100", "111", "001", "111"),
    ("111", "100", "111", "101", "111"),
    ("111", "001", "001", "010", "010"),
    ("111", "101", "111", "101", "111"),
    ("111", "101", "111", "001", "111"),
)


def validate_pixels(values):
    if values.ndim != 2 or values.shape[1] != 64 or not len(values):
        raise ValueError("Provide at least one row of 64 pixel counts.")
    valid_counts = (
        np.isfinite(values) & (values >= 0) & (values <= 16)
        & (values == np.floor(values))
    )
    if not valid_counts.all():
        raise ValueError("Pixel counts must be integers in the range 0–16.")
    if not values.any(axis=1).all():
        raise ValueError("Blank digit images are unsupported.")


def read_numeric_csv(path):
    with path.open(encoding="utf-8-sig") as source:
        if not any(line.strip() for line in source):
            raise ValueError("CSV contains no data rows.")
        source.seek(0)
        return np.loadtxt(source, delimiter=",", comments=None, dtype=float, ndmin=2)


def load_data(path):
    table = read_numeric_csv(path)
    if table.shape[1] != 65:
        raise ValueError("Expected 64 pixel columns followed by one digit label.")
    pixels = table[:, :-1]
    validate_pixels(pixels)
    if not np.isin(table[:, -1], LABELS).all():
        raise ValueError("Digit labels must be integers in the range 0–9.")
    return pixels, table[:, -1].astype(int)


def split_rows(truth):
    """Return the fixed development and held-out row IDs."""
    train, test = train_test_split(
        np.arange(len(truth)), test_size=0.25, stratify=truth, random_state=SEED
    )
    return train, np.sort(test)


def fit_svm(pixels, truth):
    """Learn the nonlinear classifier using only development rows."""
    return SVC(kernel="rbf", C=10, gamma="scale").fit(pixels / 16, truth)


def normalized_glyph(image):
    """Crop at a fixed threshold, then area-average the soft ink into 5 by 3."""
    rows, cols = np.where(image >= 4)
    if not len(rows):
        rows, cols = np.where(image > 0)
    crop = image[rows.min():rows.max() + 1, cols.min():cols.max() + 1]

    def area_weights(size, bins):
        boundaries = np.linspace(0, size, bins + 1)
        left = np.arange(size)
        overlap = np.minimum(boundaries[1:, None], left + 1) - np.maximum(
            boundaries[:-1, None], left
        )
        return np.maximum(overlap, 0) / (size / bins)

    pooled = area_weights(crop.shape[0], 5) @ crop @ area_weights(crop.shape[1], 3).T
    return pooled / image.max()


def template_predictions(pixels):
    templates = np.array([[[int(pixel) for pixel in row] for row in glyph] for glyph in GLYPHS])
    predictions = []
    for image in pixels.reshape(-1, 8, 8):
        error = np.square(templates - normalized_glyph(image)).sum(axis=(1, 2))
        predictions.append(int(error.argmin()))
    return np.array(predictions)


def write_results(pixels, truth, train, test, predictions):
    results = {}
    for name, predicted in predictions.items():
        results[name] = {
            "correct": int(np.count_nonzero(truth[test] == predicted)),
            "accuracy": accuracy_score(truth[test], predicted),
            "macro_f1": f1_score(truth[test], predicted, labels=LABELS, average="macro"),
            "matrix": confusion_matrix(truth[test], predicted, labels=LABELS).tolist(),
        }

    with (ROOT / "data" / "heldout_predictions.csv").open("w", newline="") as output:
        rows = csv.writer(output, lineterminator="\n")
        rows.writerow(["source_row_zero_based", "actual", *predictions])
        rows.writerows(zip(test, truth[test], *predictions.values()))

    errors = truth[test] != predictions["svm"]
    directions = Counter(zip(truth[test][errors].tolist(), predictions["svm"][errors].tolist()))
    error_pair = min(directions, key=lambda pair: (-directions[pair], pair), default=None)
    by_pair = [i for i in range(len(test)) if (truth[test][i], predictions["svm"][i]) == error_pair]
    other_errors = [i for i in np.flatnonzero(errors) if i not in by_pair]
    correct = np.flatnonzero(~errors)
    selected = [*by_pair[:2], *other_errors[:2], *correct[:2]]
    examples = [
        {
            "row": int(test[i]),
            "actual": int(truth[test[i]]),
            "pixels": pixels[test[i]].astype(int).tolist(),
            **{name: int(predicted[i]) for name, predicted in predictions.items()},
        }
        for i in selected
    ]
    return {
        "train_count": len(train), "test_count": len(test), "results": results,
        "examples": examples, "seed": SEED,
        "top_error": (*error_pair, directions[error_pair]) if error_pair else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predict",
        type=Path,
        metavar="PIXELS.csv",
        help="predict labels for a headerless CSV with 64 pixel counts per row",
    )
    args = parser.parse_args()

    try:
        pixels, truth = load_data(ROOT / "data" / "digits.csv")
        train, test = split_rows(truth)
        if args.predict is not None:
            new_pixels = read_numeric_csv(args.predict)
            validate_pixels(new_pixels)
            svm = fit_svm(pixels[train], truth[train])
            for digit in svm.predict(new_pixels / 16):
                print(digit)
            return

        scaled = pixels / 16
        svm = fit_svm(pixels[train], truth[train])
        logistic = LogisticRegression(C=1, max_iter=2000).fit(scaled[train], truth[train])
        predictions = {
            "svm": svm.predict(scaled[test]),
            "logistic": logistic.predict(scaled[test]),
            "template": template_predictions(pixels[test]),
        }
        summary = write_results(pixels, truth, train, test, predictions)
        write_report(ROOT, summary)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Digit recognition could not run: {error}") from error

    for name, stats in summary["results"].items():
        print(
            f"{name:>8}  {stats['correct']}/{summary['test_count']} correct"
            f"  accuracy={stats['accuracy']:.4f}  macro-F1={stats['macro_f1']:.4f}"
        )
    print("Most frequent SVM confusion (actual, predicted, count):", summary["top_error"])


if __name__ == "__main__":
    main()
