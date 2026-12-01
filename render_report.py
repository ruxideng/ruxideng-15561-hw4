"""Render evaluation results as a static HTML page for GitHub Pages."""

METHODS = {
    "svm": "RBF SVM",
    "logistic": "Logistic regression",
    "template": "Fixed glyph matcher",
}


def matrix_html(matrix):
    header = "".join(f'<th scope="col">{digit}</th>' for digit in range(len(matrix)))
    body = []
    for actual, counts in enumerate(matrix):
        cells = []
        for predicted, count in enumerate(counts):
            diagonal = str(actual == predicted).lower()
            error = str(actual != predicted and count > 0).lower()
            cells.append(f'<td data-diag="{diagonal}" data-error="{error}">{count}</td>')
        body.append(f'<tr><th scope="row">{actual}</th>{"".join(cells)}</tr>')
    return (
        f'<thead><tr><th scope="col">Actual</th>{header}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody>'
    )


def example_html(example):
    pixels = "".join(
        f'<span style="background:rgb(237 245 225 / {value / 16:.4f})"></span>'
        for value in example["pixels"]
    )
    return (
        f'<figure><div class="pixel-grid" role="img" '
        f'aria-label="Handwritten digit labeled {example["actual"]}">{pixels}</div>'
        f'<figcaption><strong>Actual {example["actual"]} · SVM {example["svm"]}</strong><br>'
        f'Logistic {example["logistic"]} · Fixed {example["template"]}<br>'
        f'Dataset row {example["row"]} (zero-based)</figcaption></figure>'
    )


def write_report(root, summary):
    results = summary["results"]
    svm = results["svm"]
    fixed = results["template"]
    test_count = summary["test_count"]
    difference = svm["accuracy"] - fixed["accuracy"]
    gap = f"{difference * 100:+.2f} percentage points"
    logistic_gap = f'{(svm["accuracy"] - results["logistic"]["accuracy"]) * 100:+.2f}'
    cards = [
        (f'{svm["accuracy"]:.1%}', "SVM accuracy"),
        (f'{fixed["accuracy"]:.1%}', "Fixed-template accuracy"),
        (test_count, "Held-out images"),
    ]
    error_text = "The SVM made no errors on this split."
    if summary["top_error"]:
        actual, predicted, count = summary["top_error"]
        noun = "example" if count == 1 else "examples"
        error_text = f"The SVM read {actual} as {predicted} in {count} held-out {noun}."
        example = summary["examples"][0]
        if example["logistic"] == example["actual"]:
            error_text += (
                f' Logistic regression classified row {example["row"]} correctly.'
            )
    replacements = {
        "CARDS": "".join(
            f'<div class="card"><strong class="number">{value}</strong>{label}</div>'
            for value, label in cards
        ),
        "SPLIT": (
            f'A stratified split (seed {summary["seed"]}) assigned approximately 75% of the images '
            f'to development ({summary["train_count"]:,}) and 25% to final evaluation ({test_count:,}). '
            "Both trained models used only the development partition. Model settings and the "
            "hand-designed templates were fixed before evaluating the held-out images."
        ),
        "SCORES": "".join(
            f'<tr><th scope="row">{METHODS[name]}</th><td>{stats["correct"]} / {test_count}</td>'
            f'<td>{stats["accuracy"]:.2%}</td><td>{stats["macro_f1"]:.4f}</td></tr>'
            for name, stats in results.items()
        ),
        "COMPARISON": (
            f"The SVM’s accuracy difference was {gap} versus the fixed matcher and "
            f"{logistic_gap} percentage points versus logistic regression. The SVM scored highest "
            "among the three methods on these preprocessed benchmark images. Performance on new "
            "writers and actual inventory forms still needs to be measured."
        ),
        "MATRIX": matrix_html(svm["matrix"]),
        "ERROR_TEXT": error_text + " The examples below come from the held-out split.",
        "EXAMPLES": "".join(example_html(example) for example in summary["examples"]),
    }
    page = (root / "report.html").read_text(encoding="utf-8")
    for token, text in replacements.items():
        page = page.replace(f"[[{token}]]", text)
    (root / "docs" / "site" / "index.html").write_text(page, encoding="utf-8")
