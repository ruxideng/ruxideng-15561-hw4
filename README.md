# MIT 15.561 HW4: Reading Handwritten Digits

An offline experiment for transcribing single, pre-cropped digits from paper inventory forms. It compares an RBF SVM and multinomial logistic regression with a non-learning template matcher.

## Reproduce the results

The results below were verified with Python 3.12.16 and the pinned dependencies. Run these commands from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python evaluate.py
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. The evaluation needs no network access or API key after dependencies are installed.

Open `docs/site/index.html` in a browser. The script regenerates the score table, confusion matrix and digit grids in that page and writes `data/heldout_predictions.csv`. Expected predictions and scores with the pinned dependencies:

| Method | Correct | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| RBF SVM | 449/450 | 99.78% | 0.9978 |
| Logistic regression | 441/450 | 98.00% | 0.9797 |
| Fixed glyph matcher | 116/450 | 25.78% | 0.2370 |

## Predict a digit

Save one or more isolated 8 × 8 digit grids as a headerless CSV, with one row per image and 64 integer pixel counts in row-major order. Counts must be between 0 and 16. For a 32 × 32 binary digit bitmap already cropped and normalized like the benchmark, each count is the number of marked pixels in a nonoverlapping 4 × 4 block. Run:

```sh
python evaluate.py --predict pixels.csv
```

The command fits the SVM on the fixed development split and prints one predicted digit per input row in the same order. The command does not read a label from the input CSV or overwrite the benchmark results. Blank images and invalid values return an error and a nonzero exit code.

## Data and evaluation

- `data/digits.csv` is a CSV repackaging of the 1,797 samples distributed by [scikit-learn load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). The first 64 columns are 8 × 8 pixel counts in row-major order. The last column is the digit label. The file has no header.
- The scikit-learn files are a copy of the original UCI test subset. This project defines its own image-level split within that subset. It reserves 450 images for evaluation and uses the remaining 1,347 for fitting. The split is stratified by digit with random seed 561. No test rows or exact pixel duplicates cross the split. The supplied data omit writer identifiers, so the split does not guarantee new writers.
- Both models use pixel counts divided by 16. The RBF SVM uses C = 10 and gamma = scale. The logistic regression uses C = 1 with L2 regularization. Both were fixed before the held-out run. The non-AI baseline uses ten hand-designed glyphs, a fixed crop threshold of 4, area pooling and squared distance. It fits no parameters to the dataset.
- The predictions CSV identifies each evaluated image by its zero-based row in `digits.csv`. Row 1575 is the only SVM error: a labeled 5 predicted as 9. Logistic regression reads it as 5. The fixed matcher reads it as 1.
- The loader rejects malformed files, incorrect shapes, nonfinite or out-of-range values, fractional pixel counts, blank images and invalid labels. The experiment assumes images already contain an isolated digit. The classifier has no out-of-scope detection and can assign a digit label to a correctly formatted letter or other non-digit image.

## Publish the report

Create a **public** GitHub repository named `ruxideng-15561-hw4` with the project files. Under Settings → Pages, use **Deploy from a branch**, select **main** and **/docs**, and save. After deployment, open the project Pages URL with `/site/` at the end in an incognito or private window and confirm the score table and sample images are visible. See [GitHub Pages publishing instructions](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site). Keep your personal reflection in a separate Google Doc.

## Data attribution

Alpaydin, E. and Kaynak, C. (1998). [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49). UCI Machine Learning Repository. Data licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project reformats the scikit-learn copy as CSV and adds a project-specific split and predictions.
