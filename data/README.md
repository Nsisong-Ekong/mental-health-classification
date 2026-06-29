# Data

## `Combined Data.csv`

| | |
|---|---|
| **Rows (raw)** | 53,043 |
| **Rows (cleaned)** | 52,681 |
| **Columns** | `statement` (text), `status` (label) |
| **Classes** | Normal, Depression, Suicidal, Anxiety, Stress, Bipolar, Personality Disorder |

### Source

Sourced from Kaggle: **Sentiment Analysis for Mental Health** by Suchintika Sarkar (2024).

<https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health>

### Cleaning applied before modelling

1. Dropped the unnamed index column.
2. Removed rows with missing `statement` values.
3. Removed duplicate statements.
4. Text normalization (in the notebook): lowercasing, punctuation/number stripping
   (numbers -> `<NUM>`), stopword removal, and lemmatization.

### How to get the data

The dataset is **not** bundled in this repository - it is downloaded directly from Kaggle so its
original license terms are respected. Place the resulting `Combined Data.csv` in this `data/` folder.

**Option A - Kaggle CLI** (requires a free [Kaggle API token](https://www.kaggle.com/docs/api)):

```bash
pip install kaggle
# place kaggle.json in ~/.kaggle/ (or %USERPROFILE%\.kaggle\ on Windows)
kaggle datasets download -d suchintikasarkar/sentiment-analysis-for-mental-health -p data/ --unzip
```

**Option B - Manual:** download from the
[dataset page](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health),
unzip, and move `Combined Data.csv` into this folder.

Expected final path: `data/Combined Data.csv`

### Verify your download

The version used in this project has the following fingerprint (53,043 rows x 3 columns,
`Unnamed: 0`, `statement`, `status`; 362 null statements -> 52,681 after cleaning):

```
MD5: 1b946c8c12666c859a051a89893469b1
```

Check it after downloading:

```bash
# Linux/macOS
md5sum "data/Combined Data.csv"
# Windows (PowerShell)
Get-FileHash "data/Combined Data.csv" -Algorithm MD5
```

A different hash just means Kaggle's copy was re-uploaded since - the columns and labels above are
what the notebook relies on.

### License

The dataset remains under its original Kaggle license terms - please cite the original Kaggle source
above when reusing it.
