# Mental Health Status Classification using Traditional and Deep Learning Models

> Multi-class NLP classification of mental health statuses from free-text statements, comparing
> traditional machine-learning baselines (Naive Bayes, Logistic Regression) against deep-learning
> models (Bidirectional LSTM, BERT).

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-LSTM-FF6F00.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-BERT-EE4C2C.svg)
![Best accuracy](https://img.shields.io/badge/Best%20accuracy-95%25%20%28BERT%29-success.svg)
![Classes](https://img.shields.io/badge/Classes-7-blueviolet.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

---

## Overview

Mental-health disorders affect close to a billion people worldwide, yet diagnosis still leans heavily
on subjective self-reporting and limited clinical access. This project explores **Natural Language
Processing (NLP)** as a scalable, objective aid for early detection, framing the problem as a
**7-class text classification** task:

`Normal` | `Depression` | `Suicidal` | `Anxiety` | `Stress` | `Bipolar` | `Personality Disorder`

Four model families are trained, tuned, and compared end-to-end - from a simple probabilistic
baseline to a fine-tuned transformer - with explicit attention to the dataset's severe **class
imbalance**.

## Results

Each model was built in iterations; the table reports the accuracy of the first ("base") and best
("tuned") variant of each family.

| Model | Type | Base accuracy | Best accuracy | Key improvement |
|-------|------|:-------------:|:-------------:|-----------------|
| Multinomial Naive Bayes | Traditional ML | 58% | **90%** (F1 ~ 0.89) | n-grams + TF-IDF, random oversampling, `alpha` tuning |
| Logistic Regression | Traditional ML | 78% | **92%** | CountVectorizer + TF-IDF, random oversampling, `C` / `max_iter` tuning |
| Bidirectional LSTM | Deep Learning | 71% | **94%** | Adam optimizer + custom resampling |
| BERT (`bert-base-uncased`) | Transformer | 80% | **95%** | Transfer learning + custom resampling |

**Takeaway:** deep contextual models outperformed traditional baselines, but careful feature
engineering and resampling lifted *every* family well past the 75% target F1 - BERT led overall
at 95% accuracy with near-perfect recall on the rare `Personality Disorder` class.

## Dataset

- **Source:** [Sentiment Analysis for Mental Health](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health) (Kaggle, Sarkar 2024)
- **Raw:** 53,043 rows x 3 columns -> **52,681 rows x 2 columns** after dropping the index column,
  null statements, and duplicates.
- **Columns:** `statement` (free text) and `status` (one of 7 mental-health labels).
- A 20,000-row stratified sample is used for the modelling experiments to keep runtimes tractable.
- The CSV is **not** bundled in this repo - download it from Kaggle into `data/` (one command, see
  [Getting started](#getting-started) or [`data/README.md`](data/README.md)).

The class distribution is highly imbalanced, which motivates the SMOTE / oversampling experiments:

![Class distribution](figures/01_class_distribution.png)

See [`data/README.md`](data/README.md) for licensing and download notes.

## Exploratory Data Analysis

| Statement length | Length without outliers |
|---|---|
| ![Statement length](figures/02_statement_length.png) | ![Without outliers](figures/03_statement_length_no_outliers.png) |

Per-class word clouds and the most frequent bigrams/trigrams surfaced the linguistic themes that
distinguish each condition:

| Word clouds per class | Top bigrams & trigrams |
|---|---|
| ![Word clouds](figures/04_word_clouds.png) | ![Top n-grams](figures/05_top_ngrams.png) |

## Methodology

```
Raw text
   │  lowercase | strip punctuation/numbers (<NUM>) | remove stopwords | lemmatize (spaCy / WordNet)
   v
Cleaned statements
   │  TF-IDF (uni/bi/tri-grams)  -->  Naive Bayes | Logistic Regression
   │  Tokenize + pad + embed     -->  Bidirectional LSTM
   │  WordPiece tokenizer        -->  BERT (bert-base-uncased)
   v
Class imbalance handling: SMOTE  |  RandomOverSampler  |  custom resampling
   v
Evaluation: accuracy | precision | recall | F1 | confusion matrices
```

### Model gallery

<details>
<summary><b>Traditional ML - confusion matrices</b></summary>

| Naive Bayes (base) | Naive Bayes (tuned) |
|---|---|
| ![NB m1](figures/06_cm_naive_bayes_m1.png) | ![NB m2](figures/07_cm_naive_bayes_m2.png) |

| Logistic Regression (base) | Logistic Regression (tuned) |
|---|---|
| ![LR m1](figures/08_cm_logreg_m1.png) | ![LR m2](figures/09_cm_logreg_m2.png) |

</details>

<details>
<summary><b>LSTM - confusion matrices & training curves</b></summary>

| Model 1 confusion | Model 1 loss/accuracy |
|---|---|
| ![LSTM cm1](figures/10_cm_lstm_m1.png) | ![LSTM curve1](figures/11_lstm_m1_curves.png) |

| Model 2 confusion | Model 2 loss/accuracy |
|---|---|
| ![LSTM cm2](figures/12_cm_lstm_m2.png) | ![LSTM curve2](figures/13_lstm_m2_curves.png) |

</details>

<details>
<summary><b>BERT - confusion matrices & training curves</b></summary>

| Model 1 | Model 2 | Model 3 (best) |
|---|---|---|
| ![BERT cm1](figures/14_cm_bert_m1.png) | ![BERT cm2](figures/15_cm_bert_m2.png) | ![BERT cm3](figures/16_cm_bert_m3.png) |

Model 3 training curves:

![BERT m3 curves](figures/17_bert_m3_curves.png)

</details>

## Repository structure

```
mental-health-classification/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── notebooks/
│   └── mental_health_classification.ipynb   # full pipeline: EDA -> NB -> LogReg -> LSTM -> BERT
├── data/
│   ├── README.md                            # Kaggle source, download steps & licensing
│   └── Combined Data.csv                     # (downloaded from Kaggle - not committed)
├── figures/                                 # all generated plots used in the report
└── reports/
    └── Mental_Health_Classification_Report.pdf
```

## Getting started

```bash
# 1. Clone
git clone https://github.com/<your-username>/mental-health-classification.git
cd mental-health-classification

# 2. Create an environment (conda or venv)
conda create -n mhc python=3.10 -y && conda activate mhc
#   or:  python -m venv .venv && source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 4. Download the dataset from Kaggle into data/  (see data/README.md)
pip install kaggle
kaggle datasets download -d suchintikasarkar/sentiment-analysis-for-mental-health -p data/ --unzip

# 5. Launch the notebook
jupyter lab notebooks/mental_health_classification.ipynb
```

> **Note:** BERT fine-tuning is GPU-accelerated. On CPU it will run but slowly - a CUDA-enabled GPU
> (or Google Colab) is recommended for the deep-learning sections.

## How to reproduce

Run the notebook top to bottom - the sections execute in this order:

1. **Data preparation** - load `Combined Data.csv`, drop the index column, nulls, and duplicates
   (53,043 -> 52,681 rows).
2. **EDA** - class distribution, statement-length analysis (with outlier removal), word clouds,
   and top bigrams/trigrams. Plots are written to `figures/`.
3. **Preprocessing** - lowercase, strip punctuation/numbers, remove stopwords, lemmatize; take a
   20,000-row sample; TF-IDF vectorize; address imbalance with SMOTE / oversampling.
4. **Modelling** - two iterations each of Naive Bayes, Logistic Regression, LSTM, and BERT, with the
   confusion matrix and metrics printed per model.

**Reproducibility note:** several steps are stochastic (`train_test_split`, SMOTE/oversampling,
Keras/BERT training), so a fresh run lands *near* - not exactly on - the figures in the table above.
The **exact outputs behind the report are saved in the committed notebook**, so they render here on
GitHub without re-running anything. The traditional models (NB, Logistic Regression) reproduce their
~90% / 92% on CPU in minutes; the LSTM and BERT sections need a GPU (or Colab) to regenerate.

## Tech stack

`pandas` | `numpy` | `scikit-learn` | `imbalanced-learn` | `spaCy` | `NLTK` | `gensim` |
`TensorFlow / Keras` | `PyTorch` | `Hugging Face Transformers` | `matplotlib` | `seaborn` | `wordcloud`

## Author

**Nsisong Patrick Ekong** - Applied Artificial Intelligence

## License

Released under the [MIT License](LICENSE). The underlying dataset retains its original Kaggle license
(see [`data/README.md`](data/README.md)).
