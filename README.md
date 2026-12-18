# LSTM-RNN: WikiText-2 Next-Word Prediction

A word-level LSTM language model trained on WikiText-2. The Streamlit app predicts likely next words, generates short continuations, displays tokenizer behavior, and evaluates predictions on user-provided text.

## Contents

- [Project overview](#project-overview)
- [Problem and objectives](#problem-and-objectives)
- [Features](#features)
- [Application demo](#application-demo)
- [Workflow](#workflow)
- [Tech stack](#tech-stack)
- [Dataset and preprocessing](#dataset-and-preprocessing)
- [Corpus and training diagnostics](#corpus-and-training-diagnostics)
- [Model](#model)
- [Results](#results)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Run the app](#run-the-app)
- [Train the model](#train-the-model)
- [Limitations and future work](#limitations-and-future-work)
- [Contributing](#contributing)
- [License and acknowledgements](#license-and-acknowledgements)

## Project overview

The project trains a next-word prediction model using the raw WikiText-2 corpus. It uses a Keras word tokenizer and a fixed 12-token context to predict a probability distribution over a 10,000-token vocabulary. The trained model, tokenizer, and training report are used by a Streamlit application.

This is a language-modeling demonstration: predictions are statistical continuations, not verified facts.

## Problem and objectives

The project explores how a recurrent neural network can use a short sequence of words to estimate the next word. A compact, word-level model keeps training and inference approachable while exposing common language-modeling concerns such as context length, vocabulary limits, and out-of-vocabulary tokens.

Objectives:

- Train and evaluate an LSTM using separate WikiText-2 train, validation, and test splits.
- Export the trained model and tokenizer for reuse outside the notebook.
- Provide interactive prediction, generation, token inspection, and evaluation in a small web app.

## Features

The Streamlit app (`app.py`) includes:

- **Next-word prediction:** ranks likely next words and allows temperature comparisons.
- **Text generation:** samples autoregressive continuations with temperature, top-k, top-p, and a reproducible random seed.
- **Tokenizer inspector:** shows token IDs, out-of-vocabulary words, and the padded model input.
- **Text evaluation:** reports perplexity, top-1 and top-5 accuracy, and per-token surprisal for teacher-forced evaluation.
- **Model report:** displays saved training metrics, learning curves, model architecture, and configuration.

## Application demo

![Streamlit app showing next-word predictions](photo/Screenshot%202026-12-18%20225656.png)

## Workflow

1. Load the WikiText-2 raw train, validation, and test splits.
2. Remove blank lines and section-heading lines.
3. Fit the word-level tokenizer on the training split only; map words outside the retained vocabulary to `<OOV>`.
4. Create next-word training examples using a left-padded context of 12 tokens.
5. Train and evaluate the LSTM, then save the model, tokenizer, report, training log, and learning-curve plot.
6. Load the saved artifacts in the Streamlit app for prediction, generation, inspection, and evaluation.

## Tech stack

| Area | Tools |
|---|---|
| Language | Python |
| Deep learning | TensorFlow 2.21.0 / Keras |
| App | Streamlit |
| Data and numerical computing | Hugging Face `datasets`, pandas, NumPy |
| Visualization | Matplotlib |
| Experiment environment | Jupyter notebook |

## Dataset and preprocessing

- **Dataset:** WikiText-2, raw version, from [Salesforce/wikitext on Hugging Face](https://huggingface.co/datasets/Salesforce/wikitext).
- **Splits:** `train`, `validation`, and `test`.
- **Local split files:** `data/train_raw.txt`, `data/validation_raw.txt`, and `data/test_raw.txt`.
- **Text processing:** strips surrounding whitespace and drops empty lines and lines that begin and end with `=` (WikiText section headings).
- **Tokenizer:** Keras word-level `Tokenizer`, fitted on the training text, with a 10,000-token limit and an `<OOV>` token.
- **Training examples:** each target word is paired with up to the preceding 12 token IDs; shorter contexts are left-padded with zero.

The training report records 17,556 cleaned training paragraphs, 1,725,827 training examples, and 90.74% training-token coverage within the retained vocabulary.

## Corpus and training diagnostics

The notebook checks tokenizer behavior and prints frequent training words as a quick corpus sanity check. It also plots training and validation loss, perplexity, and accuracy across epochs. In the saved run, training loss continues to fall while validation loss levels off, which is a sign that additional training alone may not improve generalization.

![Training loss, perplexity, and accuracy curves](artifacts/training_curves.png)

## Model

The network is a Sequential Keras model:

```text
Input (12 token IDs)
  -> Embedding (10,000 x 128)
  -> LSTM (256 units)
  -> Dropout (0.30)
  -> Dense (10,000, softmax)
```

Training uses Adam with a learning rate of `0.001` and gradient clipping (`clipnorm=1.0`), sparse categorical cross-entropy, and top-1/top-5 accuracy metrics. The configured batch size is 256 and the maximum is 15 epochs. Early stopping and learning-rate reduction use validation loss; the saved run completed 10 epochs.

## Results

Reported results from `artifacts/training_report.json`:

| Metric | Result |
|---|---:|
| Test perplexity | 141.94 |
| Test perplexity excluding OOV targets | 212.90 |
| Test top-1 accuracy | 22.22% |
| Test top-5 accuracy | 42.37% |
| Validation perplexity | 150.09 |
| Unigram baseline test perplexity | 594.57 |

Lower perplexity indicates better next-word probability estimates. These saved results are for the held-out WikiText-2 test split; the app's evaluation tab separately calculates metrics on user-supplied text.

## Project structure

```text
.
├── app.py
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── notebook/
│   └── next_word_lstm_wikitext2.ipynb
├── data/
│   ├── train_raw.txt
│   ├── validation_raw.txt
│   └── test_raw.txt
├── artifacts/
│   ├── wikitext2_lstm_final.keras
│   ├── wikitext2_lstm_best.keras
│   ├── tokenizer.pkl
│   ├── training_report.json
│   ├── training_log.csv
│   └── training_curves.png
└── photo/
    └── Screenshot 2026-12-18 225656.png
```

- `app.py` is the Streamlit application.
- `notebook/next_word_lstm_wikitext2.ipynb` contains data preparation, training, evaluation, and artifact export.
- `data/` contains the three raw WikiText-2 split files used or cached by the notebook.
- `artifacts/` contains the model checkpoints, tokenizer, training metrics/history, and plot.
- `photo/` contains the application screenshot displayed above.
- `venv/` is a local Python virtual environment and is excluded from version control.

The app needs `artifacts/tokenizer.pkl` and either `artifacts/wikitext2_lstm_final.keras` or `artifacts/wikitext2_lstm_best.keras`. The training report is optional for loading the app but is needed to show the saved metrics and history.

## Installation

Python 3.11 is the project environment used to verify the app.

```bash
git clone https://github.com/samsure13003/LSTM-RNN.git
cd LSTM-RNN
python -m venv .venv
```

Activate the virtual environment:

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

Install the project dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` pins TensorFlow to 2.21.0 to match the Keras model artifacts.

## Run the app

From the project root, run:

```bash
streamlit run app.py
```

Streamlit prints the local URL when the server starts. Keep the required model and tokenizer files in the `artifacts/` folder beside `app.py`.

## Train the model

Open `notebook/next_word_lstm_wikitext2.ipynb` in a Jupyter environment that uses the project virtual environment, then run its cells in order. The notebook reads the local raw split files when all are present; otherwise, it downloads WikiText-2 through the Hugging Face `datasets` package. It writes the model and supporting outputs to `artifacts/`.

## Limitations and future work

- The model has a fixed 10,000-token vocabulary; less frequent and unseen words map to `<OOV>`.
- It conditions on only the preceding 12 tokens and does not maintain a longer document-level context.
- Generated text can be repetitive, incoherent, or factually incorrect.
- Evaluation on text entered in the app is teacher-forced and should not be treated as a substitute for the held-out WikiText-2 test results.

Possible extensions include training on more data, comparing longer contexts or a GRU/stacked LSTM, and tying embedding and output weights.

## Contributing

Bug reports, improvements, and documentation updates are welcome. For a change, open an issue or submit a pull request with a concise description and the checks you ran.

## License and acknowledgements

This project is distributed under the [GNU General Public License, version 3](LICENSE).

The language-modeling corpus is WikiText-2, provided by Salesforce on Hugging Face. The project uses TensorFlow/Keras, Streamlit, NumPy, pandas, and the Hugging Face `datasets` library.

**Repository and maintainer:** [samsure13003/LSTM-RNN](https://github.com/samsure13003/LSTM-RNN)
