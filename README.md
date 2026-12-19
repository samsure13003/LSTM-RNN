<div align="center">

<img src="photo/LSTM-RNN-banner.png" alt="LSTM-RNN WikiText-2 next-word prediction project banner" width="100%">

<br>

# LSTM-RNN · WikiText-2 Next-Word Prediction

**A word-level language model that learns contextual word patterns and predicts what comes next.**

<p>
  <a href="https://lstm-rnn-ythf9gx5yyz8mo4fpbgiuh.streamlit.app/"><strong>🚀 Open Live Demo</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/samsure13003/LSTM-RNN"><strong>View Source Code</strong></a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/TensorFlow-2.21.0-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow 2.21.0">
  <img src="https://img.shields.io/badge/Keras-Deep%20Learning-D00000?style=for-the-badge&logo=keras&logoColor=white" alt="Keras">
  <img src="https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
</p>

<p>
  <img src="https://img.shields.io/badge/Task-Next--Word%20Prediction-6A5ACD?style=flat-square" alt="Next-word prediction">
  <img src="https://img.shields.io/badge/Dataset-WikiText--2-4B8BBE?style=flat-square" alt="WikiText-2">
  <img src="https://img.shields.io/badge/Model-LSTM-6A5ACD?style=flat-square" alt="LSTM">
  <img src="https://img.shields.io/badge/License-GPL--3.0-blue?style=flat-square" alt="GPL-3.0">
</p>

<sub>The prediction example shown in the banner is illustrative. Measured benchmark results are reported below.</sub>

</div>

---

## Overview

This project implements and deploys a **word-level next-word language model** trained on the **WikiText-2 (raw)** corpus. Given a sequence of preceding words, the model estimates a probability distribution over its vocabulary and ranks candidate words that could follow.

The repository contains the complete workflow: dataset preparation, text tokenization, sequence generation, LSTM training, evaluation, artifact export, and an interactive Streamlit application.

> **Example:** Given the prompt `the history of the`, the model ranks possible next words based on patterns learned from the training corpus.

This is an educational language-modeling project—not a fact-checking system or a general-purpose conversational assistant. Generated text can be grammatically incorrect or factually inaccurate.

## At a glance

| Item | Details |
|---|---|
| NLP task | Next-word prediction / language modeling |
| Dataset | WikiText-2 (raw) |
| Model | Embedding → LSTM → Dropout → Dense + Softmax |
| Vocabulary limit | 10,000 tokens |
| Context window | 12 tokens |
| Training examples | 1,725,827 |
| Test perplexity | **141.94** |
| Test Top-1 accuracy | **22.22%** |
| Test Top-5 accuracy | **42.37%** |
| Interface | Streamlit |
| Python | 3.11 |

## Live application

**[Launch the Streamlit app](https://lstm-rnn-ythf9gx5yyz8mo4fpbgiuh.streamlit.app/)**

The app exposes the trained model through an interactive interface. Users can test next-word predictions, generate continuations, inspect tokenization, and evaluate input text.

<!-- Keep this screenshot at the same path in your repository. -->
<p align="center">
  <img src="photo/Screenshot%202026-12-18%20225656.png" alt="Streamlit application interface for the LSTM next-word prediction project" width="92%">
</p>

### Application capabilities

| Section | Functionality |
|---|---|
| **Next-word prediction** | Enter a prompt, view ranked next-word candidates and their probabilities, and compare prediction settings. |
| **Text generation** | Generate continuations using temperature, Top-K and Top-P sampling; set a random seed and export generated text or a CSV log. |
| **Tokenizer inspector** | View token IDs, known and out-of-vocabulary words, vocabulary coverage, and the exact left-padded model input. |
| **Text evaluation** | Evaluate up to 500 tokens using perplexity, Top-1 / Top-5 accuracy and token-level surprisal; export the results. |
| **Model report** | Inspect saved training metrics, learning curves, epoch history, architecture and experiment configuration. |

## How the system works

```mermaid
flowchart TD
    A["WikiText-2 raw corpus"] --> B["Text cleaning"]
    B --> C["Word-level Keras tokenizer"]
    C --> D["Create input / target sequences"]
    D --> E["Left-pad context to 12 tokens"]
    E --> F["Train LSTM language model"]
    F --> G["Evaluate on validation and test data"]
    G --> H["Save model, tokenizer and report"]
    H --> I["Streamlit application"]
    I --> J["Next-word prediction"]
    I --> K["Autoregressive text generation"]
    I --> L["Token inspection and text evaluation"]
```

### Model architecture

The model is implemented using the Keras Sequential API.

```text
Input sequence
(12 token IDs)
      │
      ▼
Embedding
10,000 vocabulary × 128 dimensions
      │
      ▼
LSTM
256 units
      │
      ▼
Dropout
rate = 0.30
      │
      ▼
Dense + Softmax
10,000 output units
      │
      ▼
Probability distribution
over the vocabulary
```

**Prediction pipeline**

1. The tokenizer converts the input words into integer token IDs.
2. The sequence is truncated or left-padded to the fixed context length of 12.
3. The embedding layer maps token IDs to dense vector representations.
4. The LSTM processes the sequence to learn contextual patterns.
5. The Dense layer and Softmax activation produce probabilities for the 10,000 vocabulary entries.
6. The application returns the highest-ranked candidates or samples a word to continue generation.

## Results

The following figures are taken from the saved experiment report for the held-out WikiText-2 test split.

### Test-set performance

| Metric | Result |
|---|---:|
| **Test perplexity** | **141.94** |
| Test perplexity excluding OOV targets | 212.90 |
| **Test Top-1 accuracy** | **22.22%** |
| **Test Top-5 accuracy** | **42.37%** |
| Unigram baseline test perplexity | 594.57 |

### Training and validation

| Metric | Result |
|---|---:|
| Training perplexity | 77.44 |
| Validation perplexity | 150.09 |
| Epochs completed | 10 |
| Training time | 19.1 minutes |

**Interpreting the metrics**

- **Perplexity** measures how uncertain a language model is when predicting the next token. Lower values indicate better predictive performance on the evaluated text.
- **Top-1 accuracy** is the percentage of positions where the most likely predicted word matches the actual next word.
- **Top-5 accuracy** is the percentage of positions where the actual next word appears among the five highest-ranked predictions.
- **Unigram baseline** uses word frequency without contextual sequence information. The lower test perplexity of the LSTM indicates that it learned useful context beyond individual word frequency.

The app's user-input evaluation is a separate, teacher-forced evaluation. Its results should not be confused with the held-out test-set benchmark above.

## Dataset and preprocessing

**Source:** [WikiText-2 (raw) — Hugging Face Datasets](https://huggingface.co/datasets/Salesforce/wikitext)

The project uses the training, validation and test splits. The notebook can load local split files when all are present; otherwise, it retrieves the dataset using Hugging Face `datasets`.

### Preprocessing pipeline

1. Remove surrounding whitespace.
2. Remove empty lines and WikiText section-heading lines.
3. Fit a Keras word-level `Tokenizer` on the training text only.
4. Limit the vocabulary to 10,000 tokens and represent out-of-vocabulary words using `<OOV>`.
5. Build next-word training examples from preceding token sequences.
6. Truncate longer contexts and left-pad shorter contexts to 12 tokens.

### Training corpus statistics

| Statistic | Value |
|---|---:|
| Cleaned training paragraphs | 17,556 |
| Training examples | 1,725,827 |
| Training-token coverage | 90.74% |
| Vocabulary limit | 10,000 |
| Context length | 12 tokens |

## Training configuration

| Parameter | Configuration |
|---|---:|
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Loss | Sparse categorical cross-entropy |
| Gradient clipping | `clipnorm = 1.0` |
| Batch size | 256 |
| Maximum epochs | 15 |
| Epochs completed in saved run | 10 |
| Dropout | 0.30 |
| Callbacks | Early stopping and ReduceLROnPlateau |
| Evaluation metrics | Perplexity, Top-1 and Top-5 accuracy |

## Technology stack

### Core frameworks

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white" alt="Keras">
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
</p>

### Data, experimentation and development

<p>
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas">
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=matplotlib&logoColor=white" alt="Matplotlib">
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter">
  <img src="https://img.shields.io/badge/Hugging%20Face%20Datasets-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face Datasets">
  <img src="https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white" alt="Git">
  <img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub">
</p>

| Purpose | Tools |
|---|---|
| Programming language | Python 3.11 |
| Deep learning | TensorFlow 2.21.0, Keras |
| Web interface | Streamlit |
| Dataset loading | Hugging Face `datasets` |
| Data processing | NumPy, pandas |
| Visualization | Matplotlib |
| Experimentation | Jupyter Notebook |
| Version control | Git, GitHub |

## Repository structure

```text
LSTM-RNN/
│
├── app.py
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
│
├── notebook/
│   └── next_word_lstm_wikitext2.ipynb
│
├── data/
│   ├── train_raw.txt
│   ├── validation_raw.txt
│   └── test_raw.txt
│
├── artifacts/
│   ├── wikitext2_lstm_final.keras
│   ├── wikitext2_lstm_best.keras
│   ├── tokenizer.pkl
│   ├── training_report.json
│   ├── training_log.csv
│   └── training_curves.png
│
└── photo/
    ├── LSTM-RNN-banner.png
    └── Screenshot 2026-12-18 225656.png
```

| Path | Description |
|---|---|
| `app.py` | Streamlit application. |
| `notebook/` | Notebook containing preprocessing, training, evaluation and artifact export. |
| `data/` | Raw WikiText-2 train, validation and test split files. |
| `artifacts/` | Trained model files, tokenizer, report, training log and learning-curve plot. |
| `photo/` | README banner and application screenshot. |
| `requirements.txt` | Python dependencies. |

> **Model files required to run the app:** `artifacts/tokenizer.pkl` and either `artifacts/wikitext2_lstm_final.keras` or `artifacts/wikitext2_lstm_best.keras`. The `training_report.json` file is optional for prediction, but is needed to display the saved metrics and training history.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/samsure13003/LSTM-RNN.git
cd LSTM-RNN
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The saved model artifacts were created with Python 3.11 and TensorFlow 2.21.0. Use compatible dependency versions when loading the model.

## Run the Streamlit application

From the repository root:

```bash
streamlit run app.py
```

Open the local URL printed in the terminal. Confirm that the required model and tokenizer files are available in the `artifacts/` directory.

You can also use the [deployed application](https://lstm-rnn-ythf9gx5yyz8mo4fpbgiuh.streamlit.app/).

## Reproduce model training

1. Complete the installation steps above.
2. Open `notebook/next_word_lstm_wikitext2.ipynb` in Jupyter Notebook or JupyterLab.
3. Execute the notebook cells in order.
4. The notebook uses local raw split files when all required files are available; otherwise, it downloads WikiText-2 through Hugging Face `datasets`.
5. The notebook trains and evaluates the model, then saves the model and supporting outputs to `artifacts/`.

## Limitations and future work

### Current limitations

- The vocabulary is limited to 10,000 tokens; rare and unseen words are mapped to `<OOV>`.
- The model uses a fixed context window of 12 tokens and does not maintain longer document-level context.
- Generated text may be repetitive, grammatically incorrect or factually inaccurate.
- Teacher-forced evaluation on user-provided text is not a substitute for held-out test-set evaluation.

### Potential improvements

- Train on a larger corpus and evaluate a larger vocabulary.
- Experiment with longer context windows.
- Compare LSTM results with GRU and stacked-LSTM architectures.
- Explore hyperparameter tuning and alternative regularization strategies.
- Investigate embedding and output-weight tying.

## Contributing

Contributions, issue reports and suggestions are welcome.

1. Fork the repository.
2. Create a feature branch.
3. Make and test your changes.
4. Open a pull request describing the changes.

## License and acknowledgements

This project is licensed under the **GNU General Public License v3.0**. See the [`LICENSE`](LICENSE) file for details.

**Dataset:** WikiText-2, provided by Salesforce through Hugging Face.

**Libraries:** TensorFlow, Keras, Streamlit, NumPy, pandas, Matplotlib and Hugging Face `datasets`.

---

<div align="center">

**Developed by [samsure13003](https://github.com/samsure13003)**

If you find this project useful, consider giving the repository a ⭐.

</div>
