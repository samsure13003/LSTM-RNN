<div align="center">

<img src="photo\LSTM-RNN-banner.png" alt="LSTM-RNN WikiText-2 Next-Word Prediction banner" width="100%">

<p><sub><em>The prediction example shown in the banner is illustrative; benchmark results are reported in the Results section.</em></sub></p>

# LSTM-RNN: WikiText-2 Next-Word Prediction

### A word-level language model that predicts the next word and generates text using an LSTM neural network.

<p>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-2.21.0-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Keras-Deep%20Learning-D00000?style=for-the-badge&logo=keras&logoColor=white" alt="Keras">
  <img src="https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
</p>
<p>
  <img src="https://img.shields.io/badge/Dataset-WikiText--2-4B8BBE?style=flat-square" alt="WikiText-2">
  <img src="https://img.shields.io/badge/Model-LSTM-6A5ACD?style=flat-square" alt="LSTM">
  <img src="https://img.shields.io/badge/License-GPL--3.0-blue?style=flat-square" alt="GPL-3.0">
</p>

[Overview](#-project-overview) · [Features](#-key-features) · [Results](#-model-results) · [Installation](#-installation) · [Usage](#-run-the-application)

[**🚀 Live demo**](https://lstm-rnn-ythf9gx5yyz8mo4fpbgiuh.streamlit.app/)

</div>

---

## 📌 Project overview

**LSTM-RNN Next-Word Prediction** is a natural language processing project that learns word patterns from the **WikiText-2** dataset. Given a short sequence of words, the trained LSTM model estimates a probability for each possible next word and returns the most likely continuations.

The project includes a **Jupyter Notebook** for data preparation, model training and evaluation, plus a **Streamlit web application** for interactive predictions and text generation.

> **In simple terms:** Enter a phrase such as `the history of the` and the model suggests which word is likely to come next.

This is an educational language-modeling project. Its output represents learned statistical patterns; it is not a fact-checking or general-purpose conversational system.

## ✨ Key features

| Feature | What it does |
|---|---|
| 🔮 **Next-word prediction** | Predicts and ranks likely next words with probability scores. |
| ✍️ **Text generation** | Generates a continuation one word at a time using temperature, Top-K and Top-P sampling. |
| 🔎 **Tokenizer inspector** | Displays token IDs, unknown words (`<OOV>`), vocabulary coverage and the padded model input. |
| 📏 **Text evaluation** | Evaluates user-provided text with perplexity, Top-1 accuracy, Top-5 accuracy and token-level surprisal. |
| 📊 **Model report** | Shows saved training metrics, learning curves, model architecture and training configuration. |
| ⬇️ **Export results** | Downloads generated text, generation-step details and evaluation results. |

## 🖥️ Application preview

The deployed Streamlit interface brings the model's main capabilities together in one place.

**Try the live application:** [https://lstm-rnn-ythf9gx5yyz8mo4fpbgiuh.streamlit.app/](https://lstm-rnn-ythf9gx5yyz8mo4fpbgiuh.streamlit.app/)

<p align="center">
  <img src="photo/Screenshot%202026-12-18%20225656.png" alt="Screenshot of the LSTM next-word prediction Streamlit application" width="90%">
</p>

### Live app guide

| Tab | What you can do |
|---|---|
| 🔮 **Next-word prediction** | Enter a prompt or choose an example, view the top-ranked next word, inspect candidate probabilities, compare temperature values and see the final prompt-plus-prediction preview. |
| ✍️ **Text generation** | Generate 5–100 words from a starting phrase with temperature, Top-K and Top-P controls. Set a random seed for reproducible output, view confidence at every step and download the generated text or CSV generation log. |
| 🔎 **Tokenizer inspector** | Inspect cleaned tokens, token IDs, known/OOV status and vocabulary coverage. The app also displays the exact left-padded 12-token model input. |
| 📏 **Evaluate text** | Run teacher-forced evaluation on up to 500 tokens, optionally exclude OOV targets, view perplexity, Top-1/Top-5 accuracy and surprisal, inspect the token-level table and download a CSV report. |
| 📊 **Model report** | View saved test, validation and training metrics, training curves, epoch history, model architecture and experiment configuration. |

The sidebar displays the loaded model file, vocabulary size, context length and parameter count. Shared generation controls include prediction strategy (`Top suggestion` or `Sample`), temperature, Top-K, Top-P and the number of ranked suggestions.

## ⚙️ How it works

```mermaid
flowchart TD
    A[WikiText-2 dataset] --> B[Text cleaning]
    B --> C[Keras word tokenizer]
    C --> D[Create next-word sequences]
    D --> E[Left-pad to 12 tokens]
    E --> F[Train LSTM model]
    F --> G[Evaluate on validation and test splits]
    G --> H[Export model, tokenizer and report]
    H --> I[Streamlit application]
    I --> J[Next-word prediction]
    I --> K[Text generation]
    I --> L[Token inspection and evaluation]
```

### Model architecture

The model is a Sequential Keras network:

```text
Input: 12 token IDs
       │
       ▼
Embedding (10,000 × 128)
       │
       ▼
LSTM (256 units)
       │
       ▼
Dropout (0.30)
       │
       ▼
Dense (10,000 units, Softmax)
       │
       ▼
Probability distribution over the vocabulary
```

**How prediction works:**

1. The tokenizer converts the input words into integer IDs.
2. The sequence is truncated or left-padded to the fixed context length of 12 tokens.
3. The LSTM processes the sequence and learns contextual word patterns.
4. The Dense layer with Softmax produces a probability distribution over the 10,000-token vocabulary.
5. The application displays the highest-probability candidates or samples a continuation.

## 🧰 Tech stack

The badges below represent the main languages, frameworks and libraries used in this project.

<div align="center">

### Languages and frameworks

<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
<img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow">
<img src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white" alt="Keras">
<img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">

### Data, visualization and development

<img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy">
<img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas">
<img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=plotly&logoColor=white" alt="Matplotlib">
<img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter">
<img src="https://img.shields.io/badge/Hugging_Face_Datasets-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face Datasets">
<img src="https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white" alt="Git">
<img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub">

</div>

| Area | Technology |
|---|---|
| Programming language | Python 3.11 |
| Deep learning | TensorFlow 2.21.0 / Keras |
| Web application | Streamlit |
| Dataset loading | Hugging Face `datasets` |
| Data processing | pandas, NumPy |
| Visualization | Matplotlib |
| Experiment environment | Jupyter Notebook |
| Version control | Git and GitHub |

## 📚 Dataset and preprocessing

- **Dataset:** [WikiText-2 (raw)](https://huggingface.co/datasets/Salesforce/wikitext), provided by Salesforce on Hugging Face.
- **Splits:** Training, validation and test.
- **Local split files:** `data/train_raw.txt`, `data/validation_raw.txt` and `data/test_raw.txt`.
- **Cleaning:** Removes surrounding whitespace, empty lines and WikiText section-heading lines.
- **Tokenizer:** Keras word-level `Tokenizer`, fitted on the training text only.
- **Vocabulary limit:** 10,000 tokens, with an `<OOV>` token for words outside the retained vocabulary.
- **Sequence preparation:** Each target word is paired with up to the 12 preceding token IDs. Shorter contexts are left-padded with zeros.

### Corpus statistics

| Statistic | Value |
|---|---:|
| Cleaned training paragraphs | 17,556 |
| Training examples | 1,725,827 |
| Training-token coverage | 90.74% |
| Vocabulary limit | 10,000 |
| Context length | 12 tokens |

## 📈 Model results

The following results are reported by the notebook's saved `artifacts/training_report.json` for the held-out WikiText-2 test split.

| Metric | Result |
|---|---:|
| Train perplexity | **77.44** |
| Validation perplexity | 150.09 |
| Test perplexity | **141.94** |
| Test perplexity excluding OOV targets | 212.90 |
| Test Top-1 accuracy | **22.22%** |
| Test Top-5 accuracy | **42.37%** |
| Unigram baseline test perplexity | 594.57 |

**How to interpret these metrics:**
- **Perplexity:** Measures how uncertain the model is when predicting the next word. Lower is better.
- **Top-1 accuracy:** The percentage of positions where the model's first-choice word matches the actual next word.
- **Top-5 accuracy:** The percentage of positions where the actual next word appears among the five highest-ranked predictions.
- **Unigram baseline:** A simple frequency-based reference model. The LSTM's lower test perplexity indicates that it learned useful context beyond individual word frequency.

The application also has a separate evaluation feature for user-entered text. Those results are not the same as the held-out test-set results above.

## 🔧 Live app model configuration

The deployed application loads `wikitext2_lstm_final.keras` together with `tokenizer.pkl` and uses the saved `training_report.json` to populate the model report.

| Setting | Live app value |
|---|---:|
| Dataset | WikiText-2 (raw) |
| Vocabulary size | 10,000 |
| Context length | 12 tokens |
| Embedding dimension | 128 |
| LSTM units | 256 |
| Dropout | 0.30 |
| Batch size | 256 |
| Maximum epochs | 15 |
| Epochs completed | 10 |
| Learning rate | 0.001 |
| Training paragraphs | 17,556 |
| Training samples | 1,725,827 |
| Training-token coverage | 90.74% |
| Training time | 19.1 minutes |
| TensorFlow | 2.21.0 |

## 📁 Project structure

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
    ├── banner.png
    └── Screenshot 2026-12-18 225656.png
```

| File/folder | Description |
|---|---|
| `app.py` | Streamlit application. |
| `notebook/` | Notebook for preprocessing, training, evaluation and artifact export. |
| `data/` | Raw WikiText-2 train, validation and test split files. |
| `artifacts/` | Trained model checkpoints, tokenizer, training report, log and plot. |
| `photo/` | README banner and application screenshot. |
| `requirements.txt` | Python dependencies. |

**Required to run the app:** `artifacts/tokenizer.pkl` and either `artifacts/wikitext2_lstm_final.keras` or `artifacts/wikitext2_lstm_best.keras`. The `training_report.json` file is optional for prediction, but required to display the saved training metrics and history.

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/samsure13003/LSTM-RNN.git
cd LSTM-RNN
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> The project environment uses Python 3.11 and TensorFlow 2.21.0 to match the saved Keras model artifacts.

## ▶️ Run the application

From the project root directory:

```bash
streamlit run app.py
```

Streamlit will provide a local URL in the terminal. Open that URL in your browser to use the application.

Make sure the required model and tokenizer files are inside the `artifacts/` directory.

The current deployed version is available at [https://lstm-rnn-ythf9gx5yyz8mo4fpbgiuh.streamlit.app/](https://lstm-rnn-ythf9gx5yyz8mo4fpbgiuh.streamlit.app/).

## 🧪 Train the model

To reproduce the training workflow:

1. Set up the project environment and install the requirements.
2. Open `notebook/next_word_lstm_wikitext2.ipynb` in Jupyter Notebook or JupyterLab.
3. Run the notebook cells in order.
4. The notebook uses the local raw split files when all are available; otherwise, it downloads WikiText-2 using Hugging Face `datasets`.
5. The trained model and supporting outputs are saved in the `artifacts/` directory.

## ⚠️ Limitations and future improvements

### Current limitations

- The model uses a fixed vocabulary of 10,000 words. Rare and unseen words are mapped to `<OOV>`.
- It uses only the preceding 12 tokens and does not retain longer document-level context.
- Generated text may be repetitive, grammatically incorrect or factually inaccurate.
- Evaluation on user-provided text uses teacher forcing and should not replace evaluation on the held-out WikiText-2 test split.

### Possible future improvements

- Train on a larger text corpus and expand the vocabulary.
- Experiment with longer context windows.
- Compare the current model with GRU and stacked-LSTM architectures.
- Tune model hyperparameters and regularization.
- Explore embedding and output-weight tying.

## 🤝 Contributing

Suggestions, bug reports and improvements are welcome.

1. Fork the repository.
2. Create a feature branch.
3. Make your changes and test them.
4. Submit a pull request with a clear description of the update.

## 📄 License and acknowledgements

This project is distributed under the **GNU General Public License v3.0**. See [`LICENSE`](LICENSE) for details.

**Dataset:** WikiText-2, provided by Salesforce through Hugging Face.

**Libraries and frameworks:** TensorFlow/Keras, Streamlit, NumPy, pandas, Matplotlib and Hugging Face `datasets`.

---

<div align="center">

**Developed by [samsure13003](https://github.com/samsure13003)**

If you find this project useful, consider giving the repository a ⭐.

</div>
