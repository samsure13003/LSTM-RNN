"""
Next-Word Prediction with an LSTM — WikiText-2
Streamlit interface for the model/artifacts exported by next_word_lstm_wikitext2.ipynb.

Expected structure:
project/
├── app.py
└── artifacts/
    ├── wikitext2_lstm_final.keras
    ├── tokenizer.pkl
    └── training_report.json
"""

import html
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.text import text_to_word_sequence
from tensorflow.keras.models import load_model


# ---------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="WikiText-2 | LSTM Next-Word Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {max-width: 1250px; padding-top: 1.5rem; padding-bottom: 3rem;}
    .hero {
        padding: 1.7rem 2rem; border-radius: 18px; color: white; margin-bottom: 1.2rem;
        background: linear-gradient(120deg, #243b80, #6546a5 65%, #a33b82);
    }
    .hero h1 {color: white; margin: 0; font-size: 2.1rem;}
    .hero p {margin: .45rem 0 0; opacity: .92; font-size: 1rem;}
    .answer {
        padding: 1.1rem 1.3rem; border-radius: 14px;
        border: 1px solid rgba(120, 90, 210, .35);
        background: rgba(120, 90, 210, .08); text-align: center;
    }
    .answer .small {font-size: .78rem; text-transform: uppercase; letter-spacing: .1em; opacity: .7;}
    .answer .word {font-size: 2.4rem; font-weight: 800; color: #9b75f5;}
    .answer .prob {font-size: .95rem; opacity: .8;}
    .text-preview {
        padding: 1rem 1.2rem; border-radius: 12px; line-height: 1.8;
        background: rgba(128,128,128,.10); border-left: 4px solid #8b6ce0;
        overflow-wrap: anywhere;
    }
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIRS = [BASE_DIR / "artifacts", BASE_DIR / "model_data", BASE_DIR]


def locate_file(filename):
    for folder in ARTIFACT_DIRS:
        path = folder / filename
        if path.is_file():
            return path
    return None


@st.cache_resource(show_spinner="Loading your trained LSTM model...")
def load_assets():
    model_path = locate_file("wikitext2_lstm_final.keras")
    tokenizer_path = locate_file("tokenizer.pkl")
    report_path = locate_file("training_report.json")

    # Also accept the best checkpoint if the final export was not copied.
    if model_path is None:
        model_path = locate_file("wikitext2_lstm_best.keras")

    if model_path is None or tokenizer_path is None:
        raise FileNotFoundError(
            "Required model files were not found. Put wikitext2_lstm_final.keras "
            "(or wikitext2_lstm_best.keras) and tokenizer.pkl inside an artifacts/ "
            "folder beside app.py."
        )

    model = load_model(model_path, compile=False)
    with tokenizer_path.open("rb") as f:
        tokenizer = pickle.load(f)

    report = {}
    if report_path:
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            report = {}

    return model, tokenizer, report, model_path.name


try:
    model, tokenizer, report, model_filename = load_assets()
except Exception as exc:
    st.error("The model could not be loaded.")
    st.exception(exc)
    st.stop()

CONTEXT_LENGTH = int(model.input_shape[1])
VOCAB_SIZE = int(model.output_shape[-1])
OOV_TOKEN = tokenizer.oov_token or "<OOV>"
OOV_ID = tokenizer.word_index.get(OOV_TOKEN, 1)
NUM_WORDS = tokenizer.num_words or VOCAB_SIZE
FILTERS = tokenizer.filters
LOWER = tokenizer.lower
SPLIT = tokenizer.split

# Values written by the notebook; never manually type experiment metrics here.
CONFIG = report.get("config", {})
METRICS = report.get("metrics", {})
HISTORY = report.get("history", {})


# ---------------------------------------------------------------------
# Model/tokenizer helpers — follow notebook preprocessing and decoding
# ---------------------------------------------------------------------
def encode(text):
    return tokenizer.texts_to_sequences([text])[0]


def make_context_batch(ids):
    """Left-pad/truncate to the exact context length used during training."""
    x = np.zeros((1, CONTEXT_LENGTH), dtype=np.int32)
    context = ids[-CONTEXT_LENGTH:]
    if context:
        x[0, -len(context):] = context
    return x


@st.cache_data(show_spinner=False, max_entries=512)
def cached_raw_prediction(context_ids):
    x = make_context_batch(list(context_ids))
    return np.asarray(model.predict(x, verbose=0)[0], dtype=np.float64)


def next_word_distribution(text, temperature=1.0):
    ids = encode(text)
    if not ids:
        raise ValueError("Enter at least one word that the tokenizer can recognize.")

    probabilities = cached_raw_prediction(tuple(ids[-CONTEXT_LENGTH:])).copy()
    logits = np.log(probabilities + 1e-10) / max(float(temperature), 1e-3)
    logits -= logits.max()
    probabilities = np.exp(logits)
    probabilities[0] = 0.0       # padding
    if 0 <= OOV_ID < len(probabilities):
        probabilities[OOV_ID] = 0.0  # OOV is never suggested by the notebook helper
    total = probabilities.sum()
    if total <= 0:
        raise ValueError("No valid vocabulary predictions are available.")
    return probabilities / total


def top_predictions(probabilities, k=5):
    results = []
    for token_id in np.argsort(probabilities)[::-1]:
        word = tokenizer.index_word.get(int(token_id))
        if word and token_id != OOV_ID and probabilities[token_id] > 0:
            results.append((word, float(probabilities[token_id])))
        if len(results) >= k:
            break
    return results


def sample_word(probabilities, temperature=0.8, top_k=40, top_p=0.95, rng=None):
    """Temperature/top-k/top-p sampling, matching the notebook's decoding approach."""
    rng = rng or np.random.default_rng()
    order = np.argsort(probabilities)[::-1]
    if top_k and top_k > 0:
        order = order[:top_k]
    q = probabilities[order].copy()
    if q.sum() <= 0:
        return int(np.argmax(probabilities))
    if top_p < 1.0:
        cumulative = np.cumsum(q) / q.sum()
        keep = int(np.searchsorted(cumulative, top_p, side="left")) + 1
        order, q = order[:keep], q[:keep]
    q = q / q.sum()
    return int(rng.choice(order, p=q))


def generate_text(seed_text, n_words=25, temperature=0.8, top_k=40, top_p=0.95, seed=None):
    ids = encode(seed_text)
    if not ids:
        raise ValueError("Please enter a seed containing at least one known token.")
    rng = np.random.default_rng(seed)
    generated = []
    steps = []

    for step in range(1, int(n_words) + 1):
        context = make_context_batch(ids)[0]
        raw = cached_raw_prediction(tuple(ids[-CONTEXT_LENGTH:])).copy()
        logits = np.log(raw + 1e-10) / max(float(temperature), 1e-3)
        logits -= logits.max()
        p = np.exp(logits)
        p[0] = 0.0
        if 0 <= OOV_ID < len(p):
            p[OOV_ID] = 0.0
        p /= p.sum()

        token_id = sample_word(p, temperature, top_k, top_p, rng)
        word = tokenizer.index_word.get(token_id)
        if not word:
            break

        alternatives = top_predictions(p, 3)
        steps.append({
            "Step": step,
            "Generated word": word,
            "Probability": float(p[token_id]),
            "Other likely words": ", ".join(f"{w} ({v:.1%})" for w, v in alternatives),
        })
        generated.append(word)
        ids.append(token_id)

    return generated, pd.DataFrame(steps)


def inspect_tokens(text):
    words = text_to_word_sequence(text, filters=FILTERS, lower=LOWER, split=SPLIT)
    rows = []
    for word in words:
        token_id = tokenizer.word_index.get(word)
        in_vocab = token_id is not None and token_id < NUM_WORDS and token_id < VOCAB_SIZE
        rows.append({
            "Token": word,
            "Token ID": int(token_id) if in_vocab else int(OOV_ID),
            "Status": "Known" if in_vocab else "OOV",
        })
    return words, pd.DataFrame(rows)


def evaluate_text(text, max_tokens=500, ignore_oov=False):
    """Teacher-forced evaluation on the user's text, using notebook context alignment."""
    ids = encode(text)[: max_tokens + 1]
    if len(ids) < 2:
        return None

    contexts = [ids[max(0, i - CONTEXT_LENGTH):i] for i in range(1, len(ids))]
    targets = np.asarray(ids[1:], dtype=np.int32)
    x = np.zeros((len(contexts), CONTEXT_LENGTH), dtype=np.int32)
    for row, context in enumerate(contexts):
        if context:
            x[row, -len(context):] = context[-CONTEXT_LENGTH:]

    probs = model.predict(x, verbose=0, batch_size=256)
    p_actual = probs[np.arange(len(targets)), targets]
    top5_ids = np.argpartition(probs, -min(5, probs.shape[1]), axis=1)[:, -min(5, probs.shape[1]):]
    predicted = probs.argmax(axis=1)
    mask = np.ones(len(targets), dtype=bool)
    if ignore_oov:
        mask &= targets != OOV_ID
    if not mask.any():
        return None

    nll = -np.log(p_actual + 1e-10)
    rows = pd.DataFrame({
        "Context (last 5)": [
            " ".join(tokenizer.index_word.get(int(t), OOV_TOKEN) for t in c[-5:])
            for c in contexts
        ],
        "Actual next word": [tokenizer.index_word.get(int(t), OOV_TOKEN) for t in targets],
        "Model prediction": [tokenizer.index_word.get(int(t), OOV_TOKEN) for t in predicted],
        "P(actual)": p_actual,
        "Surprisal": nll,
        "Top-5 correct": [(int(t) in row) for t, row in zip(targets, top5_ids)],
    })
    rows = rows.loc[mask].reset_index(drop=True)

    return {
        "loss": float(nll[mask].mean()),
        "perplexity": float(np.exp(nll[mask].mean())),
        "top1": float((predicted[mask] == targets[mask]).mean()),
        "top5": float(rows["Top-5 correct"].mean()),
        "count": int(mask.sum()),
        "table": rows,
    }


# ---------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Generation settings")
    strategy = st.radio("Prediction strategy", ["Top suggestion", "Sample"], index=0)
    temperature = st.slider(
        "Temperature", 0.1, 2.0, 0.8, 0.05,
        help="Lower values make the distribution sharper; higher values make it more diverse.",
    )
    top_k = st.slider("Top-k", 1, 100, 40, help="Sampling considers only the k most likely words.")
    top_p = st.slider("Top-p (nucleus)", 0.1, 1.0, 0.95, 0.05)
    suggestion_count = st.slider("Number of suggestions", 3, 10, 5)
    st.divider()
    st.subheader("📦 Loaded model")
    st.metric("Vocabulary size", f"{VOCAB_SIZE:,}")
    st.metric("Context length", CONTEXT_LENGTH)
    st.metric("Model parameters", f"{model.count_params():,}")
    st.caption(f"Model file: `{model_filename}`")
    if CONFIG:
        st.caption(f"Dataset: {CONFIG.get('dataset', 'WikiText-2')}")


# ---------------------------------------------------------------------
# Header and tabs
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🧠 LSTM Next-Word Predictor</h1>
        <p>A word-level language model trained on WikiText-2. Predict the next word,
        generate text, inspect tokenization, and evaluate predictions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

predict_tab, generate_tab, tokenizer_tab, evaluate_tab, report_tab = st.tabs([
    "🔮 Next-word prediction",
    "✍️ Text generation",
    "🔎 Tokenizer inspector",
    "📏 Evaluate text",
    "📊 Model report",
])


# ---------------------------------------------------------------------
# Tab 1 — interactive next-word prediction
# ---------------------------------------------------------------------
with predict_tab:
    st.subheader("What word comes next?")
    st.write("Enter a phrase and the model will rank possible next words using its learned WikiText-2 language patterns.")

    examples = [
        "the history of the",
        "the game was released in",
        "he was born in",
        "in addition to the",
    ]
    if "prompt_text" not in st.session_state:
        st.session_state.prompt_text = examples[0]

    st.text_area("Your prompt", key="prompt_text", height=110,
                 placeholder="Start typing a sentence or phrase...")
    ecols = st.columns(len(examples))
    for col, example in zip(ecols, examples):
        col.button(example, key=f"example_{example}", use_container_width=True,
                   on_click=lambda value=example: st.session_state.update(prompt_text=value))

    prompt = st.session_state.prompt_text.strip()
    if prompt:
        try:
            ids = encode(prompt)
            probs = next_word_distribution(prompt, temperature)
            suggestions = top_predictions(probs, suggestion_count)

            if not ids:
                st.warning("The tokenizer did not recognize any words in this prompt.")
            elif suggestions:
                st.markdown("#### Most likely continuation")
                best_word, best_prob = suggestions[0]
                st.markdown(
                    f'<div class="answer"><div class="small">Top next word</div>'
                    f'<div class="word">{html.escape(best_word)}</div>'
                    f'<div class="prob">{best_prob:.2%} model probability</div></div>',
                    unsafe_allow_html=True,
                )
                st.markdown("")
                st.markdown("#### Other candidate words")
                for word, probability in suggestions:
                    c1, c2 = st.columns([1, 3])
                    c1.write(f"**{word}**")
                    c2.progress(min(max(probability, 0.0), 1.0), text=f"{probability:.2%}")

                st.markdown(
                    f'<div class="text-preview">{html.escape(prompt)} '
                    f'<b>{html.escape(best_word)}</b></div>',
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"Model context: {min(len(ids), CONTEXT_LENGTH)}/{CONTEXT_LENGTH} tokens. "
                    + ("Older prompt words are truncated." if len(ids) > CONTEXT_LENGTH else "Input is left-padded when needed.")
                )

                with st.expander("Explore the probability distribution"):
                    chart_df = pd.DataFrame(suggestions, columns=["Word", "Probability"]).set_index("Word")
                    st.bar_chart(chart_df)
                    entropy = float(-(probs[probs > 0] * np.log(probs[probs > 0])).sum())
                    st.caption(f"Prediction entropy: {entropy:.3f} nats. Higher entropy means the model is less certain.")

                with st.expander("Compare temperature values"):
                    raw = cached_raw_prediction(tuple(ids[-CONTEXT_LENGTH:])).copy()
                    rows = {}
                    words = [w for w, _ in suggestions]
                    for temp in [0.3, 0.5, 0.8, 1.0, 1.5]:
                        z = np.log(raw + 1e-10) / temp
                        z -= z.max()
                        q = np.exp(z)
                        q[0] = 0
                        if 0 <= OOV_ID < len(q):
                            q[OOV_ID] = 0
                        q /= q.sum()
                        rows[f"T={temp}"] = [q[tokenizer.word_index[w]] for w in words]
                    st.dataframe(pd.DataFrame(rows, index=words).style.format("{:.2%}"),
                                 use_container_width=True)
            else:
                st.warning("No valid next-word candidates were found.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


# ---------------------------------------------------------------------
# Tab 2 — autoregressive text generation
# ---------------------------------------------------------------------
with generate_tab:
    st.subheader("Generate text one word at a time")
    st.write("The model repeatedly predicts a word and appends it to the context for the next prediction.")

    col1, col2 = st.columns([3, 1])
    seed_text = col1.text_input("Starting phrase", "the history of the", key="generation_seed")
    word_count = col2.slider("Words to generate", 5, 100, 25)
    g1, g2, g3 = st.columns(3)
    gen_temp = g1.slider("Generation temperature", 0.1, 2.0, 0.8, 0.05, key="gen_temp")
    gen_top_k = g2.slider("Generation top-k", 1, 100, 40, key="gen_top_k")
    gen_top_p = g3.slider("Generation top-p", 0.1, 1.0, 0.95, 0.05, key="gen_top_p")
    seed_value = st.number_input("Random seed (same seed + settings = reproducible output)", 0, 999999, 42)

    if st.button("✨ Generate text", type="primary", use_container_width=True):
        try:
            generated_words, step_log = generate_text(
                seed_text, word_count, gen_temp, gen_top_k, gen_top_p,
                seed=int(seed_value),
            )
            st.session_state.generated_text = seed_text.strip() + (
                " " + " ".join(generated_words) if generated_words else ""
            )
            st.session_state.generation_log = step_log

        except Exception as exc:
            st.error(str(exc))

    if st.session_state.get("generated_text"):
        st.markdown("#### Generated result")
        st.markdown(
            f'<div class="text-preview">{html.escape(st.session_state.generated_text)}</div>',
            unsafe_allow_html=True,
        )
        result = st.session_state.generated_text
        log = st.session_state.get("generation_log", pd.DataFrame())
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Download generated text", result,
                           file_name="lstm_generated_text.txt", use_container_width=True)
        d2.download_button("⬇️ Download generation log (CSV)", log.to_csv(index=False),
                           file_name="generation_steps.csv", mime="text/csv",
                           use_container_width=True)
        if not log.empty:
            st.markdown("#### Confidence at each generation step")
            st.line_chart(log.set_index("Step")["Probability"])
            with st.expander("View each generated word"):
                st.dataframe(log, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------
# Tab 3 — tokenizer inspector
# ---------------------------------------------------------------------
with tokenizer_tab:
    st.subheader("See how the tokenizer processes your text")
    st.write("The model does not read raw sentences. Keras converts words into integer token IDs.")
    token_input = st.text_area("Text to inspect", "The history of the game was released in 2011.",
                               height=100, key="token_inspector_input")
    words, token_df = inspect_tokens(token_input)

    st.markdown(f"**Tokenizer output:** `{' '.join(words) if words else '(no tokens)'}`")
    if not token_df.empty:
        known_count = int((token_df["Status"] == "Known").sum())
        oov_count = len(token_df) - known_count
        a, b, c = st.columns(3)
        a.metric("Total tokens", len(token_df))
        b.metric("Known tokens", known_count)
        c.metric("OOV tokens", oov_count)
        st.metric("Vocabulary coverage", f"{known_count / len(token_df):.1%}")
        st.dataframe(token_df, use_container_width=True, hide_index=True)

        token_ids = [int(row) for row in token_df["Token ID"].tolist()]
        context = np.zeros(CONTEXT_LENGTH, dtype=np.int32)
        selected = token_ids[-CONTEXT_LENGTH:]
        if selected:
            context[-len(selected):] = selected
        st.markdown("**Actual model input (left-padded context vector):**")
        st.code(str(context.tolist()))
        st.caption("0 represents padding. Unknown words are mapped to the tokenizer's OOV ID.")
    else:
        st.info("Enter some text to inspect its tokens.")


# ---------------------------------------------------------------------
# Tab 4 — teacher-forced evaluation
# ---------------------------------------------------------------------
with evaluate_tab:
    st.subheader("Evaluate the model on a paragraph")
    st.write(
        "Teacher-forced evaluation gives the model the real previous words at each position, "
        "then checks how well it predicts the actual next word."
    )
    eval_default = (
        "The game was released in Japan in 2011 and received positive reviews from critics. "
        "It was developed by a small team and published for the PlayStation Portable."
    )
    evaluation_text = st.text_area("Paste text to evaluate (up to 500 tokens)", eval_default, height=150)
    ignore_oov = st.checkbox("Exclude OOV target words from the metrics", value=False,
                             help="Useful when evaluating words outside the model's limited vocabulary.")

    if st.button("📏 Evaluate paragraph", type="primary"):
        result = evaluate_text(evaluation_text, ignore_oov=ignore_oov)
        st.session_state.evaluation_result = result

    result = st.session_state.get("evaluation_result")
    if result:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Perplexity", f"{result['perplexity']:.2f}", help="Lower is better.")
        m2.metric("Top-1 accuracy", f"{result['top1']:.2%}")
        m3.metric("Top-5 accuracy", f"{result['top5']:.2%}")
        m4.metric("Tokens evaluated", f"{result['count']:,}")
        st.caption("Surprisal = −log(probability assigned to the actual next word). Large values indicate surprising words.")
        st.line_chart(result["table"]["Surprisal"])
        st.dataframe(
            result["table"],
            use_container_width=True,
            hide_index=True,
            column_config={
                "P(actual)": st.column_config.NumberColumn(format="%.5f"),
                "Surprisal": st.column_config.NumberColumn(format="%.3f"),
            },
        )
        st.download_button(
            "⬇️ Download evaluation details (CSV)",
            result["table"].to_csv(index=False),
            file_name="lstm_text_evaluation.csv",
            mime="text/csv",
        )
    elif result is None and "evaluation_result" in st.session_state:
        st.warning("There were not enough eligible tokens to calculate the metrics.")


# ---------------------------------------------------------------------
# Tab 5 — actual notebook report
# ---------------------------------------------------------------------
with report_tab:
    st.subheader("Training and test results from the notebook")
    if METRICS:
        a, b, c, d = st.columns(4)
        a.metric("Test perplexity", f"{METRICS.get('test_ppl', float('nan')):.2f}")
        b.metric("Test top-1 accuracy", f"{METRICS.get('test_top1', float('nan')):.2%}")
        c.metric("Test top-5 accuracy", f"{METRICS.get('test_top5', float('nan')):.2%}")
        d.metric("Validation perplexity", f"{METRICS.get('val_ppl', float('nan')):.2f}")

        e, f, g = st.columns(3)
        e.metric("Train perplexity", f"{METRICS.get('train_ppl', float('nan')):.2f}")
        f.metric("Test perplexity (excluding OOV)", f"{METRICS.get('test_ppl_excl_oov', float('nan')):.2f}")
        g.metric("Unigram baseline perplexity", f"{METRICS.get('unigram_ppl', float('nan')):.2f}")

        baseline = METRICS.get("unigram_ppl")
        test_ppl = METRICS.get("test_ppl")
        if baseline and test_ppl:
            improvement = baseline / test_ppl
            st.info(f"The unigram baseline has {improvement:.2f}× the test perplexity of this LSTM. "
                    "A lower perplexity indicates better next-word probability estimates.")
    else:
        st.info("No training_report.json was found. Copy the report exported by the notebook into artifacts/.")

    if HISTORY:
        history_df = pd.DataFrame(HISTORY)
        history_df.index = np.arange(1, len(history_df) + 1)
        history_df.index.name = "Epoch"

        st.markdown("#### Training curves")
        loss_cols = [c for c in ["loss", "val_loss"] if c in history_df]
        acc_cols = [c for c in ["accuracy", "val_accuracy", "top5_accuracy", "val_top5_accuracy"] if c in history_df]
        ppl_df = pd.DataFrame(index=history_df.index)
        for source, label in [("loss", "Train perplexity"), ("val_loss", "Validation perplexity")]:
            if source in history_df:
                ppl_df[label] = np.exp(history_df[source])

        left, right = st.columns(2)
        with left:
            if loss_cols:
                st.caption("Cross-entropy loss")
                st.line_chart(history_df[loss_cols])
            if not ppl_df.empty:
                st.caption("Perplexity (exp of loss)")
                st.line_chart(ppl_df)
        with right:
            if acc_cols:
                st.caption("Accuracy")
                st.line_chart(history_df[acc_cols])

        best_epoch = int(np.argmin(history_df["val_loss"].values) + 1) if "val_loss" in history_df else None
        if best_epoch:
            st.success(f"Best validation-loss epoch in the saved history: {best_epoch}.")
        with st.expander("View epoch-by-epoch training history"):
            st.dataframe(history_df, use_container_width=True)

    st.markdown("#### Model architecture")
    architecture = []
    for layer in model.layers:
        try:
            output_shape = str(layer.output.shape)
        except Exception:
            output_shape = "See model summary"
        architecture.append({
            "Layer": layer.name,
            "Layer type": layer.__class__.__name__,
            "Output shape": output_shape,
            "Parameters": layer.count_params(),
        })
    st.dataframe(pd.DataFrame(architecture), use_container_width=True, hide_index=True)

    if CONFIG:
        st.markdown("#### Training configuration")
        config_view = {
            "Dataset": CONFIG.get("dataset"),
            "Vocabulary size": CONFIG.get("vocab_size"),
            "Context length": CONFIG.get("context_length"),
            "Embedding dimension": CONFIG.get("embed_dim"),
            "LSTM units": CONFIG.get("lstm_units"),
            "Dropout": CONFIG.get("dropout"),
            "Batch size": CONFIG.get("batch_size"),
            "Maximum epochs": CONFIG.get("max_epochs"),
            "Epochs completed": CONFIG.get("epochs_run"),
            "Learning rate": CONFIG.get("learning_rate"),
            "Training paragraphs": CONFIG.get("train_paragraphs"),
            "Training samples": CONFIG.get("train_samples"),
            "Training-token coverage": CONFIG.get("oov_coverage"),
            "Training time (minutes)": CONFIG.get("train_minutes"),
            "TensorFlow version": CONFIG.get("tensorflow"),
        }
        st.dataframe(pd.DataFrame({"Setting": config_view.keys(), "Value": config_view.values()}),
                     use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "Built with Streamlit, TensorFlow/Keras and a word-level LSTM trained on WikiText-2. "
    "Predictions are model probabilities, not guaranteed factual continuations."
)
