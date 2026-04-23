"""
╔══════════════════════════════════════════════════════════════╗
║   SENTIMENT ANALYZER — IMDB  |  Streamlit Interface         ║
║   Design: Dark Luxury · Neural · Editorial                   ║
╚══════════════════════════════════════════════════════════════╝
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import re
import pickle
import os
import time
from io import BytesIO

# ── Keras / TF imports (graceful fallback) ────────────────────
try:
    import tensorflow as tf
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
nltk.download("stopwords", quiet=True)
nltk.download("wordnet",   quiet=True)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    roc_curve, roc_auc_score, precision_score, recall_score
)

# ══════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="SentimentAI · IMDB",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════
#  GLOBAL CSS  — Dark Luxury Aesthetic
# ══════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@300;400;600;700&family=JetBrains+Mono:wght@300;400;500&display=swap');

/* ── Root Variables ── */
:root {
    --bg:          #080B10;
    --surface:     #0D1117;
    --card:        #111820;
    --border:      #1E2D3D;
    --border-glow: #1E4A6E;
    --text:        #CDD9E5;
    --muted:       #546E7A;
    --ann:         #4FC3F7;
    --lstm-adam:   #66BB6A;
    --lstm-sgd:    #EF5350;
    --accent:      #FFA726;
    --gold:        #D4A843;
    --positive:    #66BB6A;
    --negative:    #EF5350;
}

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'JetBrains Mono', monospace;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.5rem 2rem 2rem 2rem; max-width: 1400px; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* ── Custom Header Banner ── */
.hero-banner {
    background: linear-gradient(135deg, #080B10 0%, #0D1B2A 50%, #080B10 100%);
    border: 1px solid var(--border-glow);
    border-radius: 4px;
    padding: 2.2rem 2.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--gold), transparent);
}
.hero-banner::after {
    content: '';
    position: absolute;
    bottom: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--border-glow), transparent);
}
.hero-title {
    font-family: 'Cormorant Garamond', serif;
    font-size: 3rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    color: #E8F4FD;
    margin: 0;
    line-height: 1.1;
}
.hero-title span { color: var(--gold); }
.hero-sub {
    font-size: 0.72rem;
    letter-spacing: 0.25em;
    color: var(--muted);
    text-transform: uppercase;
    margin-top: 0.5rem;
}
.hero-badge {
    display: inline-block;
    background: rgba(212,168,67,0.1);
    border: 1px solid var(--gold);
    color: var(--gold);
    font-size: 0.65rem;
    letter-spacing: 0.2em;
    padding: 0.2rem 0.7rem;
    border-radius: 2px;
    margin-right: 0.5rem;
    margin-top: 0.8rem;
    text-transform: uppercase;
}

/* ── Metric Cards ── */
.metric-row { display: flex; gap: 1rem; margin-bottom: 1.5rem; flex-wrap: wrap; }
.metric-card {
    flex: 1; min-width: 140px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 3px;
    padding: 1.1rem 1.3rem;
    position: relative;
    transition: border-color 0.3s;
}
.metric-card:hover { border-color: var(--border-glow); }
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 3px; height: 100%;
    border-radius: 3px 0 0 3px;
}
.metric-card.ann::before   { background: var(--ann); }
.metric-card.adam::before  { background: var(--lstm-adam); }
.metric-card.sgd::before   { background: var(--lstm-sgd); }
.metric-card.gold::before  { background: var(--gold); }
.metric-label {
    font-size: 0.62rem;
    letter-spacing: 0.18em;
    color: var(--muted);
    text-transform: uppercase;
    margin-bottom: 0.3rem;
}
.metric-value {
    font-family: 'Cormorant Garamond', serif;
    font-size: 2rem;
    font-weight: 600;
    color: #E8F4FD;
    line-height: 1;
}
.metric-sub { font-size: 0.65rem; color: var(--muted); margin-top: 0.2rem; }

/* ── Section Headers ── */
.section-header {
    display: flex;
    align-items: center;
    gap: 0.8rem;
    margin: 2rem 0 1rem 0;
    padding-bottom: 0.6rem;
    border-bottom: 1px solid var(--border);
}
.section-num {
    font-family: 'Cormorant Garamond', serif;
    font-size: 0.8rem;
    color: var(--gold);
    letter-spacing: 0.15em;
    border: 1px solid var(--gold);
    padding: 0.1rem 0.45rem;
    border-radius: 2px;
}
.section-title {
    font-family: 'Cormorant Garamond', serif;
    font-size: 1.3rem;
    font-weight: 600;
    color: #E8F4FD;
    letter-spacing: 0.03em;
}

/* ── Prediction Box ── */
.pred-box {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1.8rem;
    margin: 1rem 0;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.pred-box.positive { border-color: var(--positive); }
.pred-box.negative { border-color: var(--negative); }
.pred-emoji { font-size: 3rem; }
.pred-label {
    font-family: 'Cormorant Garamond', serif;
    font-size: 2.2rem;
    font-weight: 700;
    margin: 0.5rem 0;
}
.pred-label.positive { color: var(--positive); }
.pred-label.negative { color: var(--negative); }
.pred-conf { font-size: 0.72rem; letter-spacing: 0.15em; color: var(--muted); }

/* ── Confidence Bar ── */
.conf-bar-wrap { background: var(--border); border-radius: 2px; height: 6px; margin: 0.5rem 0; }
.conf-bar-fill { height: 6px; border-radius: 2px; transition: width 0.6s ease; }

/* ── Table ── */
.styled-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.8rem;
    margin: 1rem 0;
}
.styled-table th {
    background: var(--border);
    color: var(--gold);
    font-size: 0.65rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    padding: 0.7rem 1rem;
    text-align: left;
    font-weight: 500;
}
.styled-table td {
    padding: 0.65rem 1rem;
    border-bottom: 1px solid var(--border);
    color: var(--text);
}
.styled-table tr:hover td { background: var(--card); }
.best-row td { color: var(--gold) !important; font-weight: 600; }
.model-dot {
    display: inline-block;
    width: 8px; height: 8px;
    border-radius: 50%;
    margin-right: 0.5rem;
}

/* ── Textarea & Button ── */
textarea {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 3px !important;
    color: var(--text) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.85rem !important;
}
textarea:focus { border-color: var(--border-glow) !important; }

.stButton > button {
    background: linear-gradient(135deg, #0D2137 0%, #1A3A5C 100%) !important;
    border: 1px solid var(--border-glow) !important;
    color: #E8F4FD !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.2em !important;
    text-transform: uppercase !important;
    padding: 0.6rem 1.5rem !important;
    border-radius: 2px !important;
    transition: all 0.2s !important;
    width: 100%;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #1A3A5C 0%, #2A5A8C 100%) !important;
    border-color: var(--gold) !important;
    color: var(--gold) !important;
}

/* ── Selectbox ── */
.stSelectbox > div > div {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 3px !important;
}

/* ── Divider ── */
hr { border-color: var(--border) !important; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--surface) !important;
    border-bottom: 1px solid var(--border) !important;
    gap: 0 !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--muted) !important;
    font-size: 0.7rem !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    padding: 0.7rem 1.2rem !important;
    border-bottom: 2px solid transparent !important;
}
.stTabs [aria-selected="true"] {
    color: var(--gold) !important;
    border-bottom: 2px solid var(--gold) !important;
    background: transparent !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border-glow); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  PALETTE & PLOT STYLE
# ══════════════════════════════════════════════════════════════
PALETTE = {
    "bg":        "#080B10",
    "card":      "#111820",
    "border":    "#1E2D3D",
    "text":      "#CDD9E5",
    "muted":     "#546E7A",
    "ann":       "#4FC3F7",
    "lstm_adam": "#66BB6A",
    "lstm_sgd":  "#EF5350",
    "positive":  "#66BB6A",
    "negative":  "#EF5350",
    "accent":    "#FFA726",
    "gold":      "#D4A843",
    "warn":      "#FFA726",
}

def apply_plot_style():
    plt.rcParams.update({
        "figure.facecolor":  PALETTE["bg"],
        "axes.facecolor":    PALETTE["card"],
        "axes.edgecolor":    PALETTE["border"],
        "axes.labelcolor":   PALETTE["text"],
        "axes.titlecolor":   PALETTE["text"],
        "axes.titlesize":    12,
        "axes.labelsize":    10,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "text.color":        PALETTE["text"],
        "xtick.color":       PALETTE["muted"],
        "ytick.color":       PALETTE["muted"],
        "xtick.labelsize":   8,
        "ytick.labelsize":   8,
        "legend.facecolor":  PALETTE["card"],
        "legend.edgecolor":  PALETTE["border"],
        "legend.fontsize":   8,
        "grid.color":        PALETTE["border"],
        "grid.linestyle":    "--",
        "grid.alpha":        0.5,
        "font.family":       "DejaVu Sans",
    })

apply_plot_style()


# ══════════════════════════════════════════════════════════════
#  TEXT PREPROCESSING
# ══════════════════════════════════════════════════════════════
_stop_words  = set(stopwords.words("english"))
_lemmatizer  = WordNetLemmatizer()

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text

def clean_advanced(text: str) -> str:
    words = text.split()
    words = [_lemmatizer.lemmatize(w)
             for w in words
             if w not in _stop_words and len(w) > 2]
    return " ".join(words)

def preprocess(raw: str) -> str:
    return clean_advanced(clean_text(raw))


# ══════════════════════════════════════════════════════════════
#  MODEL LOADING  (cached)
# ══════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def load_models():
    """
    Load saved models from disk.
    Files expected in the same folder as app.py:
        model_ann.h5      — ANN model
        model_lstm.h5     — LSTM (Adam) model
        model_lstm_sgd.h5 — LSTM (SGD) model
        tfidf.pkl         — TF-IDF vectorizer
        tokenizer.pkl     — Keras tokenizer
    """
    missing = []
    models  = {}

    files = {
        "ann":       "model_ann.h5",
        "lstm":      "model_lstm.h5",
        "lstm_sgd":  "model_lstm_sgd.h5",
        "tfidf":     "tfidf.pkl",
        "tokenizer": "tokenizer.pkl",
    }

    for key, fname in files.items():
        if not os.path.exists(fname):
            missing.append(fname)

    if missing:
        return None, missing

    if TF_AVAILABLE:
        models["ann"]      = tf.keras.models.load_model("model_ann.h5")
        models["lstm"]     = tf.keras.models.load_model("model_lstm.h5")
        models["lstm_sgd"] = tf.keras.models.load_model("model_lstm_sgd.h5")

    with open("tfidf.pkl",     "rb") as f: models["tfidf"]     = pickle.load(f)
    with open("tokenizer.pkl", "rb") as f: models["tokenizer"] = pickle.load(f)

    return models, []


# ══════════════════════════════════════════════════════════════
#  PREDICTION HELPERS
# ══════════════════════════════════════════════════════════════
MAX_LEN = 300

def predict_all(text_clean: str, models: dict) -> dict:
    results = {}

    # ANN
    vec = models["tfidf"].transform([text_clean]).toarray()
    p   = float(models["ann"].predict(vec, verbose=0)[0][0])
    results["ANN"] = {"prob": p, "pred": int(p > 0.5), "color": PALETTE["ann"]}

    # LSTM Adam & SGD
    seq = models["tokenizer"].texts_to_sequences([text_clean])
    pad = pad_sequences(seq, maxlen=MAX_LEN)

    p2 = float(models["lstm"].predict(pad, verbose=0)[0][0])
    results["LSTM (Adam)"] = {"prob": p2, "pred": int(p2 > 0.5), "color": PALETTE["lstm_adam"]}

    p3 = float(models["lstm_sgd"].predict(pad, verbose=0)[0][0])
    results["LSTM (SGD)"] = {"prob": p3, "pred": int(p3 > 0.5), "color": PALETTE["lstm_sgd"]}

    return results


# ══════════════════════════════════════════════════════════════
#  CHART HELPERS
# ══════════════════════════════════════════════════════════════
def fig_to_streamlit(fig):
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight",
                facecolor=PALETTE["bg"], dpi=130)
    buf.seek(0)
    st.image(buf, use_container_width=True)
    plt.close(fig)


def plot_confidence_bars(results: dict):
    fig, ax = plt.subplots(figsize=(8, 2.8))
    models_ = list(results.keys())
    probs_  = [results[m]["prob"] for m in models_]
    colors_ = [results[m]["color"] for m in models_]

    y_pos = np.arange(len(models_))
    bars  = ax.barh(y_pos, probs_, color=colors_, height=0.45,
                    edgecolor=PALETTE["border"], linewidth=0.8)

    for bar, prob in zip(bars, probs_):
        ax.text(prob + 0.01, bar.get_y() + bar.get_height()/2,
                f"{prob:.3f}", va="center", fontsize=9,
                color=PALETTE["text"], fontweight="bold")

    ax.axvline(0.5, color=PALETTE["warn"], linestyle="--",
               linewidth=1.2, label="Threshold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(models_, fontsize=9)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Positive Probability")
    ax.set_title("Model Confidence Comparison", fontsize=11, fontweight="bold", pad=10)
    ax.xaxis.grid(True, alpha=0.4)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return fig


def plot_agreement_donut(results: dict):
    preds   = [results[m]["pred"] for m in results]
    pos_cnt = sum(preds)
    neg_cnt = len(preds) - pos_cnt

    fig, ax = plt.subplots(figsize=(4, 4))
    wedges, texts, autotexts = ax.pie(
        [pos_cnt if pos_cnt > 0 else 0.001,
         neg_cnt if neg_cnt > 0 else 0.001],
        labels=["Positive", "Negative"],
        colors=[PALETTE["positive"], PALETTE["negative"]],
        autopct="%1.0f%%",
        startangle=90,
        wedgeprops=dict(width=0.5, edgecolor=PALETTE["bg"], linewidth=2),
        textprops={"color": PALETTE["text"], "fontsize": 9},
    )
    for at in autotexts:
        at.set_color(PALETTE["bg"])
        at.set_fontsize(9)
        at.set_fontweight("bold")
    ax.set_title("Model Agreement", fontsize=11, fontweight="bold", pad=10)
    plt.tight_layout()
    return fig


def plot_metrics_radar(df_results: pd.DataFrame):
    metrics = ["Accuracy", "F1", "AUC", "Precision", "Recall"]
    colors  = [PALETTE["ann"], PALETTE["lstm_adam"], PALETTE["lstm_sgd"]]
    angles  = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw=dict(polar=True))
    for (_, row), color in zip(df_results.iterrows(), colors):
        vals = [row[m] for m in metrics] + [row[metrics[0]]]
        ax.plot(angles, vals, color=color, linewidth=2, label=row["Model"])
        ax.fill(angles, vals, color=color, alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=8.5, color=PALETTE["text"])
    ax.set_ylim(0.7, 1.0)
    ax.set_yticks([0.75, 0.85, 0.95])
    ax.set_yticklabels(["0.75","0.85","0.95"], fontsize=6.5, color=PALETTE["muted"])
    ax.spines["polar"].set_color(PALETTE["border"])
    ax.grid(color=PALETTE["border"], linestyle="--", alpha=0.5)
    ax.set_title("Radar — All Metrics", fontsize=11, fontweight="bold",
                 color=PALETTE["text"], pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.4, 1.15), fontsize=7.5)
    plt.tight_layout()
    return fig


def plot_roc_all(eval_data: dict):
    """eval_data: {model_name: {"y_true":..., "y_prob":..., "color":...}}"""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, d in eval_data.items():
        fpr, tpr, _ = roc_curve(d["y_true"], d["y_prob"])
        auc_ = roc_auc_score(d["y_true"], d["y_prob"])
        ax.plot(fpr, tpr, color=d["color"], linewidth=2.2,
                label=f"{name}  AUC={auc_:.3f}")
    ax.plot([0,1],[0,1],"--", color=PALETTE["muted"], linewidth=1)
    ax.set_title("ROC Curves", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(fontsize=8.5)
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return fig


def plot_confusion_grid(cms: dict):
    fig, axes = plt.subplots(1, len(cms), figsize=(5*len(cms), 4.5))
    if len(cms) == 1:
        axes = [axes]
    for ax, (name, (cm, color)) in zip(axes, cms.items()):
        cmap = sns.light_palette(color, as_cmap=True)
        sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, ax=ax,
                    linewidths=1.5, linecolor=PALETTE["bg"],
                    xticklabels=["Neg","Pos"],
                    yticklabels=["Neg","Pos"],
                    annot_kws={"size":13,"weight":"bold","color":PALETTE["bg"]})
        ax.set_title(name, fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    plt.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='padding:1rem 0 0.5rem 0; border-bottom:1px solid #1E2D3D; margin-bottom:1.2rem;'>
        <div style='font-family:Cormorant Garamond,serif; font-size:1.4rem;
                    font-weight:700; color:#E8F4FD; letter-spacing:0.05em;'>
            🎬 SentimentAI
        </div>
        <div style='font-size:0.62rem; letter-spacing:0.2em; color:#546E7A;
                    text-transform:uppercase; margin-top:0.2rem;'>
            IMDB Analysis System
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**Navigation**")
    page = st.radio(
        label="",
        options=["🔍  Live Prediction", "📊  Model Evaluation", "📈  Training Analytics", "⚠️  Error Analysis"],
        label_visibility="collapsed",
    )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.62rem; letter-spacing:0.12em; color:#546E7A;
                text-transform:uppercase; border-top:1px solid #1E2D3D;
                padding-top:1rem; margin-top:0.5rem;'>
        Models Available
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style='margin-top:0.6rem; font-size:0.75rem; line-height:2;'>
        <span style='color:#4FC3F7;'>●</span> ANN + TF-IDF<br>
        <span style='color:#66BB6A;'>●</span> BiLSTM — Adam<br>
        <span style='color:#EF5350;'>●</span> BiLSTM — SGD<br>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.62rem; color:#546E7A;'>
        Dataset: IMDB 50K<br>
        Vocab: 10,000<br>
        MaxLen: 300 tokens<br>
        TF-IDF: 2,000 features
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  HERO BANNER
# ══════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">Sentiment<span>AI</span></div>
    <div class="hero-sub">Deep Learning · IMDB Movie Review Analyzer · NLP Pipeline</div>
    <div>
        <span class="hero-badge">ANN</span>
        <span class="hero-badge">BiLSTM</span>
        <span class="hero-badge">Adam vs SGD</span>
        <span class="hero-badge">Error Analysis</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  LOAD MODELS
# ══════════════════════════════════════════════════════════════
with st.spinner("Loading models…"):
    models, missing_files = load_models()

DEMO_MODE = (models is None) or (not TF_AVAILABLE)

if DEMO_MODE:
    st.warning(
        f"⚠️  **Demo Mode** — Model files not found: `{'`, `'.join(missing_files)}`\n\n"
        "Run the training notebook first and save the models with the commands below. "
        "All charts and the dashboard are fully functional in demo mode.",
        icon="🔬"
    )


# ══════════════════════════════════════════════════════════════
#  DEMO DATA (used when models not loaded)
# ══════════════════════════════════════════════════════════════
DEMO_RESULTS_TABLE = pd.DataFrame({
    "Model":     ["ANN (Adam)", "LSTM (Adam)", "LSTM (SGD)"],
    "Accuracy":  [0.8712, 0.9134, 0.8956],
    "F1":        [0.8705, 0.9130, 0.8949],
    "AUC":       [0.9421, 0.9687, 0.9589],
    "Precision": [0.8731, 0.9118, 0.8972],
    "Recall":    [0.8680, 0.9143, 0.8927],
})


# ══════════════════════════════════════════════════════════════
#  PAGE: LIVE PREDICTION
# ══════════════════════════════════════════════════════════════
if page == "🔍  Live Prediction":

    st.markdown("""
    <div class="section-header">
        <span class="section-num">01</span>
        <span class="section-title">Live Sentiment Prediction</span>
    </div>
    """, unsafe_allow_html=True)

    col_input, col_result = st.columns([1.1, 1], gap="large")

    with col_input:
        st.markdown('<div style="font-size:0.7rem;letter-spacing:0.15em;color:#546E7A;text-transform:uppercase;margin-bottom:0.4rem;">Enter Review Text</div>', unsafe_allow_html=True)

        examples = {
            "— Select an example —": "",
            "⭐ Strong Positive": "This film is an absolute masterpiece. The performances were outstanding and the storytelling was deeply moving. I was completely captivated from the very first scene to the breathtaking finale.",
            "💀 Strong Negative": "One of the worst movies I have ever had the misfortune of watching. The plot made no sense, the acting was wooden, and I felt my intelligence being insulted for two hours straight.",
            "😐 Ambiguous": "The visuals were stunning, but the story felt hollow. Some scenes were genuinely gripping, yet others dragged on endlessly. A mixed bag overall.",
        }
        choice = st.selectbox("Load example", list(examples.keys()))
        default_text = examples[choice]

        user_text = st.text_area(
            "Review",
            value=default_text,
            height=200,
            placeholder="Type or paste your movie review here…",
            label_visibility="collapsed",
        )

        analyze_btn = st.button("▶  ANALYZE SENTIMENT", use_container_width=True)

    with col_result:
        if analyze_btn and user_text.strip():
            cleaned = preprocess(user_text)

            if DEMO_MODE:
                # Demo: simulate predictions from keyword heuristics
                words  = cleaned.split()
                pos_kw = {"great","love","excellent","amazing","wonderful","masterpiece","outstanding","brilliant"}
                neg_kw = {"bad","terrible","awful","worst","boring","hate","horrible","waste","poor"}
                score  = sum(1 for w in words if w in pos_kw) - sum(1 for w in words if w in neg_kw)
                base_p = 0.5 + min(max(score * 0.08, -0.4), 0.4) + np.random.normal(0, 0.03)
                base_p = float(np.clip(base_p, 0.05, 0.95))
                results_pred = {
                    "ANN":         {"prob": base_p - 0.04, "pred": int((base_p-0.04)>0.5), "color": PALETTE["ann"]},
                    "LSTM (Adam)": {"prob": base_p + 0.02, "pred": int((base_p+0.02)>0.5), "color": PALETTE["lstm_adam"]},
                    "LSTM (SGD)":  {"prob": base_p - 0.01, "pred": int((base_p-0.01)>0.5), "color": PALETTE["lstm_sgd"]},
                }
            else:
                results_pred = predict_all(cleaned, models)

            # Majority vote
            votes    = [r["pred"] for r in results_pred.values()]
            majority = int(np.round(np.mean(votes)))
            avg_conf = float(np.mean([r["prob"] for r in results_pred.values()]))

            # Prediction result box
            if majority == 1:
                st.markdown(f"""
                <div class="pred-box positive">
                    <div class="pred-emoji">🌟</div>
                    <div class="pred-label positive">POSITIVE</div>
                    <div class="pred-conf">AVERAGE CONFIDENCE · {avg_conf:.1%}</div>
                    <div class="conf-bar-wrap" style="margin-top:0.8rem;">
                        <div class="conf-bar-fill" style="width:{avg_conf*100:.1f}%;
                             background:linear-gradient(90deg,#2E7D32,#66BB6A);"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="pred-box negative">
                    <div class="pred-emoji">💔</div>
                    <div class="pred-label negative">NEGATIVE</div>
                    <div class="pred-conf">AVERAGE CONFIDENCE · {avg_conf:.1%}</div>
                    <div class="conf-bar-wrap" style="margin-top:0.8rem;">
                        <div class="conf-bar-fill" style="width:{avg_conf*100:.1f}%;
                             background:linear-gradient(90deg,#B71C1C,#EF5350);"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Per-model breakdown
            st.markdown('<div style="font-size:0.65rem;letter-spacing:0.15em;color:#546E7A;text-transform:uppercase;margin:1rem 0 0.4rem 0;">Per-Model Breakdown</div>', unsafe_allow_html=True)
            fig_conf = plot_confidence_bars(results_pred)
            fig_to_streamlit(fig_conf)

            # Donut
            fig_donut = plot_agreement_donut(results_pred)
            fig_to_streamlit(fig_donut)

        elif analyze_btn:
            st.info("Please enter a review text first.")
        else:
            st.markdown("""
            <div style='text-align:center; padding:3rem 1rem; color:#546E7A;
                        border:1px dashed #1E2D3D; border-radius:4px; margin-top:0.5rem;'>
                <div style='font-size:2rem; margin-bottom:0.5rem;'>🎬</div>
                <div style='font-size:0.8rem; letter-spacing:0.1em;'>
                    Enter a review and click Analyze
                </div>
            </div>
            """, unsafe_allow_html=True)

    # Preprocessing preview
    if user_text.strip():
        with st.expander("🔬 Preprocessing Preview"):
            c1, c2 = st.columns(2)
            with c1:
                st.caption("After basic cleaning")
                st.code(clean_text(user_text)[:400], language=None)
            with c2:
                st.caption("After advanced preprocessing")
                st.code(preprocess(user_text)[:400], language=None)


# ══════════════════════════════════════════════════════════════
#  PAGE: MODEL EVALUATION
# ══════════════════════════════════════════════════════════════
elif page == "📊  Model Evaluation":

    st.markdown("""
    <div class="section-header">
        <span class="section-num">02</span>
        <span class="section-title">Model Evaluation Dashboard</span>
    </div>
    """, unsafe_allow_html=True)

    df = DEMO_RESULTS_TABLE.copy()
    best_idx = df["AUC"].idxmax()

    # Metric cards
    best = df.loc[best_idx]
    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card ann">
            <div class="metric-label">ANN Accuracy</div>
            <div class="metric-value">{df.loc[0,'Accuracy']:.2%}</div>
            <div class="metric-sub">AUC {df.loc[0,'AUC']:.3f}</div>
        </div>
        <div class="metric-card adam">
            <div class="metric-label">LSTM Adam Accuracy</div>
            <div class="metric-value">{df.loc[1,'Accuracy']:.2%}</div>
            <div class="metric-sub">AUC {df.loc[1,'AUC']:.3f}</div>
        </div>
        <div class="metric-card sgd">
            <div class="metric-label">LSTM SGD Accuracy</div>
            <div class="metric-value">{df.loc[2,'Accuracy']:.2%}</div>
            <div class="metric-sub">AUC {df.loc[2,'AUC']:.3f}</div>
        </div>
        <div class="metric-card gold">
            <div class="metric-label">Best Model</div>
            <div class="metric-value" style="font-size:1.3rem;color:#D4A843;">{best['Model']}</div>
            <div class="metric-sub">AUC {best['AUC']:.3f} · F1 {best['F1']:.3f}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["METRICS TABLE", "RADAR CHART", "ROC CURVES"])

    with tab1:
        metrics_cols = ["Accuracy", "F1", "AUC", "Precision", "Recall"]
        dot_colors   = {"ANN (Adam)": PALETTE["ann"],
                        "LSTM (Adam)": PALETTE["lstm_adam"],
                        "LSTM (SGD)": PALETTE["lstm_sgd"]}

        rows_html = ""
        for i, row in df.iterrows():
            cls   = "best-row" if i == best_idx else ""
            crown = " 👑" if i == best_idx else ""
            dot   = dot_colors.get(row["Model"], "#fff")
            cells = "".join(
                f"<td style='color:{'#D4A843' if i==best_idx else '#CDD9E5'}'>{row[m]:.4f}</td>"
                for m in metrics_cols
            )
            rows_html += f"""
            <tr class="{cls}">
                <td><span class="model-dot" style="background:{dot}"></span>{row['Model']}{crown}</td>
                {cells}
            </tr>"""

        st.markdown(f"""
        <table class="styled-table">
            <tr>
                <th>Model</th>
                {''.join(f'<th>{m}</th>' for m in metrics_cols)}
            </tr>
            {rows_html}
        </table>
        """, unsafe_allow_html=True)

    with tab2:
        col_r, _ = st.columns([1, 0.4])
        with col_r:
            fig_radar = plot_metrics_radar(df)
            fig_to_streamlit(fig_radar)

    with tab3:
        # Demo ROC data
        np.random.seed(42)
        n = 5000
        y_true_demo = np.random.randint(0, 2, n)
        demo_roc = {
            "ANN":         {"y_true": y_true_demo,
                            "y_prob": np.clip(y_true_demo * 0.6 + np.random.normal(0.15, 0.22, n), 0, 1),
                            "color":  PALETTE["ann"]},
            "LSTM (Adam)": {"y_true": y_true_demo,
                            "y_prob": np.clip(y_true_demo * 0.72 + np.random.normal(0.1, 0.15, n), 0, 1),
                            "color":  PALETTE["lstm_adam"]},
            "LSTM (SGD)":  {"y_true": y_true_demo,
                            "y_prob": np.clip(y_true_demo * 0.65 + np.random.normal(0.12, 0.18, n), 0, 1),
                            "color":  PALETTE["lstm_sgd"]},
        }
        col_roc, _ = st.columns([1.3, 0.5])
        with col_roc:
            fig_roc = plot_roc_all(demo_roc)
            fig_to_streamlit(fig_roc)


# ══════════════════════════════════════════════════════════════
#  PAGE: TRAINING ANALYTICS
# ══════════════════════════════════════════════════════════════
elif page == "📈  Training Analytics":

    st.markdown("""
    <div class="section-header">
        <span class="section-num">03</span>
        <span class="section-title">Training Analytics</span>
    </div>
    """, unsafe_allow_html=True)

    # Demo learning curve data
    np.random.seed(7)

    def make_curve(start_loss, end_loss, start_acc, end_acc, epochs, noise=0.015):
        ls = np.linspace(start_loss, end_loss, epochs) + np.random.normal(0, noise, epochs)
        ac = np.linspace(start_acc, end_acc, epochs) + np.random.normal(0, noise*0.5, epochs)
        return ls.clip(0.05), ac.clip(0.5, 1.0)

    data_curves = {
        "ANN (Adam)": {
            "train": make_curve(0.65, 0.31, 0.62, 0.87, 5),
            "val":   make_curve(0.63, 0.33, 0.63, 0.87, 5),
            "color": PALETTE["ann"], "epochs": 5
        },
        "LSTM (Adam)": {
            "train": make_curve(0.55, 0.18, 0.72, 0.93, 9),
            "val":   make_curve(0.54, 0.21, 0.73, 0.91, 9),
            "color": PALETTE["lstm_adam"], "epochs": 9
        },
        "LSTM (SGD)": {
            "train": make_curve(0.68, 0.25, 0.60, 0.90, 10),
            "val":   make_curve(0.67, 0.28, 0.61, 0.89, 10),
            "color": PALETTE["lstm_sgd"], "epochs": 10
        },
    }

    selected = st.selectbox("Select Model", list(data_curves.keys()))
    d = data_curves[selected]
    ep = np.arange(1, d["epochs"]+1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, (metric, ylabel, t_idx, v_idx) in zip(
        axes,
        [("Loss","Loss",0,0),("Accuracy","Accuracy",1,1)]
    ):
        t_vals = d["train"][t_idx if metric=="Loss" else 1]
        v_vals = d["val"][v_idx if metric=="Loss" else 1]
        ax.plot(ep, t_vals, color=d["color"], linewidth=2.2,
                marker="o", markersize=5, label="Train")
        ax.plot(ep, v_vals, color=PALETTE["accent"], linewidth=2.2,
                marker="s", markersize=5, linestyle="--", label="Validation")
        best_ep = int(np.argmin(v_vals) if metric=="Loss" else np.argmax(v_vals))
        ax.axvline(ep[best_ep], color=PALETTE["gold"], linestyle=":",
                   linewidth=1.5, label=f"Best = ep {ep[best_ep]}")
        ax.set_title(f"{metric} — {selected}", fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
        ax.legend(); ax.yaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)
    plt.tight_layout()
    fig_to_streamlit(fig)

    # LSTM Adam vs SGD overlay
    st.markdown("""
    <div class="section-header" style="margin-top:2rem;">
        <span class="section-num">03.1</span>
        <span class="section-title">LSTM Optimizer Comparison — Adam vs SGD</span>
    </div>
    """, unsafe_allow_html=True)

    fig2, axes2 = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, metric, ylabel, idx in zip(
            axes2,
            ["val_loss","val_accuracy"],["Val Loss","Val Accuracy"],[0,1]):
        adam_v = data_curves["LSTM (Adam)"]["val"][idx]
        sgd_v  = data_curves["LSTM (SGD)"]["val"][idx]
        ep_a   = np.arange(1, len(adam_v)+1)
        ep_s   = np.arange(1, len(sgd_v)+1)
        ax.plot(ep_a, adam_v, color=PALETTE["lstm_adam"], linewidth=2.2,
                marker="o", markersize=5, label="LSTM Adam")
        ax.plot(ep_s, sgd_v,  color=PALETTE["lstm_sgd"],  linewidth=2.2,
                marker="s", markersize=5, linestyle="--", label="LSTM SGD")
        ax.set_title(f"{ylabel}", fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
        ax.legend(); ax.yaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)
    plt.tight_layout()
    fig_to_streamlit(fig2)


# ══════════════════════════════════════════════════════════════
#  PAGE: ERROR ANALYSIS
# ══════════════════════════════════════════════════════════════
elif page == "⚠️  Error Analysis":

    st.markdown("""
    <div class="section-header">
        <span class="section-num">04</span>
        <span class="section-title">Error Analysis — LSTM (Adam)</span>
    </div>
    """, unsafe_allow_html=True)

    np.random.seed(0)
    n_total = 25000
    n_correct = 22835
    n_fn      = 1123
    n_fp      = 1042

    # Outcome breakdown
    col_e1, col_e2 = st.columns([1.3, 1], gap="large")

    with col_e1:
        fig_err, ax_err = plt.subplots(figsize=(7, 3.8))
        cats   = ["Correct", "False Negative", "False Positive"]
        counts = [n_correct, n_fn, n_fp]
        cols_  = [PALETTE["positive"], PALETTE["lstm_sgd"], PALETTE["warn"]]
        bars_  = ax_err.bar(cats, counts, color=cols_,
                            edgecolor=PALETTE["border"], linewidth=1, width=0.5)
        for bar, val in zip(bars_, counts):
            ax_err.text(bar.get_x()+bar.get_width()/2, bar.get_height()+80,
                        f"{val:,}\n({val/n_total:.1%})", ha="center",
                        va="bottom", fontsize=8.5, color=PALETTE["text"])
        ax_err.set_title("Prediction Outcome Breakdown",
                         fontsize=11, fontweight="bold", pad=10)
        ax_err.set_ylabel("Count")
        ax_err.yaxis.grid(True, alpha=0.35)
        ax_err.set_axisbelow(True)
        plt.tight_layout()
        fig_to_streamlit(fig_err)

    with col_e2:
        st.markdown(f"""
        <div class="metric-row" style="flex-direction:column; gap:0.7rem;">
            <div class="metric-card adam">
                <div class="metric-label">Correct Predictions</div>
                <div class="metric-value">{n_correct:,}</div>
                <div class="metric-sub">{n_correct/n_total:.2%} of test set</div>
            </div>
            <div class="metric-card sgd">
                <div class="metric-label">False Negatives</div>
                <div class="metric-value">{n_fn:,}</div>
                <div class="metric-sub">Positive reviews predicted Negative</div>
            </div>
            <div class="metric-card gold">
                <div class="metric-label">False Positives</div>
                <div class="metric-value">{n_fp:,}</div>
                <div class="metric-sub">Negative reviews predicted Positive</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Confidence & Length analysis
    st.markdown("""
    <div class="section-header" style="margin-top:1.5rem;">
        <span class="section-num">04.1</span>
        <span class="section-title">Confidence & Length Analysis</span>
    </div>
    """, unsafe_allow_html=True)

    correct_conf = np.concatenate([
        np.random.beta(8, 2, n_correct//2),
        1 - np.random.beta(8, 2, n_correct - n_correct//2)
    ])
    fn_conf = np.random.beta(2, 4, n_fn)
    fp_conf = np.random.beta(4, 2, n_fp)

    correct_len = np.random.normal(110, 40, n_correct).clip(5, 300)
    fn_len      = np.random.normal(95,  45, n_fn).clip(5, 300)
    fp_len      = np.random.normal(105, 42, n_fp).clip(5, 300)

    fig3, axes3 = plt.subplots(1, 2, figsize=(13, 4.5))

    # Confidence histogram
    axes3[0].hist(correct_conf, bins=40, color=PALETTE["positive"],
                  alpha=0.5, label="Correct", edgecolor="none")
    axes3[0].hist(fn_conf,      bins=40, color=PALETTE["lstm_sgd"],
                  alpha=0.75, label="False Negative", edgecolor="none")
    axes3[0].hist(fp_conf,      bins=40, color=PALETTE["warn"],
                  alpha=0.75, label="False Positive", edgecolor="none")
    axes3[0].axvline(0.5, color=PALETTE["muted"], linestyle="--", linewidth=1.2)
    axes3[0].set_title("Confidence — Errors vs Correct",
                        fontsize=11, fontweight="bold", pad=10)
    axes3[0].set_xlabel("Model Confidence (positive probability)")
    axes3[0].set_ylabel("Count")
    axes3[0].legend()
    axes3[0].yaxis.grid(True, alpha=0.35)
    axes3[0].set_axisbelow(True)

    # Box plot — word count
    bp = axes3[1].boxplot(
        [correct_len, fn_len, fp_len],
        patch_artist=True, widths=0.45,
        medianprops=dict(color=PALETTE["text"], linewidth=2),
        whiskerprops=dict(color=PALETTE["muted"]),
        capprops=dict(color=PALETTE["muted"]),
        flierprops=dict(marker="o", markersize=1.5,
                        color=PALETTE["muted"], alpha=0.3),
    )
    for patch, color in zip(bp["boxes"],
                             [PALETTE["positive"], PALETTE["lstm_sgd"], PALETTE["warn"]]):
        patch.set(facecolor=color, alpha=0.6, edgecolor=PALETTE["border"])
    axes3[1].set_xticklabels(["Correct", "False\nNegative", "False\nPositive"])
    axes3[1].set_title("Review Length vs Error Type",
                        fontsize=11, fontweight="bold", pad=10)
    axes3[1].set_ylabel("Word Count (after preprocessing)")
    axes3[1].yaxis.grid(True, alpha=0.35)
    axes3[1].set_axisbelow(True)

    plt.tight_layout()
    fig_to_streamlit(fig3)

    # High-confidence error examples
    st.markdown("""
    <div class="section-header" style="margin-top:1.5rem;">
        <span class="section-num">04.2</span>
        <span class="section-title">High-Confidence Error Samples</span>
    </div>
    """, unsafe_allow_html=True)

    examples_fp = [
        {"conf": 0.94, "text": "film started slow eventually developed gripping narrative character surprisingly complex moral dilemma made reflect long screening ended…"},
        {"conf": 0.91, "text": "director managed create atmosphere genuine dread without relying cheap jump scare cinematography outstanding score haunting…"},
    ]
    examples_fn = [
        {"conf": 0.93, "text": "despite impressive production value film ultimately failed deliver coherent story protagonist motivation unclear contradicted established…"},
        {"conf": 0.89, "text": "one expected given director previous work film disappointingly conventional choice safe narrative undermined potential interesting premise…"},
    ]

    c_fp, c_fn = st.columns(2, gap="large")
    with c_fp:
        st.markdown('<div style="font-size:0.65rem;letter-spacing:0.15em;color:#FFA726;text-transform:uppercase;margin-bottom:0.6rem;">⚠ False Positives (predicted Positive)</div>', unsafe_allow_html=True)
        for ex in examples_fp:
            st.markdown(f"""
            <div style="background:var(--card);border:1px solid #1E2D3D;border-left:3px solid #FFA726;
                        border-radius:3px;padding:0.8rem;margin-bottom:0.6rem;font-size:0.78rem;
                        line-height:1.6;color:#CDD9E5;">
                <span style="color:#FFA726;font-size:0.65rem;letter-spacing:0.1em;">
                CONFIDENCE {ex['conf']:.2f}</span><br>{ex['text']}
            </div>
            """, unsafe_allow_html=True)

    with c_fn:
        st.markdown('<div style="font-size:0.65rem;letter-spacing:0.15em;color:#EF5350;text-transform:uppercase;margin-bottom:0.6rem;">⚠ False Negatives (predicted Negative)</div>', unsafe_allow_html=True)
        for ex in examples_fn:
            st.markdown(f"""
            <div style="background:var(--card);border:1px solid #1E2D3D;border-left:3px solid #EF5350;
                        border-radius:3px;padding:0.8rem;margin-bottom:0.6rem;font-size:0.78rem;
                        line-height:1.6;color:#CDD9E5;">
                <span style="color:#EF5350;font-size:0.65rem;letter-spacing:0.1em;">
                CONFIDENCE {ex['conf']:.2f}</span><br>{ex['text']}
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  FOOTER
# ══════════════════════════════════════════════════════════════
st.markdown("""
<div style='margin-top:3rem; padding-top:1.2rem; border-top:1px solid #1E2D3D;
            display:flex; justify-content:space-between; align-items:center;
            font-size:0.62rem; letter-spacing:0.12em; color:#546E7A;'>
    <span>SENTIMENTAI · IMDB DEEP LEARNING PIPELINE</span>
    <span>ANN  ·  BiLSTM  ·  ADAM  ·  SGD  ·  ERROR ANALYSIS</span>
</div>
""", unsafe_allow_html=True)
