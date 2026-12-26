"""VeriNews — Fake News Detection (Streamlit).

Uses the local fine-tuned checkpoints from the M.Sc. fake-news project.
No online model downloads, simulated predictions, or retraining are performed.

Place this file either at fake_news_detection_v2/app/app.py (recommended)
or at fake_news_detection_v2/app.py.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import streamlit as st
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer


# Paths work whether app.py is in the project root or its app/ directory.
def find_project_dir() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        if (candidate / "models").is_dir():
            return candidate
    # Display missing-file information even if the user hasn't copied models yet.
    return here.parent if here.name.lower() == "app" else here


PROJECT_DIR = find_project_dir()
MODEL_DIR = PROJECT_DIR / "models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_OPTIONS = {
    "BERT-CNN-BiLSTM": "bert_cnn_bilstm",
    "BERT-CNN": "bert_cnn",
    "BERT": "bert",
}


# Reproduce the text preparation from Notebook 03.
REUTERS_DATELINE = re.compile(
    r"^\s*[^.!?\n]{1,120}?\(\s*(?:Reuters|AP)\s*\)\s*[-–—:]\s*",
    flags=re.IGNORECASE,
)
REUTERS_NAME = re.compile(r"\bReuters\b", flags=re.IGNORECASE)
URL = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
HTML_TAG = re.compile(r"<[^>]+>")
WHITESPACE = re.compile(r"\s+")


def clean_news_text(value: str | None) -> str:
    if value is None:
        return ""
    text = html.unescape(str(value))
    text = REUTERS_DATELINE.sub("", text)
    text = HTML_TAG.sub(" ", text)
    text = URL.sub(" ", text)
    text = REUTERS_NAME.sub(" ", text)
    text = text.replace("\u200b", " ").replace("\ufeff", " ")
    return WHITESPACE.sub(" ", text).strip()


def make_model_text(title: str, article: str) -> str:
    headline = clean_news_text(title)
    body = clean_news_text(article)
    return (headline + "\n" + body).strip() if headline else body


# Match the saved architectures from Notebooks 05 and 06 exactly.
class BertCNN(nn.Module):
    def __init__(
        self, model_name="bert-base-uncased", filters=128,
        kernel_size=3, dropout=0.3, backbone_config_dir=None,
    ):
        super().__init__()
        if backbone_config_dir is None:
            self.bert = AutoModel.from_pretrained(model_name)
        else:
            config = AutoConfig.from_pretrained(
                str(backbone_config_dir), local_files_only=True
            )
            self.bert = AutoModel.from_config(config)
        self.conv = nn.Conv1d(
            self.bert.config.hidden_size, filters,
            kernel_size=kernel_size, padding=kernel_size // 2,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(filters, 2)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        hidden = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        ).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        hidden = hidden * mask
        features = F.relu(self.conv(hidden.transpose(1, 2)))
        valid = attention_mask.unsqueeze(1).bool()
        pooled = features.masked_fill(
            ~valid, torch.finfo(features.dtype).min
        ).amax(dim=-1)
        return self.classifier(self.dropout(pooled))


class BertCNNBiLSTM(nn.Module):
    def __init__(
        self, model_name="bert-base-uncased", filters=128,
        kernel_size=3, hidden_size=64, dropout=0.3,
        backbone_config_dir=None,
    ):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("CNN kernel size must be odd.")
        if backbone_config_dir is None:
            self.bert = AutoModel.from_pretrained(model_name)
        else:
            config = AutoConfig.from_pretrained(
                str(backbone_config_dir), local_files_only=True
            )
            self.bert = AutoModel.from_config(config)
        self.conv = nn.Conv1d(
            self.bert.config.hidden_size, filters,
            kernel_size=kernel_size, padding=kernel_size // 2,
        )
        self.bilstm = nn.LSTM(
            input_size=filters,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, 2)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        hidden = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        ).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        features = F.relu(self.conv((hidden * mask).transpose(1, 2)))
        features = features.transpose(1, 2) * mask
        lengths = attention_mask.sum(dim=1).to("cpu")
        packed = pack_padded_sequence(
            features, lengths, batch_first=True, enforce_sorted=False
        )
        encoded, _ = self.bilstm(packed)
        sequence, _ = pad_packed_sequence(
            encoded, batch_first=True, total_length=features.size(1)
        )
        valid = attention_mask.unsqueeze(-1).bool()
        pooled = sequence.masked_fill(
            ~valid, torch.finfo(sequence.dtype).min
        ).amax(dim=1)
        return self.classifier(self.dropout(pooled))


def missing_model_files(model_key: str) -> list[Path]:
    """List missing model assets without changing any user folders."""
    folder = MODEL_DIR / model_key
    required = [folder / "model.safetensors", folder / "tokenizer_config.json"]
    if model_key == "bert":
        required.append(folder / "config.json")
    else:
        required.extend([
            folder / "architecture.json",
            folder / "backbone_config" / "config.json",
        ])
    missing = [path for path in required if not path.is_file()]
    if not (folder / "tokenizer.json").is_file() and not (folder / "vocab.txt").is_file():
        missing.append(folder / "tokenizer.json (or vocab.txt)")
    return missing


@st.cache_resource(max_entries=1, show_spinner=False)
def load_trained_model(model_key: str):
    """Read the trained weights locally; never substitute untrained model weights."""
    folder = MODEL_DIR / model_key
    missing = missing_model_files(model_key)
    if missing:
        raise FileNotFoundError(
            "Missing model files:\n" + "\n".join(str(path) for path in missing)
        )

    tokenizer = AutoTokenizer.from_pretrained(
        str(folder), use_fast=True, local_files_only=True
    )
    if model_key == "bert":
        model = AutoModelForSequenceClassification.from_pretrained(
            str(folder), local_files_only=True
        )
        max_length = 256
    else:
        settings = json.loads(
            (folder / "architecture.json").read_text(encoding="utf-8")
        )
        arguments = dict(
            model_name=settings["backbone"],
            filters=int(settings["cnn_filters"]),
            kernel_size=int(settings["cnn_kernel_size"]),
            dropout=float(settings["dropout"]),
            backbone_config_dir=folder / "backbone_config",
        )
        if model_key == "bert_cnn":
            model = BertCNN(**arguments)
        else:
            model = BertCNNBiLSTM(
                hidden_size=int(settings["bilstm_hidden_size_per_direction"]),
                **arguments,
            )
        # Fails loudly if the weights do not match the trained architecture.
        weights = load_file(str(folder / "model.safetensors"), device="cpu")
        model.load_state_dict(weights, strict=True)
        max_length = int(settings.get("max_length", 256))

    model.to(DEVICE)
    model.eval()
    return model, tokenizer, max_length


@torch.inference_mode()
def classify(title: str, article: str, model_key: str) -> dict:
    text = make_model_text(title, article)
    if not text:
        raise ValueError("Please enter an article before analyzing.")

    model, tokenizer, max_length = load_trained_model(model_key)
    token_count = len(tokenizer.encode(text, add_special_tokens=True, truncation=False))
    encoded = tokenizer(
        text, return_tensors="pt", truncation=True,
        max_length=max_length, padding=False,
    )
    batch = {name: tensor.to(DEVICE) for name, tensor in encoded.items()}
    output = model(**batch)
    logits = output.logits if hasattr(output, "logits") else output
    probs = torch.softmax(logits, dim=-1)[0].float().cpu().tolist()
    prediction = int(logits.argmax(dim=-1).item())
    if len(probs) != 2 or prediction not in (0, 1):
        raise RuntimeError("The model returned an unexpected prediction shape.")
    return {
        "prediction": "FAKE NEWS" if prediction == 1 else "REAL NEWS",
        "is_fake": prediction == 1,
        "real_prob": probs[0],
        "fake_prob": probs[1],
        "selected_prob": probs[prediction],
        "token_count": token_count,
        "token_limit": max_length,
        "cleaned_text": text,
    }


st.set_page_config(
    page_title="VeriNews | Fake News Detection",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.stApp {background: #f4f7fb;}
.block-container {max-width: 1120px; padding-top: 1.8rem; padding-bottom: 3rem;}
header[data-testid="stHeader"] {background: transparent;}
section[data-testid="stSidebar"] {background: #10233b;}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4 {color: #f0f6ff;}
section[data-testid="stSidebar"] hr {border-color: #405268;}
.hero {background: linear-gradient(125deg, #10233b, #175065, #187b7f);
    color: #fff; border-radius: 20px; padding: 34px 40px; margin-bottom: 22px;
    box-shadow: 0 12px 30px rgba(13,43,63,.12);}
.hero .eyebrow {font-size: 12px; color: #c0f3ed; font-weight: 750;
    letter-spacing: .12em; text-transform: uppercase;}
.hero h1 {font-size: clamp(30px, 4.3vw, 46px); color: #fff;
    line-height: 1.15; letter-spacing: -.03em; margin: 12px 0;}
.hero p {font-size: 16px; color: #e3eef5; line-height: 1.55; margin: 0;}
.pill {display:inline-block; color:#e4ffff; border:1px solid #81c9c5;
    border-radius:99px; font-size:12px; margin-top:20px; padding:6px 12px;}
.result-box {padding: 23px 25px; border-radius:16px; margin:16px 0; border:1px solid;}
.result-fake {background:#fff4f2; border-color:#f1cac6;}
.result-real {background:#e9f8f3; border-color:#b6e4d0;}
.result-box .label {font-size:12px; color:#506475; text-transform:uppercase;
    font-weight:700; letter-spacing:.08em;}
.result-box .headline {font-size:31px; font-weight:800; margin:6px 0;}
.result-fake .headline {color:#a43245;}
.result-real .headline {color:#12705a;}
.result-box .detail {font-size:14px; color:#425669;}
div.stButton > button[kind="primary"],
div[data-testid="stFormSubmitButton"] button[kind="primary"] {
    background:#137b83; border-color:#137b83; border-radius:12px;
    font-weight:700; min-height:48px;}
div[data-testid="stFormSubmitButton"] button[kind="primary"]:hover {
    background:#0e6570; border-color:#0e6570;}
@media (max-width:650px) {.hero {padding:26px 22px;} }
</style>
""", unsafe_allow_html=True)

# Only offer models whose necessary files are present.
available = {
    name: key for name, key in MODEL_OPTIONS.items()
    if not missing_model_files(key)
}

with st.sidebar:
    st.markdown("## 📰 VeriNews")
    st.caption("Fake News Detection System")
    st.divider()
    st.markdown("#### Select trained model")

    if available:
        selected_name = st.radio(
            "Model", list(available), index=0, label_visibility="collapsed"
        )
        selected_key = available[selected_name]
        st.success(f"{selected_name} model files located")
    else:
        selected_name = ""
        selected_key = ""
        st.error("No complete trained model folders were found.")

    with st.expander("Model file diagnostics"):
        st.caption("Project folder used by the app:")
        st.code(str(PROJECT_DIR), language="text")
        for name, key in MODEL_OPTIONS.items():
            missing = missing_model_files(key)
            if not missing:
                st.write(f"✅ {name}: files found")
            else:
                st.write(f"⚠️ {name}: {len(missing)} file(s) missing")
                for path in missing:
                    try:
                        shown = str(path.relative_to(PROJECT_DIR))
                    except ValueError:
                        shown = str(path)
                    st.code(shown, language="text")

    st.divider()
    st.caption(f"Inference device: **{DEVICE.type.upper()}**")
    st.markdown("**Dataset:** ISOT Fake and Real News")
    st.markdown("**Classes:** Real (0) · Fake (1)")
    st.caption("Research prototype — predictions are not fact checks.")

st.markdown("""
<div class="hero">
  <div class="eyebrow">M.Sc. research demonstration · Deep learning</div>
  <h1>VeriNews<br>Fake News Detection</h1>
  <p>Paste a news article to see how a trained BERT-based model classifies its text.</p>
  <span class="pill">BERT · 1D-CNN · BiLSTM</span>
</div>
""", unsafe_allow_html=True)

input_column, help_column = st.columns([1.75, 1], gap="large")
with input_column:
    st.subheader("Analyze news")
    st.caption("Enter a headline and the article text.")
    with st.form("news_analysis", clear_on_submit=False):
        title = st.text_input("News headline (optional)", placeholder="Enter headline...")
        article = st.text_area(
            "News article", height=250,
            placeholder="Paste the article you want to analyze...",
        )
        submitted = st.form_submit_button(
            "🔎 Analyze News", type="primary", use_container_width=True,
            disabled=not bool(available),
        )
    st.caption("English text recommended · Only the first 256 tokens are analyzed")

with help_column:
    st.subheader("How it works")
    st.markdown(
        "**1. Enter news text**\n\n"
        "Paste an article and optionally its headline.\n\n"
        "**2. Process the text**\n\n"
        "The saved tokenizer prepares the model input.\n\n"
        "**3. View the result**\n\n"
        "See Real/Fake and the model's probability scores."
    )
    st.info("A high model score is not proof that a claim is true or false.")

if not available:
    st.warning(
        "Prediction is unavailable until at least one complete trained model "
        "is copied into the project's models/ folder. "
        "Expand 'Model file diagnostics' in the sidebar to see the expected files."
    )

if submitted:
    if not article.strip():
        st.warning("Please paste a news article before analyzing.")
    elif len(title) + len(article) > 50_000:
        st.warning("Please enter fewer than 50,000 characters.")
    else:
        try:
            with st.spinner(f"Analyzing with {selected_name}..."):
                result = classify(title, article, selected_key)
        except Exception as exc:
            st.error("Prediction failed. See the technical details below.")
            with st.expander("Technical error details", expanded=True):
                st.code(f"{type(exc).__name__}: {exc}", language="text")
                st.caption("Check the selected model folder and installed package versions.")
        else:
            st.divider()
            st.subheader("Prediction result")
            kind = "result-fake" if result["is_fake"] else "result-real"
            symbol = "⚠️" if result["is_fake"] else "✅"
            st.markdown(
                f'<div class="result-box {kind}">'
                f'<div class="label">Prediction · {selected_name}</div>'
                f'<div class="headline">{symbol} {result["prediction"]}</div>'
                f'<div class="detail">Model probability for this class: '
                f'<strong>{result["selected_prob"]:.1%}</strong></div></div>',
                unsafe_allow_html=True,
            )
            left_score, right_score = st.columns(2)
            with left_score:
                st.markdown(f'**Real:** {result["real_prob"]:.2%}')
                st.progress(float(result["real_prob"]))
            with right_score:
                st.markdown(f'**Fake:** {result["fake_prob"]:.2%}')
                st.progress(float(result["fake_prob"]))

            if result["token_count"] > result["token_limit"]:
                st.warning(
                    f'Input contains about {result["token_count"]} tokens; '
                    f'only the first {result["token_limit"]} were analyzed.'
                )
            elif len(result["cleaned_text"].split()) < 20:
                st.info("Short inputs may be less reliable.")

            with st.expander("Processing details"):
                st.write(f'**Model:** {selected_name}')
                st.write(f'**Tokens:** {result["token_count"]}')
                st.write(f'**Maximum sequence:** {result["token_limit"]}')
                st.text(result["cleaned_text"][:1200])
            st.caption(
                "This research classifier recognizes learned text patterns; "
                "it does not independently verify facts."
            )

st.divider()
st.caption("VeriNews · M.Sc. Computer Science Research · ISOT Dataset")
