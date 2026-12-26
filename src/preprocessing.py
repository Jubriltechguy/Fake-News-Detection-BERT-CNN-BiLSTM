"""Shared text preprocessing for model training and Streamlit."""

import html
import re

REUTERS_DATELINE = re.compile(
    r"^\s*[^.!?\n]{1,120}?\(\s*(?:Reuters|AP)\s*\)\s*[-–—:]\s*",
    flags=re.IGNORECASE,
)
REUTERS_NAME = re.compile(r"\bReuters\b", flags=re.IGNORECASE)
URL = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
HTML_TAG = re.compile(r"<[^>]+>")
WHITESPACE = re.compile(r"\s+")
NON_WORD = re.compile(r"[\W_]+", flags=re.UNICODE)


def clean_news_text(value):
    """Remove URLs, HTML and explicit Reuters markers; retain punctuation."""
    if value is None:
        return ""
    text = html.unescape(str(value))
    text = REUTERS_DATELINE.sub("", text)
    text = HTML_TAG.sub(" ", text)
    text = URL.sub(" ", text)
    text = REUTERS_NAME.sub(" ", text)
    text = text.replace("\u200b", " ").replace("\ufeff", " ")
    return WHITESPACE.sub(" ", text).strip()


def make_model_text(title, body):
    """Combine headline and article as BERT input."""
    head = clean_news_text(title)
    article = clean_news_text(body)
    return (head + "\n" + article).strip() if head else article


def normalized_key(value):
    """Case- and punctuation-insensitive matching key."""
    return NON_WORD.sub(" ", str(value).casefold()).strip()
