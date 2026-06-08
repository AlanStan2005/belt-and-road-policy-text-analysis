import re
import jieba
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


DEFAULT_STOPWORDS = {"的", "和", "与", "及", "在", "对", "为", "推动", "加强"}


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", str(text))
    return re.sub(r"[0-9A-Za-z_]+", " ", text).strip()


def tokenize(text: str, stopwords=None) -> list[str]:
    stopwords = stopwords or DEFAULT_STOPWORDS
    return [w for w in jieba.lcut(clean_text(text)) if len(w) > 1 and w not in stopwords]


def build_tfidf_frame(df: pd.DataFrame, text_col="text", top_k=20) -> pd.DataFrame:
    docs = [" ".join(tokenize(t)) for t in df[text_col]]
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(docs)
    scores = matrix.mean(axis=0).A1
    terms = vectorizer.get_feature_names_out()
    out = pd.DataFrame({"term": terms, "tfidf": scores})
    return out.sort_values("tfidf", ascending=False).head(top_k)
