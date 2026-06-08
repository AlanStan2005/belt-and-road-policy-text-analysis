import pandas as pd


def pivot_topic_trend(panel: pd.DataFrame) -> pd.DataFrame:
    return panel.pivot_table(index=["country", "topic"], columns="year", values="hit", fill_value=0).reset_index()


def export_keyword_table(tfidf: pd.DataFrame, path: str) -> None:
    tfidf.assign(rank=range(1, len(tfidf) + 1)).to_csv(path, index=False, encoding="utf-8-sig")
