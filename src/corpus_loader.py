from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


TEXT_PATTERN = re.compile(r"(?P<year>20\d{2})_(?P<title>.+?)_overall_planning\.txt$")


def load_policy_corpus(folder: str | Path) -> pd.DataFrame:
    rows = []
    for path in Path(folder).glob("*_overall_planning.txt"):
        match = TEXT_PATTERN.match(path.name)
        if not match:
            continue
        rows.append(
            {
                "year": int(match.group("year")),
                "title": match.group("title"),
                "file": path.name,
                "text": path.read_text(encoding="utf-8", errors="ignore"),
            }
        )
    return pd.DataFrame(rows).sort_values(["year", "title"]).reset_index(drop=True)


def build_country_topic_input(corpus: pd.DataFrame, default_country: str = "multi_region") -> pd.DataFrame:
    out = corpus.copy()
    out["country"] = default_country
    return out[["year", "country", "title", "text"]]


if __name__ == "__main__":
    df = load_policy_corpus("project_materials")
    print(df[["year", "title"]].head())
