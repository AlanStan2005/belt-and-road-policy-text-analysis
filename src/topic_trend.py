import pandas as pd
from text_pipeline import tokenize


TOPIC_DICT = {
    "基础设施": ["铁路", "港口", "能源", "交通", "园区"],
    "经贸合作": ["贸易", "投资", "产业链", "供应链", "市场"],
    "金融合作": ["融资", "人民币", "信贷", "基金", "结算"],
    "人文交流": ["教育", "文化", "旅游", "人才", "青年"],
    "科技绿色": ["数字", "科技", "绿色", "低碳", "新能源"],
}


def tag_topics(text: str, topic_dict=None) -> dict:
    topic_dict = topic_dict or TOPIC_DICT
    tokens = set(tokenize(text))
    return {topic: int(any(k in tokens or k in text for k in keys)) for topic, keys in topic_dict.items()}


def yearly_topic_panel(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        tagged = tag_topics(row["text"])
        for topic, flag in tagged.items():
            rows.append({"year": row["year"], "country": row["country"], "topic": topic, "hit": flag})
    panel = pd.DataFrame(rows)
    return panel.groupby(["year", "country", "topic"], as_index=False)["hit"].mean()
