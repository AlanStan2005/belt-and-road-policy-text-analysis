# 一带一路政策文本演变分析

本仓库整理政策文本分析流程，面向区域合作趋势研判场景，使用 Python 与
jieba 完成文本清洗、停用词过滤、词频统计、TF-IDF 与领域词典匹配，并按年份、
国家和议题构建时序分析表。

## 代码结构

- `src/text_pipeline.py`：文本清洗、分词、停用词过滤和 TF-IDF。
- `src/topic_trend.py`：议题词典匹配、年度趋势与国家维度聚合。
- `src/report_tables.py`：关键词表、词云输入表和时序矩阵导出。
- `src/corpus_loader.py`：批量读取政策文本、解析年份和标题。
- `project_materials/`：原始政策文本、分析脚本、TF-IDF 表、词云和趋势图。
- `docs/CORPUS_AND_METHOD.md`：语料、关键词、TF-IDF 和时序分析说明。
- `data/sample/policy_texts.csv`：脱敏示例文本。
- `outputs/topic_trend_sample.csv`：示例结果。

原始政策文件、会议纪要和内部标注词典未纳入仓库；样例数据仅用于展示接口。
