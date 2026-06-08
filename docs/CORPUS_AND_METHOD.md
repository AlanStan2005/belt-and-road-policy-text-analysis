# 语料与方法说明

`project_materials/` 保留了项目中整理的政策文本、分析脚本和可视化结果，包括 2013-2023
年多份新闻、政策文件、合作公报和成果清单。

## 分析流程

1. 语料整理：按年份、标题和来源读取文本，并统一编码。
2. 分词与清洗：使用 jieba 分词，结合停用词、领域词典和同义词表过滤噪声。
3. 词频统计：按年份生成高频词，用于观察政策文本的核心议题变化。
4. TF-IDF：提取不同阶段具有区分度的关键词，输出 `tfidf_keywords.csv`。
5. 议题词典：将关键词映射到基础设施、经贸合作、金融合作、人文交流、科技绿色等议题。
6. 时序比较：按年份和国家聚合议题权重，形成趋势表和趋势图。

## 公开材料

- `project_materials/*_overall_planning.txt`：政策文本语料。
- `project_materials/advanced_analysis.py`：进阶分析脚本。
- `project_materials/belt_road_nlp_analyzer*.py`：核心 NLP 分析脚本。
- `project_materials/domain_trends.csv`：议题时序结果。
- `project_materials/tfidf_keywords.csv`：TF-IDF 关键词结果。
- `project_materials/*.png`：词云和趋势图。

若需要替换为新的政策语料，只需保持 `year/title/text` 字段即可接入 `src/` 下的分析流程。
