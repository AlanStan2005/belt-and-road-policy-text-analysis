# ====================================================================
# "一带一路"政策文件高级NLP分析模块
# 包含：文档相似度、主题建模、关键词共现网络、情感分析
# ====================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.manifold import TSNE
import networkx as nx
from collections import defaultdict, Counter
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


class AdvancedBeltRoadAnalyzer:
    """
    一带一路政策文件高级分析器
    提供文档相似度、主题建模、关键词网络等高级分析功能
    """
    
    def __init__(self, analyzer):
        """
        初始化高级分析器
        
        参数:
            analyzer: BeltRoadNLPAnalyzer实例
        """
        self.analyzer = analyzer
        self.files_data = analyzer.files_data
        
    def calculate_document_similarity(self):
        """
        计算文档相似度矩阵
        使用TF-IDF + 余弦相似度
        
        返回:
            DataFrame: 相似度矩阵
        """
        print(f"\n{'='*60}")
        print("文档相似度分析")
        print(f"{'='*60}\n")
        
        if len(self.files_data) < 2:
            print("警告：文件数量少于2个，无法计算相似度")
            return None
        
        # 准备文本
        documents = []
        labels = []
        
        for file_data in self.files_data:
            documents.append(' '.join(file_data['words']))
            year = file_data['year']
            title = file_data['metadata'].get('title', '')[:20]
            labels.append(f"{year}_{title}")
        
        # TF-IDF向量化
        vectorizer = TfidfVectorizer(max_features=1000)
        tfidf_matrix = vectorizer.fit_transform(documents)
        
        # 计算余弦相似度
        similarity_matrix = cosine_similarity(tfidf_matrix)
        
        # 创建DataFrame
        df_sim = pd.DataFrame(
            similarity_matrix,
            index=labels,
            columns=labels
        )
        
        # 可视化热力图
        plt.figure(figsize=(14, 12))
        sns.heatmap(df_sim, annot=True, fmt='.2f', cmap='YlOrRd',
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
        plt.title('文档相似度热力图', fontsize=16, pad=20)
        plt.xlabel('文档', fontsize=12)
        plt.ylabel('文档', fontsize=12)
        plt.xticks(rotation=45, ha='right', fontsize=9)
        plt.yticks(rotation=0, fontsize=9)
        plt.tight_layout()
        
        filename = "document_similarity_heatmap.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✓ 相似度热力图已保存: {filename}")
        plt.show()
        
        # 找出最相似的文档对
        print("\n最相似的文档对（前10）：")
        print("-" * 60)
        
        similarity_pairs = []
        n = len(labels)
        for i in range(n):
            for j in range(i+1, n):
                similarity_pairs.append({
                    '文档1': labels[i],
                    '文档2': labels[j],
                    '相似度': similarity_matrix[i][j]
                })
        
        df_pairs = pd.DataFrame(similarity_pairs)
        df_pairs = df_pairs.sort_values('相似度', ascending=False).head(10)
        print(df_pairs.to_string(index=False))
        
        df_sim.to_csv('document_similarity.csv', encoding='utf-8-sig')
        print(f"\n✓ 相似度矩阵已保存: document_similarity.csv")
        
        return df_sim
    
    def perform_topic_modeling(self, n_topics=5, method='lda'):
        """
        主题建模分析
        
        参数:
            n_topics: 主题数量
            method: 'lda' (Latent Dirichlet Allocation) 或 'nmf' (Non-negative Matrix Factorization)
        
        返回:
            tuple: (模型, 特征词, 文档主题分布)
        """
        print(f"\n{'='*60}")
        print(f"主题建模分析 (方法: {method.upper()}, 主题数: {n_topics})")
        print(f"{'='*60}\n")
        
        # 准备文本
        documents = []
        labels = []
        
        for file_data in self.files_data:
            documents.append(' '.join(file_data['words']))
            year = file_data['year']
            title = file_data['metadata'].get('title', '')[:30]
            labels.append(f"{year}_{title}")
        
        # TF-IDF向量化
        vectorizer = TfidfVectorizer(max_features=1000, min_df=2, max_df=0.8)
        tfidf_matrix = vectorizer.fit_transform(documents)
        feature_names = vectorizer.get_feature_names_out()
        
        # 主题建模
        if method.lower() == 'lda':
            model = LatentDirichletAllocation(
                n_components=n_topics,
                random_state=42,
                max_iter=50,
                learning_method='batch'
            )
        else:  # nmf
            model = NMF(
                n_components=n_topics,
                random_state=42,
                max_iter=500
            )
        
        doc_topic_dist = model.fit_transform(tfidf_matrix)
        
        # 显示每个主题的TOP词汇
        print("各主题的核心词汇：\n")
        n_top_words = 10
        
        for topic_idx, topic in enumerate(model.components_):
            top_indices = topic.argsort()[-n_top_words:][::-1]
            top_words = [feature_names[i] for i in top_indices]
            print(f"主题 {topic_idx + 1}: {', '.join(top_words)}")
        
        # 可视化文档-主题分布
        plt.figure(figsize=(12, 8))
        sns.heatmap(doc_topic_dist.T, annot=True, fmt='.2f', cmap='Blues',
                   xticklabels=labels, yticklabels=[f'主题{i+1}' for i in range(n_topics)],
                   cbar_kws={"shrink": 0.8})
        plt.title('文档-主题分布', fontsize=16, pad=20)
        plt.xlabel('文档', fontsize=12)
        plt.ylabel('主题', fontsize=12)
        plt.xticks(rotation=45, ha='right', fontsize=9)
        plt.tight_layout()
        
        filename = f"topic_modeling_{method}_{n_topics}topics.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\n✓ 主题分布图已保存: {filename}")
        plt.show()
        
        # 保存主题词汇
        topic_words = []
        for topic_idx, topic in enumerate(model.components_):
            top_indices = topic.argsort()[-20:][::-1]
            for rank, idx in enumerate(top_indices, 1):
                topic_words.append({
                    '主题': f'主题{topic_idx + 1}',
                    '排名': rank,
                    '词汇': feature_names[idx],
                    '权重': topic[idx]
                })
        
        df_topics = pd.DataFrame(topic_words)
        df_topics.to_csv(f'topic_words_{method}.csv', index=False, encoding='utf-8-sig')
        print(f"✓ 主题词汇已保存: topic_words_{method}.csv")
        
        return model, feature_names, doc_topic_dist
    
    def build_keyword_cooccurrence_network(self, top_n=30, min_cooccurrence=2):
        """
        构建关键词共现网络
        
        参数:
            top_n: 使用TOP N个高频词
            min_cooccurrence: 最小共现次数阈值
        
        返回:
            networkx.Graph: 共现网络图
        """
        print(f"\n{'='*60}")
        print(f"关键词共现网络分析 (TOP {top_n} 词)")
        print(f"{'='*60}\n")
        
        # 获取TOP N关键词
        all_words = self.analyzer.all_words
        word_freq = Counter(all_words)
        top_words = [word for word, _ in word_freq.most_common(top_n)]
        
        # 计算共现矩阵
        cooccurrence = defaultdict(int)
        
        for file_data in self.files_data:
            paragraphs = file_data['paragraphs']
            
            for para in paragraphs:
                # 获取段落中的TOP词
                para_words = [w for w in self.analyzer._tokenize(para) if w in top_words]
                para_words = list(set(para_words))  # 去重
                
                # 计算共现
                for i, word1 in enumerate(para_words):
                    for word2 in para_words[i+1:]:
                        pair = tuple(sorted([word1, word2]))
                        cooccurrence[pair] += 1
        
        # 过滤低频共现
        cooccurrence = {k: v for k, v in cooccurrence.items() if v >= min_cooccurrence}
        
        print(f"发现 {len(cooccurrence)} 对共现关键词")
        
        # 构建网络图
        G = nx.Graph()
        
        # 添加边（权重为共现次数）
        for (word1, word2), weight in cooccurrence.items():
            G.add_edge(word1, word2, weight=weight)
        
        # 计算节点度中心性
        degree_centrality = nx.degree_centrality(G)
        
        # 可视化
        plt.figure(figsize=(16, 12))
        
        # 布局
        pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
        
        # 节点大小基于度中心性
        node_sizes = [degree_centrality[node] * 5000 for node in G.nodes()]
        
        # 边宽度基于共现次数
        edge_widths = [G[u][v]['weight'] * 0.5 for u, v in G.edges()]
        
        # 绘制网络
        nx.draw_networkx_nodes(G, pos, node_size=node_sizes, 
                              node_color='lightblue', alpha=0.7)
        nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.3)
        nx.draw_networkx_labels(G, pos, font_size=10, font_family='sans-serif')
        
        plt.title('关键词共现网络', fontsize=16, pad=20)
        plt.axis('off')
        plt.tight_layout()
        
        filename = "keyword_cooccurrence_network.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✓ 共现网络图已保存: {filename}")
        plt.show()
        
        # 输出核心节点
        print("\n网络中心性分析（TOP 10）：")
        print("-" * 60)
        centrality_sorted = sorted(degree_centrality.items(), 
                                  key=lambda x: x[1], reverse=True)[:10]
        for rank, (word, centrality) in enumerate(centrality_sorted, 1):
            print(f"{rank:2d}. {word:10s} - 中心性: {centrality:.4f}")
        
        # 保存共现数据
        cooc_data = []
        for (word1, word2), count in sorted(cooccurrence.items(), 
                                           key=lambda x: x[1], reverse=True):
            cooc_data.append({
                '词1': word1,
                '词2': word2,
                '共现次数': count
            })
        
        df_cooc = pd.DataFrame(cooc_data)
        df_cooc.to_csv('keyword_cooccurrence.csv', index=False, encoding='utf-8-sig')
        print(f"\n✓ 共现数据已保存: keyword_cooccurrence.csv")
        
        return G
    
    def analyze_keyword_evolution(self, keywords_list, window_size=1):
        """
        分析特定关键词的演变趋势
        
        参数:
            keywords_list: 要分析的关键词列表
            window_size: 时间窗口（年）
        
        返回:
            DataFrame: 关键词演变数据
        """
        print(f"\n{'='*60}")
        print(f"关键词演变分析")
        print(f"{'='*60}\n")
        
        # 按年份统计关键词
        year_keyword_counts = defaultdict(lambda: defaultdict(int))
        
        for file_data in self.files_data:
            year = file_data['year']
            if year == 'unknown':
                continue
            
            text = file_data['text']
            for keyword in keywords_list:
                count = text.count(keyword)
                year_keyword_counts[year][keyword] += count
        
        # 转换为DataFrame
        years = sorted(year_keyword_counts.keys())
        
        data = []
        for year in years:
            row = {'年份': year}
            for keyword in keywords_list:
                row[keyword] = year_keyword_counts[year][keyword]
            data.append(row)
        
        df = pd.DataFrame(data)
        print(df.to_string(index=False))
        
        # 可视化
        plt.figure(figsize=(14, 8))
        
        for keyword in keywords_list:
            plt.plot(df['年份'], df[keyword], marker='o', linewidth=2, 
                    markersize=8, label=keyword)
        
        plt.xlabel('年份', fontsize=12)
        plt.ylabel('出现次数', fontsize=12)
        plt.title('关键词演变趋势', fontsize=16, pad=20)
        plt.legend(loc='best', fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.xticks(df['年份'], rotation=45)
        plt.tight_layout()
        
        filename = "keyword_evolution.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\n✓ 关键词演变图已保存: {filename}")
        plt.show()
        
        df.to_csv('keyword_evolution.csv', index=False, encoding='utf-8-sig')
        print(f"✓ 演变数据已保存: keyword_evolution.csv")
        
        return df
    
    def analyze_sentiment_orientation(self):
        """
        简单的情感倾向分析
        基于积极/消极词典
        
        返回:
            DataFrame: 情感分析结果
        """
        print(f"\n{'='*60}")
        print("政策文本情感倾向分析")
        print(f"{'='*60}\n")
        
        # 定义积极和消极词汇
        positive_words = set([
            '发展', '合作', '共赢', '繁荣', '友好', '和平', '进步', '成功', '增长',
            '提升', '改善', '促进', '加强', '深化', '扩大', '推动', '支持', '鼓励',
            '创新', '开放', '包容', '互利', '共享', '共建', '共商', '机遇', '希望',
            '信心', '积极', '良好', '稳定', '安全', '繁荣', '富强', '美好', '幸福'
        ])
        
        negative_words = set([
            '困难', '挑战', '问题', '风险', '危机', '冲突', '矛盾', '阻碍', '障碍',
            '威胁', '损害', '破坏', '恶化', '衰退', '下降', '减少', '降低', '弱化'
        ])
        
        results = []
        
        for file_data in self.files_data:
            words = file_data['words']
            year = file_data['year']
            title = file_data['metadata'].get('title', '')[:30]
            
            # 统计积极/消极词
            pos_count = sum(1 for w in words if w in positive_words)
            neg_count = sum(1 for w in words if w in negative_words)
            total = pos_count + neg_count
            
            if total > 0:
                pos_ratio = pos_count / total
                neg_ratio = neg_count / total
                sentiment = '积极' if pos_ratio > neg_ratio else '消极'
            else:
                pos_ratio = neg_ratio = 0
                sentiment = '中性'
            
            results.append({
                '年份': year,
                '文档': title,
                '积极词数': pos_count,
                '消极词数': neg_count,
                '积极比例': f'{pos_ratio:.2%}',
                '情感倾向': sentiment
            })
        
        df = pd.DataFrame(results)
        print(df.to_string(index=False))
        
        # 可视化
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # 积极/消极词数对比
        x = range(len(df))
        width = 0.35
        
        ax1.bar([i - width/2 for i in x], df['积极词数'], width, 
               label='积极词', color='green', alpha=0.7)
        ax1.bar([i + width/2 for i in x], df['消极词数'], width,
               label='消极词', color='red', alpha=0.7)
        ax1.set_xlabel('文档', fontsize=12)
        ax1.set_ylabel('词数', fontsize=12)
        ax1.set_title('积极/消极词数对比', fontsize=14)
        ax1.set_xticks(x)
        ax1.set_xticklabels([f"{r['年份']}" for _, r in df.iterrows()], 
                           rotation=45, ha='right', fontsize=9)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 情感倾向分布
        sentiment_counts = df['情感倾向'].value_counts()
        ax2.pie(sentiment_counts.values, labels=sentiment_counts.index, 
               autopct='%1.1f%%', startangle=90, colors=['green', 'gray', 'red'])
        ax2.set_title('情感倾向分布', fontsize=14)
        
        plt.tight_layout()
        filename = "sentiment_analysis.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\n✓ 情感分析图已保存: {filename}")
        plt.show()
        
        df.to_csv('sentiment_analysis.csv', index=False, encoding='utf-8-sig')
        print(f"✓ 情感分析数据已保存: sentiment_analysis.csv")
        
        return df


# ====================================================================
# 使用示例
# ====================================================================

def run_advanced_analysis():
    """运行高级分析"""
    from belt_road_nlp_analyzer import BeltRoadNLPAnalyzer
    
    print("="*60)
    print("一带一路政策文件 高级NLP分析")
    print("="*60)
    print()
    
    # 初始化基础分析器
    analyzer = BeltRoadNLPAnalyzer(data_dir=".")
    analyzer.load_all_files()
    
    if not analyzer.files_data:
        print("错误：没有成功加载任何文件")
        return
    
    # 初始化高级分析器
    adv_analyzer = AdvancedBeltRoadAnalyzer(analyzer)
    
    # 1. 文档相似度分析
    print("\n" + "="*60)
    print("1. 文档相似度分析...")
    print("="*60)
    df_sim = adv_analyzer.calculate_document_similarity()
    
    # 2. 主题建模
    print("\n" + "="*60)
    print("2. 主题建模分析...")
    print("="*60)
    model, features, doc_topics = adv_analyzer.perform_topic_modeling(
        n_topics=5, method='lda'
    )
    
    # 3. 关键词共现网络
    print("\n" + "="*60)
    print("3. 关键词共现网络分析...")
    print("="*60)
    G = adv_analyzer.build_keyword_cooccurrence_network(top_n=30, min_cooccurrence=2)
    
    # 4. 关键词演变分析
    print("\n" + "="*60)
    print("4. 关键词演变分析...")
    print("="*60)
    keywords_to_track = ['合作', '发展', '互联互通', '共建', '贸易', '投资']
    df_evolution = adv_analyzer.analyze_keyword_evolution(keywords_to_track)
    
    # 5. 情感分析
    print("\n" + "="*60)
    print("5. 情感倾向分析...")
    print("="*60)
    df_sentiment = adv_analyzer.analyze_sentiment_orientation()
    
    print("\n" + "="*60)
    print("✓ 高级分析完成！")
    print("="*60)
    print("\n生成的文件:")
    print("  - document_similarity_heatmap.png")
    print("  - document_similarity.csv")
    print("  - topic_modeling_lda_5topics.png")
    print("  - topic_words_lda.csv")
    print("  - keyword_cooccurrence_network.png")
    print("  - keyword_cooccurrence.csv")
    print("  - keyword_evolution.png")
    print("  - keyword_evolution.csv")
    print("  - sentiment_analysis.png")
    print("  - sentiment_analysis.csv")
    print()


if __name__ == "__main__":
    run_advanced_analysis()

