# -*- coding: utf-8 -*-
# ====================================================================
# "一带一路"政策文件NLP分析系统 - Windows兼容版
# ====================================================================

import os
import re
import yaml
import jieba
import jieba.analyse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
from wordcloud import WordCloud
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class BeltRoadNLPAnalyzer:
    """
    一带一路政策文件NLP分析器
    支持任意数量的txt文件，自动解析YAML元数据
    """
    
    def __init__(self, data_dir="."):
        """
        初始化分析器
        
        参数:
            data_dir: 数据文件目录路径
        """
        self.data_dir = data_dir
        self.files_data = []
        self.all_words = []
        self.stopwords = self._load_stopwords()
        self.domain_keywords = self._define_domain_keywords()
        
        # 添加自定义词典
        self._add_custom_words()
        
    def _load_stopwords(self):
        """加载停用词表"""
        stopwords = set([
            '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个',
            '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好',
            '自己', '这', '那', '里', '来', '用', '对', '他', '她', '它', '们', '我们',
            '你们', '他们', '这个', '那个', '这些', '那些', '什么', '怎么', '为什么',
            '因为', '所以', '但是', '然后', '如果', '虽然', '已经', '还是', '只是',
            '可以', '能够', '应该', '必须', '需要', '可能', '已', '还', '就是', '之',
            '为', '以', '及', '与', '将', '等', '或', '对于', '关于', '在于', '通过',
            '由于', '根据', '按照', '依据', '基于', '经过', '实现', '进行', '开展',
            '推进', '促进', '加强', '提高', '提升', '增强', '深化', '完善', '建立',
            '构建', '形成', '发展', '建设', '推动', '支持', '鼓励', '引导', '坚持',
            '确保', '保障', '维护', '继续', '进一步', '不断', '持续', '全面', '积极',
            '主动', '有效', '充分', '更加', '更好', '切实', '努力', '认真', '严格',
            '年', '月', '日', '第', '届', '次', '项', '个', '位', '名', '家', '种',
            '各', '多', '少', '大', '小', '高', '低', '新', '老', '长', '短', '同',
            '此', '其', '每', '该', '各种', '各类', '各方', '双方', '多方', '有关',
            '相关', '主要', '重要', '共同', '一起', '一同', '一致', '一定', '一些',
            '某些', '若干', '许多', '大量', '少量', '部分', '全部', '整个', '整体',
            '总体', '总', '共', '合计', '累计', '约', '左右', '以上', '以下', '之间',
            '表示', '指出', '提出', '认为', '强调', '要求', '希望', '期待', '相信'
        ])
        return stopwords
    
    def _add_custom_words(self):
        """添加自定义词典"""
        custom_words = [
            '一带一路', '丝绸之路', '经济带', '海上丝绸之路', '互联互通',
            '命运共同体', '政策沟通', '设施联通', '贸易畅通', '资金融通',
            '民心相通', '五通', '共商共建共享', '高质量发展', '可持续发展',
            '绿色发展', '数字经济', '基础设施', '产业合作', '人文交流',
            '中欧班列', '经贸合作', '金融合作', '科技创新', '生态环保',
            '文明互鉴', '和平发展', '合作共赢', '开放包容', '多边主义',
            '自由贸易', '区域合作', '南南合作', '战略对接', '互利共赢',
            '丝路精神', '人类命运共同体', '新型国际关系', '全球治理',
            '国际产能合作', '跨境电商', '数字丝绸之路', '健康丝绸之路',
            '绿色丝绸之路', '廉洁丝绸之路', '创新丝绸之路', '和平之路',
            '繁荣之路', '开放之路', '绿色之路', '创新之路', '文明之路',
            '标志性工程', '早期收获', '务实合作', '项目落地', '民生项目'
        ]
        for word in custom_words:
            jieba.add_word(word, freq=100000)
    
    def _define_domain_keywords(self):
        """定义政策领域关键词"""
        domains = {
            '基础设施': ['基础设施', '互联互通', '铁路', '公路', '港口', '机场', '桥梁', '隧道', '通道', '走廊', '中欧班列', '交通', '运输', '物流', '海运', '航空', '跨境', '陆海', '设施联通', '道路联通'],
            '经贸合作': ['贸易', '投资', '经贸', '出口', '进口', '自由贸易', '关税', '海关', '通关', '贸易畅通', '贸易便利化', '经济合作', '产业合作', '产能合作', '园区', '自贸区', '电商', '跨境电商'],
            '金融合作': ['金融', '融资', '投融资', '资金', '贷款', '债券', '股权', '银行', '基金', '丝路基金', '亚投行', '开发银行', '资金融通', '货币', '结算', '本币', '汇率', '金融机构'],
            '文化交流': ['文化', '教育', '旅游', '艺术', '文明', '民心相通', '人文交流', '留学', '奖学金', '孔子学院', '文化交流', '青年', '智库', '媒体', '体育', '卫生', '医疗', '友好', '民间', '非政府组织'],
            '科技创新': ['科技', '创新', '技术', '研发', '数字', '互联网', '人工智能', '大数据', '云计算', '5G', '数字经济', '数字丝绸之路', '智能', '科技创新', '信息', '通信', '电信', '网络'],
            '绿色发展': ['绿色', '环保', '生态', '气候', '减排', '低碳', '清洁能源', '可再生能源', '新能源', '节能', '环境', '可持续', '绿色发展', '绿色丝绸之路', '巴黎协定', '应对气候变化', '生物多样性']
        }
        return domains
    
    def load_all_files(self):
        """
        加载目录下所有txt文件
        自动解析YAML元数据和文本内容
        """
        print("正在从当前目录加载文件...")
        
        txt_files = [f for f in os.listdir(self.data_dir) if f.endswith('.txt')]
        
        if not txt_files:
            print("警告：未找到任何txt文件！")
            return
        
        print(f"找到 {len(txt_files)} 个文件")
        
        for filename in txt_files:
            filepath = os.path.join(self.data_dir, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # 解析YAML元数据
                metadata, text = self._parse_file(content)
                
                # 文本预处理
                paragraphs = self._split_paragraphs(text)
                words = self._tokenize(text)
                
                file_data = {
                    'filename': filename,
                    'metadata': metadata,
                    'text': text,
                    'paragraphs': paragraphs,
                    'words': words,
                    'year': metadata.get('year', 'unknown')
                }
                
                self.files_data.append(file_data)
                self.all_words.extend(words)
                
                print(f"[OK] 已加载: {filename} ({len(words)} 词)")
                
            except Exception as e:
                print(f"[ERROR] 加载失败: {filename} - {str(e)}")
        
        print(f"\n总计加载 {len(self.files_data)} 个文件，{len(self.all_words)} 个词")
    
    def _parse_file(self, content):
        """解析文件的YAML元数据和正文内容"""
        # 查找YAML块
        yaml_pattern = r'^---\s*\n(.*?)\n---\s*\n(.*)$'
        match = re.match(yaml_pattern, content, re.DOTALL)
        
        if match:
            yaml_str = match.group(1)
            text = match.group(2)
            
            try:
                metadata = yaml.safe_load(yaml_str)
            except:
                metadata = {}
        else:
            metadata = {}
            text = content
        
        return metadata, text
    
    def _split_paragraphs(self, text):
        """按两个换行符分割自然段"""
        paragraphs = re.split(r'\n\n+', text.strip())
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        return paragraphs
    
    def _tokenize(self, text):
        """
        文本分词和清理
        
        步骤：
        1. 去除特殊字符
        2. jieba分词
        3. 过滤停用词
        4. 过滤单字词和数字
        """
        # 清理文本
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', ' ', text)
        
        # 分词
        words = jieba.cut(text)
        
        # 过滤
        words = [w.strip() for w in words 
                if len(w.strip()) > 1 
                and w.strip() not in self.stopwords 
                and not w.strip().isdigit()]
        
        return words
    
    def generate_wordcloud(self, words_list=None, title="词云图", 
                          figsize=(12, 8), max_words=200, 
                          background_color='white'):
        """
        生成词云图
        
        参数:
            words_list: 词列表，默认使用所有词
            title: 图表标题
            figsize: 图表大小
            max_words: 最大词数
            background_color: 背景颜色
        """
        if words_list is None:
            words_list = self.all_words
        
        if not words_list:
            print("警告：词列表为空，无法生成词云")
            return
        
        # 计算词频
        word_freq = Counter(words_list)
        
        # 生成词云
        wordcloud = WordCloud(
            width=1600,
            height=900,
            font_path='simhei.ttf',  # Windows系统中文字体
            background_color=background_color,
            max_words=max_words,
            relative_scaling=0.5,
            colormap='viridis'
        ).generate_from_frequencies(word_freq)
        
        # 绘图
        plt.figure(figsize=figsize)
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title(title, fontsize=20, pad=20)
        plt.tight_layout(pad=0)
        
        # 保存
        filename = f"wordcloud_{title.replace(' ', '_')}.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"[OK] 词云图已保存: {filename}")
        plt.show()
    
    def generate_wordclouds_by_year(self):
        """按年份生成词云对比图"""
        # 按年份分组
        year_words = defaultdict(list)
        for file_data in self.files_data:
            year = file_data['year']
            year_words[year].extend(file_data['words'])
        
        # 排序年份
        years = sorted([y for y in year_words.keys() if y != 'unknown'])
        
        if not years:
            print("警告：没有有效年份数据")
            return
        
        # 创建子图
        n_years = len(years)
        n_cols = 3
        n_rows = (n_years + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 6*n_rows))
        axes = axes.flatten() if n_years > 1 else [axes]
        
        for idx, year in enumerate(years):
            words = year_words[year]
            word_freq = Counter(words)
            
            if word_freq:
                wordcloud = WordCloud(
                    width=800,
                    height=600,
                    font_path='simhei.ttf',
                    background_color='white',
                    max_words=100,
                    colormap='viridis'
                ).generate_from_frequencies(word_freq)
                
                axes[idx].imshow(wordcloud, interpolation='bilinear')
                axes[idx].axis('off')
                axes[idx].set_title(f'{year}年', fontsize=16, pad=10)
        
        # 隐藏多余的子图
        for idx in range(n_years, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        filename = "wordcloud_by_year.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"[OK] 年度词云对比图已保存: {filename}")
        plt.show()
    
    def analyze_top_keywords(self, top_n=30):
        """
        分析TOP关键词
        
        参数:
            top_n: 返回前N个关键词
        
        返回:
            DataFrame: 关键词统计数据
        """
        # 词频统计
        word_freq = Counter(self.all_words)
        top_words = word_freq.most_common(top_n)
        
        # 创建DataFrame
        df = pd.DataFrame(top_words, columns=['关键词', '频次'])
        df['排名'] = range(1, len(df) + 1)
        df = df[['排名', '关键词', '频次']]
        
        print(f"\n{'='*50}")
        print(f"TOP {top_n} 关键词排名")
        print(f"{'='*50}")
        print(df.to_string(index=False))
        
        # 可视化
        plt.figure(figsize=(12, 8))
        plt.barh(range(len(df)), df['频次'], color='steelblue')
        plt.yticks(range(len(df)), df['关键词'])
        plt.xlabel('出现频次', fontsize=12)
        plt.title(f'TOP {top_n} 关键词频次统计', fontsize=16, pad=20)
        plt.gca().invert_yaxis()
        
        # 添加数值标签
        for i, v in enumerate(df['频次']):
            plt.text(v, i, f' {v}', va='center', fontsize=10)
        
        plt.tight_layout()
        filename = f"top_{top_n}_keywords.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\n[OK] 关键词排名图已保存: {filename}")
        plt.show()
        
        return df
    
    def extract_tfidf_keywords(self, top_n=20):
        """
        使用TF-IDF提取关键词
        
        参数:
            top_n: 每个文档提取前N个关键词
        
        返回:
            DataFrame: TF-IDF关键词数据
        """
        if not self.files_data:
            print("警告：没有数据")
            return None
        
        print(f"\n{'='*50}")
        print(f"TF-IDF 关键词提取 (每个文档TOP {top_n})")
        print(f"{'='*50}\n")
        
        results = []
        
        for file_data in self.files_data:
            text = file_data['text']
            year = file_data['year']
            title = file_data['metadata'].get('title', 'unknown')
            
            # 使用jieba的TF-IDF
            keywords = jieba.analyse.extract_tags(
                text, 
                topK=top_n, 
                withWeight=True,
                allowPOS=('n', 'vn', 'v', 'ns', 'nr', 'nt')
            )
            
            print(f"【{year}年】{title}")
            for keyword, weight in keywords[:10]:  # 只打印前10个
                print(f"  {keyword}: {weight:.4f}")
                results.append({
                    '年份': year,
                    '文档': title,
                    '关键词': keyword,
                    'TF-IDF值': weight
                })
            print()
        
        df = pd.DataFrame(results)
        df.to_csv('tfidf_keywords.csv', index=False, encoding='utf-8-sig')
        print(f"[OK] TF-IDF关键词已保存到: tfidf_keywords.csv")
        
        return df
    
    def analyze_domain_trends(self):
        """
        分析政策领域关键词趋势
        
        返回:
            DataFrame: 领域趋势数据
        """
        print(f"\n{'='*50}")
        print("政策领域关键词趋势分析")
        print(f"{'='*50}\n")
        
        # 按年份统计各领域关键词
        year_domain_counts = defaultdict(lambda: defaultdict(int))
        
        for file_data in self.files_data:
            year = file_data['year']
            if year == 'unknown':
                continue
            
            text = file_data['text']
            
            for domain, keywords in self.domain_keywords.items():
                count = sum(text.count(kw) for kw in keywords)
                year_domain_counts[year][domain] += count
        
        # 转换为DataFrame
        years = sorted(year_domain_counts.keys())
        domains = list(self.domain_keywords.keys())
        
        data = []
        for year in years:
            row = {'年份': year}
            for domain in domains:
                row[domain] = year_domain_counts[year][domain]
            data.append(row)
        
        df = pd.DataFrame(data)
        print(df.to_string(index=False))
        
        # 绘制趋势图
        plt.figure(figsize=(14, 8))
        
        for domain in domains:
            plt.plot(df['年份'], df[domain], marker='o', linewidth=2, 
                    markersize=8, label=domain)
        
        plt.xlabel('年份', fontsize=12)
        plt.ylabel('关键词出现次数', fontsize=12)
        plt.title('政策领域关键词趋势分析', fontsize=16, pad=20)
        plt.legend(loc='best', fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.xticks(df['年份'], rotation=45)
        plt.tight_layout()
        
        filename = "domain_trends.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\n[OK] 领域趋势图已保存: {filename}")
        plt.show()
        
        # 保存数据
        df.to_csv('domain_trends.csv', index=False, encoding='utf-8-sig')
        print(f"[OK] 领域趋势数据已保存: domain_trends.csv")
        
        return df
    
    def analyze_domain_proportion(self):
        """分析各领域关键词占比"""
        # 统计各领域总词频
        domain_counts = defaultdict(int)
        
        for file_data in self.files_data:
            text = file_data['text']
            for domain, keywords in self.domain_keywords.items():
                count = sum(text.count(kw) for kw in keywords)
                domain_counts[domain] += count
        
        # 创建DataFrame
        df = pd.DataFrame(list(domain_counts.items()), 
                         columns=['领域', '词频'])
        df = df.sort_values('词频', ascending=False)
        df['占比'] = df['词频'] / df['词频'].sum() * 100
        
        print(f"\n{'='*50}")
        print("政策领域关键词占比分析")
        print(f"{'='*50}")
        print(df.to_string(index=False))
        
        # 饼图
        plt.figure(figsize=(10, 8))
        colors = plt.cm.Set3(range(len(df)))
        plt.pie(df['词频'], labels=df['领域'], autopct='%1.1f%%',
               startangle=90, colors=colors, textprops={'fontsize': 12})
        plt.title('政策领域关键词占比', fontsize=16, pad=20)
        plt.axis('equal')
        
        filename = "domain_proportion.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\n[OK] 领域占比图已保存: {filename}")
        plt.show()
        
        return df
    
    def generate_comprehensive_report(self):
        """生成综合分析报告"""
        print(f"\n{'='*60}")
        print("一带一路政策文件 NLP 综合分析报告")
        print(f"{'='*60}\n")
        
        print(f"1. 数据概览")
        print(f"   - 文件总数: {len(self.files_data)}")
        print(f"   - 总词数: {len(self.all_words)}")
        print(f"   - 独特词数: {len(set(self.all_words))}")
        
        years = [f['year'] for f in self.files_data if f['year'] != 'unknown']
        if years:
            print(f"   - 时间跨度: {min(years)} - {max(years)}")
        
        print(f"\n2. 文件列表:")
        for idx, file_data in enumerate(self.files_data, 1):
            metadata = file_data['metadata']
            print(f"   {idx}. [{file_data['year']}] {metadata.get('title', file_data['filename'])}")
        
        print(f"\n{'='*60}\n")


# ====================================================================
# 主执行函数
# ====================================================================

def main():
    """主函数"""
    print("="*60)
    print("一带一路政策文件 NLP 分析系统")
    print("="*60)
    print()
    
    # 初始化分析器
    analyzer = BeltRoadNLPAnalyzer(data_dir=".")
    
    # 加载所有文件
    analyzer.load_all_files()
    
    if not analyzer.files_data:
        print("错误：没有成功加载任何文件，程序退出")
        return
    
    # 生成综合报告
    analyzer.generate_comprehensive_report()
    
    # 1. 生成整体词云图
    print("\n" + "="*60)
    print("1. 生成整体词云图...")
    print("="*60)
    analyzer.generate_wordcloud(title="一带一路政策文件整体词云")
    
    # 2. 生成年度词云对比
    print("\n" + "="*60)
    print("2. 生成年度词云对比...")
    print("="*60)
    analyzer.generate_wordclouds_by_year()
    
    # 3. TOP关键词分析
    print("\n" + "="*60)
    print("3. TOP关键词分析...")
    print("="*60)
    df_top = analyzer.analyze_top_keywords(top_n=30)
    
    # 4. TF-IDF关键词提取
    print("\n" + "="*60)
    print("4. TF-IDF关键词提取...")
    print("="*60)
    df_tfidf = analyzer.extract_tfidf_keywords(top_n=20)
    
    # 5. 领域趋势分析
    print("\n" + "="*60)
    print("5. 政策领域趋势分析...")
    print("="*60)
    df_trends = analyzer.analyze_domain_trends()
    
    # 6. 领域占比分析
    print("\n" + "="*60)
    print("6. 政策领域占比分析...")
    print("="*60)
    df_proportion = analyzer.analyze_domain_proportion()
    
    # 完成
    print("\n" + "="*60)
    print("所有分析完成！")
    print("="*60)
    print("\n生成的文件:")
    print("  - wordcloud_一带一路政策文件整体词云.png")
    print("  - wordcloud_by_year.png")
    print("  - top_30_keywords.png")
    print("  - tfidf_keywords.csv")
    print("  - domain_trends.png")
    print("  - domain_trends.csv")
    print("  - domain_proportion.png")
    print()


if __name__ == "__main__":
    main()

