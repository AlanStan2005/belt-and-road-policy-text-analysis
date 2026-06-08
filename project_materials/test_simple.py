# -*- coding: utf-8 -*-
"""
简单测试脚本
"""

print("开始测试...")

try:
    import jieba
    print("jieba导入成功")
    
    # 测试分词
    test_text = "一带一路政策文件分析"
    words = list(jieba.cut(test_text))
    print("分词结果:", words)
    
    import pandas as pd
    print("pandas导入成功")
    
    import matplotlib.pyplot as plt
    print("matplotlib导入成功")
    
    from wordcloud import WordCloud
    print("wordcloud导入成功")
    
    print("所有包导入成功！")
    
except Exception as e:
    print("错误:", str(e))

