# -*- coding: utf-8 -*-
"""
测试jieba是否正常工作
"""

try:
    import jieba
    print("✓ jieba导入成功！")
    
    # 测试分词
    test_text = "一带一路政策文件分析"
    words = list(jieba.cut(test_text))
    print(f"✓ 分词测试成功: {words}")
    
    # 测试其他包
    import pandas as pd
    print("✓ pandas导入成功")
    
    import matplotlib.pyplot as plt
    print("✓ matplotlib导入成功")
    
    import seaborn as sns
    print("✓ seaborn导入成功")
    
    from wordcloud import WordCloud
    print("✓ wordcloud导入成功")
    
    import yaml
    print("✓ PyYAML导入成功")
    
    from sklearn.feature_extraction.text import TfidfVectorizer
    print("✓ scikit-learn导入成功")
    
    print("\n🎉 所有依赖包安装成功！可以运行NLP分析了。")
    
except ImportError as e:
    print(f"❌ 导入错误: {e}")
except Exception as e:
    print(f"❌ 其他错误: {e}")

