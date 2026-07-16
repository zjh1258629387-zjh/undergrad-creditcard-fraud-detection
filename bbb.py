import pandas as pd
import jieba
import re
import warnings
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ===================== 配置项（适配5条新闻） =====================
DATA_PATH = "hot_news_data.csv"
STOPWORDS_PATH = "stopwords.txt"
N_CLUSTERS = 2  # 关键修复：聚类数改为2（5条新闻的最大合法数是4，2类最稳妥）
OUTPUT_PATH = "similar_news_clusters.csv"


# ===================== 1. 数据预处理（不变） =====================
class NewsDataProcessor:
    def __init__(self):
        self.stopwords = self.load_stopwords()

    def load_stopwords(self):
        base_stopwords = {"的", "是", "在", "为", "了", "和", "有", "我", "他", "她", "它",
                          "也", "都", "而", "及", "与", "之", "于", "即", "则", "因",
                          "所以", "本报讯", "记者", "编辑", "来源", "新浪", "网易", "发布",
                          "时间", "点击", "查看", "更多", "相关", "责任编辑", "版权所有"}
        try:
            with open(STOPWORDS_PATH, "r", encoding="utf-8") as f:
                file_stopwords = set([line.strip() for line in f if line.strip()])
            base_stopwords.update(file_stopwords)
        except FileNotFoundError:
            print("未找到本地停用词文件，使用内置停用词")
        return base_stopwords

    def clean_text(self, text):
        if pd.isna(text) or text == "无正文":
            return ""
        text = re.sub(r"<.*?>", "", text)
        text = re.sub(r"[^\u4e00-\u9fa5]", "", text)
        text = re.sub(r"\s+", "", text)
        return text

    def chinese_word_segment(self, text):
        if not text:
            return ""
        words = jieba.lcut(text)
        filtered_words = [word for word in words if word not in self.stopwords and len(word) > 1]
        return " ".join(filtered_words)

    def preprocess(self, df):
        print("===== 开始数据预处理 =====")
        df = df[df["正文"].notna() & (df["正文"] != "无正文")].reset_index(drop=True)
        print(f"过滤后有效新闻数量：{len(df)}")

        df["清洗后正文"] = df["正文"].apply(self.clean_text)
        df["分词后正文"] = df["清洗后正文"].apply(self.chinese_word_segment)
        df = df[df["分词后正文"].str.len() > 0].reset_index(drop=True)
        print(f"分词后有效新闻数量：{len(df)}")

        # 小数据量适配：强制检查新闻数量，避免聚类数超限
        self.valid_news_num = len(df)
        if self.valid_news_num < 2:
            raise ValueError(f"有效新闻数量仅{self.valid_news_num}条，无法聚类（至少需要2条）")
        return df


# ===================== 2. TF-IDF+K-means（适配小数据量） =====================
class NewsCluster:
    def __init__(self, n_clusters):
        self.n_clusters = n_clusters
        # 小数据量适配：降低TF-IDF特征维度，避免维度爆炸
        self.tfidf = TfidfVectorizer(
            max_features=20,  # 从5000降到20，适配5条新闻
            ngram_range=(1, 2),
            min_df=1,  # 从2降到1，保留稀有词（小数据量无需过滤）
            max_df=0.9
        )
        self.kmeans = KMeans(
            n_clusters=self.n_clusters,
            random_state=42,
            max_iter=300
        )

    def tfidf_vectorize(self, text_series):
        print("\n===== 开始TF-IDF矢量化 =====")
        tfidf_matrix = self.tfidf.fit_transform(text_series)
        print(f"TF-IDF矩阵形状：{tfidf_matrix.shape}（新闻数量×特征维度）")
        return tfidf_matrix

    def cluster(self, tfidf_matrix):
        print("\n===== 开始K-means聚类 =====")
        # 训练聚类模型
        cluster_labels = self.kmeans.fit_predict(tfidf_matrix)

        # 小数据量适配：先检查聚类数是否合法，再计算轮廓系数
        unique_labels = len(np.unique(cluster_labels))
        if 2 <= unique_labels <= tfidf_matrix.shape[0] - 1:
            silhouette_avg = silhouette_score(tfidf_matrix, cluster_labels)
            print(f"聚类完成！轮廓系数：{silhouette_avg:.4f}（>0.5为较好）")
        else:
            print(f"聚类完成！因聚类数({unique_labels})/新闻数({tfidf_matrix.shape[0]})不满足条件，跳过轮廓系数计算")
            silhouette_avg = None
        return cluster_labels, silhouette_avg

    def get_cluster_keywords(self, tfidf_matrix, text_series):
        print("\n===== 提取聚类核心关键词 =====")
        feature_names = self.tfidf.get_feature_names_out()
        cluster_centers = self.kmeans.cluster_centers_

        cluster_keywords = {}
        for i in range(self.n_clusters):
            center = cluster_centers[i]
            # 小数据量适配：取Top5关键词（而非Top10）
            top_indices = center.argsort()[-5:][::-1]
            top_keywords = [feature_names[idx] for idx in top_indices if idx < len(feature_names)]
            cluster_keywords[f"聚类{i}"] = top_keywords
            print(f"聚类{i}核心关键词：{', '.join(top_keywords)}")
        return cluster_keywords


# ===================== 3. 主流程（增加容错） =====================
def main():
    # 1. 加载数据
    try:
        df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
        print(f"原始爬虫数据数量：{len(df)}")
    except FileNotFoundError:
        print(f"未找到数据文件：{DATA_PATH}，请检查路径！")
        return

    # 2. 预处理
    processor = NewsDataProcessor()
    try:
        df_processed = processor.preprocess(df)
    except ValueError as e:
        print(e)
        return

    # 3. 适配聚类数：确保聚类数 ≤ 新闻数-1
    global N_CLUSTERS
    max_valid_clusters = processor.valid_news_num - 1
    if N_CLUSTERS > max_valid_clusters:
        print(f"警告：聚类数{N_CLUSTERS}超过最大合法值{max_valid_clusters}，自动调整为{max_valid_clusters}")
        N_CLUSTERS = max_valid_clusters

    # 4. TF-IDF矢量化
    clusterer = NewsCluster(n_clusters=N_CLUSTERS)
    tfidf_matrix = clusterer.tfidf_vectorize(df_processed["分词后正文"])

    # 5. 聚类
    cluster_labels, silhouette_avg = clusterer.cluster(tfidf_matrix)
    df_processed["聚类标签"] = cluster_labels

    # 6. 提取关键词+保存
    cluster_keywords = clusterer.get_cluster_keywords(tfidf_matrix, df_processed["分词后正文"])
    df_processed["聚类核心关键词"] = df_processed["聚类标签"].apply(
        lambda x: ", ".join(cluster_keywords[f"聚类{x}"])
    )
    df_processed.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"\n===== 相似新闻集已保存至：{OUTPUT_PATH} =====")

    # 7. 输出聚类统计
    cluster_count = df_processed["聚类标签"].value_counts().sort_index()
    print("\n各聚类新闻数量：")
    for cluster, count in cluster_count.items():
        print(f"聚类{cluster}：{count}条新闻")


if __name__ == "__main__":
    main()