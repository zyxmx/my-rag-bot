"""
retriever.py —— 检索模块：从知识库里找出和问题最相关的片段

核心思路（TF-IDF 关键词检索）：
1. 用 jieba 把文档和问题都切成词；
2. 给每个词算一个重要性权重（IDF：越少见的词越能区分内容）；
3. 问题里的词在某个片段中出现越多、且该词越少见，这个片段就越相关。

为什么不用向量检索？
    小规模知识库（几十篇文档）下，关键词检索零外部依赖、可解释、
    好调试（能直接看到命中了哪些词）。检索器做成了接口，
    以后要升级向量检索，换一个实现类就行，其他代码不用动。
"""

import math
from abc import ABC, abstractmethod

import jieba


def tokenize(text: str) -> list[str]:
    """分词：jieba 切词，过滤空白和单个标点。全部转小写，英文也能匹配。"""
    words = jieba.lcut(text.lower())
    return [w.strip() for w in words if w.strip() and w.strip() not in "，。？！、；：""''（）()…—,.?!;:"]


class BaseRetriever(ABC):
    """检索器接口。任何检索器只要实现 build_index 和 search 就能接入 main.py。"""

    @abstractmethod
    def build_index(self, chunks: list[dict]) -> None:
        """接收切分好的文档片段，建立检索索引。"""

    @abstractmethod
    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """根据问题返回最相关的 top_k 个片段（含得分）。"""


class TfidfRetriever(BaseRetriever):
    """
    简化版 TF-IDF 检索器。

    得分 = Σ (问题中每个词的 IDF × 该词在片段中的词频 TF)
    - TF  （词频）：词在片段里出现次数越多，越相关；
    - IDF（逆文档频率）：词在越少的片段里出现，越有区分度
      （比如"运费"比"的"更能说明片段内容）。
    """

    def __init__(self):
        self.chunks: list[dict] = []
        self.idf: dict[str, float] = {}
        self.tfidf_vectors: list[dict[str, float]] = []  # 每个片段一个 {词: 权重}

    def build_index(self, chunks: list[dict]) -> None:
        self.chunks = chunks
        n = len(chunks)

        # 第 1 步：统计每个词出现在多少个片段里（文档频率 df）
        df: dict[str, int] = {}
        chunk_words: list[list[str]] = []
        for chunk in chunks:
            words = tokenize(chunk["page_content"])
            chunk_words.append(words)
            for w in set(words):
                df[w] = df.get(w, 0) + 1

        # 第 2 步：算 IDF。加 1 平滑，避免除零。
        self.idf = {w: math.log((n + 1) / (count + 1)) + 1 for w, count in df.items()}

        # 第 3 步：算每个片段的 TF-IDF 向量（词数归一化，避免长片段占便宜）
        self.tfidf_vectors = []
        for words in chunk_words:
            vec: dict[str, float] = {}
            total = len(words) or 1
            for w in words:
                vec[w] = vec.get(w, 0) + 1
            for w in vec:
                vec[w] = (vec[w] / total) * self.idf.get(w, 0)
            self.tfidf_vectors.append(vec)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        query_words = tokenize(query)
        scores = [0.0] * len(self.chunks)
        hits: list[dict] = []  # 调试信息：记录每个片段命中了哪些词

        for i, vec in enumerate(self.tfidf_vectors):
            hit_words = {}
            for w in query_words:
                if w in vec:
                    scores[i] += vec[w]
                    hit_words[w] = round(vec[w], 4)
            hits.append(hit_words)

        # 按得分从高到低排序，取前 top_k（过滤掉 0 分片段）
        ranked = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)
        results = []
        for i in ranked[:top_k]:
            if scores[i] <= 0:
                break
            results.append({
                "page_content": self.chunks[i]["page_content"],
                "metadata": self.chunks[i]["metadata"],
                "score": round(scores[i], 4),
                "hit_words": hits[i],
            })
        return results


if __name__ == "__main__":
    # 简单自测：造 3 个片段，验证检索排序是否符合直觉
    demo = [
        {"page_content": "退货需要在签收后7天内申请，运费由客户承担。", "metadata": {"filename": "退换货.md"}},
        {"page_content": "工作时间为朝九晚六，迟到超过10分钟记迟到。", "metadata": {"filename": "考勤.md"}},
        {"page_content": "报销需要增值税发票，抬头是公司全称。", "metadata": {"filename": "报销.md"}},
    ]
    r = TfidfRetriever()
    r.build_index(demo)
    for item in r.search("退货要出运费吗", top_k=2):
        print(item["metadata"]["filename"], item["score"], item["hit_words"])
