# my-rag-bot：电商公司内部知识库问答 Bot

一个**能跑起来**的本地知识库 RAG 问答机器人：把电商公司的制度文档（退换货、物流、售后、报销、考勤等 10 篇）喂进知识库，员工用自然语言提问，Bot 检索相关片段后由 DeepSeek 生成答案，并标注引用来源。

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![DeepSeek](https://img.shields.io/badge/LLM-DeepSeek-green)

## 解决什么问题

电商公司制度文档散落在 wiki 各处，客服/新员工遇到"退货要出运费吗""迟到怎么扣钱"这类问题，翻文档要几分钟。本工具：**提问 → 秒级得到带出处的答案**，回答不出来的问题会明确说"没找到"而不是编造（防幻觉），并留有问答日志方便持续优化。

## 架构

```
docs/（10 篇制度文档）
   │  load_documents + split_chunks（loader.py：加载 & 切分）
   ▼
TfidfRetriever（retriever.py：jieba 分词 + TF-IDF 打分）
   │  search(问题) → 最相关的 3 个片段
   ▼
DeepSeekClient（client.py：封装 DeepSeek API）
   │  系统提示词约束"只根据资料回答" + 片段拼进 Prompt
   ▼
回答 + 来源标注 + 问答日志（qa_log.jsonl，badcase 归因用）
```

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置 API Key
cp .env.example .env
# 编辑 .env，填入你的 DeepSeek API Key（https://platform.deepseek.com）

# 3. 启动问答
python main.py
```

运行效果：

```
你问：退货要出运费吗
小助手：根据知识库，分两种情况：
1. 七天无理由退货：运费由客户承担（有运费险的除外）；
2. 质量问题退货：客户先行垫付，审核通过后以无门槛券返还（上限15元）……
（检索命中：01-退换货政策.md）
```

## 关键设计决策

| 决策 | 选择 | 为什么 |
|------|------|--------|
| 检索方案 | TF-IDF 关键词检索 | 小知识库（10 篇文档）下零外部依赖、可解释、好调试——能看到每个片段命中了哪些词；且检索器是接口化的（`BaseRetriever`），升级向量检索时其他代码零改动 |
| 防幻觉 | 系统提示词强约束 | 只根据参考资料回答，找不到就明说，数字/时限必须与原文一致 |
| 质量迭代 | `qa_log.jsonl` 问答日志 | 记录每轮的问题、命中片段、得分、回答。答坏了翻日志定位：没检索到 = 检索问题，检索到没答好 = Prompt 问题 |

## 后续升级路径

- [ ] 向量检索：接入 embedding 模型（如 bge），实现 `BaseRetriever` 的向量版
- [ ] Web 界面：Streamlit 包一层（上传文档 + 对话框）
- [ ] 效果评测：整理标准问答对，量化检索命中率

---
技术栈：Python / DeepSeek API / jieba / TF-IDF。开发过程中使用 AI 编程工具辅助，全部代码逐行理解、可独立 debug。
