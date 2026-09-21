"""
main.py —— 知识库问答 Bot 主程序（命令行版）

流程：
    加载 docs/ 下的 md 文档 → 切分成片段 → 建检索索引
    → 循环：提问 → 检索最相关的 3 个片段 → 拼进 Prompt → DeepSeek 生成回答
    → 打印回答 + 引用来源，并把这一轮问答记录到 qa_log.jsonl

运行：
    python main.py

问答日志的用途（badcase 归因）：
    每轮问答的"问题、命中片段、得分、回答"都会追加到 qa_log.jsonl，
    回答得不好时翻日志就能定位：是没检索到（检索问题）还是检索到了没答好（Prompt 问题）。
"""

import json
from datetime import datetime
from pathlib import Path

from client import DeepSeekClient
from loader import load_documents, split_chunks
from retriever import TfidfRetriever

DOCS_DIR = "./docs"          # 知识库目录
LOG_FILE = "qa_log.jsonl"    # 问答日志
TOP_K = 3                    # 每次检索返回的片段数

# 系统提示词：约束 Bot 只根据知识库回答，不知道就说不知道（防幻觉）
SYSTEM_PROMPT = """你是公司内部知识库助手，服务于电商公司的员工（客服、运营、新员工）。

回答规则：
1. 只根据【参考资料】回答问题，禁止编造资料里没有的内容；
2. 如果资料不足以回答，明确说"知识库中没有找到相关信息"，并建议用户咨询对应部门；
3. 回答要简洁直接，涉及数字、时限、金额时必须与资料完全一致；
4. 回答末尾用一行标注来源文档，格式：来源：xxx.md
"""


def build_knowledge_base(docs_dir: str) -> TfidfRetriever:
    """加载文档 → 切分 → 建索引，返回可检索的检索器。"""
    docs = load_documents(docs_dir)
    print(f"[知识库] 加载 {len(docs)} 篇文档")

    chunks = []
    for doc in docs:
        chunks.extend(split_chunks(doc, max_len=800))
    print(f"[知识库] 切分成 {len(chunks)} 个片段")

    retriever = TfidfRetriever()
    retriever.build_index(chunks)
    print("[知识库] 检索索引构建完成\n")
    return retriever


def build_prompt(question: str, results: list[dict]) -> str:
    """把问题 + 检索到的片段组装成发给大模型的 Prompt。"""
    context = "\n\n".join(
        f"【片段{i + 1}｜来源：{r['metadata']['filename']}】\n{r['page_content']}"
        for i, r in enumerate(results)
    )
    return f"""【参考资料】
{context}

【问题】
{question}"""


def log_qa(question: str, results: list[dict], answer: str) -> None:
    """把一轮问答追加写入 jsonl 日志（badcase 归因用）。"""
    record = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "question": question,
        "hits": [
            {"file": r["metadata"]["filename"], "score": r["score"], "hit_words": r["hit_words"]}
            for r in results
        ],
        "answer": answer,
    }
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    retriever = build_knowledge_base(DOCS_DIR)
    ds = DeepSeekClient()

    print("=" * 50)
    print("电商公司内部知识库助手（输入 q 退出）")
    print('试试问：退货要出运费吗 / 迟到怎么扣钱 / 大促期间售后时限')
    print("=" * 50)

    while True:
        question = input("\n你问：").strip()
        if not question:
            continue
        if question.lower() in ("q", "quit", "exit"):
            print("再见！")
            break

        # 1. 检索
        results = retriever.search(question, top_k=TOP_K)
        if not results:
            print("小助手：知识库里没有找到和这个问题相关的内容，建议咨询对应部门。")
            log_qa(question, [], "未检索到相关内容")
            continue

        # 2. 拼 Prompt 调 DeepSeek
        prompt = build_prompt(question, results)
        answer = ds.ask(prompt, system_prompt=SYSTEM_PROMPT)

        # 3. 输出
        print(f"\n小助手：{answer}")
        files = "、".join(sorted({r["metadata"]["filename"] for r in results}))
        print(f"（检索命中：{files}）")

        # 4. 记日志
        log_qa(question, results, answer)


if __name__ == "__main__":
    main()
