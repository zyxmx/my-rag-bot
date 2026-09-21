from pathlib import Path
from typing import List, Dict

def load_documents(dir_path: str, exclude_files=None, exclude_dirs=None) -> List[Dict]:
    """
    递归加载目录下所有 .md 文件，返回 list[dict]
    
    返回的 dict 结构：
    {
        "page_content": str,  # 文件文本内容
        "metadata": {
            "source": str,    # 文件绝对路径
            "filename": str   # 文件名
        }
    }
    """
    if exclude_files is None:
        exclude_files = ["README.md"]  # 默认排除 README.md
    if exclude_dirs is None:
        exclude_dirs = [".git", "__pycache__", "archive"]  # 默认排除常见无用目录

    root = Path(dir_path)
    documents = []

    for file_path in root.rglob("*.md"):
        # 1. 排除指定文件名
        if file_path.name in exclude_files:
            continue

        # 2. 排除指定目录名（路径中包含这些目录则跳过）
        if any(part in exclude_dirs for part in file_path.parts):
            continue

        # 3. 读取文件内容（处理中文编码）
        try:
            content = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            # 常见于 Windows 下中文系统，回退到 GBK
            content = file_path.read_text(encoding="gbk")

        # 4. 组装成 dict
        documents.append({
            "page_content": content,
            "metadata": {
                "source": str(file_path.absolute()),
                "filename": file_path.name
            }
        })

    return documents

def split_chunks(doc: dict, max_len=800) -> list[dict]:
    """将文档内容按最大长度分割成多个 chunk。"""
    chunks = []
    start = 0
    while start < len(doc["page_content"]):
        end = min(start + max_len, len(doc["page_content"]))
        chunks.append({
            "page_content": doc["page_content"][start:end],
            "metadata": doc["metadata"]
        })
        start = end
    return chunks

# ========== 使用示例 ==========
if __name__ == "__main__":
    docs = load_documents("./my_docs")
