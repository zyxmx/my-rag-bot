"""
DeepSeekClient —— RAG 项目的第一块砖

把 DeepSeek API 调用封装成一个类。
后续所有功能（Prompt 模板、记忆、RAG 检索）都从这个类往上加。

用法：
    from client import DeepSeekClient

    ds = DeepSeekClient()
    answer = ds.ask("你好")
"""

import os
import json
from typing import Optional
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


class DeepSeekClient:
    """
    DeepSeek API 客户端封装。

    跟 LangChain 的 ChatOpenAI 结构一致：
        ds = DeepSeekClient(model="deepseek-chat")
        answer = ds.ask("你好")
    """

    def __init__(
        self,
        model: str = "deepseek-chat",
        api_key: Optional[str] = None,
        base_url: str = "https://api.deepseek.com",
    ):
        if api_key is None:
            api_key = os.getenv("DEEPSEEK_API_KEY")
        if api_key is None:
            raise ValueError("找不到 DeepSeek API Key，请检查 .env 文件")

        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def ask(self, question: str, system_prompt: str = "") -> str:
        """问一个问题，返回回答文字。"""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": question})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
        )
        return response.choices[0].message.content

    def ask_json(self, question: str) -> dict:
        """问一个问题，要求返回 JSON，解析成字典返回。"""
        prompt = f"""请分析以下问题并返回JSON格式，包含三个字段：
- "answer": 问题的回答（一句话）
- "keywords": 关键词列表（2-3个）
- "difficulty": 难度评估（"简单"/"中等"/"困难"）

问题：{question}

请直接返回JSON，不要加其他文字。"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}

    def chat(self, messages: list[dict]) -> str:
        """多轮对话：传入完整消息历史，返回回答。"""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
        )
        return response.choices[0].message.content


if __name__ == "__main__":
    # 快速测试
    ds = DeepSeekClient()
    print(ds.ask("你好，一句话介绍你自己"))
