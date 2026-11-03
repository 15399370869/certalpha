"""对话式研究助手 CLI — 与模型对话爬论文/文章并产出精读概要.

用法:
    CERTALPHA_API_KEY=sk-... python scripts/research_chat.py

REPL 命令:
    /skills            列出 Hermes 技能
    /random [主题]     随机抓取一篇文章并精读(可指定主题)
    /fetch <url|关键词> 抓取指定网页/论文并精读
    /digest            提示: 让模型把刚才的内容整理成精读概要落盘
    /exit              退出
其余输入为自由对话(模型可自主调用 search/fetch/save_digest 等工具)。

精读概要自动落盘 data/reading_notes_chat_*.md → 下次因子挖掘的 RAG 语料。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha._paths import NOTES_DIR
from certalpha.hermes_bridge import HermesBridge
from certalpha.llm_adapter import OpenAICompatClient
from certalpha.research_chat import ChatSession


def main():
    if not os.environ.get("CERTALPHA_API_KEY"):
        print("需设置 CERTALPHA_API_KEY 环境变量(不落盘, 仅本次运行)")
        sys.exit(2)

    bridge = HermesBridge().load()
    n_skills = len(bridge.skills)
    print(f"== CertAlpha 对话式研究助手 ==  (Hermes 技能: {n_skills} 个, "
          f"库: {bridge.root})")
    if n_skills == 0:
        print("   (技能库为空: 检查 CERTALPHA_HERMES_SKILLS 或默认路径)")
    print("命令: /skills /random [主题] /fetch <url|关键词> /digest /exit\n")

    client = OpenAICompatClient()
    session = ChatSession(client, bridge=bridge, notes_dir=NOTES_DIR)
    while True:
        try:
            line = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n退出。")
            break
        if not line:
            continue
        if line == "/exit":
            break
        if line == "/skills":
            for n, d in bridge.list_skills():
                print(f"- {n}: {d}")
            continue
        if line.startswith("/random"):
            topic = line[len("/random"):].strip()
            line = (f"请随机抓取一篇文章{'(主题: ' + topic + ')' if topic else ''}, "
                    f"抓取后给出精读概要并用 save_digest 落盘。")
        elif line.startswith("/fetch "):
            arg = line[len("/fetch "):].strip()
            line = (f"请获取并精读 {arg}: 若是 URL 直接 fetch_url; "
                    f"否则先 search_papers 再 fetch。完成后 save_digest 落盘。")
        elif line == "/digest":
            line = "请把刚才抓取的内容整理成精读概要, save_digest 落盘。"
        print("--- 模型工作中(工具往返实时打印) ---")
        reply = session.send(line)
        print(f"助手> {reply}\n")


if __name__ == "__main__":
    main()
