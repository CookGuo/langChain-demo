from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware.todo import TodoListMiddleware
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain.tools import tool


load_dotenv(override=True)

WORKSPACE_ROOT = Path(__file__).resolve().parent / "todo_workspace"

# 兼容不同环境变量名，避免 demo 因 key 名称不一致而直接失败。
API_KEY = (
    os.getenv("OPENAI_API_KEY")
    or os.getenv("API_KRY")
    or os.getenv("CLOSEAI_API_KEY")
)

if not API_KEY:
    raise RuntimeError("缺少 OpenAI API key，请先设置 OPENAI_API_KEY 或 API_KRY。")


def resolve_workspace_path(relative_path: str = ".") -> Path:
    target = (WORKSPACE_ROOT / relative_path).resolve()
    workspace_root = WORKSPACE_ROOT.resolve()

    # 只允许访问工作区内部路径，避免工具越界。
    if workspace_root not in target.parents and target != workspace_root:
        raise ValueError("错误：只允许访问工作区内的路径。")

    return target


@tool
def list_files(path: str = ".") -> str:
    """列出工作区指定目录下的文件和子目录。"""
    target = resolve_workspace_path(path)

    if not target.exists():
        return f"错误：目录不存在: {path}"
    if not target.is_dir():
        return f"错误：不是目录: {path}"

    items = sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
    if not items:
        return f"目录为空: {path}"

    lines: list[str] = []
    for item in items:
        rel = item.relative_to(WORKSPACE_ROOT).as_posix()
        lines.append(f"{'[DIR]' if item.is_dir() else '[FILE]'} {rel}")
    return "\n".join(lines)


@tool
def read_file(path: str) -> str:
    """读取工作区中的文本文件内容。"""
    file_path = resolve_workspace_path(path)

    if not file_path.exists():
        return f"错误：文件不存在: {path}"

    return file_path.read_text(encoding="utf-8")


@tool
def write_file(path: str, content: str) -> str:
    """写入工作区中的文本文件。"""
    file_path = resolve_workspace_path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")
    return f"已写入文件: {path}"


@tool
def run_tests() -> str:
    """在工作区运行 pytest -q，并返回输出。"""
    try:
        result = subprocess.run(
            ["python3", "-m", "pytest", "-q"],
            cwd=WORKSPACE_ROOT,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        return (
            f"returncode={result.returncode}\n\n"
            f"STDOUT:\n{result.stdout}\n\n"
            f"STDERR:\n{result.stderr}"
        )
    except Exception as exc:
        return f"运行测试失败: {exc}"


def main() -> None:
    model = init_chat_model(
        "gpt-4.1-mini",
        model_provider="openai",
        api_key=API_KEY,
        temperature=0,
    )

    agent = create_agent(
        model=model,
        tools=[list_files, read_file, write_file, run_tests],
        middleware=[TodoListMiddleware()],
        system_prompt=(
            "你是一个代码修复助手。遇到多步骤任务时，先使用 write_todos 制定待办事项；"
            "然后读取文件、修复代码并运行测试。所有操作都限制在工作区内。"
        ),
    )

    print("正在执行 Agent 任务...")
    try:
        final_state = agent.invoke(
            {"messages": [HumanMessage(content="请测试并修复工作区下 my_add.py 文件中的代码")]}
        )
    except Exception as exc:
        print(f"Agent 执行失败: {exc}")
        return

    print("\nTODOs:")
    print(json.dumps(final_state.get("todos", []), ensure_ascii=False, indent=2))

    print("\n最终回复:")
    messages = final_state.get("messages", [])
    last_message = messages[-1].content if messages else ""
    print(last_message)


if __name__ == "__main__":
    main()
