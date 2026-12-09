"""
Markdown 文件生成工具

供主智能体把最终整理后的内容写入当前会话工作目录。工具会把模型传入的
filename/path 交给 resolve_path 统一解析，避免模型直接操作真实绝对路径。
"""

from pathlib import Path

try:
    from typing import Annotated
except ImportError:
    from typing_extensions import Annotated
from langchain_core.tools import tool

from app.api.context import get_session_context
from app.api.monitor import monitor
from app.utils.path_utils import resolve_path


@tool
def generate_markdown(
    content: Annotated[str, "要写入Markdown文档的文本内容"],
    filename: Annotated[str, "Markdown文档的文件名（不包含扩展名或包含.md）"],
    path: Annotated[str, "文件保存的绝对路径"] = "",
):
    """
    根据提供的文本内容生成 Markdown 文件

    :param content: 要写入 Markdown 文档的完整文本
    :param filename: 输出文件名，缺少 .md 后缀时会自动补全
    :param path: 可选保存路径；通常由运行时工作目录指令约束为相对路径
    :return: 文件生成结果说明
    """
    print(f"[MarkdownTool] 输入保存路径: {path or '当前会话目录'}")
    monitor.report_tool(
        "Markdown文档生成工具",
        {
            "filename": filename,
            "path": path or ".",
            "content_length": len(content or ""),
            "preview": (content or "")[:300],
        },
    )
    if not filename.endswith(".md"):
        filename += ".md"

    # session_dir 由 run_deep_agent 写入 ContextVar，保证文件写入当前会话工作目录
    session_dir = get_session_context()
    print(f"[MarkdownTool] 当前会话目录: {session_dir}")

    # 先把模型传入的 path/filename 合成一个逻辑路径，再交给 resolve_path 做统一清洗与沙箱校验
    if path and path != ".":
        full_input_path = str(Path(path) / filename)
    else:
        full_input_path = filename
    try:
        full_path_str = resolve_path(full_input_path, session_dir)
    except ValueError as e:
        err = str(e)
        monitor.report_tool_result("Markdown文档生成工具", output_summary=err, error=err)
        return err
    file_path = Path(full_path_str)

    parent_dir = file_path.parent

    print(
        f"[MarkdownTool] Debug: parent_dir={parent_dir}, filename={filename}, full_path={file_path}"
    )

    try:
        # 允许模型指定 session_dir 下的子目录；不存在时自动创建
        if not parent_dir.exists():
            parent_dir.mkdir(parents=True, exist_ok=True)
            print(f"[MarkdownTool] 已创建目录: {parent_dir}")

        file_path.write_text(content, encoding="utf-8")

        print(f"[MarkdownTool] 文件写入完成: {file_path}")
        out = f"Markdown文件 '{file_path}' 已成功生成并保存。"
        monitor.report_tool_result("Markdown文档生成工具", output_summary=out)
        return out
    except Exception as e:
        print(f"[MarkdownTool] 文件写入失败: {e}")
        err = f"生成Markdown文件失败: {str(e)}"
        monitor.report_tool_result("Markdown文档生成工具", output_summary=err, error=err)
        return err

