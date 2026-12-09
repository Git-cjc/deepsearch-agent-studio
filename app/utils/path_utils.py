"""
文件路径解析工具

负责把模型或工具返回的虚拟路径、上传文件路径和相对路径统一转换为本地绝对路径，
并在传入 session_dir 时严格校验路径沙箱，防止目录穿越、外部绝对路径或软链接越界访问。
"""

import os
from pathlib import Path
from typing import Optional

SANDBOX_ACCESS_DENIED_MSG = "拒绝访问：文件路径超出当前会话工作目录"
_VIRTUAL_PREFIXES = ("/workspace", "/mnt/data", "/home/user")


def resolve_path(filename: str, session_dir: Optional[str] = None) -> str:
    """
    解析文件路径，并在传入 session_dir 时强制限制在当前会话工作目录内

    :param filename: 模型、工具或用户传入的文件名/路径
    :param session_dir: 当前任务的会话目录
    :return: 解析后的绝对路径
    :raises ValueError: 当传入 session_dir 且解析后的真实路径越界时抛出
    """
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError(SANDBOX_ACCESS_DENIED_MSG)

    path_str = filename.strip().replace("\\", "/")

    # 大模型常返回 /workspace、/mnt/data、/home/user 这类沙箱路径，本地项目先剥离虚拟前缀
    for prefix in _VIRTUAL_PREFIXES:
        if path_str == prefix or path_str.startswith(prefix + "/"):
            path_str = path_str[len(prefix) :].lstrip("/")
            break

    path = Path(path_str)

    if not session_dir:
        return str(path.resolve())

    session_path = Path(session_dir).resolve()
    session_name = session_path.name
    is_unix_abs = path_str.startswith("/")

    if path.is_absolute() or (os.name == "nt" and is_unix_abs):
        # Windows 下 "/xxx" 没有盘符，按会话目录内的相对路径处理
        if os.name == "nt" and is_unix_abs and not path.drive:
            candidate = session_path / path_str.lstrip("/")
        else:
            candidate = path

        resolved = _ensure_within_session(candidate, session_path)
        fixed = _fix_nested_session_path(resolved, session_path, session_name)
        return str(_ensure_within_session(fixed, session_path))

    parts = path.parts

    # 仅在不含 ".." 时规整重复的 session_name 或 output 前缀，防止目录穿越被意外吞掉
    if ".." not in parts:
        cleaned_parts = list(parts)
        if cleaned_parts and cleaned_parts[0] == "output":
            cleaned_parts = cleaned_parts[1:]
        if session_name in cleaned_parts:
            last_idx = len(cleaned_parts) - 1 - cleaned_parts[::-1].index(session_name)
            cleaned_parts = cleaned_parts[last_idx + 1 :]
        if cleaned_parts:
            candidate = session_path.joinpath(*cleaned_parts)
        else:
            candidate = session_path
    else:
        candidate = session_path / path

    return str(_ensure_within_session(candidate, session_path))


def _ensure_within_session(candidate: Path, session_path: Path) -> Path:
    """
    解析真实路径（含软链接与 ..），并严格校验其位于 session_path 之内
    """
    resolved = candidate.resolve()
    if not resolved.is_relative_to(session_path):
        raise ValueError(SANDBOX_ACCESS_DENIED_MSG)
    return resolved


def _fix_nested_session_path(
    full_path: Path,
    session_path: Path,
    session_name: str,
) -> Path:
    """
    修正 session_xxx/session_xxx/file.md 这类重复嵌套路径
    """
    rel_parts = list(full_path.relative_to(session_path).parts)
    while rel_parts and rel_parts[0] == session_name:
        rel_parts.pop(0)
    if not rel_parts:
        return session_path
    return session_path.joinpath(*rel_parts)
