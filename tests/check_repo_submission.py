# -*- coding: utf-8 -*-
"""上传 plugins.qgis.org 之前，照着它的勾选清单自查一遍。

用法（任意装了标准库的 python 即可，不需要 QGIS）：
    python tests/check_repo_submission.py dist/quickindex-1.0.0.zip
    python tests/check_repo_submission.py .            # 也可以直接查目录
    python tests/check_repo_submission.py <zip> --no-net   # 跳过联网探测链接

逐项对应 https://plugins.qgis.org 上传页的 6 个勾选项：
  1. ZIP 结构：顶层一个文件夹，里面有 metadata.txt 与 __init__.py，
     且条目名用 '/' 分隔（PowerShell Compress-Archive 会写成 '\'，会被拒）
  2. 不包含编译产物（__pycache__ / *.pyc / *.pyo）
  3. metadata.txt 能被 ini 解析器正确解析（多行 about 必须缩进！）
  4. description 用英文写、有实际意义
  5. 元数据链接（homepage / tracker / repository）合法、不是占位符，
     并且默认真去 HEAD 一下，确认匿名能打开（私有仓库会返回 404）
  6. 作者邮箱已填（不是占位符）
退出码 0 = 可以提交；1 = 还有拦路项。
"""

from __future__ import annotations

import configparser
import os
import re
import sys
import zipfile

CJK = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")
URL = re.compile(r"^https?://[^\s/]+\.[^\s]+$")
PLACEHOLDER = re.compile(r"CHANGE_ME|yourname|example\.com|TODO", re.I)

REQUIRED = [
    "name", "description", "version", "author", "email",
    "qgisMinimumVersion", "repository",
]

failures: list[str] = []
warnings: list[str] = []


def ok(msg: str) -> None:
    print(f"  [ok]   {msg}")


def fail(msg: str) -> None:
    failures.append(msg)
    print(f"  [FAIL] {msg}")


def warn(msg: str) -> None:
    warnings.append(msg)
    print(f"  [warn] {msg}")


def load(path: str):
    """返回 (entries 相对路径列表, metadata 文本, 是否是 zip)。"""
    if os.path.isdir(path):
        entries = []
        for root, _dirs, files in os.walk(path):
            for name in files:
                rel = os.path.relpath(os.path.join(root, name), path)
                entries.append(rel.replace(os.sep, "/"))
        meta = None
        for e in entries:
            if e.split("/")[-1] == "metadata.txt" and e.count("/") == 0:
                with open(os.path.join(path, e), encoding="utf-8") as fh:
                    meta = fh.read()
                break
        return entries, meta, False

    with zipfile.ZipFile(path) as zf:
        entries = [i.filename for i in zf.infolist() if not i.is_dir()]
        meta = None
        for e in entries:
            if e.split("/")[-1] == "metadata.txt" and e.count("/") == 1:
                meta = zf.read(e).decode("utf-8")
                break
    return entries, meta, True


def check_structure(entries, is_zip):
    print("\n1. 插件结构")
    if not entries:
        fail("包里什么都没有")
        return
    # ZIP 规范要求路径分隔符是 '/'；PowerShell 的 Compress-Archive 会写 '\'，
    # QGIS 插件仓库见到反斜杠会直接拒绝："您的归档不符合 ZIP 规范"
    bad_sep = [e for e in entries if "\\" in e]
    if bad_sep:
        fail(f"条目名里有反斜杠（ZIP 要求 '/'），例如：{bad_sep[0]}")
        fail("  多半是用 Compress-Archive 打的包；改用 python -m zipfile 或提供的打包脚本")
    else:
        ok("条目名分隔符都是 '/'")
    tops = sorted({e.split("/")[0] for e in entries if "/" in e})
    if is_zip:
        if len(tops) != 1:
            fail(f"ZIP 顶层应该只有一个文件夹，实际有 {len(tops)} 个：{tops}")
            return
        top = tops[0]
        ok(f"顶层文件夹：{top}/")
        if f"{top}/metadata.txt" in entries:
            ok(f"含 {top}/metadata.txt")
        else:
            fail(f"缺少 {top}/metadata.txt")
        if f"{top}/__init__.py" in entries:
            ok(f"含 {top}/__init__.py")
        else:
            fail(f"缺少 {top}/__init__.py")
        stray = [e for e in entries if e.count("/") == 0]
        if stray:
            warn(f"顶层文件夹外面还有文件：{stray}")
    else:
        ok("目录模式（假设这就是插件文件夹本身）")
        if "metadata.txt" in entries:
            ok("含 metadata.txt")
        else:
            fail("缺少 metadata.txt")
        if "__init__.py" in entries:
            ok("含 __init__.py")
        else:
            fail("缺少 __init__.py")


def check_no_compiled(entries):
    print("\n2. 不含编译产物")
    bad = [e for e in entries
           if "__pycache__" in e or e.endswith((".pyc", ".pyo", ".pyd"))]
    if bad:
        fail(f"发现编译产物：{bad[:5]}")
    else:
        ok("没有 __pycache__ / *.pyc / *.pyo")
    junk = [e for e in entries if e.endswith((".log", ".tmp", ".bak"))
            or "_out/" in e or "/_out" in e]
    if junk:
        warn(f"疑似临时文件：{junk[:5]}")


def check_metadata(meta_text):
    print("\n3. metadata.txt 能正确解析")
    if meta_text is None:
        fail("没找到 metadata.txt")
        return None
    parser = configparser.ConfigParser(strict=False)
    try:
        parser.read_string(meta_text)
    except configparser.Error as exc:
        fail(f"ini 解析失败：{exc}")
        fail("  多行字段（about）的续行必须缩进，否则会被当成坏行")
        return None
    if "general" not in parser:
        fail("缺少 [general] 段")
        return None
    ok("[general] 段解析正常")
    return parser["general"]


def check_required(meta):
    print("\n4. 必填字段")
    if meta is None:
        return
    for key in REQUIRED:
        value = (meta.get(key) or "").strip()
        if not value:
            fail(f"{key} 是空的")
        elif PLACEHOLDER.search(value):
            fail(f"{key} 还是占位符：{value}")
        else:
            ok(f"{key} = {value[:60]}")


def check_description(meta):
    print("\n5. description 用英文、有实际意义")
    if meta is None:
        return
    desc = (meta.get("description") or "").strip()
    if not desc:
        fail("description 为空")
        return
    if CJK.search(desc):
        fail("description 里还有中文；插件仓库要求英文描述")
    else:
        ok("description 是纯英文")
    if len(desc) < 20:
        fail(f"description 太短（{len(desc)} 字符），写清楚它做什么")
    else:
        ok(f"description 长度 {len(desc)} 字符")


def _probe(url: str, timeout: float = 6.0):
    """HEAD 一下，返回 HTTP 状态码；连不上返回 'error:...'。"""
    import urllib.error
    import urllib.request

    req = urllib.request.Request(
        url, method="HEAD",
        headers={"User-Agent": "QuickIndex-submission-check/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status
    except urllib.error.HTTPError as exc:
        return exc.code
    except Exception as exc:  # 断网 / DNS / TLS
        return f"error:{exc}"


def check_links(meta, net: bool = True):
    print("\n6. 元数据链接")
    if meta is None:
        return
    for key in ("homepage", "tracker", "repository"):
        value = (meta.get(key) or "").strip()
        if not value:
            warn(f"{key} 没填（repository 建议必填）")
            continue
        if PLACEHOLDER.search(value):
            fail(f"{key} 还是占位符：{value}")
            continue
        if not URL.match(value):
            fail(f"{key} 不是合法的 http(s) 链接：{value}")
            continue
        ok(f"{key} = {value}")
        if not net:
            continue
        status = _probe(value)
        if status == 200:
            ok(f"       └ 匿名可访问（HTTP 200）")
        elif status in (403, 404):
            fail(f"{key} 打不开（HTTP {status}）：{value}")
            fail("       多半是仓库还没建，或者是 Private —— 匿名访问下私有仓库一律返回 404")
        elif isinstance(status, int):
            warn(f"{key} 返回 HTTP {status}，上传服务器可能会拒")
        else:
            warn(f"{key} 本机连不上（{status}），没法验证；上传服务器仍会检查")


def check_tags(meta):
    print("\n7. tags")
    if meta is None:
        return
    tags = (meta.get("tags") or "").strip()
    if not tags:
        warn("tags 为空，仓库里搜不到你的插件")
        return
    if CJK.search(tags):
        warn("tags 里有中文，英文用户搜不到；建议只用英文")
    else:
        ok(f"tags = {tags}")


def main(argv):
    args = [a for a in argv[1:] if not a.startswith("--")]
    flags = {a for a in argv[1:] if a.startswith("--")}
    if len(args) != 1:
        print(__doc__)
        return 2
    path = args[0]
    net = "--no-net" not in flags
    entries, meta_text, is_zip = load(path)
    print(f"检查对象：{os.path.abspath(path)}")
    check_structure(entries, is_zip)
    check_no_compiled(entries)
    meta = check_metadata(meta_text)
    if meta is not None:
        check_required(meta)
        check_description(meta)
        check_links(meta, net=net)
        check_tags(meta)

    print()
    if failures:
        print(f"[X] {len(failures)} 个拦路项，先改完再上传：")
        for f in failures:
            print(f"   - {f}")
        return 1
    print("[OK] 可以上传")
    if warnings:
        print(f"（另有 {len(warnings)} 条建议，不拦路）")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
