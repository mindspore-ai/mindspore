"""Preview or publish a MindSpore issue using a selected repository template."""

import argparse
import http.client
import json
import os
from pathlib import Path
import re
import stat


TEMPLATES = {p.name: p for p in sorted(
    (Path(__file__).resolve().parents[4] / ".gitcode/ISSUE_TEMPLATE").glob("*.yml")
) if p.name != "config.yml"}


def heading(label):
    return re.sub(r"^\W+", "", label).rstrip().rstrip(".").rstrip()


def load_template(filename):
    """Load the selected issue template and explain YAML errors."""
    try:
        import yaml
    except ModuleNotFoundError as exc:
        if exc.name != "yaml":
            raise
        raise ValueError("缺少 PyYAML，请在当前虚拟环境运行 python3 -m pip install PyYAML") from exc
    try:
        return yaml.safe_load(TEMPLATES[filename].read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"模板 {filename} 解析失败：{exc}") from exc


def parse_report(markdown, filename):
    """Validate Markdown against the selected template and build the issue payload."""
    template = load_template(filename)
    title, _, body = markdown.partition("\n")
    body = body.strip()
    prefix = template.get("title", "")
    if not title.startswith(prefix) or not title[len(prefix):].strip() or not body:
        raise ValueError(f"请填写非空标题和正文，标题前缀：{prefix!r}")
    if filename != "006-blank.yml":
        fields = [f for f in template["body"] if f["type"] == "textarea"]
        names = [heading(f["attributes"]["label"]) for f in fields]
        parts = re.split(r"^### (.+)$", body, flags=re.MULTILINE)
        keys = [heading(k) for k in parts[1::2]]
        if parts[0] or keys != [n for n in names if n in keys]:
            raise ValueError("请按模板顺序填写章节：" + "、".join(names))
        sections = dict(zip(keys, parts[2::2]))
        for name, field in zip(names, fields):
            if field.get("validations", {}).get("required") and not sections.get(name, "").strip():
                raise ValueError(f"缺少必填章节：{name}")
        if filename == "001-bug-report.yml":
            validate_bug(sections[names[0]])
    report = {"repo": "mindspore", "title": title, "body": body}
    if template.get("labels"):
        report["labels"] = ",".join(template["labels"])
    if template.get("type"):
        report["issue_type"] = template["type"]
    return report


def validate_bug(detail):
    blocks = re.findall(r"^```[^\n]*\n(.*?)^```[ \t]*$", detail, re.MULTILINE | re.DOTALL)
    if not detail.partition("```")[0].strip() or len(blocks) < 2 or not all(b.strip() for b in blocks):
        raise ValueError("请提供问题描述、最小复现代码块和实际结果或完整异常栈代码块")


def validate_token_file(path, info):
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise SystemExit(f"{path} 必须是当前用户私有的普通文件（建议 0600）")
    if not info.st_size:
        raise SystemExit(f"请在本地填写空文件 {path}，不要在对话中发送 Token")


def token_path():
    """Find a private GitCode token file, checking the repository first."""
    if os.name != "posix" or not all(hasattr(os, key) for key in ("getuid", "O_NOFOLLOW", "O_NONBLOCK")):
        raise SystemExit("凭据检查和发布需要支持文件权限及禁止跟随符号链接的 POSIX 环境，当前仅支持离线预览")
    for root in (Path(__file__).resolve().parents[4], Path.home()):
        path = root / ".config/gitcode-token"
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        validate_token_file(path, info)
        return path
    raise SystemExit("请先创建仓库内 .config/gitcode-token 或 ~/.config/gitcode-token"
                     "（单行，权限 0600），不要在对话中发送 Token")


def read_token():
    path = token_path()
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        validate_token_file(path, os.fstat(stream.fileno()))
        token = stream.read().strip()
    if not re.fullmatch(rb"[!-~]+", token):
        raise SystemExit("Token 应为单行非空 ASCII 字符串")
    return token.decode("ascii")


def publish(report, update=None):
    """Create a GitCode issue or update the title and body of an existing issue."""
    # Fixed destination; do not follow redirects or log remote responses.
    headers = {"Authorization": "Bearer " + read_token(), "Content-Type": "application/json"}
    conn = http.client.HTTPSConnection("api.gitcode.com", timeout=30)
    try:
        method, path = "POST", "/api/v5/repos/mindspore/issues"
        if update is not None:
            method, path = "PATCH", f"{path}/{update}"
            report = {key: report[key] for key in ("repo", "title", "body")}
        conn.request(method, path, json.dumps(report), headers)
        response = conn.getresponse()
        if response.status not in (200, 201):
            raise SystemExit(f"HTTP {response.status}，请先核查仓库，勿直接重试")
        number = json.load(response)["number"]
        if not re.fullmatch(r"[0-9]+", str(number)) or (update and str(number) != update):
            raise ValueError
        print(f"https://gitcode.com/mindspore/mindspore/issues/{number}")
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        raise SystemExit("提交结果不明，请先核查仓库，勿直接重试") from None
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("draft", type=Path, nargs="?")
    parser.add_argument("--template", choices=TEMPLATES)
    parser.add_argument("--check-token", action="store_true", help="check file metadata only")
    parser.add_argument("--submit", action="store_true", help="publish immediately without prompting")
    parser.add_argument("--update", metavar="NUMBER", help="replace an existing issue's title and body")
    args = parser.parse_args()
    if args.check_token and (args.draft or args.submit or args.update is not None or args.template):
        parser.error("--check-token 必须单独使用")
    if not args.check_token and not (args.draft and args.template):
        parser.error("请指定草稿文件和 --template 模板文件名")
    if args.update is not None and not re.fullmatch(r"[1-9][0-9]*", args.update):
        parser.error("--update 需要原 Issue 的正整数编号")
    try:
        if args.check_token or args.submit:
            token_path()
        if args.check_token:
            print("Token 文件元数据检查通过")
            return
        report = parse_report(args.draft.read_text(encoding="utf-8"), args.template)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(report["title"], report["body"], sep="\n\n")
    action = f"覆盖 mindspore/mindspore #{args.update} 的标题和正文" if args.update else "在 mindspore/mindspore 新建 Issue"
    print(action)
    if args.submit:
        try:
            publish(report, args.update)
        except OSError as exc:
            raise SystemExit(f"无法打开 Token 文件 {exc.filename}: {exc.strerror}") from None


if __name__ == "__main__":
    main()
