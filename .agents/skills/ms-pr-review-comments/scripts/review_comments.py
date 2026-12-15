"""Export GitCode review discussions and select or reply to notes by ID."""

import argparse
import http.client
import json
import os
from pathlib import Path
import re
import stat
import subprocess
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[4]
REPO = "mindspore/mindspore"


def pull_id(target):
    """Resolve a PR number from a target or the unique remote PR matching HEAD."""
    if target:
        match = re.fullmatch(
            rf"(?:https://(?:gitcode|atomgit)\.com/{REPO}/(?:pull|merge_requests)/|!?)"
            r"([1-9][0-9]*)/?(?:[?#].*)?", target)
        if not match:
            raise SystemExit("请提供 MindSpore PR 编号或链接")
        return match[1]

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, timeout=60)

    head = git("rev-parse", "HEAD").strip()
    refs = git("ls-remote", "origin", "refs/merge-requests/*/head")
    matches = re.findall(rf"^{head}\s+refs/merge-requests/(\d+)/head$", refs, re.M)
    if len(matches) != 1:
        raise SystemExit(f"HEAD 匹配 {matches}，请指定 PR 编号")
    return matches[0]


def read_token():
    """Read and validate the GitCode token from the repository or home directory."""
    for root in (ROOT, Path.home()):
        path = root / ".config/gitcode-token"
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(info.st_mode):
            raise SystemExit("请使用普通 Token 文件")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(path, flags), "rb") as stream:
            info = os.fstat(stream.fileno())
            if os.name == "posix" and (info.st_uid != os.getuid() or info.st_mode & 0o077):
                raise SystemExit("Token 文件应为本人所有，权限建议 0600")
            token = stream.read().strip()
        if not re.fullmatch(rb"[!-~]+", token):
            raise SystemExit("Token 必须是非空单行 ASCII 文本")
        return token.decode("ascii")
    raise SystemExit("请在仓库或主目录创建 .config/gitcode-token")


def get(path, token):
    """Fetch a GitCode API resource and return its decoded JSON and response headers."""
    headers = ({"Authorization": "Bearer " + token} if path == "/api/v5/user"
               else {"PRIVATE-TOKEN": token})
    conn = http.client.HTTPSConnection("api.gitcode.com", timeout=30)
    try:
        conn.request("GET", path, headers=headers)
        response = conn.getresponse()
        if response.status != 200:
            raise SystemExit(f"GitCode HTTP {response.status}")
        raw = response.read()
        if token.encode() in raw:
            raise SystemExit("响应包含凭据，已停止保存")
        return json.loads(raw), response.headers
    finally:
        conn.close()


def discussions(number, token):
    """Collect all pages of discussions for a pull request."""
    endpoint = f"/api/v4/projects/{quote(REPO, safe='')}/merge_requests/{number}/discussions"
    page = 1
    rows = []
    while True:
        result, headers = get(f"{endpoint}?per_page=100&page={page}", token)
        rows.extend(result["data"])
        following = headers.get("X-Next-Page")
        if not following:
            if headers.get("X-Total") and len(rows) != int(headers["X-Total"]):
                raise SystemExit("讨论数量与分页总数不符，请重新拉取")
            return {**result, "data": rows}
        if int(following) <= page:
            raise SystemExit("无效分页")
        page = int(following)


def filtered(source, keep):
    rows = []
    for row in source["data"]:
        if "notes" in row:
            notes = [note for note in row["notes"] if keep(note)]
            if notes:
                rows.append({**row, "notes": notes})
        elif keep(row):
            rows.append(row)
    return {**source, "data": rows}


def save(path, data):
    count = sum(len(row.get("notes", [row])) for row in data["data"])
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path.name, count)


def drafts(args, token):
    """Validate the entire batch before any write."""
    if args.file:
        if args.comment_id is not None:
            raise SystemExit("--file 不能与评论 ID 同时使用")
        items = json.loads(args.file.read_text(encoding="utf-8"))
    else:
        items = [{"comment_id": args.comment_id, "body": args.body}]
    if not isinstance(items, list) or not items:
        raise SystemExit("回复文件须为非空数组")
    result = {}
    for item in items:
        if not isinstance(item, dict):
            raise SystemExit("回复须为 JSON 对象")
        cid, body = str(item.get("comment_id")), item.get("body")
        if not re.fullmatch("[1-9][0-9]*", cid) or cid in result:
            raise SystemExit("请提供有效且不重复的评论 ID")
        if not isinstance(body, str) or not body.strip() or token in body:
            raise SystemExit("回复为空或包含凭据")
        result[cid] = body
    return result


def post_reply(number, thread, body, token):
    path = f"/api/v5/repos/{REPO}/pulls/{number}/discussions/{thread}/comments"
    headers = {"Authorization": "Bearer " + token, "Content-Type": "application/json"}
    conn = http.client.HTTPSConnection("api.gitcode.com", timeout=30)
    try:
        conn.request("POST", path, json.dumps({"body": body}).encode(), headers)
        response = conn.getresponse()
        if response.status not in (200, 201):
            print("GitCode HTTP", response.status)
            return None
        return json.loads(response.read())["note_id"]
    finally:
        conn.close()


def own_reply(row, login, body):
    return next((n["id"] for n in row["notes"]
                 if (n.get("author") or {}).get("username") == login
                 and n["body"].strip() == body.strip()), None)


def reply(number, token, login, items, send):
    """Use unfiltered live threads for both deduplication and verification."""
    for cid, body in items.items():
        rows = discussions(number, token)["data"]
        match = next(((d, n) for d in rows for n in d.get("notes", [])
                      if str(n["id"]) == cid), None)
        if not match:
            print(cid, "跳过，未找到所属讨论")
            continue
        row, note = match
        thread = note.get("discussion_id")
        if not thread or thread != row.get("id") or not re.fullmatch("[a-zA-Z0-9_-]+", thread):
            print(cid, "跳过，讨论 ID 无效")
            continue
        blocked = [key for key in ("is_outdated", "resolved", "archived")
                   if row.get(key) or note.get(key) or row["notes"][0].get(key)]
        if blocked:
            print(cid, "跳过", *blocked)
            continue
        existing = own_reply(row, login, body)
        if existing:
            print(cid, "跳过，已有相同回复", existing)
            continue
        print(cid, "准备发送" if send else "预览", body, flush=True)
        if not send:
            continue
        try:
            expected = post_reply(number, thread, body, token)
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
            expected = None
        try:
            updated = next(d for d in discussions(number, token)["data"] if d.get("id") == thread)
            actual = own_reply(updated, login, body)
        except (OSError, http.client.HTTPException, ValueError, KeyError, StopIteration, SystemExit):
            actual = None
        if not actual or (expected is not None and str(expected) != str(actual)):
            raise SystemExit(f"{cid} 未确认发送结果，请回读讨论后再决定是否重试，剩余回复已暂停")
        print(cid, "已验证回复", actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("target", nargs="?")
    fetch.add_argument("--exclude", action="append", default=["司小南"])
    select = commands.add_parser("select")
    select.add_argument("target")
    select.add_argument("ids", nargs="*")
    respond = commands.add_parser("reply", allow_abbrev=False)
    respond.add_argument("target")
    respond.add_argument("comment_id", nargs="?")
    content = respond.add_mutually_exclusive_group(required=True)
    content.add_argument("--body")
    content.add_argument("--file", type=Path)
    respond.add_argument("--send", action="store_true", help="实际发送，默认只预览")
    args = parser.parse_args()
    number = pull_id(args.target)
    directory = ROOT / ".pr-review" / number
    current = directory / "discussions-filtered.json"
    if args.command == "select":
        source = json.loads(current.read_text(encoding="utf-8"))
        ids = set(args.ids)
        available = {str(n["id"]) for d in source["data"] for n in d.get("notes", [d])}
        if ids - available:
            parser.error("存在不属于当前过滤结果的评论 ID")
        save(directory / "code-review.json", filtered(source, lambda n: str(n["id"]) in ids))
        return

    token = read_token()
    user, _ = get("/api/v5/user", token)
    login = user.get("login")
    if not login:
        raise SystemExit("无法确定当前用户")

    if args.command == "reply":
        reply(number, token, login, drafts(args, token), args.send)
        return

    def keep(note):
        author = note.get("author") or {}
        name = (author.get("enterprise_name") or "").strip()
        return (name and author.get("username") != login
                and not any(part in name for part in args.exclude))

    source = discussions(number, token)
    result = filtered(source, keep)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    print(f".pr-review/{number}/")
    save(directory / "discussions.json", source)
    save(current, result)


if __name__ == "__main__":
    try:
        main()
    except (OSError, http.client.HTTPException, ValueError, KeyError, subprocess.SubprocessError) as error:
        raise SystemExit(f"操作失败，请检查本地文件、Git 或接口响应 ({type(error).__name__})") from None
