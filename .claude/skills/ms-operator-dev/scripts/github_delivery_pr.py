"""Push one reviewed operator commit and create/update its GitHub PR from the host."""
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.parse import urlparse

from github_delivery_issue import IssueError, atomic_write, graphql, request_json, token
from pr_render import git


class PullRequestError(ValueError):
    """Remote delivery is incomplete or ambiguous."""


INTERNAL_TRACES = ('本地草稿', '待宿主', '宿主统计', '宿主本轮',
                   'review 未重新执行', '历史报告保留', 'attempts/')


def sanitize_pr_body(body, issue):
    """Return the publication-clean PR body, or refuse an unclean draft.

    Deterministic template artifacts (guidance comments and duplicate or
    placeholder ``Fixes`` lines) are removed. Internal acceptance traces are
    refused instead of silently rewritten, so the stage that produced the
    draft has to revise it.
    """
    cleaned = re.sub(r'<!--.*?-->', '', body, flags=re.S).lstrip('\n')
    for marker in INTERNAL_TRACES:
        if marker in cleaned:
            raise PullRequestError('PR draft keeps internal acceptance trace: ' + marker)
    lines = cleaned.splitlines()
    indexes = [i for i, line in enumerate(lines) if line.strip().startswith('Fixes #')]
    if not indexes:
        raise PullRequestError('PR draft has no Fixes line')
    numbers = {line.strip()[len('Fixes #'):].strip() for line in (lines[i] for i in indexes)}
    real = {number for number in numbers if re.fullmatch(r'[A-Za-z0-9_-]+', number)}
    keep = 'Fixes #' + str(issue)
    if real and real != {str(issue)}:
        raise PullRequestError('PR draft links a different Issue than the delivery record')
    first = indexes[0]
    result = [line for i, line in enumerate(lines) if i not in indexes]
    result.insert(first, keep)
    return '\n'.join(result).rstrip('\n') + '\n'


def fork_name(worktree):
    """Verify fork name."""
    remote = git(worktree, 'remote', 'get-url', 'origin').strip()
    match = re.fullmatch(
        r'(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)'
        r'([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?', remote)
    if not match:
        raise PullRequestError('origin fetch URL must identify a GitHub fork')
    return match.group(1)


def matching_prs(repo, fork, branch, base, access_token):
    """Find the exact source and target PR without creating duplicates."""
    matched = []
    for page in range(1, 11):
        result = request_json('GET', 'repos/' + repo + '/pulls', access_token,
                              {'state': 'open', 'base': base, 'page': page, 'per_page': 100})
        if not isinstance(result, list):
            raise PullRequestError('PR search returned an invalid response')
        for item in result:
            head, target = item.get('head') or {}, item.get('base') or {}
            if head.get('ref') != branch or target.get('ref') != base:
                continue
            if not head.get('repo') and item.get('number'):
                item = request_json('GET', 'repos/' + repo + '/pulls/' + str(item['number']), access_token)
                head, target = item.get('head') or {}, item.get('base') or {}
            if (head.get('repo') or {}).get('full_name', '').lower() == fork.lower():
                matched.append(item)
        if len(result) < 100:
            return matched
    raise PullRequestError('PR search exceeded ten pages; refusing a possible duplicate')


def git_auth_env(access_token, directory):
    """Use a temporary askpass helper without putting the token in Git URLs."""
    askpass = Path(directory) / 'github-askpass.sh'
    askpass.write_text('''#!/bin/sh
case "$1" in
  *Username*) printf '%s\\n' x-access-token ;;
  *Password*) printf '%s\\n' "$OPDEV_GITHUB_TOKEN" ;;
  *) exit 1 ;;
esac
''', encoding='utf-8')
    askpass.chmod(0o700)
    env = dict(os.environ, GIT_ASKPASS=str(askpass), GIT_TERMINAL_PROMPT='0',
               OPDEV_GITHUB_TOKEN=access_token)
    return env


def push(worktree, fork, branch, commit, base, access_token, expected_head=None):
    """Push the reviewed commit with an explicit remote-branch lease."""
    if git(worktree, 'rev-parse', 'HEAD') != commit:
        raise PullRequestError('worktree HEAD changed after review')
    changed = git(worktree, 'diff', '--name-only', base + '..HEAD').splitlines()
    if not changed:
        raise PullRequestError('operator PR has no changed files')
    lfs = any(subprocess.run(['git', '-C', str(worktree), 'show', 'HEAD:' + name],
                             capture_output=True, check=False).stdout.startswith(
                                 b'version https://git-lfs.github.com/spec/v1') for name in changed)
    url = 'https://github.com/' + fork + '.git'
    ref = 'refs/heads/' + branch
    with tempfile.TemporaryDirectory(prefix='opdev-github-') as temporary:
        env = git_auth_env(access_token, temporary)
        if not lfs:
            env['GIT_LFS_SKIP_PUSH'] = '1'
        remote = subprocess.run(['git', '-C', str(worktree), 'ls-remote', url, ref],
                                env=env, capture_output=True, text=True, timeout=90, check=False)
        if remote.returncode:
            raise PullRequestError('cannot read fork branch before push')
        old = remote.stdout.split()[0] if remote.stdout.strip() else ''
        if old == commit:
            return
        if expected_head is not None and old != expected_head:
            raise PullRequestError('imported PR branch advanced; review its new head before pushing')
        lease = '--force-with-lease=' + ref + ':' + old
        result = subprocess.run(['git', '-C', str(worktree), '-c', 'credential.helper=',
                                 'push', lease, url, 'HEAD:' + ref], env=env,
                                capture_output=True, text=True, timeout=300, check=False)
        if result.returncode:
            raise PullRequestError('fork push failed; verify remote branch before retrying')


def _validate_pr_identity(detail, repo, number, fork, branch, base, commit):
    """Bind each metadata write/readback to one open PR and reviewed revision."""
    if not isinstance(detail, dict):
        raise PullRequestError('PR readback is not an object')
    head, target = detail.get('head') or {}, detail.get('base') or {}
    if (not isinstance(head, dict) or not isinstance(target, dict)
            or not isinstance(head.get('repo'), dict) or not isinstance(target.get('repo'), dict)):
        raise PullRequestError('PR readback lacks repository identity')
    if (str(detail.get('number')) != str(number) or detail.get('state') != 'open'
            or head.get('sha') != commit or head.get('ref') != branch
            or head.get('repo', {}).get('full_name', '').lower() != fork.lower()
            or target.get('ref') != base
            or target.get('repo', {}).get('full_name', '').lower() != repo.lower()):
        raise PullRequestError('PR identity changed; reconcile repository, head, fork, branch, target and state')


def mark_ready(detail, access_token):
    """Convert a draft PR to ready-for-review through the GitHub GraphQL mutation."""
    node_id = detail.get('node_id')
    if not isinstance(node_id, str) or not node_id:
        raise PullRequestError('PR lacks node_id required to leave draft state')
    query = ('mutation($id:ID!){markPullRequestReadyForReview(input:{pullRequestId:$id})'
             '{pullRequest{isDraft}}}')
    try:
        data = graphql(query, {'id': node_id}, access_token)
    except IssueError as exc:
        raise PullRequestError(str(exc)) from None
    result = data.get('markPullRequestReadyForReview')
    if not isinstance(result, dict) or (result.get('pullRequest') or {}).get('isDraft') is not False:
        raise PullRequestError('PR draft state update was not confirmed')


def update_existing_pr(repo, number, access_token, *, fork, branch, base, commit, title, body, previous):
    """Update one verified PR: one JSON write, then read back the exact result.

    ``previous`` is the caller's verified remote metadata baseline, not the new
    local draft. Re-read before and after writes; refuse third-party edits.
    An uncertain write is resolved only by GET and never blindly retried.
    """
    endpoint = 'repos/' + repo + '/pulls/' + str(number)
    desired = {'title': title, 'body': body}
    if not isinstance(previous, dict) or any(
            key not in previous for key in ('title', 'body', 'draft')):
        raise PullRequestError('Verified previous PR metadata is required before updating')
    previous_head = previous.get('head')
    if not isinstance(previous_head, dict) or not previous_head.get('sha'):
        raise PullRequestError('Verified previous PR revision is required before updating')
    _validate_pr_identity(previous, repo, number, fork, branch, base, previous_head['sha'])

    def readback():
        try:
            detail = request_json('GET', endpoint, access_token)
        except IssueError as exc:
            raise PullRequestError(str(exc)) from None
        _validate_pr_identity(detail, repo, number, fork, branch, base, commit)
        for key, value in desired.items():
            if key not in detail or (detail[key] != previous[key] and detail[key] != value):
                raise PullRequestError('PR ' + key + ' changed remotely; reconcile before overwriting')
        if 'draft' not in detail or detail['draft'] not in (previous.get('draft'), False):
            raise PullRequestError('PR draft changed remotely; reconcile before overwriting')
        return detail

    def complete(detail):
        return (detail.get('title') == title and detail.get('body') == body
                and detail.get('draft') is False)

    before = readback()
    if complete(before):
        return before
    # Use the immediately observed metadata as the next concurrency baseline.
    previous = {key: before.get(key) for key in ('title', 'body', 'draft')}
    payload = {key: value for key, value in desired.items() if before.get(key) != value}
    write_error = None
    if payload:
        try:
            request_json('PATCH', endpoint, access_token, payload=payload)
        except IssueError as exc:
            write_error = exc
    after = readback()
    if complete(after):
        return after
    if write_error is not None:
        raise PullRequestError(str(write_error)) from None
    if after.get('draft') is True and payload:
        # Title/body updates landed; convert the still-draft PR only after readback.
        mark_ready(after, access_token)
        after = readback()
    elif after.get('draft') is True and not payload:
        mark_ready(after, access_token)
        after = readback()
    if complete(after):
        return after
    raise PullRequestError('PR update readback differs after JSON update; reconcile before retrying')


def ensure_pr(task_path, existing_target=None):
    """Publish a ready PR only after validating the current publication gate."""
    task_path = Path(task_path)
    from delivery_evidence import validate_publication_gate
    validate_publication_gate(task_path)
    task = json.loads(task_path.read_text(encoding='utf-8'))
    root = task_path.parent
    repo = task['target_repo']
    worktree = Path(task['repo'])
    commit = git(worktree, 'rev-parse', 'HEAD')
    branch = git(worktree, 'symbolic-ref', '--short', 'HEAD')
    fork = fork_name(worktree)
    base = task['target_branch']
    body = (root / task['delivery']['pr_body']).read_text(encoding='utf-8')
    title = task['delivery'].get('pr_title')
    issue = str(task['delivery'].get('issue', ''))
    if not isinstance(title, str) or not title.strip() or not re.fullmatch(r'[A-Za-z0-9_-]+', issue):
        raise PullRequestError('reviewed PR title or linked Issue is missing')
    title = re.sub(r'^(?:(?:\[(?:WIP|Draft)\]|(?:WIP|Draft)\s*:)\s*)+',
                   '', title.strip(), flags=re.I).strip()
    if not title:
        raise PullRequestError('reviewed PR title contains only draft markers')
    body = sanitize_pr_body(body, issue)
    if 'Fixes #' + issue not in body:
        raise PullRequestError('reviewed PR body is missing the linked Issue')
    access_token = token()
    expected_head = None
    if existing_target:
        branch = existing_target['branch']
        expected_head = existing_target['head']
        number = str(existing_target['number'])
        pr = request_json('GET', 'repos/' + repo + '/pulls/' + number, access_token)
        head = pr.get('head', {})
        if (str(pr.get('number')) != number or pr.get('state') != 'open'
                or existing_target['fork'].lower() != fork.lower()
                or head.get('repo', {}).get('full_name', '').lower() != fork.lower()
                or head.get('ref') != branch or pr.get('base', {}).get('ref') != base
                or head.get('sha') not in (expected_head, commit)):
            raise PullRequestError('imported PR no longer matches the queued repository, branch or revision')
        if 'metadata' in existing_target:
            previous = existing_target['metadata']
            desired = {'title': title, 'body': body, 'draft': False}
            if (not isinstance(previous, dict) or any(
                    key not in previous or key not in pr or pr[key] not in (previous[key], value)
                    for key, value in desired.items())):
                raise PullRequestError('PR metadata changed remotely; reconcile before pushing or overwriting')
        existing = [pr]
    else:
        existing = matching_prs(repo, fork, branch, base, access_token)
    if len(existing) > 1:
        raise PullRequestError('multiple matching open PRs need manual review')
    state_file = root / 'published-pr-state.json'
    if existing and state_file.is_file():
        prior = json.loads(state_file.read_text(encoding='utf-8'))
        remote_body = existing[0].get('body')
        if remote_body not in (prior.get('body'), body):
            raise PullRequestError('PR body changed remotely; reconcile before overwriting')
        if str(existing[0].get('number')) != str(prior.get('number')):
            raise PullRequestError('known PR identity changed; reconcile before pushing')
        expected_head = prior.get('head')
        if existing[0].get('head', {}).get('sha') not in (expected_head, commit):
            raise PullRequestError('remote branch advanced outside this task; reconcile before pushing')
    elif existing and not existing_target:
        expected_head = task['delivery'].get('expected_pr_head')
        actual_head = existing[0].get('head', {}).get('sha')
        if actual_head not in (commit, expected_head) or not actual_head:
            raise PullRequestError('record the verified existing PR head before updating an imported PR')
    push(worktree, fork, branch, commit, task['base_commit'], access_token, expected_head)
    path = 'repos/' + repo + '/pulls'
    try:
        if existing:
            number = str(existing[0]['number'])
            detail = update_existing_pr(repo, number, access_token, fork=fork, branch=branch, base=base,
                                        commit=commit, title=title, body=body, previous=existing[0])
        else:
            created = request_json('POST', path, access_token,
                                   payload={'title': title, 'head': fork.split('/')[0] + ':' + branch,
                                            'base': base, 'body': body, 'draft': False})
            number = str(created.get('number', ''))
            if not number.isdigit():
                raise PullRequestError('PR create response lacks number; search before retrying')
            detail = request_json('GET', path + '/' + number, access_token)
            if (detail.get('body') != body or detail.get('title') != title
                    or detail.get('draft') is not False):
                detail = update_existing_pr(repo, number, access_token, fork=fork, branch=branch, base=base,
                                            commit=commit, title=title, body=body, previous=detail)
    except IssueError as exc:
        raise PullRequestError(str(exc)) from None
    head = detail.get('head', {})
    if (head.get('sha') != commit or head.get('repo', {}).get('full_name', '').lower() != fork.lower()
            or detail.get('base', {}).get('ref') != base or detail.get('body') != body
            or detail.get('title') != title
            or detail.get('state') != 'open' or detail.get('draft') is not False):
        raise PullRequestError('PR readback must match commit, source, target, title and body, '
                               'with state=open and draft=false')
    published = {'number': number, 'head': commit, 'title': title, 'body': body, 'state': 'open', 'draft': False}
    atomic_write(root / 'published-pr-state.json', json.dumps(published, ensure_ascii=False, indent=2) + '\n')
    task['delivery'].update(pr=number, pr_url=detail['html_url'], pr_title=title,
                            pr_state='open', pr_draft=False)
    atomic_write(task_path, json.dumps(task, ensure_ascii=False, indent=2) + '\n')
    return detail
