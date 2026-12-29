"""Create and verify a task's Feature Issue from the unsandboxed host stage."""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import urllib.error
import urllib.parse
import urllib.request

API = 'https://api.github.com/'


class IssueError(ValueError):
    """Issue delivery could not be verified without risking a duplicate."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Reject redirects so credentials are never forwarded to another host."""
    def redirect_request(self, request, fp, code, message, headers, url):
        """Verify redirect request."""
        raise IssueError('GitHub API redirected; verify the endpoint before retrying')


def token():
    """Verify token."""
    import operator_config
    settings, _ = operator_config.load()
    value, _ = operator_config.credential_token(settings)
    if not value:
        raise IssueError('GitHub credentials are not configured')
    return value


def request_json(method, path, value, params=None, payload=None):
    """Never include token-bearing headers or remote bodies in exceptions."""
    query = urllib.parse.urlencode(params) if params else ''
    url = API + path + ('?' + query if query else '')
    headers = {'Accept': 'application/vnd.github+json',
               'X-GitHub-Api-Version': '2022-11-28',
               'User-Agent': 'ms-operator-dev',
               'Authorization': 'Bearer ' + value}
    data = None
    if payload is not None:
        headers['Content-Type'] = 'application/json'
        data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.build_opener(NoRedirect).open(req, timeout=20) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise IssueError('GitHub ' + method + ' failed with HTTP ' + str(exc.code)) from None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        raise IssueError('GitHub ' + method + ' outcome is uncertain; search before retrying') from None


def graphql(query, variables, value):
    """Run one authenticated GitHub GraphQL request without exposing credentials."""
    url = 'https://api.github.com/graphql'
    headers = {'Accept': 'application/vnd.github+json',
               'User-Agent': 'ms-operator-dev',
               'Authorization': 'Bearer ' + value,
               'Content-Type': 'application/json'}
    data = json.dumps({'query': query, 'variables': variables}, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(url, data=data, headers=headers, method='POST')
    try:
        with urllib.request.build_opener(NoRedirect).open(req, timeout=20) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        raise IssueError('GitHub GraphQL failed with HTTP ' + str(exc.code)) from None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        raise IssueError('GitHub GraphQL outcome is uncertain; read before retrying') from None
    if not isinstance(result, dict) or result.get('errors') or not isinstance(result.get('data'), dict):
        raise IssueError('GitHub GraphQL returned errors or no data')
    return result['data']


def atomic_write(path, content):
    """Replace one UTF-8 record atomically."""
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def issue_detail(repo, number, value):
    """Verify issue detail."""
    result = request_json('GET', 'repos/' + repo + '/issues/' + str(number), value)
    if not isinstance(result, dict):
        raise IssueError('Issue readback is not an object')
    repository_url = str(result.get('repository_url', '')).rstrip('/').lower()
    repository = result.get('repository')
    repository_name = repository.get('full_name', '') if isinstance(repository, dict) else ''
    expected_url = 'https://api.github.com/repos/' + repo.lower()
    if (str(result.get('number')) != str(number) or
            (repository_url != expected_url and repository_name.lower() != repo.lower())):
        raise IssueError('Created Issue readback has wrong identity')
    return result


def update_task(task_path, task, issue, candidates):
    """Bind the verified Issue without fabricating development or review results."""
    root = task_path.parent
    number = str(issue['number'])
    pr_path = root / task['delivery']['pr_body']
    pr = pr_path.read_text(encoding='utf-8') if pr_path.is_file() else None
    if pr is not None:
        pr, count = re.subn(r'(\*\*Which issue\(s\) this PR fixes\*\*:\s*\n)[^\n]*',
                            lambda match: match.group(1) + 'Fixes #' + number, pr, count=1)
        if count != 1:
            raise IssueError('PR draft lacks the Issue link section')
    delivery = task['delivery']
    delivery.update(issue=number, issue_url=issue['html_url'], issue_verified='remote-issue.json',
                    issue_search='issue-search.json', issue_title=issue['title'])
    search = {'repository': task['target_repo'], 'operator': task['operator'],
              'candidates': [{'number': str(item.get('number')), 'title': item.get('title')}
                             for item in candidates or []],
              'result': 'verified Feature Issue', 'issue_number': number}
    readback = {'repository': task['target_repo'], 'number': number, 'html_url': issue['html_url'],
                'title': issue['title'],
                'body_sha256': hashlib.sha256(issue.get('body', '').strip().encode()).hexdigest(),
                'labels': issue['labels'], 'verified': True}
    if pr is not None:
        atomic_write(pr_path, pr)
    if candidates is not None or not (root / 'issue-search.json').exists():
        atomic_write(root / 'issue-search.json', json.dumps(search, ensure_ascii=False, indent=2) + '\n')
    atomic_write(root / 'remote-issue.json', json.dumps(readback, ensure_ascii=False, indent=2) + '\n')
    quality = task.get('quality', {})
    changed = {pr_path, root / 'issue-search.json', root / 'remote-issue.json'}

    def refresh(value):
        """Verify refresh."""
        if isinstance(value, dict):
            if value.get('path') and value.get('sha256') and Path(value['path']) in changed:
                value['sha256'] = hashlib.sha256(Path(value['path']).read_bytes()).hexdigest()
            for item in value.values():
                refresh(item)
        elif isinstance(value, list):
            for item in value:
                refresh(item)

    refresh(quality)
    atomic_write(task_path, json.dumps(task, ensure_ascii=False, indent=2) + '\n')


def ensure_issue(task_path):
    """Use the prepared draft; stop on ambiguous duplicates or uncertain writes."""
    task_path = Path(task_path)
    task = json.loads(task_path.read_text(encoding='utf-8'))
    repo = task['target_repo']
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repo):
        raise IssueError('Invalid target repository')
    draft = (task_path.parent / task['delivery']['issue_body']).read_text(encoding='utf-8')
    title, _, body = draft.partition('\n')
    title = title.removeprefix('# ').strip()
    body = body.strip()
    import operator_task
    try:
        operator_task.validate_issue_body(task, {'title': title, 'body': body, 'labels': ['feature']})
    except (operator_task.CheckError, KeyError, ValueError) as exc:
        raise IssueError('Feature Issue draft is incomplete: ' + str(exc)) from None
    value = token()
    if task['delivery'].get('issue'):
        issue = issue_detail(repo, task['delivery']['issue'], value)
        if issue['title'] != title or issue.get('body', '').strip() != body:
            previous = task_path.parent / 'remote-issue.json'
            known = json.loads(previous.read_text(encoding='utf-8')) if previous.is_file() else {}
            remote_hash = hashlib.sha256(issue.get('body', '').strip().encode()).hexdigest()
            if (known.get('number') != str(issue['number']) or known.get('title') != issue['title']
                    or known.get('body_sha256') != remote_hash):
                raise IssueError('Recorded Issue differs from draft and remote baseline; reconcile before updating')
            endpoint = 'repos/' + repo + '/issues/' + str(issue['number'])
            request_json('PATCH', endpoint, value, payload={'title': title, 'body': body})
            issue = issue_detail(repo, issue['number'], value)
            if issue['title'] != title or issue.get('body', '').strip() != body:
                raise IssueError('Issue update readback differs from prepared draft')
        update_task(task_path, task, issue, None)
        return issue
    symbol = task['operator'].split('.')[-1]
    response = request_json('GET', 'search/issues', value,
                            {'q': 'repo:' + repo + ' is:issue in:title ' + symbol, 'per_page': 100})
    if (not isinstance(response, dict) or response.get('incomplete_results') is not False
            or not isinstance(response.get('items'), list) or len(response['items']) >= 100
            or response.get('total_count', 0) > len(response['items'])):
        raise IssueError('Issue search is incomplete; refusing to create a possible duplicate')
    candidates = response['items']
    exact = [item for item in candidates if item.get('title') == title]
    related = [item for item in candidates if symbol.lower() in item.get('title', '').lower()]
    if len(exact) == 1:
        issue = issue_detail(repo, exact[0]['number'], value)
    elif exact or related:
        raise IssueError('Potential duplicate Issues need review: ' + ', '.join(
            str(item.get('number')) for item in related))
    else:
        issue = request_json('POST', 'repos/' + repo + '/issues', value,
                             payload={'title': title, 'body': body, 'labels': ['feature']})
        if not isinstance(issue, dict) or not issue.get('number'):
            raise IssueError('Issue POST outcome is uncertain; search before retrying')
        issue = issue_detail(repo, issue['number'], value)
    if issue['title'] != title or issue.get('body', '').strip() != body:
        raise IssueError('Feature Issue readback differs from the prepared draft')
    update_task(task_path, task, issue, candidates)
    return issue
