"""Read-only GitHub REST/GraphQL delivery verification. Credentials stay inside the process."""
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import operator_config


class RemoteError(ValueError):
    """Remote state could not be verified."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RemoteError('API redirect encountered; verify the current API endpoint')


def token():
    data, _ = operator_config.load()
    return operator_config.credential_token(data)[0]


def endpoint(repo, path):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repo):
        raise RemoteError('target_repo must be owner/repo')
    return 'https://api.github.com/repos/' + repo + '/' + path


def _headers(value):
    headers = {'Accept': 'application/vnd.github+json',
               'X-GitHub-Api-Version': '2022-11-28',
               'User-Agent': 'ms-operator-dev'}
    if value:
        headers['Authorization'] = 'Bearer ' + value
    return headers


def get(repo, path, **params):
    """Read authenticated GitHub metadata with bounded pagination checks."""
    value = token()
    url = endpoint(repo, path) + ('?' + urllib.parse.urlencode(params) if params else '')
    request = urllib.request.Request(url, headers=_headers(value), method='GET')
    try:
        with urllib.request.build_opener(NoRedirect).open(request, timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        # Error URLs may contain query parameters: never print the exception/body.
        raise RemoteError('GitHub GET failed with HTTP ' + str(exc.code)) from None
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        raise RemoteError('GitHub GET unavailable or invalid JSON; remote state unverified') from None


def get_all(repo, path):
    result = []
    for page in range(1, 101):
        data = get(repo, path, page=page, per_page=100)
        if not isinstance(data, list):
            raise RemoteError('Expected an array from GitHub list endpoint')
        result.extend(data)
        if len(data) < 100:
            return result
    raise RemoteError('Pagination limit reached; refusing to report partial data')


def fetch_issue(repo, number):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', number):
        raise RemoteError('Invalid issue number')
    data = get(repo, 'issues/' + urllib.parse.quote(number, safe=''))
    if not isinstance(data, dict) or str(data.get('number')) != number:
        raise RemoteError('Issue response identity mismatch')
    repository_url = str(data.get('repository_url', '')).rstrip('/').lower()
    repository = data.get('repository')
    repository_name = repository.get('full_name', '') if isinstance(repository, dict) else ''
    expected = 'https://api.github.com/repos/' + repo.lower()
    if repository_url != expected and repository_name.lower() != repo.lower():
        raise RemoteError('Issue repository mismatch')
    return data


def closing_issues(repo, number):
    """Return Issues linked as closing references by the GitHub server."""
    if not number.isdigit():
        raise RemoteError('Invalid PR number')
    owner, name = repo.split('/', 1)
    query = '''query($owner:String!,$name:String!,$number:Int!){
      repository(owner:$owner,name:$name){pullRequest(number:$number){
        closingIssuesReferences(first:100){totalCount nodes{number}}
      }}
    }'''
    value = token()
    request = urllib.request.Request(
        'https://api.github.com/graphql',
        data=json.dumps({'query': query, 'variables': {
            'owner': owner, 'name': name, 'number': int(number)}}).encode('utf-8'),
        headers={**_headers(value), 'Content-Type': 'application/json'}, method='POST')
    try:
        with urllib.request.build_opener(NoRedirect).open(request, timeout=30) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as exc:
        raise RemoteError('GitHub GraphQL failed with HTTP ' + str(exc.code)) from None
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        raise RemoteError('GitHub GraphQL unavailable or invalid JSON; remote state unverified') from None
    if not isinstance(payload, dict) or payload.get('errors'):
        raise RemoteError('GitHub GraphQL returned errors; linked Issue state unverified')
    repository = ((payload.get('data') or {}).get('repository') or {}) if isinstance(payload.get('data'), dict) else {}
    pull = repository.get('pullRequest') if isinstance(repository, dict) else None
    refs = pull.get('closingIssuesReferences') if isinstance(pull, dict) else None
    if not isinstance(refs, dict) or not isinstance(refs.get('nodes'), list):
        raise RemoteError('GitHub GraphQL returned no closing issue references')
    nodes = refs['nodes']
    if refs.get('totalCount', len(nodes)) > len(nodes):
        raise RemoteError('Closing issue pagination exceeded limit')
    return [{'number': node.get('number')} for node in nodes if isinstance(node, dict)]


def fetch_pr(repo, number):
    """Read PR details, complete commits, files and closing Issues."""
    if not number.isdigit():
        raise RemoteError('Invalid PR number')
    path = 'pulls/' + number
    data = get(repo, path)
    if not isinstance(data, dict) or str(data.get('number')) != number:
        raise RemoteError('PR response identity mismatch')
    return {'pr': data, 'commits': get_all(repo, path + '/commits'),
            'files': get_all(repo, path + '/files'), 'issues': closing_issues(repo, number)}


def wait_for_pr_detail(repo, number, head, body, branch, attempts=5, delay=1):
    """Read a known PR after mutation; never create or update it on a retry."""
    if not str(number).isdigit() or not 1 <= attempts <= 10 or not 0 <= delay <= 5:
        raise RemoteError('Invalid bounded PR readback parameters')
    missing = []
    for attempt in range(attempts):
        data = get(repo, 'pulls/' + str(number))
        if not isinstance(data, dict):
            raise RemoteError('Expected PR detail object')
        missing = []
        if str(data.get('number')) != str(number):
            missing.append('identity')
        if data.get('head', {}).get('sha') != head:
            missing.append('head')
        if data.get('base', {}).get('ref') != branch:
            missing.append('base')
        if str(data.get('body', '')).strip() != body.strip():
            missing.append('body')
        if not missing:
            return data
        if attempt + 1 < attempts:
            time.sleep(delay)
    raise RemoteError('PR readback still differs after bounded retries: ' + ', '.join(missing))
