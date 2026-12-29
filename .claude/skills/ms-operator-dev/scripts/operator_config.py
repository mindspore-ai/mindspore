"""Portable machine inputs, frozen task settings, and checkout resource lookup."""
import copy
import hashlib
import json
import os
from pathlib import Path
import re

ROOT_KEYS = {'schema_version', 'paths', 'test_repositories', 'python', 'repository',
             'skills', 'lint', 'credentials', 'revisions'}
REPO_DEFAULTS = {
    'pr_template': '.gitcode/PULL_REQUEST_TEMPLATE.zh-CN.md',
    'issue_template': '.gitcode/ISSUE_TEMPLATE/003-feature-request.yml',
    'pylintrc': '.jenkins/rules/pylint/pylintrc',
    'pylint_filters': '.jenkins/check/config/filter_pylint.txt',
    'cpplint_filters': '.jenkins/check/config/filter_cpplint.txt',
    'cppcheck_filters': '.jenkins/check/config/filter_cppcheck.txt',
    'whitelizard': '.jenkins/check/config/whitelizard.txt',
    'markdown_rules': '.jenkins/rules/markdownlint/markdownlint_mindspore.rb',
}


def config_path(override=None):
    raw = override or os.environ.get('MS_OPERATOR_CONFIG')
    return Path(expand(os.fspath(raw), Path.cwd())) if raw else (
        Path.home() / '.config/mindspore-pta-operator/config.json')


def expand(value, base, *, command=False):
    """Expand paths while preserving an executable's virtual environment."""
    if not isinstance(value, str):
        raise ValueError('configured path/command must be a string')
    value = os.path.expandvars(os.path.expanduser(value))
    if re.search(r'\$[A-Za-z_]|\$\{', value):
        raise ValueError('configured path contains an undefined environment variable')
    if not value:
        return value
    if command and '/' not in value:
        return value
    path = Path(value)
    if command:
        # Dereferencing venv/bin/python changes sys.prefix and its packages.
        return os.path.abspath(path if path.is_absolute() else base / path)
    return str((path if path.is_absolute() else base / path).resolve())


def load(override=None):
    """Read explicit or default settings without searching other machines."""
    path = config_path(override)
    explicit = bool(override or os.environ.get('MS_OPERATOR_CONFIG'))
    if not path.is_file():
        if explicit:
            raise ValueError('operator configuration does not exist: ' + str(path))
        return {}, None
    data = json.loads(path.read_text(encoding='utf-8'))
    if (not isinstance(data, dict) or isinstance(data.get('schema_version'), bool)
            or not isinstance(data.get('schema_version'), int) or data['schema_version'] != 1):
        raise ValueError('operator configuration needs schema_version=1')
    if set(data) - ROOT_KEYS:
        raise ValueError('unknown operator configuration fields: ' + ', '.join(sorted(set(data) - ROOT_KEYS)))
    for key in ROOT_KEYS - {'schema_version', 'python'}:
        if key in data and not isinstance(data[key], dict):
            raise ValueError('configuration section must be an object: ' + key)
    lint = data.get('lint', {})
    if set(lint) - {'tools', 'versions'}:
        raise ValueError('lint supports tools and versions only')
    tools = {'clang_format', 'pylint', 'cpplint', 'cmakelint', 'cppcheck', 'markdownlint', 'lizard'}
    for key in ('tools', 'versions'):
        value = lint.get(key, {})
        if not isinstance(value, dict) or set(value) - tools:
            raise ValueError('unknown or invalid lint.' + key)
    if set(data.get('skills', {})) - {'pylint', 'document'}:
        raise ValueError('skills supports pylint and document only')
    if set(data.get('repository', {})) - (set(REPO_DEFAULTS) | {'pylint_policy'}):
        raise ValueError('unknown repository resource')
    if any(not isinstance(value, str) for value in data.get('repository', {}).values()):
        raise ValueError('repository resource paths must be strings')
    resolved = copy.deepcopy(data)
    for section in ('paths', 'test_repositories'):
        for key, value in data.get(section, {}).items():
            resolved[section][key] = expand(value, path.parent)
    if data.get('python'):
        resolved['python'] = expand(data['python'], path.parent, command=True)
    for key, value in data.get('skills', {}).items():
        # Skill and rule paths are relative to the target checkout, not this config.
        if not isinstance(value, str):
            raise ValueError('skill location must be a string: ' + key)
        resolved['skills'][key] = os.path.expandvars(os.path.expanduser(value))
    for name, argv in data.get('lint', {}).get('tools', {}).items():
        if not isinstance(argv, list) or not argv or any(not isinstance(x, str) for x in argv):
            raise ValueError('lint tool must be a nonempty argv list: ' + name)
        resolved['lint']['tools'][name] = [expand(argv[0], path.parent, command=True), *argv[1:]]
        for index, arg in enumerate(argv[1:], 1):
            if arg.startswith(('./', '../', '~/', '${')) or re.match(r'^\$[A-Za-z_]', arg):
                resolved['lint']['tools'][name][index] = expand(arg, path.parent, command=True)
    for name, version in data.get('lint', {}).get('versions', {}).items():
        if not isinstance(version, str) or not version.strip():
            raise ValueError('lint version must be a nonempty string: ' + name)
    credentials = data.get('credentials', {})
    if set(credentials) - {'token_env', 'token_file'}:
        raise ValueError('credentials accepts token_env/token_file references only; never store a token here')
    if any(not isinstance(value, str) for value in credentials.values()):
        raise ValueError('credential references must be strings')
    if credentials.get('token_env') and not re.fullmatch(r'[A-Za-z_]\w*', credentials['token_env']):
        raise ValueError('token_env must name an environment variable')
    if credentials.get('token_file'):
        resolved['credentials']['token_file'] = expand(credentials['token_file'], path.parent)
    return resolved, path


def bind(task, data, source):
    """Freeze non-secret machine inputs for a new task; do not rewrite old evidence."""
    if not data:
        return
    task['configuration'] = {'schema_version': 1, 'resolved': copy.deepcopy(data),
                             'source': str(source), 'sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
    task['lint_tools'] = copy.deepcopy(data.get('lint', {}).get('tools', {}))
    task['lint_versions'] = copy.deepcopy(data.get('lint', {}).get('versions', {}))
    task['repository_options'] = copy.deepcopy(data.get('repository', {}))
    task['skill_locations'] = copy.deepcopy(data.get('skills', {}))
    if data.get('python'):
        task['python'] = data['python']


def repo_file(task, key, default=None):
    value = task.get('repository_options', {}).get(key) or default or REPO_DEFAULTS.get(key)
    if not value:
        raise ValueError('repository resource not configured: ' + key)
    value = os.path.expandvars(os.path.expanduser(value))
    if re.search(r'\$[A-Za-z_]|\$\{', value):
        raise ValueError('repository resource has an undefined variable: ' + key)
    return value


def template_file(task, key, default):
    repo = Path(task['repo']).resolve()
    path = (repo / repo_file(task, key, default)).resolve()
    if not path.is_relative_to(repo):
        raise ValueError('template must belong to the target Git checkout: ' + key)
    return path.relative_to(repo).as_posix()


def find_skill(repo, name, configured=None):
    """Resolve one named checkout skill, rejecting missing or ambiguous matches."""
    repo = Path(repo).resolve()
    if configured:
        paths = [(repo / configured).resolve()]
    else:
        paths = sorted({p.resolve() for root in ('.claude/skills', '.agents/skills', '.codex/skills', 'skills')
                        for p in (repo / root).glob('*/SKILL.md')})
    matches = []
    for path in paths:
        if path.is_file():
            frontmatter = re.match(r'\A---\s*\n(.*?)\n---(?:\n|$)', path.read_text(), re.S)
            pattern = r'^name:\s*[\"\']?' + re.escape(name) + r'[\"\']?\s*$'
            if frontmatter and re.search(pattern, frontmatter[1], re.M):
                matches.append(path)
    if len(matches) != 1:
        raise ValueError('expected exactly one ' + name +
                         ' skill in target checkout; configure skills location explicitly')
    path = matches[0]
    return path.relative_to(repo).as_posix() if path.is_relative_to(repo) else str(path)


def pylint_exclusions(task, skill):
    """Use a reviewed structured policy or the legacy target-skill adapter."""
    policy = task.get('repository_options', {}).get('pylint_policy')
    if policy:
        path = Path(task['repo']) / repo_file(task, 'pylint_policy')
        data = json.loads(path.read_text())
        if (isinstance(data.get('schema_version'), bool) or not isinstance(data.get('schema_version'), int)
                or data['schema_version'] != 1 or
                data.get('source_skill_sha256') != hashlib.sha256(skill.read_bytes()).hexdigest()):
            raise ValueError('pylint policy does not match the reviewed target skill')
        values = data.get('excluded_symbols')
        if not isinstance(values, list) or any(not isinstance(x, str) or not x for x in values):
            raise ValueError('pylint policy needs an excluded_symbols list')
        return set(values)
    # Compatibility adapter for the current checkout; no silent rule guessing.
    match = re.search(r"Don't fix pylint issues:\s*([^\n]+)", skill.read_text())
    if match is None:
        raise ValueError('pylint skill text changed; configure a reviewed, hash-bound pylint_policy JSON')
    return {value.strip().rstrip('.') for value in match[1].split(',')}


def credential_token(data):
    """Read a credential reference; the caller must never print the returned token."""
    options = data.get('credentials', {})
    environment = options.get('token_env') or 'GITHUB_TOKEN'
    value = os.environ.get(environment, '').strip()
    if value:
        return value, 'environment:' + environment
    if not options.get('token_env'):
        value = os.environ.get('GH_TOKEN', '').strip()
        if value:
            return value, 'environment:GH_TOKEN'
    file = Path(options.get('token_file') or Path.home() / '.config/github-skills/config.json')
    if not file.is_file():
        return '', str(file)
    record = json.loads(file.read_text(encoding='utf-8'))
    if not isinstance(record, dict) or not isinstance(record.get('access_token'), str):
        raise ValueError('credential file requires a string access_token')
    return record['access_token'].strip(), str(file)
