#!/usr/bin/env python3
"""Local evidence and delivery checks for a single operator. Publication uses explicit gates and live remote readback."""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import uuid

import evidence_reuse
import quality_contracts
import paired_results
import delivery_protocol
import lint_gates
import operator_config

from evidence_io import digest

VERSION = 1
CXX = lint_gates.CXX
KINDS = ('build', 'pta', 'atk', 'native', 'api')
PR_TEMPLATE = '.gitcode/PULL_REQUEST_TEMPLATE.zh-CN.md'
ISSUE_TEMPLATE = '.gitcode/ISSUE_TEMPLATE/003-feature-request.yml'
PYLINT_SKILL = '.claude/skills/ms-pylint-fix/SKILL.md'


class CheckError(Exception):
    """An incomplete or invalid evidence record."""


def require(condition, message):
    if not condition:
        raise CheckError(message)



def save(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding="utf-8")
    temp.replace(path)


def git(repo, *args):
    result = subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, check=False)
    require(result.returncode == 0, 'git failed: ' + ' '.join(args[:2]))
    return result.stdout.rstrip('\n')


def load_task(path):
    path = Path(path).resolve()
    task = json.loads(path.read_text(encoding="utf-8"))
    require(task.get('schema_version') == VERSION, 'unsupported task schema')
    require(task.get('kind') != 'public_feature',
            'public feature records require the explicit operator_task.py public entry')
    return path, task


def snapshot(repo):
    return {'commit': git(repo, 'rev-parse', 'HEAD'),
            'tree': git(repo, 'rev-parse', 'HEAD^{tree}'),
            'tracked_dirty': bool(git(repo, 'status', '--porcelain', '--untracked-files=no'))}


def files_changed(task):
    # Do not hide renames: both old and new paths belong to the reviewed scope.
    raw = git(task['repo'], 'diff', '--no-renames', '--name-only', '-z',
              task['base_commit'] + '...HEAD')
    return sorted(x for x in raw.split('\0') if x)


def task_file(path, value):
    return (path.parent / value).resolve()


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def init(args):
    """Initialize an operator task and freeze its machine configuration."""
    settings, source = operator_config.load(getattr(args, 'config', None))
    repo = str(Path(args.repo).resolve())
    require(Path(git(repo, 'rev-parse', '--show-toplevel')).resolve() == Path(repo),
            '--repo must be a repository root')
    directory = Path(args.directory).resolve()
    require(not directory.is_relative_to(Path(repo)), 'keep task evidence outside the code worktree')
    require(not (directory / 'task.json').exists(), 'task already initialized; resume the existing record')
    directory.mkdir(parents=True, exist_ok=True)
    base = git(repo, 'rev-parse', args.base + '^{commit}')
    task = {
        'schema_version': VERSION, 'operator': args.operator, 'mode': args.mode,
        'repo': repo, 'base_ref': args.base, 'base_commit': base,
        'target_repo': args.target_repo, 'target_branch': args.target_branch,
        'api_changed': True if args.mode == 'new' else None,
        'scope': {},
        'analysis': {'pta_chain': '', 'ms_chain': '', 'root_cause_or_plan': '',
                     'api_mapping': '', 'backward': '', 'shared_mechanisms': ''},
        'workflow_contract': {'delivery_gate': 1, 'description_schema': 1},
        'public_mechanism_status': 'unknown',
        'public_mechanism_cases': [],
        'docs': {'zh': [], 'en': []},
        'manual_review': {'implementation': '', 'api': '', 'coverage': '', 'docs': ''},
        'tests': {k: {'required': True, 'reason': '', 'verdict': 'pending',
                      'effective_checks': 0, 'summary': ''}
                  for k in KINDS if k != 'native' or args.mode == 'repair'},
        'delivery': {'issue': '', 'pr': '', 'pr_body': 'pr.md', 'issue_body': 'issue.md'},
        'untracked_baseline': [name for name in
                               git(repo, 'ls-files', '--others', '--exclude-standard', '-z').split('\0') if name],
        'current_stage': 'analysis', 'blocker': '', 'next_action': '填写调用链、范围与测试计划',
        'quality': quality_contracts.blank(),
    }
    operator_config.bind(task, settings, source)
    save(directory / 'task.json', task)
    (directory / 'runs').mkdir()
    print(directory / 'task.json')


def receipt(path, task, kind, before, after, commands, details=None, cwd=None):
    """Save command evidence together with source states and input hashes."""
    runs = path.parent / 'runs'
    runs.mkdir(exist_ok=True)
    result = {'schema_version': VERSION, 'kind': kind, 'operator': task['operator'],
              'repo': task['repo'], 'base_commit': task['base_commit'],
              'created_at': time.time(), 'before': before, 'after': after,
              'commands': commands, 'cwd': str(cwd or task['repo']), 'details': details or {}}
    file = runs / (str(time.time_ns()) + '-' + kind + '.json')
    save(file, result)
    print(file)
    return result


def command(path, argv, cwd):
    """Execute argv and preserve its original log, exit code and input hashes."""
    require(bool(argv), 'empty command')
    logs = path.parent / 'runs'
    logs.mkdir(exist_ok=True)
    name = uuid.uuid4().hex + '.log'
    log = logs / name
    start = time.time()
    inputs = evidence_reuse.input_hashes(argv, cwd)
    # Explicit argv, never eval a task file or execute shell text from evidence.
    with log.open('wb') as stream:
        try:
            result = subprocess.run(argv, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, check=False)
            rc = result.returncode
        except OSError as exc:
            stream.write((type(exc).__name__ + ': executable unavailable\n').encode())
            rc = 127
    return {'argv': argv, 'exit_code': rc, 'log': str(log.relative_to(path.parent)),
            'log_sha256': digest(log), 'input_hashes': inputs,
            'elapsed_seconds': round(time.time() - start, 3)}


def run(args):
    """Run the requested build or test with source identity checks."""
    path, task = load_task(args.task)
    before = snapshot(task['repo'])
    require(not before['tracked_dirty'], 'commit task changes before collecting evidence')
    source_repo = str(Path(args.source_repo or task['repo']).resolve())
    source = snapshot(source_repo)
    require(not source['tracked_dirty'] and source['tree'] == before['tree'],
            'build/test source checkout differs from task tree')
    argv = args.command[1:] if args.command[:1] == ['--'] else args.command
    inputs = {str(task_file(path, file)): digest(task_file(path, file))
              for file in task['tests'].get(args.kind, {}).get('inputs', [])}
    item = command(path, argv, args.cwd or source_repo)
    after = snapshot(task['repo'])
    source_after = snapshot(source_repo)
    receipt(path, task, args.kind, before, after, [item],
            {'source_repo': source_repo, 'source': source, 'source_after': source_after,
             'evidence_inputs': inputs}, args.cwd or source_repo)
    return item['exit_code'] if item['exit_code'] >= 0 else 1


def parse_filters(text):
    """Parse the repository path and message filter table."""
    entries = []
    for line in text.splitlines():
        try:
            values = shlex.split(line, comments=True)
        except ValueError:
            # Current repository has one quoted path + symbol with a missing final quote.
            legacy = re.fullmatch(r'\s*"([^"\n]+)"\s+"([A-Za-z0-9_-]+)\s*', line)
            require(legacy is not None, 'unknown pylint filter syntax; review repository rules')
            values = list(legacy.groups())
        if not values:
            continue
        require(len(values) in (1, 2), 'unknown pylint filter syntax; review repository rules')
        entries.append((values[0], '*') if len(values) == 1 else tuple(values))
    return entries


def pylint_findings(messages, filters, repo, excluded):
    """Separate active Pylint findings from explicitly configured exclusions."""
    active, filtered = [], []
    for message in messages:
        require(isinstance(message, dict) and 'symbol' in message and 'path' in message,
                'invalid pylint JSON message')
        raw = Path(message['path'])
        full = raw.resolve() if raw.is_absolute() else (Path(repo) / raw).resolve()
        require(full.is_relative_to(Path(repo).resolve()), 'pylint path outside repository')
        rel = full.relative_to(Path(repo).resolve()).as_posix()
        # The checked-in filter prefixes paths with the checkout name "mindspore".
        canonical = 'mindspore/' + rel
        matching = []
        for prefix, rule in filters:
            base = prefix.rstrip('/')
            matches_path = canonical == base or canonical.startswith(base + '/')
            if matches_path and rule in {'*', message['symbol'], message.get('message-id')}:
                matching.append([prefix, rule])
        if message['symbol'] in excluded or matching:
            filtered.append({'message': message, 'rules': matching or ['skill exclusion']})
        else:
            active.append(message)
    return active, filtered


def lint(args):
    path, task = load_task(args.task)
    return lint_record(path, task, args)


def lint_record(path, task, args, commit_verifier=None):
    """Run the same repository lint checks for an explicitly selected route."""
    repo = task['repo']
    before = snapshot(repo)
    require(not before['tracked_dirty'], 'commit changes before lint')
    # Every changed C/C++/Python file is checked below, including an approved prefix.
    from commit_policy import verify as verify_commit_policy
    if commit_verifier is None:
        verify_commit_policy(path.parent, task, git)
    else:
        commit_verifier()
    changed = files_changed(task)
    existing = [p for p in changed if (Path(repo) / p).is_file()]
    python_command = args.python or task.get('python') or sys.executable
    cpp = [p for p in existing if Path(p).suffix in CXX]
    python = [p for p in existing if Path(p).suffix == '.py']
    commands, details = [], {'cpp_files': cpp, 'python_files': python, 'active_pylint': [], 'filtered_pylint': []}
    extra, extra_commands, config_paths = lint_gates.run(
        path, task, existing, python_command, command,
        lambda item: task_file(path, item['log']).read_text(encoding="utf-8"), parse_filters, pylint_findings)
    details.update(extra)
    commands.extend(extra_commands)
    if cpp:
        config_paths += ['scripts/format_source_code.sh', '.clang-format']
        formatter = task.get('lint_tools', {}).get('clang_format', ['clang-format'])
        commands.append(command(path, formatter + ['--version'], repo))
        lint_gates.verify_version(task, 'clang_format', task_file(
            path, commands[-1]['log']).read_text(encoding="utf-8"))
        # The repository -l script runs clang-format -i and dirties a committed worktree.
        # Compare formatter output without modifying sources, including files that script omits.
        for file in cpp:
            item = command(path, formatter + ['--style=file', file], repo)
            if item['exit_code'] == 0:
                formatted = task_file(path, item['log']).read_bytes()
                if formatted != (Path(repo) / file).read_bytes():
                    details.setdefault('unformatted_cpp', []).append(file)
            commands.append(item)
    if python:
        pylint_skill = operator_config.find_skill(
            repo, 'ms-pylint-fix', task.get('skill_locations', {}).get('pylint'))
        config_paths += [pylint_skill, operator_config.repo_file(task, 'pylintrc'),
                         operator_config.repo_file(task, 'pylint_filters')]
        for file in config_paths:
            require((Path(repo) / file).is_file(), 'missing lint input: ' + file)
        excluded = operator_config.pylint_exclusions(task, Path(repo) / pylint_skill)
        if task.get('repository_options', {}).get('pylint_policy'):
            config_paths.append(operator_config.repo_file(task, 'pylint_policy'))
        # Keep the rule table separate: an optional policy is not a path filter.
        filters = parse_filters(
            (Path(repo) /
             operator_config.repo_file(
                task,
                'pylint_filters')).read_text(
                encoding="utf-8"))
        pylint_command = task.get('lint_tools', {}).get('pylint', [python_command, '-m', 'pylint'])
        commands.append(command(path, pylint_command + ['--version'], repo))
        lint_gates.verify_version(task, 'pylint', task_file(path, commands[-1]['log']).read_text(encoding="utf-8"))
        item = command(path, pylint_command + ['--rcfile=' + operator_config.repo_file(task, 'pylintrc'),
                                               '--persistent=n', '--output-format=json', *python], repo)
        commands.append(item)
        try:
            messages = json.loads(task_file(path, item['log']).read_text(encoding="utf-8"))
            require(isinstance(messages, list), 'pylint output must be a message list')
            active, filtered = pylint_findings(messages, filters, repo, excluded)
            details.update(active_pylint=active, filtered_pylint=filtered)
            # Preserve raw rc; filtered findings are not claimed to have been fixed.
            details['pylint_effective_pass'] = (item['exit_code'] >= 0 and not (item['exit_code'] & 32)
                                                and not active and (item['exit_code'] == 0 or bool(messages)))
        except (ValueError, CheckError):
            details['pylint_effective_pass'] = False
    details['config_hashes'] = {p: digest(Path(repo) / p) for p in config_paths if (Path(repo) / p).is_file()}
    accepted_logs = {row.get('log') for row in details['local_checks'].values() if row['status'] == 'passed'}
    after = snapshot(repo)
    details['passed'] = (not after['tracked_dirty'] and before['tree'] == after['tree']
                         and not details.get('unformatted_cpp')
                         and all(row['status'] in ('passed', 'not_applicable')
                                 for row in details['local_checks'].values())
                         and details.get('pylint_effective_pass', True)
                         and all(c['exit_code'] == 0 for c in commands
                                 if '--output-format=json' not in c['argv'] and c['log'] not in accepted_logs))
    receipt(path, task, 'lint', before, after, commands, details)
    return 0 if details['passed'] else 1


def latest_receipt(path, kind):
    candidates = sorted((path.parent / 'runs').glob('*-' + kind + '.json'))
    require(bool(candidates), 'missing execution receipt: ' + kind)
    return json.loads(candidates[-1].read_text(encoding="utf-8"))


def validate_receipt(path, task, kind, current):
    """Check source, inputs, coverage and results in a saved execution receipt."""
    record = latest_receipt(path, kind)
    require(record['operator'] == task['operator'] and record['repo'] == task['repo']
            and record['base_commit'] == task['base_commit'], 'receipt belongs to a different task: ' + kind)
    if record.get('details', {}).get('reuse'):
        require(kind != 'lint', 'final lint must be rerun')
        evidence_reuse.verify_record(path.parent, task, record, current)
        require(record['after']['tree'] == current['tree'], 'reuse proof needs refresh for current commit')
        return record
    for side in ('before', 'after'):
        require(record[side]['tree'] == current['tree'] and not record[side]['tracked_dirty'],
                'stale or dirty execution evidence: ' + kind)
    for item in record['commands']:
        file = task_file(path, item['log'])
        require(file.is_file() and digest(file) == item['log_sha256'], 'missing/changed execution log: ' + kind)
        evidence_reuse.verify_inputs(item.get('input_hashes', {}))
    if kind == 'lint':
        require(record['details'].get('passed') is True, 'lint has unresolved findings')
        expected = [p for p in files_changed(task) if (Path(task['repo']) / p).is_file()]
        lint_gates.validate(record['details'], expected, record['commands'], task)
        require(sorted(record['details']['cpp_files']) == sorted(p for p in expected if Path(p).suffix in CXX),
                'C/C++ lint file coverage differs')
        require(sorted(record['details']['python_files']) == sorted(p for p in expected if Path(p).suffix == '.py'),
                'Python lint file coverage differs')
        for file, sha in record['details']['config_hashes'].items():
            require(digest(Path(task['repo']) / file) == sha, 'lint configuration changed: ' + file)
    else:
        deferred_pta = (kind in ('pta', 'api', 'native') and task['public_mechanism_status'] == 'scoped_deferred' and
                        task['tests'].get(kind, {}).get('verdict') == 'passed_with_deferred')
        require(record['commands'] and (all(c['exit_code'] == 0 for c in record['commands']) or
                (deferred_pta and len(record['commands']) == 1 and record['commands'][0]['exit_code'] == 1)),
                'command failed without scoped deferral: ' + kind)
        for key in ('source', 'source_after'):
            source = record['details'][key]
            require(source['tree'] == current['tree'] and not source['tracked_dirty'],
                    'source checkout changed during execution: ' + kind)
        evidence_reuse.verify_inputs(record['details'].get('evidence_inputs', {}))
    return record


def reuse(args):
    """Record justified reuse of unchanged successful execution evidence."""
    path, task = load_task(args.task)
    require(args.kind != 'lint', 'final lint must be rerun')
    current = snapshot(task['repo'])
    require(not current['tracked_dirty'], 'commit reviewed changes before reusing evidence')
    original = latest_receipt(path, args.kind)
    evidence_reuse.verify_record(path.parent, task, original, current)
    candidates = sorted((path.parent / 'runs').glob('*-' + args.kind + '.json'))
    original_path = candidates[-1]
    changes = evidence_reuse.classify(task['repo'], original['after']['commit'], current['commit'], args.kind)
    require(nonempty(args.reason), 'explain why execution inputs/environment remain applicable')
    receipt(path, task, args.kind, current, current, [], {'reuse': {
        'receipt': str(original_path.relative_to(path.parent)), 'sha256': digest(original_path),
        'reason': args.reason, 'changes': changes, 'executed': False,
    }})
    return 0


def read_base(task, path):
    return git(task['repo'], 'show', task['base_commit'] + ':' + path)


def template_sections(body, headers):
    # Only count real standalone headings, not copied comments or code examples.
    """Read the section headers from a repository template."""
    body = re.sub(r'<!--.*?-->', '', body, flags=re.S)
    body = re.sub(r'```.*?```', '', body, flags=re.S)
    lines = body.splitlines()
    positions = []
    for header in headers:
        normalized = header.strip().strip('#').strip().strip('*').rstrip(':：').strip()
        found = [i for i, line in enumerate(lines)
                 if line.strip().lstrip('#').strip().strip('*').rstrip(':：').strip() == normalized]
        require(len(found) == 1, 'missing/duplicate template section: ' + header)
        positions.append(found[0])
    require(positions == sorted(positions), 'template sections out of order')
    for i, pos in enumerate(positions):
        end = positions[i + 1] if i + 1 < len(positions) else len(lines)
        require(any(line.strip() and line.strip() != '----' for line in lines[pos + 1:end]),
                'empty template section: ' + headers[i])


def validate_pr_body(task, body):
    """Validate PR contents against the official template and task evidence."""
    template = read_base(task, operator_config.template_file(task, 'pr_template', PR_TEMPLATE))
    headers = re.findall(r'^\*\*[^\n]+', re.sub(r'<!--.*?-->', '', template, flags=re.S), re.M)
    require(bool(headers), 'unrecognized PR template')
    template_sections(body, headers)
    # Publication state: the delivered body must not retain template guidance,
    # placeholders or internal acceptance traces.
    require('<!--' not in body and '-->' not in body,
            'PR must not retain template guidance comments')
    fixes = re.findall(r'^Fixes #(\S*)\s*$', body, re.M)
    require(len(fixes) == 1 and fixes[0].strip(),
            'PR must contain exactly one real Fixes #<issue number>')
    require(not any(mark in fixes[0] for mark in ('<', '>', '待', '填', '...')),
            'PR must not keep a Fixes placeholder')
    for marker in ('本地草稿', '待宿主', '宿主统计', '宿主本轮',
                   'review 未重新执行', '历史报告保留', 'attempts/'):
        require(marker not in body, 'PR must not contain internal acceptance trace: ' + marker)
    checklist = re.findall(r'^- \[[ xX]\] (.+)$', template, re.M)
    for item in checklist:
        require(re.search(r'^- \[[ xX]\] ' + re.escape(item) + r'\s*$', body, re.M), 'missing PR checklist item')
    require(re.search(r'^/kind (bug|feature|task|refactor|clean_code)\s*$', body, re.M), 'missing PR kind')
    require(re.search(r'^Fixes #' + re.escape(str(task['delivery']['issue'])) + r'\s*$', body, re.M),
            'PR must link the actual Issue number')
    fixed_description = task.get('workflow_contract', {}).get('description_schema') == 1
    if fixed_description or '### 3. 本 PR 后仍存在的行为差异' in body:
        import pr_description
        route = 'thirdparty' if task.get('task_kind') == 'thirdparty' else 'native'
        pr_description.validate_body(body, route, task['mode'])
        return
    clean_body = re.sub(r'<!--.*?-->', '', body, flags=re.S)
    new_repair_format = task['mode'] == 'repair' and bool(re.search(
        r'^### 1\. 接口变更\s*$', clean_body, re.M))
    import pr_render
    if new_repair_format:
        detail_sections = pr_render.change_sections('repair') + pr_render.test_sections()
        implementation_section = 2
    else:
        changes = pr_render.change_sections('new')
        if task['mode'] == 'repair':
            changes = ('### 1. 接口变更与功能变化',) + changes[1:]
        detail_sections = changes + pr_render.test_sections()
        implementation_section = 1
    positions = []
    for heading in detail_sections:
        matches = list(re.finditer(r'^' + re.escape(heading) + r'\s*$', clean_body, re.M))
        require(len(matches) == 1, 'missing/duplicate PR detail section: ' + heading)
        positions.append(matches[0].start())
    require(positions == sorted(positions), 'PR detail sections out of order')
    interface = clean_body[positions[0]:positions[1]]
    interface_text = interface.partition('\n')[2].strip()
    if not (new_repair_format and interface_text in ('无', '无。')):
        signature_count = 3 if task['mode'] == 'repair' else 2
        require(len(re.findall(r'```python\s*\n.*?\n```', interface, re.S)) >= signature_count,
                'PR needs MS and official PyTorch Python signatures')
        require(re.search(r'官方文档\s*[:：].*https?://\S+', interface),
                'PR needs versioned official PyTorch documentation link')
        require('接口差异' in interface or '与 PyTorch' in interface,
                'PR needs explicit API difference assessment')
    if new_repair_format:
        results = clean_body[positions[-2]:positions[-1]]
        for row in re.findall(r'^\|\s*A[25]\s*\|[^\n]+', results, re.M):
            cells = row.strip('|').split('|')
            require(len(cells) >= 3, 'hardware result row needs a PTA column')
            pta_cell = cells[2].strip()
            if re.fullmatch(r'(未验证|未执行|未要求|不适用)(?:（[^）]+）)?', pta_cell):
                continue
            pair = re.search(r'(?:修复|修改)前\s*(\d+)\s*/\s*(\d+).*?(?:修复|修改)后\s*(\d+)\s*/\s*(\d+)', pta_cell)
            require(pair, 'PTA result needs before/after method counts on the same device')
            before, old_total, after, new_total = map(int, pair.groups())
            require(old_total == new_total and old_total > 0 and max(before, after) <= old_total,
                    'invalid before/after PTA method counts')
    for name, pattern in (('PyNative', r'^\|\s*PyNative\s*\|'),
                          ('KBK', r'^\|\s*KBK(?:（图模式）)?\s*\|'),
                          ('A2', r'^\|\s*A2\s*\|'), ('A5', r'^\|\s*A5\s*\|')):
        require(re.search(pattern, clean_body, re.M), 'PR needs ' + name + ' result row')
    require('PTA' in clean_body and 'ATK' in clean_body,
            'PR needs explicit PTA and ATK validation status')
    if task['public_mechanism_status'] == 'scoped_deferred':
        section = clean_body[positions[implementation_section]:positions[implementation_section + 1]]
        require(re.search(r'^### 公共机制延期场景\s*$', section, re.M),
                'PR needs a public-mechanism deferral section')
        require('未计入通过' in section and '部分通过' in clean_body,
                'PR must distinguish deferred cases from passed checks')
        for case in task['public_mechanism_cases']:
            require(case['id'] in section, 'PR missing deferred case: ' + case['id'])


def validate_public_mechanisms(root, task):
    """Check scoped public limitations and their concrete affected cases."""
    status = task.get('public_mechanism_status')
    cases = task.get('public_mechanism_cases', [])
    if status == 'existing_sufficient':
        require(not cases, 'remove stale public-mechanism deferments')
        return
    require(status == 'scoped_deferred' and isinstance(cases, list) and cases,
            'core public-mechanism decision unresolved')
    ids = set()
    for case in cases:
        require(isinstance(case, dict) and nonempty(case.get('id')) and case['id'] not in ids,
                'duplicate or missing deferred case id')
        ids.add(case['id'])
        require(isinstance(case.get('condition'), dict) and case['condition'] and
                all(value is not None and (not isinstance(value, (str, dict, list)) or bool(value))
                    for value in case['condition'].values()),
                'deferred case needs an exact input condition: ' + case['id'])
        require(all(nonempty(case.get(key)) for key in ('impact', 'unaffected_core_path', 'mechanism', 'reason')),
                'deferred case needs impact, unaffected core path and mechanism: ' + case['id'])
        quality_contracts.evidence(root, case.get('evidence'))


def validate_issue_body(task, issue):
    template = read_base(task, operator_config.template_file(task, 'issue_template', ISSUE_TEMPLATE))
    headers = re.findall(r'^\s+label:\s*(.+?)\s*$', template, re.M)
    require(bool(headers), 'unrecognized Feature template')
    template_sections(issue['body'], headers)
    prefix = re.search(r'^title:\s*[\"\'](.*?)[\"\']\s*$', template, re.M)
    require(prefix and issue['title'].startswith(prefix.group(1)), 'Issue title differs from Feature template')


def check(args):
    """Run the requested operator delivery stage checks."""
    path, task = load_task(args.task)
    errors, checked, quality_result = [], [], {}
    def test(name, fn):
        try:
            fn()
            checked.append(name)
        except (CheckError, KeyError, OSError, ValueError, TypeError) as exc:
            errors.append(delivery_protocol.finding(name, exc))
    test(
        'task identity',
        lambda: require(
            nonempty(
                task['operator']) and task['mode'] in (
                'repair',
                'new'),
                 'invalid task'))
    def check_analysis():
        record = delivery_protocol.analysis(path.parent, task)
        present = bool if delivery_protocol.enabled(task) else nonempty
        require(all(present(record.get(k)) for k in ('pta_chain', 'ms_chain', 'root_cause_or_plan',
                    'api_mapping', 'backward', 'shared_mechanisms')), 'fill analysis evidence, not just statuses')
    test('analysis recorded', check_analysis)
    test('public mechanisms', lambda: validate_public_mechanisms(path.parent, task))
    test('API decision', lambda: require(isinstance(task['api_changed'], bool), 'api_changed must be explicit'))
    test('scope declared', lambda: require(task['scope'] and all(nonempty(v)
         for v in task['scope'].values()), 'declare exact paths and reasons'))
    if args.stage in ('before-code', 'behavior'):
        test('execution mode plan', lambda: quality_contracts.execution_contracts.plan(
            path.parent, task, task.get('quality', {}).get('execution_modes', {})))
    if args.stage in ('before-code', 'behavior'):
        test('chip implementation coverage', lambda: quality_contracts.validate_chip_coverage(
            path.parent, task, delivery_protocol.quality_view(path.parent, task).get('chip_coverage', {}),
            complete=args.stage == 'behavior'))
    if args.stage == 'behavior':
        test('PTA behavior contract', lambda: quality_contracts.validate_behavior_contract(
            path.parent, delivery_protocol.quality_view(path.parent, task).get('behavior_contract', {})))
    if args.stage in ('pre-push', 'delivered'):
        current = snapshot(task['repo'])
        changed = files_changed(task)
        test('clean tracked source', lambda: require(not current['tracked_dirty'], 'uncommitted source changes'))
        test('base ancestry',
             lambda: require(git(task['repo'],
                                 'merge-base',
                                 task['base_commit'],
                                 'HEAD') == task['base_commit'],
                             'target commit must be an ancestor of HEAD'))
        test('one commit', lambda: __import__('commit_policy').verify(path.parent, task, git))
        test('base unchanged',
             lambda: require(git(task['repo'],
                                 'rev-parse',
                                 task['base_ref'] + '^{commit}') == task['base_commit'],
                             'target ref advanced; review/rebase before delivery'))
        test('scope matches diff', lambda: require(changed and set(changed) <= set(
            task['scope']), 'undeclared files: ' + str(sorted(set(changed) - set(task['scope'])))))
        untracked = {
            name for name in git(
                task['repo'],
                'ls-files',
                '--others',
                '--exclude-standard',
                '-z').split('\0') if name}
        test('no new untracked task files', lambda: require(
            not (untracked - set(task['untracked_baseline'])), 'new untracked files need review'))
        message = git(task['repo'], 'log', '-1', '--format=%B')
        test(
            'commit convention',
            lambda: require(
                message.splitlines()[0].isascii() and not re.search(
                    r'(?im)^.*(?:co-authored-by|generated-by).*\b(?:codex|agent|openai)\b',
                    message),
             'review English commit / agent attribution'))
        if not delivery_protocol.enabled(task) and task.get('workflow_contract', {}).get('delivery_gate') != 1:
            test('manual assessments present', lambda: require(
                all(nonempty(task['manual_review'].get(k)) for k in ('implementation', 'api', 'coverage', 'docs')),
                'record implementation/API/coverage/documentation assessments'))
        if task['mode'] == 'new' or task['api_changed']:
            for language in ('zh', 'en'):
                paths = task['docs'][language]
                test(
                    language +
                    ' documentation',
                    lambda paths=paths: require(
                        paths and all(
                            p in changed and (
                                Path(
                                    task['repo']) /
                                p).is_file() for p in paths),
                     'missing corresponding changed documentation source'))
        required = set(KINDS) if task['mode'] == 'repair' else set(KINDS) - {'native'}
        required.update(k for k in KINDS if task['tests'].get(k, {}).get('required') is True)
        test(
            'test plan complete',
            lambda: require(
                required <= set(
                    task['tests']),
             'missing required test-plan category'))
        for kind in sorted(required):
            spec = task['tests'].get(kind, {})
            if spec.get('required') is False:
                test(
                    kind + ' exclusion',
                    lambda spec=spec: require(
                        spec.get('verdict') == 'not_applicable' and nonempty(
                            spec.get('reason')),
                        'test exclusion needs explicit reason; unavailable is not not_applicable'))
                continue
            test(kind + ' execution', lambda kind=kind: validate_receipt(path, task, kind, current))
            test(kind + ' result assessment', lambda spec=spec,kind=kind: require(
                (spec.get('verdict') == 'passed' or
                 (kind in ('pta', 'api', 'native') and task['public_mechanism_status'] == 'scoped_deferred' and
                  spec.get('verdict') == 'passed_with_deferred')) and nonempty(spec.get('summary')) and
                # Exact JSON integers exclude booleans and subclass-specific behavior.
                # pylint: disable-next=unidiomatic-typecheck
                (kind == 'build' or type(spec.get('effective_checks')) is int and spec['effective_checks'] > 0),
                'must assess effective checks and scoped deferments; exit 0 alone is insufficient'))
        if task.get('workflow_contract', {}).get('delivery_gate') == 1:
            import delivery_evidence
            test('independent code review', lambda: delivery_evidence.validate_review(path, task))
            test('generated PR provenance', lambda: delivery_evidence.validate_generated(path, task))
        test('lint', lambda: validate_receipt(path, task, 'lint', current))
        def quality_check():
            logs = []
            for kind in required:
                if task['tests'].get(kind, {}).get('required') is not False:
                    logs.extend(evidence_reuse.command_logs(path.parent, latest_receipt(path, kind)))
            findings = []
            quality_result.update(quality_contracts.validate(path.parent, task, logs, findings=findings))
            errors.extend(
                delivery_protocol.finding(
                    'quality evidence and retrospective',
                    item['detail'],
                    item['section']) for item in findings)
        test('quality evidence and retrospective', quality_check)
        body_path = task_file(path, task['delivery']['pr_body'])
        test('PR draft template', lambda: validate_pr_body(task, body_path.read_text(encoding="utf-8")))
        if task['mode'] == 'repair':
            def check_counts():
                body = body_path.read_text(encoding="utf-8")
                require('### 1. 接口变更\n' in body, 'use current repair PR template for publication')
                paired_results.verify(path.parent, task, body, current['tree'])
            test('paired PTA method counts', check_counts)
        # Always fetch now: a cached snapshot is evidence, not a fresh remote check.
        if not errors:
            test('remote delivery', lambda: check_remote(path, task, current, changed, args.stage))
    report = {'stage': args.stage, 'automated_checks_passed': not errors,
              'checked': checked, 'errors': errors,
              'declared_exclusions': {k: v.get('reason') for k, v in task.get('tests', {}).items()
                                      if v.get('required') is False},
              'quality': quality_result,
              'manual_limit': ('Evidence structure is checked, not semantic correctness. Review root cause, support '
                               'completeness, exceptions and shared-mechanism boundary. '
                               'Include quality.skill_feedback in the final user response.')}
    save(path.parent / ('check-' + args.stage + '.json'), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


def check_remote(path, task, current, changed, stage):
    """Verify live PR identity, commits, file scope and linked Issue."""
    from remote_readback import fetch_issue, fetch_pr
    delivery = task['delivery']
    require(nonempty(str(delivery['issue'])), 'Issue not created')
    issue = fetch_issue(task['target_repo'], str(delivery['issue']))
    validate_issue_body(task, issue)
    snapshot_data = {'fetched_at': time.time(), 'target_repo': task['target_repo'], 'issue': issue}
    if stage == 'delivered':
        require(str(delivery['pr']).isdigit(), 'PR not created')
        remote = fetch_pr(task['target_repo'], str(delivery['pr']))
        pr = remote['pr']
        require(pr.get('state') == 'open' and pr.get('draft') is False,
                'remote PR must be open and ready for review (draft=false)')
        require(pr['head']['sha'] == current['commit'], 'remote PR head differs from final local commit')
        require(pr['base']['ref'] == task['target_branch'] and pr['base']['repo']['full_name'].lower()
                == task['target_repo'].lower(), 'wrong target repository/branch')
        local_commits = git(task['repo'], 'rev-list', task['base_commit'] + '..HEAD').splitlines()
        require(sorted(row['sha'] for row in remote['commits']) == sorted(local_commits),
                'remote PR commits differ from the approved local chain')
        remote_files = set()
        for item in remote['files']:
            remote_files.add(item['filename'])
            patch_info = item.get('patch') or {}
            if isinstance(patch_info, dict) and patch_info.get('renamed_file'):
                remote_files.add(patch_info['old_path'])
            if item.get('previous_filename'):
                remote_files.add(item['previous_filename'])
        require(remote_files == set(changed), 'remote PR file scope differs')
        require(any(str(x['number']) == str(delivery['issue']) for x in remote['issues']), 'Issue not linked by server')
        validate_pr_body(task, pr['body'])
        require(
            pr['body'].strip() == task_file(
                path,
                delivery['pr_body']).read_text(
                encoding="utf-8").strip(),
             'remote PR body differs from reviewed draft')
        snapshot_data.update(remote)
    save(path.parent / ('remote-' + stage + '.json'), snapshot_data)


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ['public']:
        # Route adapters are imported only after this CLI module has initialized.
        import public_feature  # pylint: disable=cyclic-import
        return public_feature.main(arguments[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('public', help='explicit authorized public component route; use public --help')
    p = sub.add_parser('init')
    for name in ('repo', 'base', 'operator', 'directory', 'target-repo', 'target-branch'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--mode', choices=('repair', 'new'), required=True)
    p.add_argument('--config')
    p.set_defaults(func=init)
    p = sub.add_parser('run')
    p.add_argument('--task', required=True)
    p.add_argument('--kind', choices=KINDS, required=True)
    p.add_argument('--cwd')
    p.add_argument('--source-repo')
    p.add_argument('command', nargs=argparse.REMAINDER)
    p.set_defaults(func=run)
    p = sub.add_parser('lint')
    p.add_argument('--task', required=True)
    p.add_argument('--python')
    p.set_defaults(func=lint)
    p = sub.add_parser('reuse')
    p.add_argument('--task', required=True)
    p.add_argument('--kind', choices=KINDS, required=True)
    p.add_argument('--reason', required=True)
    p.set_defaults(func=reuse)
    p = sub.add_parser('check')
    p.add_argument('--task', required=True)
    p.add_argument('--stage', choices=('before-code', 'behavior', 'pre-push', 'delivered'), required=True)
    p.set_defaults(func=check)
    # Delivery callbacks reuse this initialized CLI; they are deliberately deferred.
    import delivery_workflow  # pylint: disable=cyclic-import
    p = sub.add_parser('render', help='generate a PR from shared skill template and original result reports')
    p.add_argument('--task', required=True)
    p.add_argument('--materials', required=True)
    p.add_argument('--context')
    p.add_argument('--replace-body-sha256', help='explicitly reconcile an existing draft; archive its exact original')
    p.add_argument('--output', help='preview only; does not update publication receipt')
    p.set_defaults(func=delivery_workflow.render)
    p = sub.add_parser('record-review', help='bind the actual independent reviewer report to code changes')
    p.add_argument('--task', required=True)
    p.add_argument('--developer', required=True, help='actual development session identity')
    p.add_argument('--reviewer', required=True, help='actual independent reviewer session identity')
    p.add_argument('--report', required=True)
    p.add_argument('--verdict', required=True, choices=('passed', 'needs_changes'))
    p.add_argument('--unresolved', action='append', default=[])
    p.set_defaults(func=delivery_workflow.record_review)
    p = sub.add_parser('issue', help='create/reconcile a prepared Feature Issue; requires task authorization')
    p.add_argument('--task', required=True)
    p.set_defaults(func=delivery_workflow.create_issue)
    p = sub.add_parser('publish', help='pre-push check, publish ready PR, then live delivered check')
    p.add_argument('--task', required=True)
    p.set_defaults(func=delivery_workflow.publish)
    args = parser.parse_args(arguments)
    try:
        return args.func(args) or 0
    except (CheckError, OSError, KeyError, ValueError, TypeError) as exc:
        print(type(exc).__name__ + ': ' + str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
