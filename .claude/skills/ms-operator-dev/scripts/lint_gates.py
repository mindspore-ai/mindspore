"""Additional local PR checks; records coverage separately from CI completion."""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import operator_config

CXX = {'.c', '.cc', '.cpp', '.cxx', '.h', '.hh', '.hpp', '.hxx', '.cu', '.cuh'}
SOURCE = {'.c', '.cc', '.cpp', '.cxx', '.cu'}
CPP_FILTER = ('-build/header_guard,-build/c++11,-build/include_what_you_use,'
              '-whitespace/indent_namespace,-whitespace/newline,-readability/casting')
CMAKE_FILTER = ('+convention/filename,+linelength,+package/consistency,+readability/logic,'
                '-readability/mixedcase,-readability/wonkycase,-syntax,+whitespace/eol,'
                '+whitespace/extra,+whitespace/indent,+whitespace/mismatch,+whitespace/newline,+whitespace/tabs')
LABELS = ('Feature', 'Description', 'Expectation')
VERSION = 2
TOOL_VERSIONS = {'cpplint': '2.0.2', 'cmakelint': '1.4.1', 'cppcheck': '1.90',
                 'markdownlint': '0.9.33', 'lizard': '1.17.19'}
LIZARD_CCN = 19
LIZARD_NLOC = 100


def policy_hash():
    source = Path(__file__)
    return hashlib.sha256(source.read_bytes() + source.with_name('operator_task.py').read_bytes()
                          + source.with_name('operator_config.py').read_bytes()).hexdigest()


def scopes(files):
    return {
        'cpplint': sorted(p for p in files if Path(p).suffix in CXX and not p.startswith('tests/')),
        'cppcheck': sorted(p for p in files if Path(p).suffix in SOURCE and not p.startswith('tests/')),
        'lizard': sorted(p for p in files if Path(p).suffix in CXX | {'.py'}
                         and not any(part in ('tests', 'test', 'third_party') for part in Path(p).parts)),
        'cmakelint': sorted(p for p in files if Path(p).suffix == '.cmake' or Path(p).name.lower() == 'cmakelists.txt'),
        'markdownlint': sorted(p for p in files if Path(p).suffix == '.md'),
        'test_design': sorted(p for p in files if p.startswith('tests/') and Path(p).suffix in CXX | {'.py'}),
    }


def settings_hash(task):
    settings = {key: task.get(key) for key in ('lint_tools', 'lint_versions', 'repository_options',
                                               'skill_locations', 'python')}
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def validate(details, files, commands=(), task=None):
    """Check the complete lint scope, versions and original execution receipts."""
    if details.get('lint_gate_version') != VERSION or details.get('lint_policy_sha256') != policy_hash():
        raise ValueError('lint coverage policy missing or changed; rerun final lint')
    if task is not None and details.get('lint_settings_sha256') != settings_hash(task):
        raise ValueError('lint tool or rule configuration changed; rerun final lint')
    checks = details.get('local_checks', {})
    executed = {item['log']: item for item in commands}
    for name, expected in scopes(files).items():
        row = checks.get(name, {})
        status = 'passed' if expected else 'not_applicable'
        if row.get('files') != expected or row.get('status') != status:
            raise ValueError('lint check missing, failed or uncovered: ' + name)
        if expected and name != 'test_design':
            version = executed.get(row.get('version_log'), {})
            scan = executed.get(row.get('log'), {})
            if version.get('exit_code') != 0 or not scan or not all(p in scan.get('argv', []) for p in expected):
                raise ValueError('lint execution evidence missing: ' + name)
        if row.get('findings'):
            raise ValueError('lint check has unresolved findings: ' + name)


def added_lines(repo, base, filename):
    result = subprocess.run(['git', '-C', str(repo), 'diff', '--no-ext-diff', '--unified=0',
                             base + '...HEAD', '--', filename], capture_output=True, text=True, check=True)
    found = set()
    for start, count in re.findall(r'^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@', result.stdout, re.M):
        found.update(range(int(start), int(start) + (int(count) if count else 1)))
    return found


def missing_labels(text):
    return [label for label in LABELS if not re.search(r'\b' + label + r':\s*\S', text or '')]


def _test_nodes(tree):
    """Match test identities by class scope, not only their short names."""
    found = {}
    def visit(body, prefix='', decorators=()):
        for node in body:
            if isinstance(node, ast.ClassDef):
                class_marks = tuple(child.value for child in node.body if isinstance(child, ast.Assign)
                                    and any(isinstance(t, ast.Name) and t.id == 'pytestmark' for t in child.targets))
                visit(node.body, prefix + node.name + '.', decorators + tuple(node.decorator_list) + class_marks)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith('test_'):
                found[prefix + node.name] = (node, decorators + tuple(node.decorator_list))
    visit(tree.body)
    return found


def _base_test_names(repo, base, filename):
    """Read the baseline without importing test modules or loading a device."""
    result = subprocess.run(['git', '-C', str(repo), 'show', base + ':' + filename],
                            capture_output=True, text=True, check=False)
    if result.returncode:
        # A newly added file is valid; an unavailable baseline is not proof of novelty.
        subprocess.run(['git', '-C', str(repo), 'cat-file', '-e', base],
                       capture_output=True, check=True)
        return set()
    return set(_test_nodes(ast.parse(result.stdout, filename=filename)))


def _platform_marks(expressions):
    """Read explicit arg_mark lists and pytest platform decorators statically."""
    marks = set()
    for expression in expressions:
        for node in ast.walk(expression):
            if isinstance(node, ast.Attribute) and node.attr.startswith('platform_ascend'):
                marks.add(node.attr)
            if not isinstance(node, ast.Call):
                continue
            for keyword in node.keywords:
                if keyword.arg != 'plat_marks':
                    continue
                try:
                    values = ast.literal_eval(keyword.value)
                except (ValueError, TypeError):
                    continue
                if isinstance(values, (list, tuple)):
                    marks.update(value for value in values if isinstance(value, str))
    return marks


def ascend_platform_findings(repo, base, filename, tree, changed):
    """Apply the A2/A5 CI convention to newly added Ascend ST functions only."""
    if not filename.startswith(('tests/st/', 'tests/msadapter/st/')):
        return []
    tests = _test_nodes(tree)
    touched = {name: item for name, item in tests.items()
               if any(min([item[0].lineno] + [d.lineno for d in item[1]]) <= line <= item[0].end_lineno
                      for line in changed)}
    if not touched:
        return []
    previous = _base_test_names(repo, base, filename)
    module_marks = [node.value for node in tree.body if isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == 'pytestmark' for target in node.targets)]
    findings = []
    for name, (node, decorators) in touched.items():
        if name in previous:
            continue
        marks = _platform_marks([*module_marks, *decorators])
        ascend = {mark for mark in marks if mark.startswith('platform_ascend')}
        if (ascend or '/ascend/' in filename) and ascend != {'platform_ascend910b'}:
            findings.append({'file': filename, 'line': node.lineno, 'test': name,
                             'code': 'ASCEND_PLATFORM_MARK',
                             'missing': ["new Ascend ST must use plat_marks=['platform_ascend910b']"]})
    return findings


def test_findings(repo, base, files):
    """Find missing test design labels and invalid new Ascend platform marks."""
    findings = []
    for filename in files:
        text = (Path(repo) / filename).read_text(encoding="utf-8")
        changed = added_lines(repo, base, filename)
        if filename.endswith('.py'):
            tree = ast.parse(text, filename=filename)
            findings.extend(ascend_platform_findings(repo, base, filename, tree, changed))
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or not node.name.startswith('test_'):
                    continue
                first = min([node.lineno] + [d.lineno for d in node.decorator_list])
                if not any(first <= line <= node.end_lineno for line in changed):
                    continue
                missing = missing_labels(ast.get_docstring(node))
                if missing:
                    findings.append({'file': filename, 'line': node.lineno, 'test': node.name, 'missing': missing})
        else:
            matches = list(re.finditer(r'\b(?:TEST|TEST_F|TEST_P|TYPED_TEST)\s*\([^)]*\)\s*\{', text))
            for index, match in enumerate(matches):
                line = text.count('\n', 0, match.start()) + 1
                end = text.count('\n', 0, matches[index + 1].start()) if index + \
                    1 < len(matches) else len(text.splitlines())
                if not any(line <= number <= end for number in changed):
                    continue
                previous = text[:match.start()].splitlines()
                comment = []
                for value in reversed(previous):
                    if value.strip().startswith(('//', '/*', '*')):
                        comment.append(value)
                    elif not value.strip() and not comment:
                        continue
                    else:
                        break
                missing = missing_labels('\n'.join(reversed(comment)))
                if missing:
                    findings.append({'file': filename, 'line': line, 'test': match.group(), 'missing': missing})
    return findings


def markdown_args(text):
    """Translate the checkout's simple MD rule settings, rejecting unknown Ruby."""
    disabled, enabled, settings = [], [], []
    for raw in text.splitlines():
        line = raw.split('#', 1)[0].strip()
        if not line or line == 'all':
            continue
        match = re.fullmatch(r"exclude_rule ['\"](MD\d+)['\"]", line)
        if match:
            disabled.append(match[1])
            continue
        match = re.fullmatch(r"rule ['\"](MD\d+)['\"], :(\w+) => (\d+|:\w+)", line)
        if not match:
            raise ValueError('unsupported Markdown rule configuration: ' + line)
        rule, key, value = match.groups()
        enabled.append(rule)
        settings += ['--set', 'plugins.' + rule.lower() + '.' + key + '=' + value.lstrip(':')]
    args = ['-e', ','.join(sorted(set(enabled) - set(disabled)))] if set(enabled) - set(disabled) else []
    # mdl has MD001..MD040 by default; Python has additional newer rules.
    disabled += ['MD' + str(i).zfill(3) for i in range(41, 60)]
    args += ['-d', ','.join(sorted(set(disabled)))]
    return ['--enable-extensions', 'front-matter', *args, *settings]


def check_filters(text, parse_filters):
    # The checked-in Cpplint table has one legacy unterminated category quote.
    # Parse only that unambiguous two-field form; never eval or widen a rule.
    lines = []
    for line in text.splitlines():
        match = re.fullmatch(r'\s*"([^"\n]+)"\s+"([A-Za-z0-9_/-]+)\s*', line)
        lines.append(line + '"' if match else line)
    return parse_filters('\n'.join(lines))


def tool_commands(python):
    return {
        'clang_format': ['clang-format'],
        'pylint': [python, '-m', 'pylint'],
        'cpplint': [python, '-m', 'cpplint'],
        'cmakelint': [python, '-c', 'from cmakelint.main import main; raise SystemExit(main())'],
        'cppcheck': ['cppcheck'],
        'markdownlint': [python, '-m', 'pymarkdown'],
        'lizard': [python, '-m', 'lizard'],
    }


def lizard_whitelist(repo, task):
    """Normalize the repository whitelist to local repo-relative paths."""
    source = repo / operator_config.repo_file(task, 'whitelizard')
    lines = []
    for raw in source.read_text(encoding='utf-8').splitlines():
        path, separator, functions = raw.partition(':')
        if separator and (path.startswith('mindspore/mindspore/') or path.startswith('mindspore/model_zoo/')):
            raw = path[len('mindspore/'):] + separator + functions
        lines.append(raw)
    return '\n'.join(lines) + '\n'


def lizard_findings(text):
    """Parse warnings-only Lizard output into structured findings."""
    findings = []
    for line in text.splitlines():
        match = re.match(r'^(.+?):(\d+): warning: (.+) has (\d+) NLOC, (\d+) CCN,', line)
        if match:
            findings.append({'path': match.group(1), 'line': int(match.group(2)),
                             'function': match.group(3), 'message': match.group(3),
                             'nloc': int(match.group(4)), 'ccn': int(match.group(5)),
                             'symbol': 'lizard'})
    return findings


def verify_version(task, name, text):
    expected = task.get('lint_versions', {}).get(name, TOOL_VERSIONS.get(name))
    if expected and not re.search(r'(?<![\d.])' + re.escape(expected) + r'(?![\d.])', text):
        raise ValueError('lint tool version differs from configured baseline: ' + name)


def run(path, task, files, python, command, read_log, parse_filters, filter_messages):
    """Execute applicable repository checks and retain their unfiltered results."""
    repo = Path(task['repo'])
    commands, checks, configs = [], {}, []
    defaults = tool_commands(python)
    for name, selected in scopes(files).items():
        row = checks[name] = {'files': selected, 'status': 'not_applicable' if not selected else 'failed'}
        if not selected:
            continue
        try:
            if name == 'test_design':
                row['findings'] = test_findings(repo, task['base_commit'], selected)
                row['status'] = 'failed' if row['findings'] else 'passed'
                continue
            argv = task.get('lint_tools', {}).get(name, defaults[name])
            if not isinstance(argv, list) or not argv or any(not isinstance(arg, str) for arg in argv):
                raise ValueError('lint_tools.' + name + ' must be an argv list')
            version = command(path, argv + (['version'] if name == 'markdownlint' else ['--version']), repo)
            commands.append(version)
            row['version_log'] = version['log']
            row['version'] = read_log(version).strip()
            if version['exit_code'] or not row['version']:
                raise ValueError('lint tool unavailable or invalid version: ' + name)
            verify_version(task, name, row['version'])
            if name == 'cpplint':
                item = command(path, argv + ['--filter=' + CPP_FILTER, '--quiet', '--linelength=120', *selected], repo)
                commands.append(item)
                text = read_log(item)
                findings = []
                for line in text.splitlines():
                    match = re.match(r'(.+?):(\d+):\s*(.*?)\s+\[([^\]]+)\] \[\d+\]$', line)
                    if match:
                        findings.append({'path': match[1], 'line': int(match[2]),
                                        'message': match[3], 'symbol': match[4]})
                config = operator_config.repo_file(task, 'cpplint_filters')
                configs.append(config)
                active, filtered = filter_messages(findings, check_filters(
                    (repo / config).read_text(encoding="utf-8"), parse_filters), repo, set())
                row.update(findings=active, filtered=filtered)
                row['status'] = 'passed' if not active and (
                    item['exit_code'] == 0 or (
                        item['exit_code'] == 1 and findings)) else 'failed'
            elif name == 'cppcheck':
                item = command(path, argv + ['--force', '--enable=style', '--xml',
                               '--xml-version=2', '--inline-suppr', *selected], repo)
                commands.append(item)
                text = read_log(item)
                xml = text[text.index('<?xml'):text.rindex('</results>') + len('</results>')]
                errors = ET.fromstring(xml).findall('.//error')
                findings = []
                for error in errors:
                    locations = error.findall('location')
                    for location in locations or [{}]:
                        findings.append({'path': location.get('file', ''), 'line': location.get('line', 0),
                                         'message': error.get('msg'), 'symbol': error.get('id')})
                config = operator_config.repo_file(task, 'cppcheck_filters')
                configs.append(config)
                active, filtered = filter_messages(findings, check_filters(
                    (repo / config).read_text(encoding="utf-8"), parse_filters), repo, set())
                row.update(findings=active, filtered=filtered)
                row['status'] = 'passed' if item['exit_code'] == 0 and not active else 'failed'
            elif name == 'lizard':
                config = operator_config.repo_file(task, 'whitelizard')
                configs.append(config)
                with tempfile.TemporaryDirectory() as temporary:
                    whitelist = Path(temporary) / 'whitelizard.txt'
                    whitelist.write_text(lizard_whitelist(repo, task), encoding='utf-8')
                    item = command(path, argv + ['-l', 'cpp', '-l', 'python', '-l', 'java',
                                                 '-C', str(LIZARD_CCN), '-L', str(LIZARD_NLOC),
                                                 '-W', str(whitelist), '-w', *selected], repo)
                commands.append(item)
                findings = lizard_findings(read_log(item))
                row.update(findings=findings, filtered=[])
                row['status'] = 'passed' if item['exit_code'] == 0 and not findings else 'failed'
            elif name == 'cmakelint':
                item = command(path, argv + ['--filter=' + CMAKE_FILTER, '--spaces=2',
                               '--linelength=120', '--quiet', *selected], repo)
                commands.append(item)
                row['status'] = 'passed' if item['exit_code'] == 0 else 'failed'
            else:
                config = operator_config.repo_file(task, 'markdown_rules')
                configs.append(config)
                item = command(path, argv + markdown_args((repo / config).read_text(encoding="utf-8")) + \
                               ['scan', *selected], repo)
                commands.append(item)
                row['engine'] = 'pymarkdown; local MD rule translation, not the CI Ruby engine'
                row['status'] = 'passed' if item['exit_code'] == 0 else 'failed'
            row['log'] = item['log']
        except (ValueError, OSError, ET.ParseError, subprocess.CalledProcessError) as exc:
            row['error'] = str(exc)
    return {'lint_gate_version': VERSION, 'lint_policy_sha256': policy_hash(),
            'lint_settings_sha256': settings_hash(task), 'local_checks': checks}, commands, configs
