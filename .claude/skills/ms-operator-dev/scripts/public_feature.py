"""Explicit evidence and publication route for an authorized public component.

This is deliberately separate from the operator task protocol. It has no PTA,
ATK, scheduler-stage or runtime-installation shortcuts.
"""
import argparse
import ast
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid
from xml.etree import ElementTree

from evidence_io import digest
import lint_gates
from lint_gates import _test_nodes as python_tests
import operator_config

CATEGORIES = ('build', 'lint', 'tooling', 'pynative', 'graph', 'kbk')
REFERENCE = ('graph', 'kbk')
TEMPLATE = '.gitcode/PULL_REQUEST_TEMPLATE.zh-CN.md'


def require(value, message):
    """Reject incomplete or inconsistent evidence with a concise reason."""
    if not value:
        raise ValueError(message)


def tool():
    """Load the existing operator helpers without an import cycle."""
    import operator_task
    return operator_task


def fingerprint(value):
    """Hash a canonical JSON representation of evidence or materials."""
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def load(path):
    """Load only explicitly typed public-component records."""
    path = Path(path).resolve()
    task = json.loads(path.read_text(encoding='utf-8'))
    require(task.get('schema_version') == 1 and task.get('kind') == 'public_feature',
            'explicit public_feature record required')
    return path, task


def text(value):
    """Recognize a nonempty descriptive string."""
    return isinstance(value, str) and bool(value.strip())


def relative(name):
    """Reject absolute paths and traversal in declared repository scope."""
    require(text(name) and not Path(name).is_absolute() and '..' not in Path(name).parts,
            'repository paths must be relative and cannot contain ..')
    return name


def source(repo):
    """Record every tracked file's Git content hash, including modes and symlinks."""
    repo = str(Path(repo).resolve())
    snap = tool().snapshot(repo)
    require(not snap['tracked_dirty'], 'commit source changes before collecting evidence')
    require(not tool().git(repo, 'ls-files', '--others', '--exclude-standard'),
            'untracked source files cannot enter public build/test evidence')
    raw = tool().git(repo, 'ls-tree', '-rz', '--full-tree', 'HEAD')
    files = {}
    submodules = {}
    for row in raw.split('\0'):
        if row:
            metadata, name = row.split('\t', 1)
            mode, kind, oid = metadata.split()
            require(kind in ('blob', 'commit'), 'unsupported tracked source kind')
            files[name] = {'mode': mode, 'git_blob' if kind == 'blob' else 'git_commit': oid}
            if kind == 'commit':
                checkout = Path(repo) / name
                if (checkout / '.git').exists():
                    nested = source(checkout)
                    require(nested['commit'] == oid, 'submodule checkout differs from the recorded commit')
                    submodules[name] = nested
                else:
                    submodules[name] = {'initialized': False, 'git_commit': oid}
    return dict(snap, repo=repo, files=files, submodules=submodules)


def execution_plan(spec):
    """Disclosure edits require review/rerender, not another unchanged test run."""
    excluded = ('runs', 'scenarios', 'assertions', 'skip_reason', 'not_run_reason', 'before_not_run_reason')
    return {key: value for key, value in spec.items() if key not in excluded}


def regression_base(task):
    """Choose the verified public PR head or the fixed target baseline."""
    return task.get('public_history', {}).get('head', task['base_commit'])


def changed(task):
    """Read the complete PR file scope including both sides of renames."""
    return tool().files_changed(task)


def init(args):
    """Initialize an isolated public-component record with a fixed source baseline."""
    settings, config_source = operator_config.load(getattr(args, 'config', None))
    repo = str(Path(args.repo).resolve())
    require(Path(tool().git(repo, 'rev-parse', '--show-toplevel')).resolve() == Path(repo),
            '--repo must be a repository root')
    directory = Path(args.directory).resolve()
    require(not directory.is_relative_to(Path(repo)), 'keep public evidence outside the worktree')
    require(not (directory / 'task.json').exists(), 'task already exists')
    directory.mkdir(parents=True, exist_ok=True)
    task = {'schema_version': 1, 'kind': 'public_feature', 'name': args.name,
            # The existing Feature Issue transport searches by title only.
            'operator': args.name, 'mode': 'new', 'repo': repo,
            'base_ref': args.base, 'base_commit': tool().git(repo, 'rev-parse', args.base + '^{commit}'),
            'target_repo': args.target_repo, 'target_branch': args.target_branch,
            'scope': {}, 'component': args.component,
            'pr_kind': getattr(args, 'pr_kind', 'feature'), 'build_not_applicable': '',
            'materials': {'background': '', 'problem': '', 'affected_cases': [],
                          'solution': '', 'dependencies_and_limits': '',
                          'environment': '', 'build_source': '', 'uncovered': ''},
            'pynative': {'applicable': args.component == 'runtime', 'reason': ''},
            'integration_policy': {'allowed_paths': {}},
            'tests': {},
            'delivery': {'issue': '', 'pr': '', 'pr_title': '',
                         'issue_body': 'issue.md', 'pr_body': 'pr.md'},
            'publication_authorized': False}
    operator_config.bind(task, settings, config_source)
    tool().save(directory / 'task.json', task)
    print(directory / 'task.json')
    return 0


def validate_plan(task):
    """Check exact scope, regression identities and required evidence categories."""
    require(task.get('component') in ('runtime', 'build', 'tooling', 'test'), 'invalid public component')
    require(task.get('pr_kind') in ('bug', 'feature', 'refactor'), 'choose actual public PR kind')
    require(task.get('scope') and all(text(v) for v in task['scope'].values()), 'declare exact scope and reasons')
    for name in task['scope']:
        relative(name)
    require(set(changed(task)) == set(task['scope']), 'public scope must equal the complete PR diff')
    material = task['materials']
    for key in ('background', 'problem', 'solution', 'dependencies_and_limits',
                'environment', 'build_source', 'uncovered'):
        require(text(material.get(key)), 'fill public materials.' + key)
    require(material.get('affected_cases') and all(
        isinstance(row, dict) and all(text(row.get(k)) for k in ('case', 'condition', 'problem'))
        for row in material['affected_cases']), 'affected cases need case, condition and actual problem')
    native = task['pynative']
    require(isinstance(native.get('applicable'), bool), 'pynative.applicable must be explicit')
    require(native['applicable'] or (task['component'] != 'runtime' and text(native.get('reason'))),
            'runtime changes require PyNative; non-runtime exclusions need a specific reason')
    tests = task['tests']
    require(isinstance(tests, dict) and tests, 'declare real public tests')
    committed_files = source(task['repo'])['files']
    for name, spec in tests.items():
        require(re.fullmatch(r'[A-Za-z0-9_-]+', name), 'test ID must be a simple filename component')
        require(spec.get('category') in CATEGORIES and spec.get('role') in ('existing', 'new', 'reference'),
                'test needs category and role')
        require((spec['category'] in REFERENCE) == (spec['role'] == 'reference'),
                'Graph/KBK are separate reference results only')
        require(text(spec.get('scenarios')) and text(spec.get('assertions')), 'test needs scenarios and assertions')
        require(isinstance(spec.get('paths'), list) and spec['paths'], 'test needs actual test/input paths')
        for name in spec['paths']:
            relative(name)
            file = Path(task['repo']) / name
            require(file.is_file() and not file.is_symlink(), 'test path must be a tracked regular file')
            require(name in committed_files, 'test path is not committed')
        if spec['role'] == 'new':
            require(set(spec['paths']) <= set(changed(task)), 'new regressions must actually enter this PR')
            require(new_tests(task, spec), 'new regression needs a changed normal Python test definition and assertion')
        elif spec['role'] == 'existing' and spec['category'] in ('tooling', 'pynative'):
            require(existing_tests(task, spec), 'existing regression needs a real test definition in the fixed base')
        if spec['category'] == 'lint':
            require(set(spec.get('scope_paths', [])) == set(changed(task)),
                    'lint must assess the entire PR file collection')
    for category in ('build', 'lint'):
        if category == 'build' and text(task.get('build_not_applicable')):
            require(task['component'] != 'runtime', 'runtime changes need actual build evidence')
            continue
        require(any(spec['category'] == category for spec in tests.values()), 'missing ' + category + ' evidence plan')
    primary = 'pynative' if native['applicable'] else 'tooling'
    for role in ('existing', 'new'):
        require(any(spec['category'] == primary and spec['role'] == role for spec in tests.values()),
                'require ' + role + ' ' + primary + ' regression; reference modes cannot replace it')
    for name, reason in task.get('integration_policy', {}).get('allowed_paths', {}).items():
        relative(name)
        require(text(reason), 'integration increments need per-path reasons')


def parse_results(path):
    """Read original cases; do not turn a process exit code into passing tests."""
    path = Path(path)
    cases = []
    loaded_artifacts = {}
    producer = None
    duplicates = []
    modes = None
    if path.suffix.lower() == '.xml':
        root = ElementTree.parse(path).getroot()
        loaded_artifacts = {node.get('name').removeprefix('loaded_artifact:'): node.get('value')
                            for node in root.iter('property') if node.get('name', '').startswith('loaded_artifact:')}
        for node in root.iter('testcase'):
            status = ('failed' if node.find('failure') is not None or node.find('error') is not None
                      else 'skipped' if node.find('skipped') is not None
                      else 'not_run' if node.get('status') in ('notrun', 'not_run', 'disabled') else 'passed')
            cases.append({'id': node.get('classname', '') + '::' + node.get('name', ''), 'status': status})
        # Collection errors may appear outside testcase elements.
        require(max((int(node.get('errors', '0')) + int(node.get('failures', '0')) for node in root.iter()), default=0)
                <= sum(c['status'] == 'failed' for c in cases),
                'JUnit contains unrepresented collection/suite failures')
        require(max((int(node.get('tests', '0')) for node in root.iter()), default=0) <= len(cases),
                'JUnit case list is incomplete')
        require(max((int(node.get('skipped', '0')) for node in root.iter()), default=0)
                <= sum(c['status'] == 'skipped' for c in cases), 'JUnit skip list is incomplete')
    else:
        result = json.loads(path.read_text(encoding='utf-8'))
        require(result.get('schema') == 1 and isinstance(result.get('cases'), list),
                'structured report must contain schema=1 and original cases[]')
        cases = result['cases']
        loaded_artifacts = result.get('loaded_artifacts', {})
        producer = result.get('producer_sha256')
        duplicates = result.get('duplicate_selections', [])
        modes = result.get('execution_modes')
    require(cases and all(isinstance(c, dict) and text(c.get('id')) and
                         c.get('status') in ('passed', 'failed', 'skipped', 'not_run') for c in cases),
            'report has no valid original cases')
    require(len({c['id'] for c in cases}) == len(cases), 'duplicate case IDs in result report')
    require(isinstance(loaded_artifacts, dict) and all(Path(name).is_absolute() and
            isinstance(value, str) and re.fullmatch(r'[a-f0-9]{64}', value)
            for name, value in loaded_artifacts.items()),
            'loaded artifacts must map actual absolute module paths to SHA256')
    counts = {key: sum(c['status'] == key for c in cases) for key in ('passed', 'failed', 'skipped', 'not_run')}
    return {'counts': counts, 'cases_sha256': fingerprint(cases), 'case_ids': sorted(c['id'] for c in cases),
            'passed_case_ids': sorted(c['id'] for c in cases if c['status'] == 'passed'),
            'loaded_artifacts': loaded_artifacts, 'producer_sha256': producer,
            'case_sources': {c['id']: c.get('source_file', '') for c in cases},
            'duplicate_selections': duplicates, 'execution_modes': modes}


def new_tests(task, spec):
    """A changed production file or unchanged test file is not a new regression."""
    found = {}
    for name in spec['paths']:
        if Path(name).suffix != '.py':
            continue
        current = python_tests(ast.parse((Path(task['repo']) / name).read_text(encoding="utf-8")))
        previous = subprocess.run(['git', '-C', task['repo'], 'show', regression_base(task) + ':' + name],
                                  capture_output=True, text=True, check=False)
        old = python_tests(ast.parse(previous.stdout)) if previous.returncode == 0 else {}
        for identity, (node, _) in current.items():
            def executable(value):
                """Normalize a test body without its descriptive docstring."""
                clone = ast.parse(ast.unparse(value)).body[0]
                if ast.get_docstring(clone):
                    clone.body = clone.body[1:]
                return ast.dump(clone, include_attributes=False)
            if identity in old and executable(node) == executable(old[identity][0]):
                continue
            asserted = any(isinstance(child, ast.Assert) or
                           (isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) and
                            (child.func.attr.startswith('assert') or child.func.attr == 'raises'))
                           for child in ast.walk(node))
            if asserted:
                found.setdefault(name, []).append(identity)
    return found


def existing_tests(task, spec):
    """Read genuine existing test identities from the verified baseline."""
    found = {}
    for name in spec['paths']:
        if Path(name).suffix != '.py':
            continue
        previous = subprocess.run(['git', '-C', task['repo'], 'show', regression_base(task) + ':' + name],
                                  capture_output=True, text=True, check=False)
        if previous.returncode == 0:
            tests = python_tests(ast.parse(previous.stdout))
            if tests:
                found[name] = list(tests)
    return found


def verify_test_selection(task, spec, command, parsed, phase):
    """Bind framework callbacks and actual test files to the declared regressions."""
    if spec['role'] != 'new' and not (spec['role'] == 'existing' and spec['category'] in ('tooling', 'pynative')):
        return
    definitions = new_tests(task, spec) if spec['role'] == 'new' else existing_tests(task, spec)
    require(definitions, 'regression has no real declared test definitions')
    runner = Path(__file__).with_name('public_test_runner.py').resolve()
    require(len(command['argv']) > 1 and Path(command['argv'][1]).resolve() == runner and
            command['input_hashes'].get(str(runner)) == digest(runner) and parsed['producer_sha256'] == digest(runner),
            'regression results must come from the owned Python framework result hooks')
    for name, identities in definitions.items():
        file = (Path(task['repo']) / name).resolve()
        candidates = parsed['passed_case_ids'] if phase == 'after' else parsed['case_ids']
        candidates = [case for case in candidates if parsed['case_sources'].get(case) and
                      Path(parsed['case_sources'][case]).is_file() and
                      digest(parsed['case_sources'][case]) == digest(file)]
        matches = [any(re.search(r'(?:^|[.:/])' + re.escape(identity.replace('.', '::')) + r'(?:$|\[)', case)
                       or re.search(r'(?:^|[.:/])' + re.escape(identity) + r'(?:$|\[)', case) for case in candidates)
                   for identity in identities]
        require(all(matches) if spec['role'] == 'new' else any(matches),
                'original case IDs do not cover the declared test definition: ' + name)


def projection(task, public, integration, phase):
    """Exact production content by default, regardless of commit/cherry-pick history.

    New PR regression inputs can live in the public checkout. Other differences
    require explicit per-file reasons and the public patch must still reverse
    apply: unrelated implementations cannot borrow passing integration tests.
    """
    if phase == 'before':
        require(integration['commit'] == regression_base(task),
                'before evidence must use the fixed regression baseline revision')
        return None
    if public['tree'] == integration['tree']:
        return None
    delta = sorted(name for name in set(public['files']) | set(integration['files'])
                   if public['files'].get(name) != integration['files'].get(name))
    test_paths = set(p for spec in task['tests'].values() if spec['role'] == 'new' for p in spec['paths'])
    omitted_tests = {name for name in delta if name in test_paths and name not in integration['files']}
    allowed = task.get('integration_policy', {}).get('allowed_paths', {})
    require(set(delta) - omitted_tests <= set(allowed),
            'integration contains undeclared source differences: ' + str(sorted(set(delta) - omitted_tests)))
    production_changes = sorted(set(changed(task)) - test_paths)
    if production_changes and set(delta) - omitted_tests:
        patch = subprocess.run(['git', '-C', public['repo'], 'diff', '--binary', '--full-index', '-U0',
                                task['base_commit'], public['commit'], '--', *production_changes],
                               capture_output=True, check=True).stdout
        result = subprocess.run(['git', '-C', integration['repo'], 'apply', '--reverse', '--check',
                                 '--unidiff-zero', '--whitespace=nowarn', '-'],
                                input=patch, capture_output=True, check=False)
        require(result.returncode == 0, 'integration does not retain the actual public production patch')
    parts = []
    for name in delta:
        require(public['files'].get(name, {}).get('mode') != '160000' and
                integration['files'].get(name, {}).get('mode') != '160000',
                'integration submodule revision differences need separate source validation')
        left = str(Path(public['repo']) / name) if name in public['files'] else '/dev/null'
        right = str(Path(integration['repo']) / name) if name in integration['files'] else '/dev/null'
        result = subprocess.run(['git', 'diff', '--no-index', '--no-ext-diff', '--binary', '--full-index',
                                 '--', left, right], capture_output=True, check=False)
        require(result.returncode in (0, 1), 'cannot freeze actual integration file diff')
        parts.append(result.stdout)
    raw = b''.join(parts)
    require(raw, 'integration difference could not be frozen')
    return {'paths': delta, 'reasons': {name: allowed[name] for name in delta if name not in omitted_tests},
            'omitted_public_test_inputs': sorted(omitted_tests),
            'diff_sha256': hashlib.sha256(raw).hexdigest(), 'diff': raw}


def run(args):
    """Execute a tool or owned Python runner and retain its original evidence."""
    path, task = load(args.task)
    validate_plan(task)
    require(args.test in task['tests'], 'unknown public test ID')
    require(task['tests'][args.test]['category'] != 'lint',
            'use public lint; ordinary PASS reports cannot prove lint coverage')
    public = source(task['repo'])
    integration = source(args.source_repo or task['repo'])
    delta = projection(task, public, integration, args.phase)
    cwd = Path(args.cwd or integration['repo']).resolve()
    require(cwd.is_relative_to(Path(integration['repo'])), 'test cwd must be within the declared source checkout')
    result = Path(args.result).resolve()
    require(not result.exists(), 'use a fresh result path; stale pre-existing reports cannot prove execution')
    require(not result.is_relative_to(Path(task['repo'])) and
            not result.is_relative_to(Path(integration['repo'])), 'write raw reports outside source worktrees')
    inputs = {}
    for name in args.input:
        file = Path(name).resolve()
        require(file.is_file(), 'missing run input: ' + str(file))
        inputs[str(file)] = digest(file)
    # Freeze test definitions even when the pre-change checkout does not contain them.
    for name in task['tests'][args.test]['paths']:
        file = Path(task['repo']) / name
        inputs[str(file)] = digest(file)
    argv = args.command[1:] if args.command[:1] == ['--'] else args.command
    requested = list(argv)
    spec = task['tests'][args.test]
    if spec['role'] == 'new' or (spec['role'] == 'existing' and spec['category'] in ('tooling', 'pynative')):
        require(len(argv) >= 3 and argv[1:3] in (['-m', 'unittest'], ['-m', 'pytest']),
                'primary regressions require python -m unittest/pytest; '
                'inline or custom result generators are rejected')
        require(result.suffix.lower() == '.json', 'owned Python result hooks require a fresh JSON result path')
        observed = []
        if spec['category'] == 'pynative':
            observed += ['--observe-pynative']
            for build in task['tests'].values():
                if build['category'] == 'build' and build.get('runs', {}).get('after'):
                    built = json.loads(Path(build['runs']['after']).read_text(encoding="utf-8"))
                    for name in built.get('artifacts', {}):
                        observed += ['--observe-artifact', name]
        argv = [argv[0], str(Path(__file__).with_name('public_test_runner.py').resolve()),
                '--framework', argv[2], '--result', str(result), *observed, '--', *argv[3:]]
    item = tool().command(path, argv, str(cwd))
    item['cwd'] = str(cwd)
    item['requested_argv'] = requested
    require(source(task['repo']) == public and source(integration['repo']) == integration,
            'source changed during execution')
    require(all(Path(name).is_file() and digest(name) == value for name, value in inputs.items()),
            'test inputs changed during execution')
    run_id = uuid.uuid4().hex
    details = {'public': public, 'integration': integration, 'projection': None}
    if delta:
        file = path.parent / 'runs' / (run_id + '.integration.diff')
        file.write_bytes(delta.pop('diff'))
        details['projection'] = dict(delta, path=str(file))
    item['input_hashes'].update(inputs)
    report = {'path': str(result), 'sha256': digest(result)} if result.is_file() else None
    artifacts = {str(Path(name).resolve()): digest(Path(name).resolve()) for name in getattr(args, 'artifact', [])}
    record = {'schema': 1, 'kind': 'public_feature', 'test': args.test, 'phase': args.phase,
              'plan_sha256': fingerprint(execution_plan(task['tests'][args.test])),
              'source': details, 'command': item, 'result': report,
              'artifacts': artifacts,
              'created_at': time.time()}
    # Keep failed, skipped and missing-report runs too; never overwrite the raw log.
    file = path.parent / 'runs' / (run_id + '.public.json')
    tool().save(file, record)
    task['tests'][args.test].setdefault('runs', {})[args.phase] = str(file)
    tool().save(path, task)
    print(file)
    return item['exit_code'] if item['exit_code'] >= 0 else 1


def verify_run(path, task, name, phase, public):
    """Validate source, inputs, raw outcomes and effective regression coverage."""
    spec = task['tests'][name]
    ref = spec.get('runs', {}).get(phase)
    require(ref, 'test has not run: ' + name + '/' + phase)
    receipt = Path(ref)
    require(receipt.resolve().is_relative_to(path.parent / 'runs') and receipt.is_file(), 'invalid run receipt path')
    record = json.loads(receipt.read_text(encoding='utf-8'))
    require(record.get('schema') == 1 and record.get('kind') == 'public_feature' and
            record.get('test') == name and record.get('phase') == phase, 'wrong public run receipt')
    require(record.get('plan_sha256') == fingerprint(execution_plan(spec)),
            'test plan changed since execution: ' + name)
    details = record['source']
    require(details['public'] == public, 'test evidence belongs to a different final public source')
    integration = details['integration']
    require(source(integration['repo']) == integration, 'integration/baseline source changed after execution')
    delta = projection(task, public, integration, phase)
    if delta:
        frozen = details.get('projection') or {}
        require({k: v for k, v in frozen.items() if k != 'path'} ==
                {k: v for k, v in delta.items() if k != 'diff'}, 'integration policy/delta changed since execution')
        require(Path(frozen.get('path', '')).is_file() and digest(frozen['path']) == delta['diff_sha256'],
                'frozen integration diff is missing or changed')
    else:
        require(details.get('projection') is None, 'unexpected integration projection')
    command = record['command']
    log = (path.parent / command['log']).resolve()
    require(log.is_relative_to(path.parent / 'runs') and log.is_file() and digest(log) == command['log_sha256'],
            'raw command log is missing or changed')
    import evidence_reuse
    evidence_reuse.verify_inputs(command['input_hashes'])
    result = record.get('result') or {}
    report = Path(result.get('path', ''))
    require(report.is_file() and digest(report) == result.get('sha256'), 'original result report missing or changed')
    parsed = parse_results(report)
    verify_test_selection(task, spec, command, parsed, phase)
    if spec['category'] == 'pynative':
        modes = parsed.get('execution_modes') or {}
        expected = modes.get('pynative_mode')
        require(isinstance(expected, int) and not isinstance(expected, bool) and
                Path(modes.get('source_file', '')).is_file() and
                digest(modes['source_file']) == modes.get('source_sha256') and text(modes.get('version')),
                'PyNative requires observed MindSpore mode and actual module source/version')
        require(all(modes.get('cases', {}).get(case) and all(value == expected for value in modes['cases'][case])
                    for case in parsed['passed_case_ids']),
                'Graph or unobserved execution cannot count as PyNative regression')
    counts = parsed['counts']
    if phase == 'after' and spec['category'] not in REFERENCE:
        require(command['exit_code'] == 0 and counts['passed'] > 0 and not counts['failed'] and not counts['not_run'],
                'required regression failed, not run, or has no effective checks: ' + name)
        require(not counts['skipped'] or text(spec.get('skip_reason')), 'skips require an explicit disclosure: ' + name)
    parsed.update(receipt=str(receipt), receipt_sha256=digest(receipt),
                  report=str(report), report_sha256=digest(report),
                  exit_code=command['exit_code'],
                  source_commit=integration['commit'], source_tree=integration['tree'],
                  integration_checkout=integration['repo'] != public['repo'],
                  integration_delta=details.get('projection'))
    parsed['artifacts'] = record.get('artifacts', {})
    evidence_reuse.verify_inputs(parsed['artifacts'])
    evidence_reuse.verify_inputs(parsed['loaded_artifacts'])
    return parsed


def evidence(path, task):
    """Collect current validated facts without rerunning tests."""
    validate_plan(task)
    verify_history(path, task)
    public = source(task['repo'])
    require(tool().git(task['repo'], 'merge-base', task['base_commit'], 'HEAD') == task['base_commit'],
            'public base must be an ancestor')
    tests = {}
    for name, spec in task['tests'].items():
        if spec['category'] == 'lint':
            record = tool().validate_receipt(path, task, 'lint', public)
            validate_lint_coverage(path, task, record)
            count = len(record['details']['python_files']) + len(record['details']['cpp_files']) + sum(
                row['status'] == 'passed' for row in record['details']['local_checks'].values())
            tests[name] = {'after': {'counts': {'passed': count, 'failed': 0, 'skipped': 0, 'not_run': 0},
                                     'exit_code': 0, 'source_commit': public['commit'], 'source_tree': public['tree'],
                                     'receipt_sha256': fingerprint(record)}}
            continue
        result = {}
        phases = ('before', 'after') if spec['role'] == 'new' else ('after',)
        for phase in phases:
            if not spec.get('runs', {}).get(phase) and (spec['category'] in REFERENCE or phase == 'before'):
                reason = spec.get('before_not_run_reason') if phase == 'before' else spec.get('not_run_reason')
                require(text(reason), 'unexecuted test needs an explicit reason: ' + name + '/' + phase)
                result[phase] = {'not_run_reason': reason}
            else:
                result[phase] = verify_run(path, task, name, phase, public)
        if spec['role'] == 'new' and 'case_ids' in result['before']:
            require(result['before']['case_ids'] == result['after']['case_ids'],
                    'before/after regression case IDs differ; use the same original test inputs')
        tests[name] = result
    if task['component'] == 'runtime' and any(Path(name).suffix in lint_gates.CXX for name in changed(task)):
        artifacts = {}
        for name, spec in task['tests'].items():
            if spec['category'] == 'build':
                artifacts.update(tests[name]['after'].get('artifacts', {}))
        require(artifacts, 'runtime C/C++ changes need actual built artifacts with SHA256')
        require(all(re.search(r'(?:\.so(?:\.\d+)*|\.pyd|\.dll|\.dylib)$', name) for name in artifacts),
                'runtime C/C++ outputs must identify the actual built shared libraries')
        for name, spec in task['tests'].items():
            if spec['category'] == 'pynative':
                loaded = tests[name]['after'].get('loaded_artifacts', {})
                require(all(loaded.get(file) == value for file, value in artifacts.items()),
                        'PyNative original report must identify the actual loaded build artifacts')
    return {'public': public, 'tests': tests}


def validate_lint_coverage(path, task, record):
    """Also bind Python/formatter coverage to actual argv and original output."""
    py = record['details']['python_files']
    scans = [item for item in record['commands'] if '--output-format=json' in item['argv']]
    if py:
        require(len(scans) == 1 and all(name in scans[0]['argv'] for name in py),
                'actual Python lint execution does not cover all changed files')
        messages = json.loads((path.parent / scans[0]['log']).read_text(encoding="utf-8"))
        skill = operator_config.find_skill(task['repo'], 'ms-pylint-fix', task.get('skill_locations', {}).get('pylint'))
        excluded = operator_config.pylint_exclusions(task, Path(task['repo']) / skill)
        filters = tool().parse_filters(
            (Path(task['repo']) / operator_config.repo_file(task, 'pylint_filters')).read_text(encoding="utf-8"))
        active, filtered = tool().pylint_findings(messages, filters, task['repo'], excluded)
        require(not active and active == record['details'].get('active_pylint') and
                filtered == record['details'].get('filtered_pylint'), 'raw Python lint findings differ')
    for name in record['details']['cpp_files']:
        scans = [item for item in record['commands'] if item['argv'][-2:] == ['--style=file', name]]
        require(len(scans) == 1 and (path.parent / scans[0]['log']).read_bytes() ==
                (Path(task['repo']) / name).read_bytes(),
                'actual formatter coverage/output differs')


def material_binding(path, task):
    # Exclude only transport output and review itself. Authorization, source,
    # scope, test plan, inputs, original reports and all integration deltas bind.
    """Bind final source, evidence and template inputs to independent review."""
    fields = {key: value for key, value in task.items() if key not in ('delivery', 'code_review')}
    fields['delivery'] = {key: task['delivery'].get(key) for key in
                          ('issue', 'pr_title', 'issue_body', 'pr_body', 'expected_pr_head')}
    issue_file = path.parent / task['delivery']['issue_body']
    require(issue_file.is_file(), 'prepare the official Feature Issue draft before independent review')
    return fingerprint({'task': fields, 'evidence': evidence(path, task), 'issue_sha256': digest(issue_file),
                        'generator_sha256': digest(__file__), 'template': template(task)})


def record_review(args):
    """Attach an independent report to the exact current public-component materials."""
    path, task = load(args.task)
    require(text(args.developer) and text(args.reviewer) and args.developer.strip() != args.reviewer.strip(),
            'actual independent reviewer must differ from developer')
    require(args.verdict != 'passed' or not args.unresolved, 'passed review cannot have unresolved findings')
    report = Path(args.report).resolve()
    require(report.is_file() and report.read_text(encoding='utf-8').strip(), 'independent report missing')
    task['code_review'] = {'status': args.verdict, 'developer': args.developer.strip(),
                           'reviewer': args.reviewer.strip(), 'unresolved': args.unresolved,
                           'binding': material_binding(path, task),
                           'report': {'path': str(report), 'sha256': digest(report)}}
    tool().save(path, task)
    return 0


def validate_review(path, task):
    """Reject missing, unresolved or stale independent review records."""
    review = task.get('code_review', {})
    require(review.get('status') == 'passed' and not review.get('unresolved') and
            text(review.get('developer')) and text(review.get('reviewer')) and
            review['developer'] != review['reviewer'], 'independent public feature review missing/unresolved')
    report = review.get('report', {})
    require(Path(report.get('path', '')).is_file() and digest(report['path']) == report.get('sha256'),
            'independent review report changed')
    require(review.get('binding') == material_binding(path, task),
            'independent public review is stale: code, evidence, integration diff or materials changed')


def template(task):
    """Read the configured official headings and checklist at the fixed revision."""
    filename = operator_config.template_file(task, 'pr_template', TEMPLATE)
    raw = tool().git(task['repo'], 'show', task['base_commit'] + ':' + filename)
    clean = re.sub(r'<!--.*?-->', '', raw, flags=re.S).strip()
    headers = re.findall(r'^\*\*[^\n]+', clean, re.M)
    require(len(headers) == 5 and 'Self-checklist' in headers[-1], 'unsupported official PR template')
    checklist = re.findall(r'^- \[[ xX]\].*$', clean, re.M)
    require(checklist, 'official Self-checklist missing')
    return {'source': filename, 'revision': task['base_commit'], 'sha256': fingerprint(raw),
            'headers': headers, 'checklist': checklist}


def count_line(result):
    """Describe original outcomes without folding skips or reference modes into passes."""
    if 'not_run_reason' in result:
        return '未运行（未验证）：' + result['not_run_reason']
    c = result['counts']
    line = '通过 {passed} / 失败 {failed} / skip {skipped} / 未运行 {not_run}（退出码 '.format(
        **c) + str(result['exit_code']) + '）'
    if result.get('duplicate_selections'):
        line += '；重复选择 ' + str(len(result['duplicate_selections'])) + ' 项已在执行前去重。'
    return line


def body(path, task):
    """Fill official PR sections from validated public-component materials."""
    facts = evidence(path, task)
    official = template(task)
    m = task['materials']
    rows = ['### 背景', m['background'], '', '### 当前问题与影响', m['problem'], '',
            '| 接口/用例 | 触发条件 | 当前问题 |', '|---|---|---|']
    for row in m['affected_cases']:
        rows.append('| ' + ' | '.join(row[k].replace('|', '\\|').replace('\n', ' ')
                    for k in ('case', 'condition', 'problem')) + ' |')
    rows += ['', '### 解决方案', m['solution'], '', '依赖与剩余限制：' + m['dependencies_and_limits']]
    tests = ['### 环境与版本/构建来源', m['environment'], '', m['build_source'], '',
             '公共 PR 源码：`' + facts['public']['commit'] + '`；tree：`' + facts['public']['tree'] + '`。']
    if not task['pynative']['applicable']:
        tests += ['', 'PyNative 不适用：' + task['pynative']['reason']]
    if text(task.get('build_not_applicable')):
        tests += ['', '独立构建不适用：' + task['build_not_applicable']]
    for role, heading in (('existing', '### 已有相关用例回归'), ('new', '### 新增回归随本 PR 提交'),
                          ('reference', '### 图模式参考（不替代 PyNative，不计入其通过率）')):
        tests += ['', heading]
        entries = [(name, spec) for name, spec in task['tests'].items() if spec['role'] == role]
        if not entries:
            tests.append('未运行；本次计划未要求图模式验证。')
        for name, spec in entries:
            paths = spec.get('scope_paths', spec['paths']) if spec['category'] == 'lint' else spec['paths']
            tests += ['', '- ' + name + '（' + spec['category'] + '）：' + ', '.join('`' + p + '`' for p in paths),
                      '  场景：' + spec['scenarios'], '  关键断言：' + spec['assertions']]
            for phase, result in facts['tests'][name].items():
                tests.append('  ' + ('修改前' if phase == 'before' else '修改后') + '：' + count_line(result))
                if 'source_commit' in result:
                    tests.append('  实测源码：`' + result['source_commit'] + '`；tree：`' + result['source_tree'] + '`。')
                if result.get('execution_modes'):
                    observed = result['execution_modes']
                    tests.append('  实测 MindSpore：' + observed['version'] + '；来源 `' + \
                                 observed['source_file'] + '`；已观察 PyNative 模式与上下文切换。')
                if result.get('integration_delta'):
                    delta = result['integration_delta']
                    tests += ['  此结果来自业务集成分支，不表示公共分支独立构建通过。',
                              '  已冻结并独立复核增量：' + ', '.join(delta['paths']) +
                              '；diff SHA256：`' + delta['diff_sha256'] + '`。']
                elif phase == 'after' and result.get('integration_checkout'):
                    tests.append('  在独立检出目录验证；逐文件生产源码等价，不宣称公共分支整树独立构建。')
            if spec.get('skip_reason'):
                tests.append('  skip 原因：' + spec['skip_reason'])
    tests += ['', '### 结果与未覆盖范围', m['uncovered'], '',
              '以上逐来源保留失败、skip 与未运行；图模式参考结果不并入 PyNative。']
    # Preserve exact official checklist wording; review records are not maintainer/API approvals.
    checklist = [re.sub(r'^- \[[ xX]\]', '- [ ]', line) for line in official['checklist']]
    sections = ['/kind ' + task['pr_kind'], '\n'.join(rows), 'Fixes #' + str(task['delivery']['issue']),
                '\n'.join(tests), '\n'.join(checklist)]
    return '\n\n----\n\n'.join(h + '\n\n' + s for h, s in zip(official['headers'], sections)) + '\n'


def render(args):
    """Generate and bind the reviewed PR draft, archiving explicitly reconciled edits."""
    path, task = load(args.task)
    require(re.fullmatch(r'[A-Za-z0-9_-]+', str(task['delivery']['issue'])),
            'create/verify Feature Issue before rendering')
    validate_review(path, task)
    rendered = body(path, task)
    output = path.parent / task['delivery']['pr_body']
    if output.exists() and output.read_text(encoding='utf-8') != rendered:
        require(getattr(args, 'replace_body_sha256', None) == digest(output),
                'existing draft differs; reconcile with --replace-body-sha256 of its exact current body')
        archive = path.parent / ('pr-before-' + uuid.uuid4().hex + '.md')
        archive.write_bytes(output.read_bytes())
    output.write_text(rendered, encoding='utf-8')
    tool().save(path.parent / 'rendered-public-pr.json',
                {'kind': 'public_feature', 'binding': material_binding(path, task),
                 'review_sha256': fingerprint(task['code_review']), 'body_sha256': digest(output)})
    return 0


def validate_generated(path, task):
    """Reject stale generation inputs and edits outside the reviewed materials."""
    receipt = path.parent / 'rendered-public-pr.json'
    require(receipt.is_file(), 'render public PR before publication')
    record = json.loads(receipt.read_text(encoding='utf-8'))
    require(record.get('kind') == 'public_feature' and record.get('binding') == material_binding(path, task)
            and record.get('review_sha256') == fingerprint(task.get('code_review')), 'generated public PR is stale')
    output = path.parent / task['delivery']['pr_body']
    require(output.is_file() and digest(output) == record.get('body_sha256') and
            output.read_text(encoding='utf-8') == body(path, task),
            'public PR body differs from reviewed generated materials')


def remote(path, task, delivered=False, previous_metadata=None):
    """Verify fresh server identity, content, scope and Issue linkage."""
    from remote_readback import fetch_issue, fetch_pr
    issue_detail = fetch_issue(task['target_repo'], str(task['delivery']['issue']))
    tool().validate_issue_body(task, issue_detail)
    draft = (path.parent / task['delivery']['issue_body']).read_text(encoding='utf-8')
    title, _, expected = draft.partition('\n')
    require(issue_detail['title'] == title.removeprefix('# ').strip() and
            issue_detail.get('body', '').strip() == expected.strip(),
            'remote Feature Issue differs from reviewed draft')
    if delivered:
        from github_delivery_pr import fork_name, _validate_pr_identity
        number = str(task['delivery']['pr'])
        response = fetch_pr(task['target_repo'], number)
        pr = response['pr']
        commit = tool().git(task['repo'], 'rev-parse', 'HEAD')
        history = task.get('public_history', {})
        branch = history['branch'] if history.get('purpose') == 'update' else tool().git(
            task['repo'], 'symbolic-ref', '--short', 'HEAD')
        _validate_pr_identity(pr, task['target_repo'], number, fork_name(task['repo']), branch,
                              task['target_branch'], commit)
        desired = {'draft': False, 'body': body(path, task), 'title': task['delivery']['pr_title']}
        if previous_metadata is None:
            require(pr.get('draft') is False and all(pr.get(key) == value for key, value in desired.items()),
                    'remote public PR title/body/state differs')
        else:
            require(pr.get('draft') is False and all(key in previous_metadata and key in pr and
                    pr[key] in (previous_metadata[key], value) for key, value in desired.items()),
                    'remote public PR metadata differs from frozen or reviewed values')
        commits = tool().git(task['repo'], 'rev-list', task['base_commit'] + '..HEAD').splitlines()
        require(sorted(row['sha'] for row in response['commits']) == sorted(commits), 'remote public PR commits differ')
        files = set()
        for row in response['files']:
            files.add(row['filename'])
            if row.get('previous_filename'):
                files.add(row['previous_filename'])
            patch = row.get('patch') or {}
            if isinstance(patch, dict) and patch.get('renamed_file'):
                files.add(patch['old_path'])
        require(files == set(changed(task)), 'remote public PR scope differs')
        if previous_metadata is None:
            require(any(str(row['number']) == str(task['delivery']['issue']) for row in response['issues']),
                    'remote public PR does not link the Feature Issue')
        filename = 'remote-public-delivered.json' if previous_metadata is None else 'remote-public-pre-update.json'
        tool().save(path.parent / filename, response)


def history_identity(task, response, number):
    """Match a published PR to its exact source, target and local commit chain."""
    from github_delivery_pr import fork_name, _validate_pr_identity
    pr = response['pr']
    branch = pr.get('head', {}).get('ref')
    head = pr.get('head', {}).get('sha')
    require(text(branch) and text(head), 'source PR lacks exact head/branch')
    _validate_pr_identity(pr, task['target_repo'], number, fork_name(task['repo']), branch,
                          task['target_branch'], head)
    require(pr.get('draft') is False, 'history source PR must be ready/open')
    commits = tool().git(task['repo'], 'rev-list', '--reverse', task['base_commit'] + '..' + head).splitlines()
    require(commits and set(commits) == {row['sha'] for row in response['commits']} and commits[-1] == head,
            'history source PR commit chain differs from this fixed target base')
    require(tool().git(task['repo'], 'merge-base', task['base_commit'], head) == task['base_commit'],
            'history source PR does not descend from the fixed target base')
    return {'pr': str(number), 'head': head, 'branch': branch, 'commits': commits,
            'fork': pr['head']['repo']['full_name'], 'target': task['target_repo'], 'base': task['target_branch']}


def import_history(args):
    """Freeze existing public PR history, with exact live remote identity."""
    from remote_readback import fetch_pr
    path, task = load(args.task)
    require(str(args.pr).isdigit(), 'history source PR must have a numeric ID')
    response = fetch_pr(task['target_repo'], str(args.pr))
    record = history_identity(task, response, str(args.pr))
    record['purpose'] = 'prefix' if getattr(args, 'as_prefix', False) else 'update'
    report = path.parent / ('history-' + uuid.uuid4().hex + '.json')
    tool().save(report, response)
    record['evidence'] = {'path': str(report), 'sha256': digest(report)}
    task['public_history'] = record
    if record['purpose'] == 'update':
        task['delivery'].update(pr=record['pr'], expected_pr_head=record['head'])
    verify_history(path, task)
    tool().save(path, task)
    return 0


def verify_history(path, task, live=False):
    """Allow only verified published history plus the reviewed component commit."""
    chain = tool().git(task['repo'], 'rev-list', '--reverse', task['base_commit'] + '..HEAD').splitlines()
    history = task.get('public_history')
    if history is None:
        require(len(chain) == 1, 'public feature needs one component commit or exact imported public PR history')
        return
    ref = history.get('evidence', {})
    report = Path(ref.get('path', ''))
    require(report.is_file() and digest(report) == ref.get('sha256'), 'public history evidence missing or changed')
    response = json.loads(report.read_text(encoding='utf-8'))
    identity = history_identity(task, response, str(history['pr']))
    require(history.get('purpose') in ('prefix', 'update') and identity ==
            {key: value for key, value in history.items() if key not in ('evidence', 'purpose')},
            'public history identity changed')
    if history['purpose'] == 'update':
        require(str(task['delivery']['pr']) == history['pr'] and
                task['delivery'].get('expected_pr_head') == history['head'],
                'existing public PR update target differs from imported identity')
    old = history['commits']
    require(chain == old or (len(chain) > 0 and chain[:-1] in (old, old[:-1])),
            'public commits differ from exact published history plus one component commit')
    if live:
        from remote_readback import fetch_pr
        fresh = fetch_pr(task['target_repo'], history['pr'])
        observed = history_identity(task, fresh, history['pr'])
        if observed != identity:
            require(history['purpose'] == 'update' and observed['head'] == chain[-1] and
                    observed['commits'] == chain and all(observed[key] == identity[key] for key in
                    ('pr', 'branch', 'fork', 'target', 'base')),
                    'source public PR history advanced; import and review its exact new revision')
        if history['purpose'] == 'update':
            desired = {'title': task['delivery']['pr_title'], 'draft': False,
                       'body': (path.parent / task['delivery']['pr_body']).read_text(encoding='utf-8')}
            require(all(key in response['pr'] and key in fresh['pr'] and
                        fresh['pr'][key] in (response['pr'][key], value) for key, value in desired.items()),
                    'public PR metadata changed remotely; reconcile before overwriting')
        if observed != identity:
            # A completed push may precede metadata updates. Check the complete
            # reviewed source and permit only frozen/desired metadata until ensure_pr finishes it.
            remote(path, task, delivered=True, previous_metadata=response['pr'])


def lint(args):
    """Run the existing complete repository lint with public history verification."""
    path, task = load(args.task)
    validate_plan(task)
    return tool().lint_record(path, task, args, commit_verifier=lambda: verify_history(path, task))


def check(args):
    """Validate current review, generated content and optional fresh remote state."""
    path, task = load(args.task)
    validate_review(path, task)
    validate_generated(path, task)
    verify_history(path, task, live=bool(args.remote) and not getattr(args, 'delivered', False))
    require(not tool().git(task['repo'], 'ls-files', '--others', '--exclude-standard'),
            'untracked files cannot be part of public build/test evidence')
    require(text(task['delivery'].get('pr_title')), 'public PR title missing')
    if args.remote or getattr(args, 'delivered', False):
        remote(path, task, getattr(args, 'delivered', False))
    report = {'kind': 'public_feature', 'automated_checks_passed': True,
              'binding': material_binding(path, task), 'remote_checked': bool(args.remote),
              'source': tool().snapshot(task['repo'])}
    tool().save(path.parent / 'check-public.json', report)
    return 0


def validate_publication_gate(path, task):
    """Reject stale or unauthorized publication even when called by the backend."""
    validate_review(path, task)
    validate_generated(path, task)
    gate = path.parent / 'publication.json'
    require(gate.is_file(), 'use operator_task.py public publish')
    record = json.loads(gate.read_text(encoding='utf-8'))
    report = path.parent / 'check-public.json'
    require(task.get('publication_authorized') is True and record.get('kind') == 'public_feature' and
            record.get('status') == 'ready' and record.get('binding') == material_binding(path, task) and
            record.get('source') == tool().snapshot(task['repo']), 'public publication gate stale or unauthorized')
    require(report.is_file() and digest(report) == record.get('check_sha256'), 'public publication check changed')
    check_record = json.loads(report.read_text(encoding='utf-8'))
    require(check_record.get('automated_checks_passed') is True and check_record.get('remote_checked') is True and
            check_record.get('binding') == record['binding'], 'public publication check incomplete')


def issue(args):
    """Create or reconcile an authorized Feature Issue under the publication lock."""
    path, task = load(args.task)
    require(task.get('publication_authorized') is True, 'record user publication authorization first')
    from github_delivery_issue import ensure_issue
    with (path.parent / 'publication.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ensure_issue(path)
    return 0


def publish(args):
    """Check, publish once and confirm the exact server result under one lock."""
    path, task = load(args.task)
    require(task.get('publication_authorized') is True, 'record user publication authorization first')
    from github_delivery_pr import ensure_pr
    with (path.parent / 'publication.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(argparse.Namespace(task=str(path), remote=True, delivered=False))
        record = {'kind': 'public_feature', 'status': 'ready', 'binding': material_binding(path, task),
                  'source': tool().snapshot(task['repo']), 'check_sha256': digest(path.parent / 'check-public.json')}
        tool().save(path.parent / 'publication.json', record)
        try:
            history = task.get('public_history', {})
            if history.get('purpose') == 'update':
                original = json.loads(Path(history['evidence']['path']).read_text(encoding='utf-8'))['pr']
                ensure_pr(path, existing_target={'number': history['pr'], 'head': history['head'],
                          'branch': history['branch'], 'fork': history['fork'],
                          'metadata': {key: original[key] for key in ('title', 'body', 'draft')}})
            else:
                ensure_pr(path)
            record['status'] = 'published_unverified'
            tool().save(path.parent / 'publication.json', record)
            check(argparse.Namespace(task=str(path), remote=True, delivered=True))
            record['status'] = 'delivered'
        except (ValueError, OSError) as exc:
            record.update(status='publication_unverified', error=str(exc))
            tool().save(path.parent / 'publication.json', record)
            raise
        tool().save(path.parent / 'publication.json', record)
    return 0


def main(argv=None):
    """Dispatch only explicitly selected public-component actions."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('init')
    for key in ('repo', 'base', 'name', 'directory', 'target-repo', 'target-branch'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--component', choices=('runtime', 'build', 'tooling', 'test'), required=True)
    p.add_argument('--pr-kind', choices=('bug', 'feature', 'refactor'), default='feature')
    p.add_argument('--config')
    p.set_defaults(func=init)
    p = sub.add_parser('run')
    p.add_argument('--task', required=True)
    p.add_argument('--test', required=True)
    p.add_argument('--phase', choices=('before', 'after'), default='after')
    p.add_argument('--source-repo')
    p.add_argument('--cwd')
    p.add_argument('--result', required=True, help='fresh raw JUnit XML or schema=1 cases JSON produced by command')
    p.add_argument('--input', action='append', default=[])
    p.add_argument('--artifact', action='append', default=[],
                   help='actual built output; runtime C/C++ requires matching PyNative loaded-artifact evidence')
    p.add_argument('command', nargs=argparse.REMAINDER)
    p.set_defaults(func=run)
    p = sub.add_parser('lint')
    p.add_argument('--task', required=True)
    p.add_argument('--python')
    p.set_defaults(func=lint)
    p = sub.add_parser('import-history')
    p.add_argument('--task', required=True)
    p.add_argument('--pr', required=True)
    p.add_argument('--as-prefix', action='store_true',
                   help='reuse source PR history explicitly; otherwise update that exact PR')
    p.set_defaults(func=import_history)
    p = sub.add_parser('record-review')
    p.add_argument('--task', required=True)
    for key in ('developer', 'reviewer', 'report'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--verdict', choices=('passed', 'needs_changes'), required=True)
    p.add_argument('--unresolved', action='append', default=[])
    p.set_defaults(func=record_review)
    for name, func in (('render', render), ('check', check), ('issue', issue), ('publish', publish)):
        p = sub.add_parser(name)
        p.add_argument('--task', required=True)
        if name == 'render':
            p.add_argument('--replace-body-sha256')
        if name == 'check':
            p.add_argument('--remote', action='store_true', help='also perform fresh remote GET checks')
            p.add_argument('--delivered', action='store_true')
        p.set_defaults(func=func)
    args = parser.parse_args(argv)
    try:
        return args.func(args) or 0
    except (ValueError, OSError, KeyError, TypeError, tool().CheckError) as exc:
        print(type(exc).__name__ + ': ' + str(exc), file=sys.stderr)
        return 2
