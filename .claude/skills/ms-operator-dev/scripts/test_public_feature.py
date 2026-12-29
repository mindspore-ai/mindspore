"""Real temporary-repository/command coverage for the explicit public route."""
import argparse
import contextlib
import copy
import fcntl
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import delivery_evidence
from evidence_io import digest
import operator_task
import public_feature as public


# A real unittest runner writes its actual outcomes, including the baseline
# assertion failure. No prepared success receipt is substituted for execution.
RUNNER = '''import importlib.util
import json
from pathlib import Path
import sys
import unittest
source, mode, report, testfile = sys.argv[1:5]
sys.path.insert(0, source)
import component
class Checks(unittest.TestCase):
    def test_contract(self):
        if mode == "new":
            spec = importlib.util.spec_from_file_location("regression", testfile)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.test_twice(component)
        elif mode == "existing":
            self.assertEqual(component.stable(), 5)
        else:
            for name in ("component.py", "regression.py"):
                raw = (Path(source) / name).read_text()
                compile(raw, name, "exec")
                if mode == "lint":
                    self.assertNotIn("\\t", raw)
suite = unittest.defaultTestLoader.loadTestsFromTestCase(Checks)
result = unittest.TextTestRunner(verbosity=2).run(suite)
status = "passed" if result.wasSuccessful() else "failed"
case_id = ("regression.test_twice" if mode == "new" else "Checks.test_contract") + (sys.argv[5] if len(sys.argv) > 5 else "")
Path(report).write_text(json.dumps({"schema": 1, "cases": [{"id": case_id, "status": status}]}))
sys.exit(0 if result.wasSuccessful() else 1)
'''

OFFICIAL = '''<!-- official guidance -->
**What type of PR is this?**
/kind <label>
----
**What does this PR do / why do we need it**:
----
**Which issue(s) this PR fixes**:
Fixes #
----
**Test Plan and Test result：What scenarios were tested, and what were the verification results（Function, performance, reliability, etc.）**：
----
**Self-checklist**:（请自检）
- [ ] **设计**：PR对应的方案是否已经经过Maintainer评审
- [ ] **测试**：新增测试用例是否随本PR一并上库
- [ ] **接口**：相应变更已得到接口评审组织的通过
'''


class PublicFeatureTests(unittest.TestCase):
    """Exercise actual public-component commands and publication boundaries."""
    def setUp(self):
        """Create a real Git baseline, public fix, normal tests and isolated evidence directory."""
        # unittest.addCleanup owns the directory across setUp, test body and tearDown.
        self.temp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repo = self.root / 'public'
        self.repo.mkdir()
        self.git('init', '-q', '-b', 'public-feature')
        self.git('config', 'user.email', 'test@example.invalid')
        self.git('config', 'user.name', 'Test')
        self.write('.gitignore', '__pycache__/\n')
        self.write('.gitcode/PULL_REQUEST_TEMPLATE.zh-CN.md', OFFICIAL)
        self.write('.gitcode/ISSUE_TEMPLATE/003-feature-request.yml',
                   'title: "[Feature]: "\nbody:\n  - attributes:\n      label: 背景\n'
                   '  - attributes:\n      label: 方案\n')
        self.write('component.py', 'def twice(n):\n    return n + 1\n\ndef stable():\n    return 5\n')
        self.write('runner.py', RUNNER)
        self.write('test_existing.py', 'import unittest\nimport component\n\n'
                   'class Existing(unittest.TestCase):\n'
                   '    def test_stable(self):\n        self.assertEqual(component.stable(), 5)\n')
        self.write('lint_driver.py', 'import ast, json, pathlib, sys\n'
                   'if "--version" in sys.argv:\n    print("AST fixture lint 1.0")\n'
                   'else:\n    findings=[]\n'
                   '    for name in sys.argv[1:]:\n'
                   '        if name.endswith(".py") and not name.startswith("--"):\n'
                   '            try:\n                ast.parse(pathlib.Path(name).read_text())\n'
                   '            except SyntaxError:\n'
                   '                findings.append({"path":name,"symbol":"syntax-error"})\n'
                   '    print(json.dumps(findings))\n    sys.exit(2 if findings else 0)\n')
        self.write('.claude/skills/ms-pylint-fix/SKILL.md',
                   "---\nname: ms-pylint-fix\n---\nDon't fix pylint issues: no-member\n")
        self.write('.jenkins/rules/pylint/pylintrc', '[MASTER]\n')
        self.write('.jenkins/check/config/filter_pylint.txt', '')
        self.write('.jenkins/check/config/whitelizard.txt', '')
        self.git('add', '.')
        self.git('commit', '-qm', 'Baseline component')
        self.base = self.git('rev-parse', 'HEAD')
        self.git('branch', 'target-base')
        self.baseline = self.root / 'before'
        self.git('worktree', 'add', '--detach', str(self.baseline), self.base)
        self.write('component.py', 'def twice(n):\n    return n * 2\n\ndef stable():\n    return 5\n')
        self.write('regression.py', 'import unittest\nimport component\n\n'
                   'class SharedRegression(unittest.TestCase):\n'
                   '    def test_twice(self):\n        self.assertEqual(component.twice(2), 4)\n')
        self.git('add', '.')
        self.git('commit', '-qm', 'Fix shared component and add regression')
        self.directory = self.root / 'evidence'
        self.quiet(public.init, argparse.Namespace(repo=str(self.repo), base='target-base', name='shared-feature',
                   directory=str(self.directory), target_repo='mindspore/mindspore',
                   target_branch='master', component='tooling'))
        self.path = self.directory / 'task.json'
        _, task = public.load(self.path)
        task['scope'] = {'component.py': 'Fix shared behavior', 'regression.py': 'Prevent repeat'}
        task['materials'] = {'background': '共享工具被多个调用方使用。', 'problem': '输入 2 返回 3。',
                             'affected_cases': [{'case': 'twice(2)', 'condition': 'tool invocation',
                                                 'problem': '3 instead of 4'}],
                             'solution': 'component.py 使用乘法，调用方接口不变。', 'dependencies_and_limits': '依赖 Python；无额外运行时。',
                             'environment': 'CPU Python 3；真实 unittest。',
                             'build_source': 'Python 源码编译；无 MindSpore runtime 产物。',
                             'uncovered': '未验证 NPU；此工具不依赖 NPU。'}
        task['pynative']['reason'] = '纯 Python 生成工具，不执行 MindSpore runtime。'
        task['delivery'].update(issue='I123', pr_title='Fix shared tooling')
        task['publication_authorized'] = True
        task['lint_tools'] = {'pylint': [sys.executable, str(self.repo / 'lint_driver.py')],
                              'lizard': [sys.executable, str(self.repo / 'lint_driver.py')]}
        task['lint_versions'] = {'pylint': '1.0', 'lizard': '1.0'}
        task['tests'] = {
            'build': {'category': 'build', 'role': 'existing', 'paths': ['runner.py'],
                      'scenarios': 'Compile changed Python inputs', 'assertions': 'Syntax compilation succeeds'},
            'lint': {'category': 'lint', 'role': 'existing', 'paths': ['runner.py'],
                     'scenarios': 'Assess full changed Python scope', 'assertions': 'Syntax and indentation',
                     'scope_paths': ['component.py', 'regression.py']},
            'existing': {'category': 'tooling', 'role': 'existing', 'paths': ['test_existing.py'],
                         'scenarios': 'Existing stable helper', 'assertions': 'stable() == 5'},
            'new': {'category': 'tooling', 'role': 'new', 'paths': ['regression.py'],
                    'scenarios': 'Shared twice helper input 2', 'assertions': 'twice(2) == 4'},
        }
        operator_task.save(self.path, task)
        (self.directory / \
         'issue.md').write_text('# [Feature]: shared-feature\n背景\n工具返回错误。\n方案\n修复并回归。\n', encoding="utf-8")
        self.review_report = self.directory / 'review.md'
        self.review_report.write_text(
            'Independent review: implementation, inputs, command logs, raw outcomes '
            'and any integration diff examined. No blockers.\n', encoding="utf-8")

    def quiet(self, fn, *args, **kwargs):
        """Capture routine tool output while preserving return values and failures."""
        with contextlib.redirect_stdout(io.StringIO()):
            return fn(*args, **kwargs)

    def git(self, *args, repo=None):
        """Run actual local Git commands in the selected fixture checkout."""
        return subprocess.check_output(['git', '-C', str(repo or self.repo), *args],
                                       stderr=subprocess.DEVNULL, text=True).strip()

    def write(self, name, value):
        """Write a UTF-8 file into the public fixture repository."""
        file = self.repo / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(value, encoding="utf-8")

    def update(self, fn):
        """Apply a deliberate fixture-record mutation for a gate regression."""
        _, task = public.load(self.path)
        fn(task)
        operator_task.save(self.path, task)

    def run_test(self, name, phase='after', source=None, argv=None):
        """Execute the selected actual tool or owned Python regression runner."""
        if name == 'lint' and argv is None:
            return self.quiet(public.lint, argparse.Namespace(task=str(self.path), python=sys.executable))
        report = self.directory / ('result-' + name + '-' + phase + '-' + \
                                   str(len(list(self.directory.glob('result-*')))) + '.json')
        source = source or (self.baseline if phase == 'before' else self.repo)
        default = ([sys.executable, '-m', 'unittest',
                    str(self.repo / ('regression.py' if name == 'new' else 'test_existing.py'))]
                   if name in ('new', 'existing') else
                   [sys.executable, str(self.repo / 'runner.py'), str(source), name,
                    str(report), str(self.repo / 'regression.py')])
        command = argv(report) if callable(argv) else argv or default
        return self.quiet(public.run, argparse.Namespace(task=str(self.path), test=name, phase=phase,
                          source_repo=str(source), cwd=None, result=str(report), input=[], command=command))

    def execute(self, source=None):
        """Collect baseline and final evidence from real fixture commands."""
        self.assertIn(self.run_test('new', 'before'), (0, 1))
        for name in ('build', 'lint', 'existing', 'new'):
            self.assertEqual(self.run_test(name, source=source), 0)

    def review(self):
        """Bind a distinct fixture reviewer report to the current source and evidence."""
        return self.quiet(public.record_review, argparse.Namespace(task=str(self.path), developer='developer-session',
                           reviewer='independent-session', report=str(self.review_report),
                           verdict='passed', unresolved=[]))

    def prepare(self):
        """Collect actual evidence, record review and generate the official PR draft."""
        self.execute()
        self.review()
        self.quiet(public.render, argparse.Namespace(task=str(self.path), replace_body_sha256=None))

    def check(self, remote=False, delivered=False):
        """Run public evidence checks with optional fake remote verification."""
        return self.quiet(public.check, argparse.Namespace(task=str(self.path), remote=remote, delivered=delivered))

    def test_actual_commands_baseline_failure_after_success_review_render_check(self):
        """Verify actual commands baseline failure after success review render check."""
        self.prepare()
        self.assertEqual(self.check(), 0)
        _, task = public.load(self.path)
        facts = public.evidence(self.path, task)
        self.assertEqual(facts['tests']['new']['before']['counts']['failed'], 1)
        self.assertEqual(facts['tests']['new']['after']['counts']['passed'], 1)
        draft = (self.directory / 'pr.md').read_text(encoding="utf-8")
        self.assertIn('修改前：通过 0 / 失败 1', draft)
        self.assertIn('PyNative 不适用：', draft)
        self.assertNotIn('/kind <label>', draft)
        self.assertNotIn('<!--', draft)
        self.assertNotIn('- [x]', draft)

    def test_default_operator_protocol_rejects_public_record(self):
        """Verify default operator protocol rejects public record."""
        with self.assertRaisesRegex(operator_task.CheckError, 'explicit'):
            operator_task.load_task(self.path)
        self.assertEqual(self.quiet(operator_task.main, ['check', '--task', str(self.path), '--stage', 'pre-push']), 2)

    def test_explicit_public_cli_loads_route(self):
        """Verify explicit public cli loads route."""
        self.assertEqual(self.quiet(operator_task.main, ['public', 'check', '--task', str(self.path)]), 2)

    def test_exit_zero_without_report_does_not_pass(self):
        """Verify exit zero without report does not pass."""
        self.run_test('new', 'before')
        self.assertEqual(self.run_test('build', argv=[sys.executable, '-c', 'pass']), 0)
        _, task = public.load(self.path)
        with self.assertRaisesRegex(ValueError, 'report missing'):
            public.verify_run(self.path, task, 'build', 'after', public.source(self.repo))

    def test_existing_report_cannot_be_reused_as_new_execution(self):
        """Verify existing report cannot be reused as new execution."""
        report = self.directory / 'old.json'
        report.write_text('{"schema":1,"cases":[{"id":"old","status":"passed"}]}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, 'fresh result'):
            public.run(argparse.Namespace(task=str(self.path), test='new', phase='after', source_repo=None,
                       cwd=None, result=str(report), input=[], command=[sys.executable, '-c', 'pass']))

    def test_changed_original_report_and_changed_log_fail_review(self):
        """Verify changed original report and changed log fail review."""
        self.execute()
        _, task = public.load(self.path)
        receipt = json.loads(Path(task['tests']['new']['runs']['after']).read_text(encoding="utf-8"))
        raw = Path(receipt['result']['path'])
        original = raw.read_bytes()
        raw.write_text('{"schema": 1, "cases": []}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, 'report missing or changed'):
            self.review()
        raw.write_bytes(original)
        log = self.directory / receipt['command']['log']
        log.write_text('replaced command log', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, 'log is missing or changed'):
            self.review()

    def test_changed_materials_and_changed_test_assertion_invalidate_review(self):
        """Verify changed materials and changed test assertion invalidate review."""
        self.prepare()
        self.update(lambda task: task['materials'].update(problem='new problem description'))
        with self.assertRaisesRegex(ValueError, 'review is stale'):
            self.check()
        self.update(lambda task: task['tests']['new'].update(assertions='different contract'))
        with self.assertRaisesRegex(ValueError, 'review is stale'):
            self.check()

    def test_final_code_change_invalidates_receipts_and_review(self):
        """Verify final code change invalidates receipts and review."""
        self.prepare()
        self.write(
    'component.py',
    (self.repo /
    'component.py').read_text(
        encoding="utf-8") +
         '\n# Changed final code\n')
        self.git('add', '.')
        self.git('commit', '--amend', '--no-edit', '-q')
        with self.assertRaisesRegex(ValueError, 'different final public source'):
            self.check()

    def test_edited_draft_rejected_and_explicit_reconciliation_archives(self):
        """Verify edited draft rejected and explicit reconciliation archives."""
        self.prepare()
        output = self.directory / 'pr.md'
        output.write_text(output.read_text(encoding="utf-8") + '\nmanual edit\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, 'body differs'):
            self.check()
        with self.assertRaisesRegex(ValueError, 'existing draft differs'):
            public.render(argparse.Namespace(task=str(self.path), replace_body_sha256=None))
        public.render(argparse.Namespace(task=str(self.path), replace_body_sha256=digest(output)))
        self.assertEqual(len(list(self.directory.glob('pr-before-*.md'))), 1)
        self.assertEqual(self.check(), 0)

    def test_new_tests_must_be_in_pr(self):
        """Verify new tests must be in pr."""
        self.update(lambda task: task['tests']['new'].update(paths=['runner.py']))
        with self.assertRaisesRegex(ValueError, 'actually enter this PR'):
            self.run_test('new')

    def test_scope_and_complete_lint_scope_enforced(self):
        """Verify scope and complete lint scope enforced."""
        self.update(lambda task: task['tests']['lint'].update(scope_paths=['component.py']))
        with self.assertRaisesRegex(ValueError, 'entire PR'):
            self.run_test('lint')
        self.update(lambda task: task['scope'].pop('regression.py'))
        with self.assertRaisesRegex(ValueError, 'complete PR diff'):
            self.run_test('lint')

    def test_runtime_cannot_claim_tooling_as_pynative(self):
        """Verify runtime cannot claim tooling as pynative."""
        self.update(lambda task: task.update(component='runtime'))
        with self.assertRaisesRegex(ValueError, 'runtime changes require PyNative'):
            self.run_test('new')
        self.update(lambda task: task['pynative'].update(applicable=True))
        with self.assertRaisesRegex(ValueError, 'existing pynative regression'):
            self.run_test('new')

    def test_graph_does_not_replace_pynative(self):
        """Verify graph does not replace pynative."""
        self.update(lambda task: task.update(component='runtime', pynative={'applicable': True, 'reason': ''}))
        self.update(lambda task: task['tests']['existing'].update(category='graph', role='reference'))
        with self.assertRaisesRegex(ValueError, 'existing pynative regression'):
            self.run_test('new')

    def integration(self, extra='component.py'):
        """Create an actual business integration worktree and commit its shared-file delta."""
        repo = self.root / 'integration'
        self.git('worktree', 'add', '-b', 'business-integration', str(repo), 'HEAD')
        file = repo / extra
        file.write_text(file.read_text(encoding="utf-8") + '\n# Business caller increment\n', encoding="utf-8")
        self.git('add', '.', repo=repo)
        self.git('commit', '-qm', 'Business integration increment', repo=repo)
        return repo

    def test_different_source_is_rejected_by_default(self):
        """Verify different source is rejected by default."""
        repo = self.integration()
        with self.assertRaisesRegex(ValueError, 'undeclared source differences'):
            self.run_test('new', source=repo)

    def test_before_unexecuted_reason_is_honest_and_after_still_required(self):
        """Verify before unexecuted reason is honest and after still required."""
        self.update(lambda task: task['tests']['new'].update(before_not_run_reason='基线机器未保留，无法执行修改前。'))
        for name in ('build', 'lint', 'existing', 'new'):
            self.assertEqual(self.run_test(name), 0)
        self.review()
        public.render(argparse.Namespace(task=str(self.path), replace_body_sha256=None))
        self.assertEqual(self.check(), 0)
        self.assertIn('修改前：未运行（未验证）：基线机器未保留', (self.directory / 'pr.md').read_text(encoding="utf-8"))
        self.update(lambda task: task['tests']['new']['runs'].pop('after'))
        with self.assertRaisesRegex(ValueError, 'has not run: new/after'):
            self.review()

    def test_equivalent_production_source_without_ancestry_or_new_test_is_accepted(self):
        """Verify equivalent production source without ancestry or new test is accepted."""
        repo = self.root / 'cherry-picked'
        self.git('worktree', 'add', '-b', 'cherry-picked', str(repo), self.base)
        (repo / 'component.py').write_bytes((self.repo / 'component.py').read_bytes())
        self.git('add', '.', repo=repo)
        self.git('commit', '-qm', 'Cherry-picked production change without PR regression', repo=repo)
        # Build/lint of the PR test inputs remain public-tree checks. Runtime
        # regression executes against the equivalent integration production file.
        self.assertEqual(self.run_test('new', 'before'), 1)
        for name in ('build', 'lint'):
            self.assertEqual(self.run_test(name), 0)
        for name in ('existing', 'new'):
            self.assertEqual(self.run_test(name, source=repo), 0)
        self.review()
        public.render(argparse.Namespace(task=str(self.path), replace_body_sha256=None))
        self.assertEqual(self.check(), 0)
        _, task = public.load(self.path)
        receipt = json.loads(Path(task['tests']['new']['runs']['after']).read_text(encoding="utf-8"))
        self.assertEqual(receipt['source']['projection']['omitted_public_test_inputs'], ['regression.py'])

    def test_legitimate_shared_file_increment_frozen_and_independently_bound(self):
        """Verify legitimate shared file increment frozen and independently bound."""
        repo = self.integration()
        self.update(lambda task: task['integration_policy']['allowed_paths'].update(
            {'component.py': 'Business caller comment, reviewed actual full diff'}))
        self.execute(source=repo)
        self.review()
        self.quiet(public.render, argparse.Namespace(task=str(self.path), replace_body_sha256=None))
        self.assertEqual(self.check(), 0)
        draft = (self.directory / 'pr.md').read_text(encoding="utf-8")
        self.assertIn('不表示公共分支独立构建通过', draft)
        _, task = public.load(self.path)
        receipt = json.loads(Path(task['tests']['new']['runs']['after']).read_text(encoding="utf-8"))
        delta = Path(receipt['source']['projection']['path'])
        self.assertIn('Business caller increment', delta.read_text(encoding="utf-8"))
        delta.write_text('tampered', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, 'frozen integration diff'):
            self.check()

    def test_undeclared_integration_delta_and_non_descendant_rejected(self):
        """Verify undeclared integration delta and non descendant rejected."""
        repo = self.integration(extra='runner.py')
        self.update(lambda task: task['integration_policy']
                    ['allowed_paths'].update({'component.py': 'Shared file change'}))
        with self.assertRaisesRegex(ValueError, 'undeclared source differences'):
            self.run_test('new', source=repo)
        # Rewriting a public fix on a branch from baseline cannot borrow success.
        self.git('reset', '--hard', self.base, repo=repo)
        (repo / 'component.py').write_text('def twice(n):\n    return 99\n', encoding="utf-8")
        self.git('add', '.', repo=repo)
        self.git('commit', '-qm', 'Unrelated source', repo=repo)
        self.update(lambda task: task['integration_policy']
                    ['allowed_paths'].update({'regression.py': 'Missing PR-only test'}))
        with self.assertRaisesRegex(ValueError, 'retain the actual public production patch'):
            self.run_test('new', source=repo)

    def test_review_identity_and_review_report_immutability(self):
        """Verify review identity and review report immutability."""
        self.execute()
        with self.assertRaisesRegex(ValueError, 'differ from developer'):
            public.record_review(argparse.Namespace(task=str(self.path), developer='same', reviewer='same',
                                  report=str(self.review_report), verdict='passed', unresolved=[]))
        self.review()
        self.review_report.write_text('Changed report', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, 'review report changed'):
            self.check()

    def test_junit_and_structured_results_classify_failed_skip_not_run(self):
        """Verify junit and structured results classify failed skip not run."""
        xml = self.directory / 'report.xml'
        xml.write_text('<testsuite tests="3" failures="1"><testcase name="pass"/>'
                       '<testcase name="fail"><failure/></testcase>'
                       '<testcase name="skip"><skipped/></testcase></testsuite>', encoding="utf-8")
        self.assertEqual(public.parse_results(xml)['counts'], {'passed': 1, 'failed': 1, 'skipped': 1, 'not_run': 0})
        jsonfile = self.directory / 'report.json'
        jsonfile.write_text(json.dumps(
            {'schema': 1, 'cases': [{'id': 'unrun', 'status': 'not_run'}]}), encoding="utf-8")
        self.assertEqual(public.parse_results(jsonfile)['counts']['not_run'], 1)
        xml.write_text('<testsuite errors="1"><testcase name="pass"/></testsuite>', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, 'collection/suite failures'):
            public.parse_results(xml)

    def test_failure_or_all_skip_cannot_pass_with_zero_exit(self):
        """Verify failure or all skip cannot pass with zero exit."""
        for status in ('failed', 'skipped', 'not_run'):
            def command(report, case_status=status):
                """Emit a raw tool outcome for the selected rejection scenario."""
                return [sys.executable, '-c',
                        'import json,sys; from pathlib import Path; '
                        'Path(sys.argv[1]).write_text(json.dumps({"schema":1,"cases":'
                        '[{"id":"actual", "status":sys.argv[2]}]}))', str(report), case_status]
            self.assertEqual(self.run_test('build', argv=command), 0)
            _, task = public.load(self.path)
            with self.assertRaisesRegex(ValueError, 'no effective checks'):
                public.verify_run(self.path, task, 'build', 'after', public.source(self.repo))

    def test_skip_disclosure_preserves_counts_without_reexecution(self):
        """Verify skip disclosure preserves counts without reexecution."""
        def command(report):
            """Write the selected raw tool outcome without running a regression."""
            return [sys.executable, '-c', 'import json,sys; from pathlib import Path; '
                    'Path(sys.argv[1]).write_text(json.dumps({"schema":1,"cases":'
                    '[{"id":"normal", "status":"passed"},{"id":"optional", "status":"skipped"}]}))', str(report)]
        self.run_test('build', argv=command)
        _, task = public.load(self.path)
        with self.assertRaisesRegex(ValueError, 'skips require'):
            public.verify_run(self.path, task, 'build', 'after', public.source(self.repo))
        self.update(lambda task: task['tests']['build'].update(
            skip_reason='Optional dependency unavailable; kept out of passing count.'))
        _, task = public.load(self.path)
        counts = public.verify_run(self.path, task, 'build', 'after', public.source(self.repo))['counts']
        self.assertEqual((counts['passed'], counts['skipped']), (1, 1))

    def test_before_after_different_case_ids_are_not_paired(self):
        """Verify before after different case ids are not paired."""
        self.run_test('new', 'before')
        self.run_test('new', argv=[sys.executable, '-m', 'unittest', str(self.repo / 'test_existing.py')])
        _, task = public.load(self.path)
        with self.assertRaisesRegex(ValueError, 'declared test definition'):
            public.verify_run(self.path, task, 'new', 'after', public.source(self.repo))

    def test_production_file_cannot_be_declared_as_new_regression(self):
        """Verify production file cannot be declared as new regression."""
        self.update(lambda task: task['tests']['new'].update(paths=['component.py']))
        with self.assertRaisesRegex(ValueError, 'changed normal Python test definition'):
            self.run_test('new')

    def test_changed_file_with_unchanged_test_definition_is_not_new_regression(self):
        """Verify changed file with unchanged test definition is not new regression."""
        self.write(
    'runner.py',
    (self.repo /
    'runner.py').read_text(
        encoding="utf-8") +
         '\n# Documentation-only change\n')
        self.git('add', '.')
        self.git('commit', '--amend', '--no-edit', '-q')
        self.update(lambda task: task['scope'].update({'runner.py': 'Comment'}))
        self.update(lambda task: task['tests']['lint']['scope_paths'].append('runner.py'))
        self.update(lambda task: task['tests']['new'].update(paths=['runner.py']))
        with self.assertRaisesRegex(ValueError, 'changed normal Python test definition'):
            self.run_test('new')

    def test_unrelated_pass_report_cannot_cover_declared_new_test(self):
        """Verify unrelated pass report cannot cover declared new test."""
        for select_test in (False, True):
            def command(report, include_test=select_test):
                """Write the selected raw tool outcome without running a regression."""
                argv = [sys.executable, '-c', 'import json,sys; from pathlib import Path; '
                        'Path(sys.argv[1]).write_text(json.dumps({"schema":1,"cases":'
                        '[{"id":"unrelated", "status":"passed"}]}))', str(report)]
                return argv + ([str(self.repo / 'regression.py')] if include_test else [])
            with self.assertRaisesRegex(ValueError, 'inline or custom result generators'):
                self.run_test('new', argv=command)

    def test_generic_lint_success_receipt_cannot_claim_complete_scope(self):
        """Verify generic lint success receipt cannot claim complete scope."""
        with self.assertRaisesRegex(ValueError, 'ordinary PASS reports cannot prove lint'):
            self.run_test('lint', argv=[sys.executable, '-c', 'pass'])
        self.run_test('lint')
        _, task = public.load(self.path)
        receipt = operator_task.latest_receipt(self.path, 'lint')
        scan = next(item for item in receipt['commands'] if '--output-format=json' in item['argv'])
        scan['argv'].remove('regression.py')
        file = sorted((self.directory / 'runs').glob('*-lint.json'))[-1]
        operator_task.save(file, receipt)
        # Shared parser/coverage checker refuses the missing actual file argument.
        with self.assertRaisesRegex(ValueError, 'Python lint execution'):
            public.validate_lint_coverage(self.path, task, receipt)

    def test_source_supports_real_unrelated_gitlink_and_binds_initialized_checkout(self):
        """Verify source supports real unrelated gitlink and binds initialized checkout."""
        nested = self.root / 'nested-source'
        nested.mkdir()
        self.git('init', '-q', repo=nested)
        self.git('config', 'user.email', 'test@example.invalid', repo=nested)
        self.git('config', 'user.name', 'Test', repo=nested)
        (nested / 'lib.py').write_text('VALUE = 1\n', encoding="utf-8")
        self.git('add', '.', repo=nested)
        self.git('commit', '-qm', 'Submodule source', repo=nested)
        parent = self.root / 'parent-source'
        parent.mkdir()
        self.git('init', '-q', repo=parent)
        self.git('config', 'user.email', 'test@example.invalid', repo=parent)
        self.git('config', 'user.name', 'Test', repo=parent)
        self.git('-c', 'protocol.file.allow=always', 'submodule', 'add', '-q', str(nested), 'vendor/lib', repo=parent)
        self.git('commit', '-qm', 'Include unrelated gitlink', repo=parent)
        snap = public.source(parent)
        self.assertEqual(snap['files']['vendor/lib']['git_commit'], self.git('rev-parse', 'HEAD', repo=nested))
        self.assertIn('lib.py', snap['submodules']['vendor/lib']['files'])
        (parent / 'vendor/lib/lib.py').write_text('VALUE = 2\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, 'commit source changes'):
            public.source(parent)
        self.git('reset', '--hard', repo=parent / 'vendor/lib')
        self.git('submodule', 'deinit', '-f', '--all', repo=parent)
        self.assertFalse(public.source(parent)['submodules']['vendor/lib']['initialized'])

    def history_fixture(self, previous_title=None):
        """Create a real stacked commit chain and import its fake server identity."""
        first = self.git('rev-parse', 'HEAD')
        self.write('extra.py', 'VALUE = 1\n')
        self.write('regression.py', (self.repo / 'regression.py').read_text(encoding="utf-8") +
                   '\n    def test_edge(self):\n        self.assertEqual(component.twice(3), 6)\n')
        self.git('add', '.')
        self.git('commit', '-qm', 'Extend shared tooling')
        self.update(lambda task: task['scope'].update({'extra.py': 'Related public extension'}))
        self.update(lambda task: task['tests']['lint']['scope_paths'].append('extra.py'))
        self.git('remote', 'add', 'origin', 'https://github.com/contributor/mindspore.git')
        _, task = public.load(self.path)
        _, response = self.fake_remote(task)
        if previous_title is not None:
            response['pr']['title'] = previous_title
        response['pr']['head']['sha'] = first
        response['commits'] = [{'sha': first}]
        with patch('remote_readback.fetch_pr', return_value=response):
            self.quiet(public.import_history, argparse.Namespace(task=str(self.path), pr='42'))
        self.baseline = self.root / 'history-before'
        self.git('worktree', 'add', '--detach', str(self.baseline), first)
        return response

    def test_exact_published_history_supports_stacked_public_pr_without_primary_approval(self):
        """Verify exact published history supports stacked public pr without primary approval."""
        response = self.history_fixture()
        self.prepare()
        _, task = public.load(self.path)
        issue, _ = self.fake_remote(task)
        with patch('remote_readback.fetch_issue', return_value=issue), \
                patch('remote_readback.fetch_pr', return_value=response):
            self.assertEqual(self.check(remote=True), 0)
        self.assertNotIn('approval', task['public_history'])

    def test_arbitrary_history_prefix_and_advanced_source_pr_are_rejected(self):
        """Verify arbitrary history prefix and advanced source pr are rejected."""
        response = self.history_fixture()
        self.write('extra2.py', 'VALUE = 2\n')
        self.git('add', '.')
        self.git('commit', '-qm', 'Unpublished extra prefix')
        unrelated = self.git('rev-parse', 'HEAD')
        _, task = public.load(self.path)
        with self.assertRaisesRegex(ValueError, 'plus one component commit'):
            public.verify_history(self.path, task)
        self.git('reset', '--hard', 'HEAD~1')
        _, task = public.load(self.path)
        response['pr']['head']['sha'] = unrelated
        response['commits'].extend([{'sha': self.git('rev-parse', 'HEAD')}, {'sha': unrelated}])
        with patch('remote_readback.fetch_pr', return_value=response), \
                self.assertRaisesRegex(ValueError, 'history advanced'):
            public.verify_history(self.path, task, live=True)

    def test_imported_update_uses_exact_pr_with_renamed_local_branch_and_allows_own_readback(self):
        """Verify imported update uses exact pr with renamed local branch and allows own readback."""
        previous = self.history_fixture()
        self.git('branch', '-m', 'isolated-local-name')
        self.prepare()
        _, task = public.load(self.path)
        issue, final = self.fake_remote(task)
        expected = {'number': '42', 'head': previous['pr']['head']['sha'],
                    'branch': 'public-feature', 'fork': 'contributor/mindspore',
                    'metadata': {key: previous['pr'][key] for key in ('title', 'body', 'draft')}}
        def ensure(path, existing_target):
            """Validate the publication gate and return the fake server response."""
            delivery_evidence.validate_publication_gate(path)
            self.assertEqual(existing_target, expected)
            return final['pr']
        with patch('remote_readback.fetch_issue', return_value=issue), \
                patch('remote_readback.fetch_pr', side_effect=[previous, final]), \
                patch('github_delivery_pr.ensure_pr', side_effect=ensure):
            self.assertEqual(self.quiet(public.publish, argparse.Namespace(task=str(self.path))), 0)
        with patch('remote_readback.fetch_issue', return_value=issue), \
                patch('remote_readback.fetch_pr', return_value=final), \
                patch('github_delivery_pr.ensure_pr', side_effect=ensure) as backend:
            self.assertEqual(self.quiet(public.publish, argparse.Namespace(task=str(self.path))), 0)
            backend.assert_called_once()

    def metadata_fixture(self):
        """Prepare an imported PR and its frozen server metadata for transport regressions."""
        previous = self.history_fixture(previous_title='Previous public PR title')
        self.prepare()
        _, task = public.load(self.path)
        target = {'number': '42', 'head': previous['pr']['head']['sha'],
                  'branch': 'public-feature', 'fork': 'contributor/mindspore',
                  'metadata': {key: previous['pr'][key] for key in ('title', 'body', 'draft')}}
        server = copy.deepcopy(previous['pr'])
        server['html_url'] = 'https://github.com/mindspore-ai/mindspore/pull/42'
        return previous, task, target, server

    def test_live_history_rejects_external_same_head_metadata_but_prefix_is_unaffected(self):
        """Reject external title/body edits without imposing update metadata rules on a prefix dependency."""
        previous, task, _, _ = self.metadata_fixture()
        for key in ('title', 'body'):
            fresh = copy.deepcopy(previous)
            fresh['pr'][key] = 'External reviewer edit'
            with patch('remote_readback.fetch_pr', return_value=fresh), \
                    self.assertRaisesRegex(ValueError, 'metadata changed remotely'):
                public.verify_history(self.path, task, live=True)
            prefix = copy.deepcopy(task)
            prefix['public_history']['purpose'] = 'prefix'
            with patch('remote_readback.fetch_pr', return_value=fresh):
                public.verify_history(self.path, prefix, live=True)

    def test_transport_rejects_external_same_head_metadata_before_push_or_patch(self):
        """Keep an imported PR's frozen metadata authoritative at the transport's first fresh GET."""
        from github_delivery_pr import ensure_pr
        _, _, target, server = self.metadata_fixture()
        server['body'] = 'External reviewer edit'
        with patch('delivery_evidence.validate_publication_gate'), \
                patch('github_delivery_pr.token', return_value='fake'), \
                patch('github_delivery_pr.request_json', return_value=copy.deepcopy(server)) as endpoint, \
                patch('github_delivery_pr.push') as push, \
                self.assertRaisesRegex(ValueError, 'metadata changed remotely'):
            ensure_pr(self.path, existing_target=target)
        push.assert_not_called()
        self.assertEqual([call.args[0] for call in endpoint.call_args_list], ['GET'])

    def test_transport_accepts_reviewed_partial_metadata_and_completed_retry(self):
        """Recover a permitted partial update, then verify the same completed target without another PATCH."""
        from github_delivery_pr import ensure_pr
        previous, task, target, server = self.metadata_fixture()
        server['body'] = (self.directory / 'pr.md').read_text(encoding='utf-8')
        writes = []
        partial = copy.deepcopy(previous)
        partial['pr'] = copy.deepcopy(server)
        with patch('remote_readback.fetch_pr', return_value=partial):
            public.verify_history(self.path, task, live=True)

        def endpoint(method, path, access_token, payload=None, **_kwargs):
            """Return independent fresh responses and apply only actual requested metadata changes."""
            self.assertEqual(path, 'repos/mindspore/mindspore/pulls/42')
            self.assertEqual(access_token, 'fake')
            if method == 'PATCH':
                writes.append(copy.deepcopy(payload))
                server.update({key: value for key, value in payload.items() if key in ('title', 'body', 'draft')})
            else:
                self.assertEqual(method, 'GET')
            return copy.deepcopy(server)

        def push(*_args):
            """Advance the fake fork to the actual reviewed local commit."""
            server['head']['sha'] = self.git('rev-parse', 'HEAD')

        with patch('delivery_evidence.validate_publication_gate'), \
                patch('github_delivery_pr.token', return_value='fake'), \
                patch('github_delivery_pr.request_json', side_effect=endpoint), \
                patch('github_delivery_pr.push', side_effect=push):
            ensure_pr(self.path, existing_target=target)
            self.assertEqual(server['title'], task['delivery']['pr_title'])
            self.assertEqual(len(writes), 1)
            ensure_pr(self.path, existing_target=target)
        self.assertEqual(len(writes), 1)
        _, current = public.load(self.path)
        issue, final = self.fake_remote(current)
        final['pr'] = copy.deepcopy(server)
        with patch('remote_readback.fetch_pr', return_value=final), \
                patch('remote_readback.fetch_issue', return_value=issue):
            public.verify_history(self.path, current, live=True)
        self.assertEqual(previous['pr']['head']['sha'], target['head'])

    def test_transport_refuses_concurrent_metadata_edit_after_checked_get(self):
        """A later GET cannot turn an external edit into the helper's new authorized baseline."""
        from github_delivery_pr import ensure_pr
        _, _, target, server = self.metadata_fixture()
        requests = []

        def endpoint(method, path, access_token, **_kwargs):
            """Expose the concurrent third value only after the initial checked metadata snapshot."""
            requests.append(method)
            self.assertEqual(path, 'repos/mindspore/mindspore/pulls/42')
            self.assertEqual(access_token, 'fake')
            self.assertEqual(method, 'GET')
            return copy.deepcopy(server)

        def push(*_args):
            """Simulate a concurrent edit between the first GET and the metadata helper's GET."""
            server['head']['sha'] = self.git('rev-parse', 'HEAD')
            server['body'] = 'External concurrent edit'

        with patch('delivery_evidence.validate_publication_gate'), \
                patch('github_delivery_pr.token', return_value='fake'), \
                patch('github_delivery_pr.request_json', side_effect=endpoint), \
                patch('github_delivery_pr.push', side_effect=push), \
                self.assertRaisesRegex(ValueError, 'changed remotely'):
            ensure_pr(self.path, existing_target=target)
        self.assertEqual(requests, ['GET', 'GET'])

    def test_publish_recovers_completed_push_with_frozen_old_metadata(self):
        """Finish metadata after a successful push while retaining strict final delivered readback."""
        _, task, _, server = self.metadata_fixture()
        server['head']['sha'] = self.git('rev-parse', 'HEAD')
        issue, response = self.fake_remote(task)
        writes = []
        desired_body = (self.directory / 'pr.md').read_text(encoding='utf-8')

        def fetch(target, number):
            """Return the actual fake server revision with complete commits, scope and Issue linkage."""
            self.assertEqual((target, number), ('mindspore/mindspore', '42'))
            fresh = copy.deepcopy(response)
            fresh['pr'] = copy.deepcopy(server)
            fresh['issues'] = response['issues'] if server['body'] == desired_body else []
            return fresh

        def endpoint(method, path, access_token, payload=None, **_kwargs):
            """Permit the real transport helper to complete only the missing approved metadata."""
            self.assertEqual((path, access_token), ('repos/mindspore/mindspore/pulls/42', 'fake'))
            if method == 'PATCH':
                self.assertTrue((self.directory / 'remote-public-pre-update.json').is_file())
                before = json.loads((self.directory / 'remote-public-pre-update.json').read_text(encoding='utf-8'))
                self.assertEqual(before['issues'], [])
                self.assertFalse((self.directory / 'remote-public-delivered.json').exists())
                writes.append(copy.deepcopy(payload))
                server.update({key: value for key, value in payload.items() if key in ('title', 'body', 'draft')})
            else:
                self.assertEqual(method, 'GET')
            return copy.deepcopy(server)

        with patch('remote_readback.fetch_issue', return_value=issue), \
                patch('remote_readback.fetch_pr', side_effect=fetch), \
                patch('github_delivery_pr.token', return_value='fake'), \
                patch('github_delivery_pr.request_json', side_effect=endpoint), \
                patch('github_delivery_pr.push') as push:
            self.assertEqual(self.quiet(public.publish, argparse.Namespace(task=str(self.path))), 0)
        push.assert_called_once()
        self.assertEqual(len(writes), 1)
        self.assertEqual(server['body'], (self.directory / 'pr.md').read_text(encoding='utf-8'))
        self.assertEqual(server['title'], task['delivery']['pr_title'])
        self.assertTrue((self.directory / 'remote-public-delivered.json').is_file())
        gate = json.loads((self.directory / 'publication.json').read_text(encoding='utf-8'))
        self.assertEqual(gate['status'], 'delivered')

    def test_new_test_cannot_also_satisfy_existing_regression(self):
        """Verify new test cannot also satisfy existing regression."""
        self.update(lambda task: task['tests']['existing'].update(paths=['regression.py']))
        with self.assertRaisesRegex(ValueError, 'real test definition in the fixed base'):
            self.run_test('existing')

    def test_nonruntime_build_na_and_actual_pr_kind(self):
        """Verify nonruntime build na and actual pr kind."""
        self.update(lambda task: task['tests'].pop('build'))
        self.update(lambda task: task.update(
            build_not_applicable='Only Python protocol tests changed; no standalone compile or package artifact.',
            pr_kind='bug'))
        self.run_test('new', 'before')
        for name in ('lint', 'existing', 'new'):
            self.assertEqual(self.run_test(name), 0)
        self.review()
        public.render(argparse.Namespace(task=str(self.path), replace_body_sha256=None))
        self.assertEqual(self.check(), 0)
        body = (self.directory / 'pr.md').read_text(encoding="utf-8")
        self.assertIn('/kind bug', body)
        self.assertIn('独立构建不适用：Only Python', body)
        self.update(lambda task: task.update(component='runtime', pynative={'applicable': True, 'reason': ''}))
        self.update(lambda task: task['tests']['existing'].update(category='pynative'))
        self.update(lambda task: task['tests']['new'].update(category='pynative'))
        self.update(lambda task: task['pynative'].update(applicable=True))
        with self.assertRaisesRegex(ValueError, 'runtime changes need actual build'):
            self.run_test('new')

    def test_owned_runner_handles_class_error_skip_and_duplicate_selection(self):
        """Verify owned runner handles class error skip and duplicate selection."""
        helper = Path(public.__file__).with_name('public_test_runner.py')
        for kind, exception, expected in (('error', 'RuntimeError("real class error")', 'failed'),
                                          ('skip', 'unittest.SkipTest("dependency missing")', 'skipped')):
            file = self.directory / ('test_class_' + kind + '.py')
            file.write_text('import unittest\nclass Example(unittest.TestCase):\n'
                            '    @classmethod\n    def setUpClass(cls):\n        raise ' + exception + '\n'
                            '    def test_body(self):\n        self.assertTrue(True)\n', encoding="utf-8")
            result = self.directory / ('class-' + kind + '.json')
            subprocess.run([sys.executable, str(helper), '--framework', 'unittest',
                            '--result', str(result), '--', str(file)],
                           cwd=self.repo, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            parsed = public.parse_results(result)
            self.assertEqual(parsed['counts'][expected], 1)
            self.assertFalse(any('framework:execution' in value for value in parsed['case_ids']))
        self.run_test('existing', argv=[sys.executable, '-m', 'unittest',
                      str(self.repo / 'test_existing.py'), str(self.repo / 'test_existing.py')])
        _, task = public.load(self.path)
        parsed = public.verify_run(self.path, task, 'existing', 'after', public.source(self.repo))
        self.assertEqual(parsed['counts']['passed'], 1)
        self.assertEqual(len(parsed['duplicate_selections']), 1)

    def test_existing_nonfirst_test_can_be_selected(self):
        # A previous normal test remains a valid selected regression even when
        # another declaration precedes it in the same committed test module.
        """Verify existing nonfirst test can be selected."""
        self.history_fixture()
        self.update(lambda task: task['tests']['existing'].update(paths=['regression.py']))
        self.run_test('existing', argv=[sys.executable, '-m', 'unittest',
                      str(self.repo / 'regression.py') + '::SharedRegression.test_twice'])
        _, task = public.load(self.path)
        parsed = public.verify_run(self.path, task, 'existing', 'after', public.source(self.repo))
        self.assertEqual(parsed['counts']['passed'], 1)

    def test_pynative_mode_is_observed_and_graph_relabeling_is_rejected(self):
        # This is a fake MindSpore context module in an isolated fixture, not an
        # NPU/real MindSpore result. It tests the actual result-hook observation.
        """Verify pynative mode is observed and graph relabeling is rejected."""
        self.write('mindspore.py', '__version__="fixture-context-only"\nPYNATIVE_MODE=1\n'
                   'GRAPH_MODE=0\nmode=0\nimport os\n'
                   'def set_context(**kw):\n    global mode\n'
                   '    mode=0 if os.getenv("FIXTURE_FORCE_GRAPH") else kw.get("mode",mode)\n'
                   'def get_context(key):\n    return mode\n'
                   'import sys\ncontext=sys.modules[__name__]\n')
        self.write('test_existing.py', 'import unittest\nimport mindspore as ms\nclass Existing(unittest.TestCase):\n'
                   '    def test_stable(self):\n        ms.set_context(mode=ms.PYNATIVE_MODE)\n'
                   '        self.assertTrue(True)\n'
                   '    def test_graph(self):\n        ms.set_context(mode=ms.GRAPH_MODE)\n'
                   '        self.assertTrue(True)\n')
        self.git('add', '.')
        self.git('commit', '--amend', '--no-edit', '-q')
        self.update(lambda task: task['scope'].update(
            {'mindspore.py': 'Fake context protocol fixture', 'test_existing.py': 'Context scenarios'}))
        self.update(lambda task: task['tests']['lint'].update(scope_paths=list(task['scope'])))
        self.update(lambda task: task['tests']['existing'].update(category='pynative'))
        self.update(lambda task: task['tests']['new'].update(category='pynative'))
        self.update(lambda task: task['pynative'].update(applicable=True))
        for force_graph, valid in (('', True), ('1', False)):
            with patch.dict(os.environ, {'FIXTURE_FORCE_GRAPH': force_graph}):
                self.run_test('existing', argv=[sys.executable, '-m', 'unittest',
                              str(self.repo / 'test_existing.py') + '::Existing.test_stable'])
            _, task = public.load(self.path)
            if valid:
                parsed = public.verify_run(self.path, task, 'existing', 'after', public.source(self.repo))
                self.assertEqual(parsed['execution_modes']['version'], 'fixture-context-only')
            else:
                with self.assertRaisesRegex(ValueError, 'Graph or unobserved'):
                    public.verify_run(self.path, task, 'existing', 'after', public.source(self.repo))

    def test_owned_hook_reports_only_actually_loaded_artifacts(self):
        """Verify owned hook reports only actually loaded artifacts."""
        import _struct
        actual = Path(_struct.__file__).resolve()
        absent = self.directory / 'not-loaded.so'
        absent.write_bytes(b'not a loaded build output')
        test = self.directory / 'test_loaded.py'
        test.write_text('import unittest\nimport _struct\nclass Loaded(unittest.TestCase):\n'
                        '    def test_actual(self):\n        self.assertEqual(_struct.calcsize("b"), 1)\n',
                        encoding="utf-8")
        report = self.directory / 'loaded.json'
        helper = Path(public.__file__).with_name('public_test_runner.py')
        proc = subprocess.run([sys.executable, str(helper), '--framework', 'unittest', '--result', str(report),
                               '--observe-artifact', str(actual), '--observe-artifact', str(absent), '--', str(test)],
                              cwd=self.repo, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        self.assertEqual(proc.returncode, 0)
        loaded = public.parse_results(report)['loaded_artifacts']
        self.assertEqual(loaded, {str(actual): digest(actual)})

    def test_init_head_is_a_fixed_baseline_after_development_commit(self):
        """Verify init head is a fixed baseline after development commit."""
        _, original = public.load(self.path)
        first = self.git('rev-parse', 'HEAD')
        directory = self.root / 'from-head'
        self.quiet(public.init, argparse.Namespace(repo=str(self.repo), base='HEAD', name='head-feature',
                   directory=str(directory), target_repo='mindspore/mindspore',
                   target_branch='master', component='tooling'))
        self.path = directory / 'task.json'
        self.directory = directory
        _, fresh = public.load(self.path)
        for key in ('materials', 'pynative', 'delivery', 'tests',
                    'lint_tools', 'lint_versions', 'publication_authorized'):
            fresh[key] = original[key]
        fresh['scope'] = {'regression.py': 'Add a normal edge regression'}
        fresh['tests']['lint']['scope_paths'] = ['regression.py']
        operator_task.save(self.path, fresh)
        self.review_report = directory / 'review.md'
        self.review_report.write_text(
            'Independent fixture review of final source and actual hook reports. No blockers.', encoding="utf-8")
        (directory / 'issue.md').write_text('# [Feature]: shared-feature\n背景\n工具返回错误。\n方案\n修复并回归。\n', encoding="utf-8")
        self.baseline = self.root / 'head-before'
        self.git('worktree', 'add', '--detach', str(self.baseline), first)
        self.write('regression.py', (self.repo / 'regression.py').read_text(encoding="utf-8") +
                   '\n    def test_edge(self):\n        self.assertEqual(component.twice(3), 6)\n')
        self.git('add', '.')
        self.git('commit', '-qm', 'Add edge regression after initializing from HEAD')
        self.prepare()
        self.assertEqual(self.check(), 0)
        _, task = public.load(self.path)
        self.assertEqual(task['base_ref'], 'HEAD')
        self.assertEqual(task['base_commit'], first)

    def test_pytest_owned_hooks_preserve_real_baseline_failure_and_final_success(self):
        """Verify pytest owned hooks preserve real baseline failure and final success."""
        executable = os.environ.get('PUBLIC_TEST_PYTEST_PYTHON', sys.executable)
        probe = subprocess.run([executable, '-c', 'import pytest'], capture_output=True, check=False)
        if probe.returncode:
            self.skipTest('pytest is not installed for the selected optional test interpreter')
        for phase, source, rc in (('before', self.baseline, 1), ('after', self.repo, 0)):
            self.assertEqual(self.run_test('new', phase, source=source,
                argv=[executable, '-m', 'pytest', '-q', str(self.repo / 'regression.py')]), rc)
            _, task = public.load(self.path)
            parsed = public.verify_run(self.path, task, 'new', phase, public.source(self.repo))
            self.assertEqual(parsed['counts']['failed' if phase == 'before' else 'passed'], 1)

    def fake_remote(self, task, *, scope=None, fork='contributor/mindspore', state='open'):
        """Build complete fake Issue and PR responses from the actual local repository."""
        issue_text = (self.directory / 'issue.md').read_text(encoding="utf-8")
        title, _, content = issue_text.partition('\n')
        issue = {'number': 'I123', 'title': title.removeprefix('# '), 'body': content,
                 'labels': ['feature'], 'repository': {'full_name': task['target_repo']}}
        pr = {'number': '42', 'state': state, 'draft': False, 'title': task['delivery']['pr_title'],
              'body': (self.directory / 'pr.md').read_text(encoding="utf-8")
                      if (self.directory / 'pr.md').exists() else '',
              'head': {'sha': self.git('rev-parse', 'HEAD'), 'ref': 'public-feature', 'repo': {'full_name': fork}},
              'base': {'ref': 'master', 'repo': {'full_name': 'mindspore/mindspore'}}}
        response = {'pr': pr, 'commits': [{'sha': sha} for sha in
                    self.git('rev-list', task['base_commit'] + '..HEAD').splitlines()],
                    'files': [{'filename': name} for name in (scope or task['scope'])], 'issues': [{'number': 'I123'}]}
        return issue, response

    def test_publication_gate_dispatch_requires_authorization_review_and_remote_check(self):
        """Verify publication gate dispatch requires authorization review and remote check."""
        self.prepare()
        _, task = public.load(self.path)
        issue, _ = self.fake_remote(task)
        with patch('remote_readback.fetch_issue', return_value=issue):
            self.check(remote=True)
        operator_task.save(self.directory / 'publication.json', {'kind': 'public_feature', 'status': 'ready',
                           'binding': public.material_binding(self.path, task),
                           'source': operator_task.snapshot(self.repo),
                           'check_sha256': digest(self.directory / 'check-public.json')})
        delivery_evidence.validate_publication_gate(self.path)
        self.update(lambda task: task.update(publication_authorized=False))
        with self.assertRaises(ValueError):
            delivery_evidence.validate_publication_gate(self.path)

    def test_publish_reuses_backend_and_strict_remote_readback(self):
        """Verify publish reuses backend and strict remote readback."""
        self.prepare()
        self.git('remote', 'add', 'origin', 'https://github.com/contributor/mindspore.git')
        _, task = public.load(self.path)
        issue, response = self.fake_remote(task)
        def ensure(path):
            """Validate the publication gate and return the fake server response."""
            delivery_evidence.validate_publication_gate(path)
            self.update(lambda task: task['delivery'].update(pr='42'))
            return response['pr']
        with patch('github_delivery_pr.ensure_pr', side_effect=ensure) as backend, \
                patch('remote_readback.fetch_issue', return_value=issue), \
                patch('remote_readback.fetch_pr', return_value=response):
            self.assertEqual(self.quiet(public.publish, argparse.Namespace(task=str(self.path))), 0)
            backend.assert_called_once_with(self.path)
        self.assertEqual(json.loads((self.directory / 'publication.json').read_text(encoding="utf-8"))
                         ['status'], 'delivered')

    def test_remote_closed_wrong_fork_or_scope_rejected(self):
        """Verify remote closed wrong fork or scope rejected."""
        self.prepare()
        self.git('remote', 'add', 'origin', 'https://github.com/contributor/mindspore.git')
        self.update(lambda task: task['delivery'].update(pr='42'))
        _, task = public.load(self.path)
        for overrides in ({'state': 'closed'}, {'fork': 'someone/mindspore'}, {'scope': ['component.py']}):
            issue, response = self.fake_remote(task, **overrides)
            with patch('remote_readback.fetch_issue', return_value=issue), \
                    patch('remote_readback.fetch_pr', return_value=response), self.assertRaises(ValueError):
                self.check(remote=True, delivered=True)

    def test_local_check_cannot_be_used_as_publication_gate(self):
        """Verify local check cannot be used as publication gate."""
        self.prepare()
        self.check()
        _, task = public.load(self.path)
        operator_task.save(self.directory / 'publication.json', {'kind': 'public_feature', 'status': 'ready',
                           'binding': public.material_binding(self.path, task),
                           'source': operator_task.snapshot(self.repo),
                           'check_sha256': digest(self.directory / 'check-public.json')})
        with self.assertRaisesRegex(ValueError, 'check incomplete'):
            delivery_evidence.validate_publication_gate(self.path)

    def test_publish_requires_authorization_and_exclusive_lock(self):
        """Verify publish requires authorization and exclusive lock."""
        self.prepare()
        self.update(lambda task: task.update(publication_authorized=False))
        with patch('github_delivery_pr.ensure_pr') as backend, self.assertRaisesRegex(ValueError, 'authorization'):
            public.publish(argparse.Namespace(task=str(self.path)))
        backend.assert_not_called()
        self.update(lambda task: task.update(publication_authorized=True))
        with (self.directory / 'publication.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with patch('github_delivery_pr.ensure_pr') as backend, self.assertRaises(BlockingIOError):
                public.publish(argparse.Namespace(task=str(self.path)))
            backend.assert_not_called()

    def test_uncertain_publish_is_not_marked_delivered_or_blindly_retried(self):
        """Verify uncertain publish is not marked delivered or blindly retried."""
        self.prepare()
        _, task = public.load(self.path)
        issue, _ = self.fake_remote(task)
        with patch('remote_readback.fetch_issue', return_value=issue), \
                patch('github_delivery_pr.ensure_pr',
                      side_effect=ValueError('uncertain response; search before retry')) as backend, \
                self.assertRaisesRegex(ValueError, 'uncertain response'):
            public.publish(argparse.Namespace(task=str(self.path)))
        backend.assert_called_once_with(self.path)
        record = json.loads((self.directory / 'publication.json').read_text(encoding="utf-8"))
        self.assertEqual(record['status'], 'publication_unverified')
        with self.assertRaisesRegex(ValueError, 'gate stale'):
            delivery_evidence.validate_publication_gate(self.path)


if __name__ == '__main__':
    unittest.main()
