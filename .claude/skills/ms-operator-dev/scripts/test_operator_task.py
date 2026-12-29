"""Offline contract tests in temporary Git repos; these are not operator accuracy tests."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from contextlib import ExitStack
import unittest
from unittest.mock import patch

import operator_task as tasktool
import remote_readback

PR = '''**What type of PR is this?**
/kind bug

**What does this PR do / why do we need it**:
### 1. 接口变更与功能变化
修改 mindspore.mint.fixture，修复类型行为。
原接口：
```python
mint.fixture(input)
```
修改后接口：
```python
mint.fixture(input, dim=None)
```
PyTorch 官方接口：
```python
torch.fixture(input, dim=None)
```
官方文档：https://pytorch.org/docs/2.13/generated/torch.fixture.html 。
接口差异：无。

### 2. 实现与功能差异
PTA 与 MS 在目标输入的推导对齐；反向及限制已记录。

### 3. 执行模式支持
| 执行模式 | 原支持情况 | 本次支持情况 | 验证结果 |
|---|---|---|---|
| PyNative | 支持 | 支持 | 合成用例通过 |
| KBK（图模式） | 支持 | 支持 | 合成用例通过 |

### 4. 文档主要变更
中英文文档按接口变化检查。

**Which issue(s) this PR fixes**:
Fixes #I12

**Test Plan and Test result**:
### 1. 环境与基线
合成基线；PTA 和 ATK 状态单列。

### 2. 对拍方法
同输入比较 dtype、shape 和数值。

### 3. 验证硬件与结果
| 硬件类型 | 实际芯片 | PTA 对拍 | ATK | MS PyNative | MS KBK |
|---|---|---|---|---|---|
| A2 | 模拟 | 通过 | 未运行 | 通过 | 通过 |
| A5 | 未具备 | 未验证 | 未验证 | 未验证 | 未验证 |

### 4. 新增用例与存量回归
合成用例通过。

**Self-checklist**:
- [ ] **接口**：已核对
'''
LEGACY_PR = PR
PR = (PR.replace('### 1. 接口变更与功能变化', '### 1. 接口变更')
      .replace('### 2. 实现与功能差异', '### 2. 功能差异\n修复类型行为。\n\n### 3. 实现与剩余差异')
      .replace('### 3. 执行模式支持', '### 4. 执行模式支持')
      .replace('### 4. 文档主要变更', '### 5. 文档主要变更')
      .replace('| 模拟 | 通过 |', '| 模拟 | 修复前 0/1，修复后 1/1 |'))
ISSUE_TEMPLATE = '''title: "[Feature]: "
labels: ["feature"]
body:
- type: textarea
  attributes:
    label: 🚀 背景描述
- type: textarea
  attributes:
    label: 设计思路
'''
ISSUE = {'number': 'I12', 'title': '[Feature]: 离线样例',
         'body': '## 🚀 背景描述\n验证工具。\n## 设计思路\n临时仓库。',
         'labels': [{'name': 'feature'}], 'repository': {'full_name': 'example/ms'}}


class TaskChecks(unittest.TestCase):
    """Offline TaskChecks contract checks."""
    def setUp(self):
        self.temp = ExitStack()
        self.addCleanup(self.temp.close)
        self.root = Path(self.temp.enter_context(tempfile.TemporaryDirectory()))
        self.repo = self.root / 'repo'
        self.repo.mkdir()
        self.git('init', '-q')
        self.git('config', 'user.email', 'fixture@example.invalid')
        self.git('config', 'user.name', 'Fixture')
        self.write(tasktool.PR_TEMPLATE, PR)
        self.write(tasktool.ISSUE_TEMPLATE, ISSUE_TEMPLATE)
        self.write('.claude/skills/ms-common-document/SKILL.md', '---\nname: ms-document\n---\nFixture.\n')
        self.write('op.txt', 'old\n')
        self.git('add', '.')
        self.git('commit', '-qm', 'initial fixture')
        self.git('branch', 'target')
        self.directory = self.root / 'evidence'
        args = argparse.Namespace(repo=str(self.repo), base='target', operator='mint.fixture',
                                  mode='repair', directory=str(self.directory),
                                  target_repo='example/ms', target_branch='next_gen')
        with contextlib.redirect_stdout(io.StringIO()):
            tasktool.init(args)
        self.path = self.directory / 'task.json'
        self.task = json.loads(self.path.read_text())
        self.task.pop('workflow_contract', None)  # Legacy-record compatibility; new gates tested separately.
        self.task['scope'] = {'op.txt': 'fixture operator change'}
        self.task['analysis'] = {k: 'fixture evidence' for k in self.task['analysis']}
        self.task['manual_review'] = {k: 'fixture assessment, not operator proof' for k in self.task['manual_review']}
        self.task['api_changed'] = False
        self.task['public_mechanism_status'] = 'existing_sufficient'
        self.task['delivery']['issue'] = 'I12'
        self.task['delivery']['pr'] = '7'
        for k, v in self.task['tests'].items():
            v.update(verdict='passed', effective_checks=1, summary='synthetic command receipt')
        self.persist()
        (self.directory / 'pr.md').write_text(PR)
        self.write('op.txt', 'new\n')
        self.git('add', '.')
        self.git('commit', '-qm', 'fix: update fixture operator')

    def tearDown(self):
        self.temp.close()

    def git(self, *args):
        return subprocess.check_output(['git', '-C', str(self.repo), *args], text=True).strip()

    def write(self, file, text):
        path = self.repo / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def persist(self):
        tasktool.save(self.path, self.task)

    def execute(self, kind, code='print("offline fixture")'):
        args = argparse.Namespace(task=str(self.path), kind=kind, cwd=None, source_repo=None,
                                  command=[sys.executable, '-c', code])
        with contextlib.redirect_stdout(io.StringIO()):
            return tasktool.run(args)

    def ready(self):
        if self.task['mode'] == 'repair':
            from test_paired_results import make_pair
            make_pair(self.directory, self.task, self.git('rev-parse', 'HEAD^{tree}'))
        self.task['quality'] = self.quality_fixture()
        self.persist()
        for kind in self.task['tests']:
            self.execute(kind)
        with contextlib.redirect_stdout(io.StringIO()):
            tasktool.lint(argparse.Namespace(task=str(self.path), python=sys.executable))

    def ref(self, path):
        return {'path': str(path), 'sha256': tasktool.digest(path)}

    def quality_fixture(self):
        """Quality fixture."""
        proof = self.directory / 'review.txt'
        proof.write_text('Synthetic evidence for offline checker tests; not operator validation.\n')
        raw = self.directory / 'methods.jsonl'
        raw.write_text(json.dumps({'case': 'Case.test', 'status': 'passed', 'events': [
            {'status': 'passed', 'comparisons': [{'passed': True, 'numerical_validation': True,
                                                'dtype_check': 'passed', 'shape_check': 'passed'}]}]}) + '\n')
        quality = tasktool.quality_contracts.blank()
        quality['behavior_contract'] = {'status': 'reviewed', 'cases': [{
            'feature': 'fixture dtype', 'chip': 'A2', 'input': 'float32 tensor',
            'validation': 'runtime', 'pta_result': 'accepted',
            'pta_observation': 'synthetic successful call',
            'ms_target': 'accept float32', 'change': 'verify changed API behavior',
            'source': 'torch fixture 2.13', 'evidence': [self.ref(proof)]}]}
        runtime = self.directory / 'runtime.json'
        runtime.write_text(json.dumps({'loaded_artifacts': [self.ref(self.repo / 'op.txt')]}))
        quality['build_provenance'] = {'status': 'reviewed',
            'source_tree': self.git('rev-parse', 'HEAD^{tree}'),
            'inputs': [self.ref(self.repo / 'op.txt')], 'generation': 'not_applicable',
            'reason': 'Synthetic fixture has no code generation', 'artifacts': [self.ref(self.repo / 'op.txt')],
            'runtime_reports': [self.ref(runtime)],
            'probes': [{'file': self.ref(self.repo / 'op.txt'), 'contains': ['new'],
                        'reason': 'Synthetic changed content, not a real binary'}]}
        quality['execution_modes'] = {'status': 'reviewed', 'rows': [
            {'mode': mode, 'previously_supported': True, 'required': True, 'basis': [self.ref(proof)],
             'requirements': [{'id': 'fixture-regression', 'covers': ['regression', 'changed_behavior'], 'report': {},
                               'selector': {'kind': 'rows', 'input': {'case': 1}}}]}
            for mode in ('PyNative', 'KBK')]}
        for mode in ('PyNative', 'KBK'):
            file = self.directory / (mode + '.json')
            file.write_text(json.dumps({'rows': [{'mode': mode, 'input': {'case': 1},
                'status': 'passed', 'comparisons': [{'dtype': 'float32'}]}]}))
            requirements = quality['execution_modes']['rows'][0 if mode == 'PyNative' else 1]['requirements']
            requirements[0]['report'] = self.ref(file)
        quality['chip_coverage'] = {'status': 'reviewed', 'implementation_chips': ['A2', 'A5'],
            'validation_chips': ['A2'], 'scope_basis': [self.ref(proof)],
            'pta_entries': [self.ref(proof)], 'exclusions': [], 'branches': [{
                'id': 'common', 'chips': ['A2', 'A5'], 'condition': 'common dispatch',
                'pta_sources': [self.ref(proof)], 'ms_plan': 'same synthetic path',
                'implementation': 'existing', 'ms_sources': [self.ref(self.repo / 'op.txt')]}]}
        quality['support_matrix'] = {'status': 'reviewed', 'rows': [{
            'chip': chip, 'dtype': 'float32', 'forward': 'supported', 'backward': 'supported',
            'branches': ['common'], 'validation': 'runtime' if chip == 'A2' else 'source_only',
            'sources': [self.ref(self.repo / 'op.txt')], 'tests': [self.ref(proof)],
            'reason': 'Offline fixture; A5 is source only'} for chip in ('A2', 'A5')]}
        quality['output_memory'] = {'status': 'not_applicable', 'reason': 'No tensors in synthetic fixture'}
        quality['acceptance'] = {'status': 'reviewed', 'kind': 'numerical',
                                 'raw_reports': [self.ref(raw)], 'exceptions': [], 'whole_suite_passed': True}
        quality['documentation'] = {'status': 'not_applicable', 'reason': 'No API change in fixture'}
        if self.task['mode'] == 'new' or self.task['api_changed']:
            quality['documentation'] = {
                'status': 'reviewed', 'skill': self.ref(self.repo / '.claude/skills/ms-common-document/SKILL.md'),
                'english': [self.ref(self.repo / p) for p in self.task['docs']['en']],
                'chinese': [self.ref(self.repo / p) for p in self.task['docs']['zh']],
                'checks': {k: {'status': 'passed', 'evidence': [self.ref(proof)]}
                           for k in ('source_format', 'dtype_support', 'bilingual', 'examples')},
                'build': {'status': 'not_run', 'reason': 'Offline fixture, no Sphinx execution'},
            }
        quality['logs'] = {'status': 'reviewed', 'files': [self.ref(proof)], 'findings': []}
        quality['retrospective'] = {'status': 'complete', 'user_summary': 'No new skill gap in synthetic fixture.',
            'events': [{'observed': 'Offline fixture only.', 'category': 'no_new_gap',
                        'action': 'No production change.', 'verification': 'Offline checks only.',
                        'evidence': [self.ref(proof)]}]}
        return quality

    def remote(self):
        sha = self.git('rev-parse', 'HEAD')
        return {'pr': {'state': 'open', 'draft': False, 'head': {'sha': sha},
                       'base': {'ref': 'next_gen', 'repo': {'full_name': 'example/ms'}},
                       'body': PR},
                'commits': [{'sha': sha}], 'files': [{'filename': f} for f in tasktool.files_changed(self.task)],
                'issues': [{'number': 'I12'}]}

    def check(self, stage='pre-push', remote=None):
        with patch.object(remote_readback, 'fetch_issue', return_value=ISSUE), \
             patch.object(remote_readback, 'fetch_pr', return_value=remote or self.remote()), \
             contextlib.redirect_stdout(io.StringIO()):
            rc = tasktool.check(argparse.Namespace(task=str(self.path), stage=stage))
        return rc, json.loads((self.directory / ('check-' + stage + '.json')).read_text())

    def test_local_failure_does_not_query_remote(self):
        self.ready()
        self.task['quality']['execution_modes']['rows'][1]['requirements'] = []
        self.persist()
        with patch.object(tasktool, 'check_remote') as remote:
            self.assertEqual(self.check()[0], 1)
            remote.assert_not_called()

    def test_complete_offline_fixture(self):
        self.ready()
        self.assertEqual(self.check()[0], 0)
        self.assertEqual(self.check('delivered')[0], 0)

    def test_delivered_requires_open_non_draft_pr(self):
        self.ready()
        for state, draft in (('open', True), ('open', None), ('closed', False)):
            with self.subTest(state=state, draft=draft):
                remote = self.remote()
                remote['pr'].update(state=state, draft=draft)
                self.assertEqual(self.check('delivered', remote)[0], 1)

    def test_pre_push_rejects_partial_lint_receipt_marked_passed(self):
        self.ready()
        file = sorted((self.directory / 'runs').glob('*-lint.json'))[-1]
        record = json.loads(file.read_text())
        record['details'].pop('local_checks')
        record['details']['passed'] = True
        tasktool.save(file, record)
        self.assertEqual(self.check()[0], 1)

    def test_missing_retrospective_cannot_finish(self):
        self.ready()
        self.task['quality']['retrospective']['user_summary'] = ''
        self.persist()
        self.assertEqual(self.check('delivered')[0], 1)

    def test_unknown_support_state_is_rejected(self):
        self.ready()
        self.task['quality']['support_matrix']['rows'][0]['forward'] = 'unknown'
        self.persist()
        self.assertEqual(self.check()[0], 1)

    def test_declared_out_exclusion_keeps_partial_coverage_visible(self):
        """Test declared out exclusion keeps partial coverage visible."""
        self.ready()
        path = self.directory / 'methods.jsonl'
        row = json.loads(path.read_text())
        row['events'].append({'status': 'excluded_out', 'kwargs': {'out': {'tensor': True}},
                              'reason': 'out= explicitly outside phase-one scope'})
        path.write_text(json.dumps(row) + '\n')
        spec = self.task['quality']['acceptance']
        spec.update(raw_reports=[self.ref(path)], excluded_out_calls=1,
                    whole_call_coverage=False, scope_note='out= is outside this API scope.')
        self.persist()
        self.assertEqual(self.check()[0], 0)
        row['events'][1]['kwargs'] = {}
        path.write_text(json.dumps(row) + '\n')
        spec['raw_reports'] = [self.ref(path)]
        self.persist()
        self.assertEqual(self.check()[0], 1)

    def test_expected_exception_in_passing_method_is_not_numerical(self):
        """Test expected exception in passing method is not numerical."""
        self.ready()
        path = self.directory / 'methods.jsonl'
        numeric = json.loads(path.read_text())
        expected = {'case': 'Case.expected_device_error', 'status': 'passed', 'events': [{
            'status': 'both_raised', 'pta_error': 'Expected all tensors on the same device',
            'exception_source': 'source_assertion', 'phase': 'isolated_exception_check',
            'negative_check': {'status': 'rejected', 'error': 'same device required', 'phase': 'forward'},
            'exception_contract': {'type_matches': True, 'message_matches': True,
                                   'phase_matches': True},
            'difference': None, 'comparisons': []}]}
        path.write_text(json.dumps(numeric) + '\n' + json.dumps(expected) + '\n')
        self.task['quality']['acceptance']['raw_reports'] = [self.ref(path)]
        self.persist()
        self.assertEqual(self.check()[0], 0)
        expected['events'][0]['exception_contract']['type_matches'] = False
        path.write_text(json.dumps(numeric) + '\n' + json.dumps(expected) + '\n')
        self.task['quality']['acceptance']['raw_reports'] = [self.ref(path)]
        self.persist()
        self.assertEqual(self.check()[0], 1)

    def test_upstream_failure_keeps_prior_numeric_calls_and_verified_rejection(self):
        """Test upstream failure keeps prior numeric calls and verified rejection."""
        self.ready()
        raw = self.directory / 'methods.jsonl'
        original = json.loads(raw.read_text())
        baseline = self.directory / 'upstream-methods.jsonl'
        baseline.write_text(json.dumps({'case': 'Case.upstream', 'status': 'error',
                                        'errors': ['Input data type should not be float64']}) + '\n')
        good = {'status': 'passed', 'comparisons': [{'passed': True,
                'numerical_validation': True, 'dtype_check': 'passed', 'shape_check': 'passed'}]}
        bad = {'status': 'both_raised', 'exception_source': 'pta_call',
               'phase': 'isolated_exception_check', 'pta_error': 'Input data type should not be float64',
               'negative_check': {'status': 'rejected', 'error': 'dtype unsupported', 'phase': 'forward'},
               'exception_contract': {'source': 'pta_call', 'phase_matches': True,
                                      'entry_matches': True}, 'difference': None, 'comparisons': []}
        upstream = {'case': 'Case.upstream', 'status': 'upstream_failure', 'events': [good, bad]}
        raw.write_text(json.dumps(original) + '\n' + json.dumps(upstream) + '\n')
        self.task['tests']['pta']['effective_checks'] = 2
        spec = self.task['quality']['acceptance']
        spec.update(raw_reports=[self.ref(raw)], whole_suite_passed=False, exceptions=[{
            'case': 'Case.upstream', 'category': 'upstream_failure', 'raw_status': 'upstream_failure',
            'baseline': self.ref(baseline), 'evidence': [self.ref(raw)]}])
        self.persist()
        self.assertEqual(self.check()[0], 0)
        bad['exception_contract']['phase_matches'] = False
        raw.write_text(json.dumps(original) + '\n' + json.dumps(upstream) + '\n')
        spec['raw_reports'] = [self.ref(raw)]
        spec['exceptions'][0]['evidence'] = [self.ref(raw)]
        self.persist()
        self.assertEqual(self.check()[0], 1)

    def test_upstream_failure_requires_exact_record_for_target_mismatch(self):
        """Test upstream failure requires exact record for target mismatch."""
        self.ready()
        raw = self.directory / 'methods.jsonl'
        original = json.loads(raw.read_text())
        baseline = self.directory / 'upstream-methods.jsonl'
        baseline.write_text(json.dumps({'case': 'Case.upstream', 'status': 'error',
                                        'errors': ['original assertion failed']}) + '\n')
        good = {'status': 'passed', 'comparisons': [{'passed': True,
                'numerical_validation': True, 'dtype_check': 'passed', 'shape_check': 'passed'}]}
        bad = {'index': 1, 'call': 'fixture', 'status': 'mismatch',
               'phase': 'native_backward', 'error': 'gradient values differ'}
        upstream = {'case': 'Case.upstream', 'status': 'upstream_failure', 'events': [good, bad]}
        raw.write_text(json.dumps(original) + '\n' + json.dumps(upstream) + '\n')
        self.task['tests']['pta']['effective_checks'] = 2
        spec = self.task['quality']['acceptance']
        spec.update(raw_reports=[self.ref(raw)], whole_suite_passed=False, exceptions=[{
            'case': 'Case.upstream', 'category': 'upstream_failure',
            'raw_status': 'upstream_failure', 'baseline': self.ref(baseline),
            'evidence': [self.ref(raw)],
            'upstream_difference': [{'index': 1, 'call': 'fixture',
                                     'status': 'mismatch', 'phase': 'native_backward',
                                     'error_signature': 'gradient values differ'}]}])
        self.persist()
        self.assertEqual(self.check()[0], 0)
        spec['exceptions'][0]['upstream_difference'][0]['error_signature'] = 'unseen error'
        self.persist()
        self.assertEqual(self.check()[0], 1)

    def test_retained_difference_counts_only_passing_target_calls(self):
        """Test retained difference counts only passing target calls."""
        self.ready()
        raw = self.directory / 'methods.jsonl'
        original = json.loads(raw.read_text())
        good = {'status': 'passed', 'comparisons': [{'passed': True,
                'numerical_validation': True, 'dtype_check': 'passed', 'shape_check': 'passed'}]}
        bad = {'status': 'mismatch', 'call': 'clone', 'phase': 'native_backward',
               'error': 'Gradient presence differs'}
        retained = {'case': 'Case.retained', 'status': 'parity_failure',
                    'events': [good, bad]}
        raw.write_text(json.dumps(original) + '\n' + json.dumps(retained) + '\n')
        self.task['tests']['pta']['effective_checks'] = 2
        spec = self.task['quality']['acceptance']
        spec.update(raw_reports=[self.ref(raw)], whole_suite_passed=False, exceptions=[{
            'case': 'Case.retained', 'category': 'retained_difference',
            'raw_status': 'parity_failure', 'basis_field': 'analysis',
            'condition': {'phase': 'native_backward'},
            'error_signature': 'Gradient presence differs', 'evidence': [self.ref(raw)]}])
        self.persist()
        self.assertEqual(self.check()[0], 0)
        bad['error'] = 'different error'
        raw.write_text(json.dumps(original) + '\n' + json.dumps(retained) + '\n')
        spec['raw_reports'] = [self.ref(raw)]
        spec['exceptions'][0]['evidence'] = [self.ref(raw)]
        self.persist()
        self.assertEqual(self.check()[0], 1)

    def test_target_only_counts_and_no_target_method_stays_unverified(self):
        """Test target only counts and no target method stays unverified."""
        self.ready()
        raw = self.directory / 'methods.jsonl'
        row = json.loads(raw.read_text())
        row['events'][0]['execution'] = {'actual_entry': 'mindspore.mint.fixture', 'public_api': True}
        unrelated = {'status': 'passed', 'execution': {'actual_entry': 'mindspore.Tensor.fixture_',
                     'public_api': False}, 'comparisons': [{'passed': True, 'numerical_validation': True,
                     'dtype_check': 'passed', 'shape_check': 'passed'}]}
        expected = {'status': 'both_raised', 'execution': {'actual_entry': 'mindspore.mint.fixture',
                    'public_api': True}, 'exception_source': 'source_assertion',
                    'phase': 'isolated_exception_check', 'pta_error': 'same device required',
                    'negative_check': {'status': 'rejected', 'error': 'same device required',
                                       'phase': 'forward'},
                    'exception_contract': {'type_matches': True, 'message_matches': True,
                                           'phase_matches': True},
                    'difference': None, 'comparisons': []}
        row['events'].extend([unrelated, expected])
        no_target = {'case': 'Case.unobserved', 'status': 'no_target_call',
                     'source_status': 'passed', 'comparison_status': 'not_observed', 'events': []}
        raw.write_text(json.dumps(row) + '\n' + json.dumps(no_target) + '\n')
        baseline = self.directory / 'original-methods.jsonl'
        baseline.write_text(json.dumps({'case': 'Case.unobserved', 'status': 'passed'}) + '\n')
        self.task['tests']['pta']['effective_checks'] = 2
        spec = self.task['quality']['acceptance']
        spec.update(raw_reports=[self.ref(raw)], whole_suite_passed=False,
                    target_public_only=True, count_expected_exceptions=True,
                    expected_exception_checks=1, exceptions=[{
                        'case': 'Case.unobserved', 'category': 'no_target_call',
                        'raw_status': 'no_target_call', 'reason': 'source did not call target API',
                        'baseline': self.ref(baseline), 'evidence': [self.ref(raw), self.ref(baseline)]}])
        self.persist()
        self.assertEqual(self.check()[0], 0)
        no_target['events'] = [unrelated]
        raw.write_text(json.dumps(row) + '\n' + json.dumps(no_target) + '\n')
        spec['raw_reports'] = [self.ref(raw)]
        spec['exceptions'][0]['evidence'] = [self.ref(raw), self.ref(baseline)]
        self.persist()
        self.assertEqual(self.check()[0], 1)

    def test_unclassified_method_cannot_be_hidden_by_zero_exit(self):
        self.ready()
        path = self.directory / 'methods.jsonl'
        path.write_text(json.dumps({'case': 'Case.test', 'status': 'parity_failure', 'events': []}) + '\n')
        self.task['quality']['acceptance'].update(raw_reports=[self.ref(path)], whole_suite_passed=False)
        self.persist()
        self.assertEqual(self.check()[0], 1)

    def test_declared_dtype_difference_is_tied_to_real_input(self):
        """Test declared dtype difference is tied to real input."""
        self.ready()
        path = self.directory / 'methods.jsonl'
        original = path.read_text()
        row = {'case': 'Case.double', 'status': 'parity_failure', 'events': [
            {'status': 'mismatch', 'args': [{'tensor': True, 'dtype': 'float64', 'shape': [1]}],
             'error': 'float64 unsupported'}]}
        path.write_text(original + json.dumps(row) + '\n')
        self.task['scope_authorization'] = 'Fixture explicitly excludes float64.'
        spec = self.task['quality']['acceptance']
        spec.update(raw_reports=[self.ref(path)], whole_suite_passed=False, exceptions=[{
            'case': 'Case.double', 'category': 'declared_unsupported', 'raw_status': 'parity_failure',
            'basis_field': 'scope_authorization', 'condition': {'dtype': 'float64'},
            'error_signature': 'float64 unsupported', 'evidence': [self.ref(path)]}])
        self.persist()
        self.assertEqual(self.check()[0], 0)
        row['events'][0]['args'][0]['dtype'] = 'float32'
        path.write_text(original + json.dumps(row) + '\n')
        spec['raw_reports'] = [self.ref(path)]
        spec['exceptions'][0]['evidence'] = [self.ref(path)]
        self.persist()
        self.assertEqual(self.check()[0], 1)

    def test_scoped_public_mechanism_failure_can_finish_with_visible_deferment(self):
        """Test scoped public mechanism failure can finish with visible deferment."""
        self.ready()
        raw = self.directory / 'methods.jsonl'
        original = raw.read_text()
        failed = {'case': 'Case.complex_half', 'status': 'parity_failure', 'events': [
            {'status': 'mismatch', 'args': [{'tensor': True, 'dtype': 'complex32', 'shape': [1]}],
             'error': 'complex32 dtype unavailable'}]}
        raw.write_text(original + json.dumps(failed) + '\n')
        proof = self.directory / 'review.txt'
        self.task['public_mechanism_status'] = 'scoped_deferred'
        self.task['public_mechanism_cases'] = [{
            'id': 'complex32-a2', 'condition': {'dtype': 'complex32'},
            'impact': 'one dtype branch of the parity test',
            'unaffected_core_path': 'float32 forward and backward passed',
            'mechanism': 'shared complex32 dtype support', 'reason': 'case-local public type gap',
            'evidence': [self.ref(proof)]}]
        self.task['tests']['pta'].update(verdict='passed_with_deferred', summary='one exact case deferred')
        self.task['quality']['acceptance'].update(raw_reports=[self.ref(raw)], whole_suite_passed=False,
            exceptions=[{'case': 'Case.complex_half', 'category': 'shared_mechanism_deferred',
                         'deferred_id': 'complex32-a2', 'raw_status': 'parity_failure',
                         'condition': {'dtype': 'complex32'}, 'error_signature': 'complex32 dtype unavailable',
                         'evidence': [self.ref(raw)]}])
        body = PR.replace('### 4. 执行模式支持',
            '### 公共机制延期场景\ncomplex32-a2：complex32 输入失败，未计入通过；float32 核心路径通过。\n'
            '原始套件部分通过，后续补公共 complex32 类型。\n\n### 4. 执行模式支持')
        (self.directory / 'pr.md').write_text(body)
        self.persist()
        self.assertEqual(self.execute('pta', code='raise SystemExit(1)'), 1)
        self.assertEqual(self.check()[0], 0)
        (self.directory / 'pr.md').write_text(PR)
        self.assertEqual(self.check()[0], 1)

    def test_zero_exit_does_not_clear_error_logs(self):
        self.ready()
        log = self.directory / 'nested.log'
        log.write_text('[ERROR] unresolved receive error 107002\n')
        self.task['quality']['logs']['files'] = [self.ref(log)]
        self.persist()
        self.assertEqual(self.check()[0], 1)

    def test_new_operator_required_native_is_checked(self):
        self.ready()
        self.task['mode'] = 'new'
        self.persist()
        self.execute('native', 'raise SystemExit(3)')
        rc, report = self.check()
        self.assertEqual(rc, 1)
        self.assertIn('native execution', {x['check'] for x in report['errors']})

    def test_reuse_records_no_execution_and_checks_original_log(self):
        """Test reuse records no execution and checks original log."""
        self.ready()
        self.write('docs/api/note.rst', 'Documentation only\n')
        self.git('add', '.')
        self.git('commit', '--amend', '-qm', 'fix: clarify documentation')
        with contextlib.redirect_stdout(io.StringIO()):
            tasktool.reuse(argparse.Namespace(task=str(self.path), kind='api', reason='Only API RST changed.'))
        record = tasktool.latest_receipt(self.path, 'api')
        self.assertEqual(record['commands'], [])
        self.assertFalse(record['details']['reuse']['executed'])
        tasktool.validate_receipt(self.path, self.task, 'api', tasktool.snapshot(self.repo))
        old = json.loads(tasktool.task_file(self.path, record['details']['reuse']['receipt']).read_text())
        tasktool.task_file(self.path, old['commands'][0]['log']).write_text('tampered')
        with self.assertRaises(ValueError):
            tasktool.validate_receipt(self.path, self.task, 'api', tasktool.snapshot(self.repo))

    def test_test_only_change_reuses_build_but_not_test_receipt(self):
        self.ready()
        self.write('tests/st/mint/test_fixture.py', 'pass\n')
        self.git('add', '.')
        self.git('commit', '--amend', '-qm', 'fix: update ST only')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(tasktool.reuse(
                argparse.Namespace(task=str(self.path), kind='build', reason='ST only.')), 0)
        with self.assertRaises(ValueError):
            tasktool.reuse(argparse.Namespace(task=str(self.path), kind='api', reason='ST only.'))

    def test_executable_python_change_cannot_reuse(self):
        self.write('mindspore/python/ms/op.py', 'def f():\n    return 1\n')
        self.git('add', '.')
        self.git('commit', '--amend', '-qm', 'fix: add executable fixture')
        self.execute('api')
        self.write('mindspore/python/ms/op.py', 'def f():\n    return 2\n')
        self.git('add', '.')
        self.git('commit', '--amend', '-qm', 'fix: change execution')
        with self.assertRaises(ValueError):
            tasktool.reuse(argparse.Namespace(task=str(self.path), kind='api', reason='Not documentation.'))

    def test_python_docstring_only_change_can_reuse(self):
        """Test python docstring only change can reuse."""
        file = 'mindspore/python/ms/op.py'
        self.write(file, 'def f():\n    """Old description."""\n    return 1\n')
        self.git('add', '.')
        self.git('commit', '--amend', '-qm', 'fix: add fixture')
        self.execute('api')
        self.write(file, 'def f():\n    """New description."""\n    return 1\n')
        self.git('add', '.')
        self.git('commit', '--amend', '-qm', 'fix: describe fixture')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(tasktool.reuse(
                argparse.Namespace(task=str(self.path), kind='api', reason='Docstring only.')), 0)

    def test_decorated_docstring_change_is_not_automatically_reusable(self):
        """Test decorated docstring change is not automatically reusable."""
        file = 'mindspore/python/ms/op.py'
        self.write(file, '@decorator\ndef f():\n    """Old."""\n    return 1\n')
        self.git('add', '.')
        self.git('commit', '--amend', '-qm', 'fix: decorated fixture')
        self.execute('api')
        self.write(file, '@decorator\ndef f():\n    """New."""\n    return 1\n')
        self.git('add', '.')
        self.git('commit', '--amend', '-qm', 'fix: change decorated doc')
        with self.assertRaises(ValueError):
            tasktool.reuse(argparse.Namespace(task=str(self.path), kind='api', reason='Decorator may read doc.'))

    def test_external_runner_change_invalidates_execution(self):
        runner = self.root / 'external.py'
        runner.write_text('print("original")\n')
        args = argparse.Namespace(task=str(self.path), kind='api', cwd=None, source_repo=None,
                                  command=[sys.executable, str(runner)])
        with contextlib.redirect_stdout(io.StringIO()):
            tasktool.run(args)
        runner.write_text('print("different")\n')
        with self.assertRaises(ValueError):
            tasktool.validate_receipt(self.path, self.task, 'api', tasktool.snapshot(self.repo))

    def test_new_operator_flow_with_bilingual_docs(self):
        """Test new operator flow with bilingual docs."""
        self.task.update(mode='new', api_changed=True)
        (self.directory / 'pr.md').write_text(
            LEGACY_PR.replace('/kind bug', '/kind feature')
              .replace('### 1. 接口变更与功能变化', '### 1. 算子定义与接口'))
        self.task['tests'].pop('native')
        for name in ('zh.rst', 'en_doc.yaml'):
            self.write(name, 'fixture documentation\n')
            self.task['scope'][name] = 'new API documentation'
        self.task['docs'] = {'zh': ['zh.rst'], 'en': ['en_doc.yaml']}
        self.persist()
        self.git('add', '.')
        self.git('commit', '--amend', '-qm', 'feat: add fixture operator')
        self.ready()
        self.assertEqual(self.check()[0], 0)
        remote = self.remote()
        remote['pr']['body'] = (self.directory / 'pr.md').read_text()
        self.assertEqual(self.check('delivered', remote)[0], 0)

    def test_new_task_defaults_to_both_implementation_chips(self):
        self.assertEqual(self.task['quality']['chip_coverage']['implementation_chips'], ['A2', 'A5'])
        self.assertEqual(self.task['quality']['chip_coverage']['validation_chips'], [])

    def test_chip_scope_is_checked_before_code(self):
        """Reject either single-chip omission at the actual before-code gate."""
        self.ready()
        self.assertEqual(self.check('before-code')[0], 0)
        for targets in (['A2'], ['A5']):
            with self.subTest(targets=targets):
                self.task['quality']['chip_coverage'].update(
                    implementation_chips=targets, validation_chips=targets)
                self.persist()
                rc, report = self.check('before-code')
                self.assertEqual(rc, 1)
                self.assertTrue(any(item['check'] == 'chip implementation coverage' for item in report['errors']))

    def test_planned_a5_branch_blocks_build_gate(self):
        self.ready()
        self.task['quality']['chip_coverage']['branches'][0]['implementation'] = 'planned'
        self.persist()
        self.assertEqual(self.check('before-code')[0], 0)
        rc, report = self.check('behavior')
        self.assertEqual(rc, 1)
        self.assertTrue(any('still planned' in item['detail'] for item in report['errors']))

    def test_final_check_rejects_omitted_a5_matrix_row(self):
        self.ready()
        self.task['quality']['support_matrix']['rows'].pop()
        self.persist()
        rc, report = self.check()
        self.assertEqual(rc, 1)
        self.assertTrue(any(item.get('section') == 'support_matrix' for item in report['errors']))

    def test_missing_analysis_does_not_pass(self):
        self.task['analysis'] = {}
        self.persist()
        self.assertEqual(self.check('before-code')[0], 1)

    def test_pending_shared_mechanism_stops_before_code(self):
        self.task['public_mechanism_status'] = 'blocked'
        self.persist()
        self.assertEqual(self.check('before-code')[0], 1)

    def test_failed_command_cannot_reuse_older_pass(self):
        self.ready()
        self.assertEqual(self.execute('pta', 'raise SystemExit(5)'), 5)
        self.assertEqual(self.check()[0], 1)

    def test_changed_log_is_rejected(self):
        self.ready()
        receipt = tasktool.latest_receipt(self.path, 'pta')
        tasktool.task_file(self.path, receipt['commands'][0]['log']).write_text('different report')
        self.assertEqual(self.check()[0], 1)

    def test_source_change_invalidates_evidence(self):
        self.ready()
        self.write('op.txt', 'newer\n')
        self.git('add', '.')
        self.git('commit', '--amend', '-qm', 'fix: newer implementation')
        self.assertEqual(self.check()[0], 1)

    def test_message_only_amend_keeps_tree_evidence(self):
        self.ready()
        self.git('commit', '--amend', '-qm', 'fix: clarify operator behavior')
        self.assertEqual(self.check()[0], 0)

    def test_extra_file_or_commit_is_rejected(self):
        self.ready()
        self.write('other.txt', 'unrelated')
        self.git('add', '.')
        self.git('commit', '-qm', 'other change')
        rc, report = self.check()
        self.assertEqual(rc, 1)
        failed = {e['check'] for e in report['errors']}
        self.assertIn('one commit', failed)
        self.assertIn('scope matches diff', failed)

    def test_dirty_or_untracked_source_is_rejected(self):
        self.ready()
        self.write('op.txt', 'uncommitted')
        self.write('missing_test.py', '# not committed')
        rc, report = self.check()
        failed = {e['check'] for e in report['errors']}
        self.assertEqual(rc, 1)
        self.assertIn('clean tracked source', failed)
        self.assertIn('no new untracked task files', failed)

    def test_clean_worktree_does_not_create_empty_untracked_name(self):
        self.ready()
        rc, report = self.check()
        self.assertEqual(rc, 0, report['errors'])
        self.assertNotIn('no new untracked task files', {e['check'] for e in report['errors']})

    def test_pta_behavior_evidence_is_required(self):
        self.ready()
        self.task['quality']['behavior_contract']['cases'][0]['evidence'] = []
        self.persist()
        rc, report = self.check()
        self.assertEqual(rc, 1)
        self.assertIn('quality evidence and retrospective', {e['check'] for e in report['errors']})

    def test_checker_output_cannot_be_its_own_evidence(self):
        self.ready()
        self.assertEqual(self.check()[0], 0)
        report = self.directory / 'check-pre-push.json'
        self.task['quality']['behavior_contract']['cases'][0]['evidence'] = [self.ref(report)]
        self.persist()
        rc, checked = self.check()
        self.assertEqual(rc, 1)
        self.assertIn('quality evidence and retrospective', {e['check'] for e in checked['errors']})

    def test_behavior_gate_runs_before_build_and_rejects_missing_evidence(self):
        """Test behavior gate runs before build and rejects missing evidence."""
        if self.task['mode'] == 'repair':
            from test_paired_results import make_pair
            make_pair(self.directory, self.task, self.git('rev-parse', 'HEAD^{tree}'))
        self.task['quality'] = self.quality_fixture()
        self.persist()
        self.assertEqual(self.check('behavior')[0], 0)
        self.task['quality']['behavior_contract']['cases'][0]['evidence'] = []
        self.persist()
        rc, report = self.check('behavior')
        self.assertEqual(rc, 1)
        self.assertIn('PTA behavior contract', {e['check'] for e in report['errors']})

    def test_source_only_pta_behavior_cannot_claim_runtime_acceptance(self):
        """Test source only pta behavior cannot claim runtime acceptance."""
        if self.task['mode'] == 'repair':
            from test_paired_results import make_pair
            make_pair(self.directory, self.task, self.git('rev-parse', 'HEAD^{tree}'))
        self.task['quality'] = self.quality_fixture()
        case = self.task['quality']['behavior_contract']['cases'][0]
        case.update(validation='source_only', pta_result='accepted', reason='A5 unavailable')
        self.persist()
        self.assertEqual(self.check('behavior')[0], 1)
        case['pta_result'] = 'unverified'
        self.persist()
        self.assertEqual(self.check('behavior')[0], 0)

    def test_repair_pr_accepts_separate_interface_function_and_implementation_sections(self):
        body = PR.replace('修复前 0/1，修复后 1/1', '修复前 2/3，修复后 3/3')
        tasktool.validate_pr_body(self.task, body)
        unchanged = body[:body.index('### 1. 接口变更')] + '### 1. 接口变更\n无\n\n' + body[body.index('### 2. 功能差异'):]
        tasktool.validate_pr_body(self.task, unchanged)
        for invalid in ('修复后 3/3', '修复前 2/4，修复后 3/3', '修复前 4/3，修复后 3/3'):
            with self.subTest(invalid=invalid), self.assertRaises(tasktool.CheckError):
                tasktool.validate_pr_body(self.task, body.replace('修复前 2/3，修复后 3/3', invalid))

    def test_pr_with_only_fixed_headings_is_rejected(self):
        """Test pr with only fixed headings is rejected."""
        self.ready()
        (self.directory / 'pr.md').write_text('''**What type of PR is this?**
/kind bug
**What does this PR do / why do we need it**:
增加接口。
**Which issue(s) this PR fixes**:
Fixes #I12
**Test Plan and Test result**:
离线测试。
**Self-checklist**:
- [ ] **接口**：已核对
''')
        rc, report = self.check()
        self.assertEqual(rc, 1)
        self.assertIn('PR draft template', {e['check'] for e in report['errors']})

    def test_zero_effective_checks_does_not_pass(self):
        self.ready()
        self.task['tests']['pta']['effective_checks'] = 0
        self.persist()
        self.assertEqual(self.check()[0], 1)

    def test_new_api_requires_both_changed_doc_sources(self):
        self.ready()
        self.task.update(mode='new', api_changed=True)
        self.persist()
        rc, report = self.check()
        self.assertEqual(rc, 1)
        self.assertIn('zh documentation', {e['check'] for e in report['errors']})
        self.assertIn('en documentation', {e['check'] for e in report['errors']})

    def test_wrong_publication_identity_scope_and_link_are_rejected(self):
        """Test wrong publication identity scope and link are rejected."""
        self.ready()
        for field in ('head', 'base', 'commits', 'files', 'issues', 'body'):
            remote = self.remote()
            if field == 'head':
                remote['pr']['head']['sha'] = '0' * 40
            elif field == 'base':
                remote['pr']['base']['ref'] = 'wrong'
            elif field == 'body':
                remote['pr']['body'] = PR + '\nchanged remotely\n'
            else:
                remote[field] = []
            with self.subTest(field=field):
                self.assertEqual(self.check('delivered', remote)[0], 1)

    def test_missing_template_section_or_issue_is_rejected(self):
        self.ready()
        (self.directory / 'pr.md').write_text(PR.replace('Fixes #I12', 'Fixes #I13'))
        self.assertEqual(self.check()[0], 1)
        with self.assertRaises(tasktool.CheckError):
            tasktool.validate_issue_body(self.task, {**ISSUE, 'body': '设计思路: incomplete'})

    def test_build_checkout_mismatch_is_rejected(self):
        other = self.root / 'other'
        subprocess.run(['git', 'clone', '-q', str(self.repo), str(other)], check=True)
        subprocess.run(['git', '-C', str(other), 'checkout', '-q', 'HEAD~1'], check=True)
        args = argparse.Namespace(task=str(self.path), kind='build', cwd=None, source_repo=str(other),
                                  command=[sys.executable, '-c', 'print(1)'])
        with self.assertRaises(tasktool.CheckError):
            tasktool.run(args)

    @patch.object(tasktool.lint_gates, 'run')
    def test_formatter_changes_require_amend_and_rerun(self, additional):
        # This fixture exercises the formatter; other gates have independent tests.
        """Test formatter changes require amend and rerun."""
        additional.return_value = ({'local_checks': {}}, [], [])
        self.write('scripts/format_source_code.sh', '#!/bin/bash\nexit 99\n')
        self.write('.clang-format', 'BasedOnStyle: Google\n')
        self.write('op.cc', 'BAD\n')
        self.git('add', '.')
        self.git('commit', '--amend', '-qm', 'fix: cpp fixture')
        bindir = self.root / 'bin'
        bindir.mkdir()
        fake = bindir / 'clang-format'
        fake.write_text('#!/bin/sh\nif [ "$1" = --version ]; then echo fixture-format; else sed s/BAD/GOOD/ "$2"; fi\n')
        fake.chmod(0o755)
        args = argparse.Namespace(task=str(self.path), python=sys.executable)
        with patch.dict(os.environ, {'PATH': str(bindir) + os.pathsep + os.environ['PATH']}), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(tasktool.lint(args), 1)
            self.assertEqual(self.git('status', '--porcelain'), '')
            self.write('op.cc', 'GOOD\n')
            self.git('add', 'op.cc')
            self.git('commit', '--amend', '--no-edit', '-q')
            self.assertEqual(tasktool.lint(args), 0)


    def python_lint_fixture(self, messages, code=4, raw=None):
        """Python lint fixture."""
        self.write('op.py', 'pass\n')
        self.write(tasktool.PYLINT_SKILL, "---\nname: ms-pylint-fix\n---\nDon't fix pylint issues: no-member\n")
        self.write('.jenkins/rules/pylint/pylintrc', '[MASTER]\n')
        self.write('.jenkins/check/config/filter_pylint.txt', '"mindspore/op.py" "unused-import"\n')
        self.write('.jenkins/check/config/whitelizard.txt', '')
        self.write('.jenkins/rules/markdownlint/markdownlint_mindspore.rb', 'all\n')
        self.git('add', '.')
        self.git('commit', '--amend', '-qm', 'fix: python fixture')
        executable = self.root / 'fixture-python'
        output = json.dumps(messages) if raw is None else raw
        executable.write_text('#!' + sys.executable + '\nimport sys\n'
                              'if "pymarkdown" in sys.argv:\n    print("0.9.33" if "version" in sys.argv else "")\n'
                              'elif "lizard" in sys.argv:\n'
                              '    if "--version" in sys.argv:\n        print("1.17.19")\n'
                              '    raise SystemExit(0)\n'
                              'elif "--version" in sys.argv:\n    print("fixture pylint")\n'
                              'else:\n    print(' + repr(output) + ')\n    raise SystemExit(' + str(code) + ')\n')
        executable.chmod(0o755)
        with contextlib.redirect_stdout(io.StringIO()):
            return tasktool.lint(argparse.Namespace(task=str(self.path), python=str(executable)))

    def test_pylint_keeps_raw_failure_but_applies_exact_existing_filter(self):
        rc = self.python_lint_fixture([{'path': 'op.py', 'symbol': 'unused-import'}])
        self.assertEqual(rc, 0)
        result = tasktool.latest_receipt(self.path, 'lint')
        self.assertEqual(result['commands'][-1]['exit_code'], 4)
        self.assertEqual(len(result['details']['filtered_pylint']), 1)

    def test_failed_additional_check_blocks_otherwise_clean_lint(self):
        result = {'local_checks': {'cppcheck': {'status': 'failed'}}}
        with patch.object(tasktool.lint_gates, 'run', return_value=(result, [], [])):
            self.assertEqual(self.python_lint_fixture([], code=0), 1)

    def test_pylint_active_error_is_not_filtered(self):
        self.assertEqual(self.python_lint_fixture([{'path': 'op.py', 'symbol': 'syntax-error'}]), 1)

    def test_pylint_invalid_output_never_passes(self):
        self.assertEqual(self.python_lint_fixture([], code=0, raw='tool output is not JSON'), 1)


class RuleChecks(unittest.TestCase):
    """Offline RuleChecks contract checks."""
    def test_known_pr_readback_waits_for_full_identity_and_updated_body(self):
        ready = {'number': '7', 'head': {'sha': 'abc'}, 'base': {'ref': 'next_gen'}, 'body': 'new'}
        responses = [{'body': 'new'}, {**ready, 'body': 'old'}, ready]
        with patch.object(remote_readback, 'get', side_effect=responses) as get, \
             patch.object(remote_readback.time, 'sleep'):
            self.assertEqual(remote_readback.wait_for_pr_detail('example/ms', '7', 'abc', 'new', 'next_gen'), ready)
            self.assertEqual(get.call_count, 3)
            self.assertTrue(all(call.args == ('example/ms', 'pulls/7') for call in get.call_args_list))

    def test_pr_readback_never_retries_indefinitely(self):
        with patch.object(remote_readback, 'get', return_value={'number': '7'}) as get, \
             patch.object(remote_readback.time, 'sleep'):
            with self.assertRaises(remote_readback.RemoteError):
                remote_readback.wait_for_pr_detail('example/ms', '7', 'abc', 'new', 'next_gen', attempts=2)
            self.assertEqual(get.call_count, 2)

    def test_filter_is_path_and_message_specific(self):
        filters = tasktool.parse_filters('"mindspore/tests/st/ops" "unused-import"\n')
        with tempfile.TemporaryDirectory() as repo:
            messages = [{'path': 'tests/st/ops/a.py', 'symbol': 'unused-import'},
                        {'path': 'tests/st/ops/a.py', 'symbol': 'syntax-error'},
                        {'path': 'tests/st/ops_extra/a.py', 'symbol': 'unused-import'}]
            active, filtered = tasktool.pylint_findings(messages, filters, repo, set())
            self.assertEqual(len(active), 2)
            self.assertEqual(len(filtered), 1)

    def test_existing_legacy_filter_and_whole_path_exclusion(self):
        rules = tasktool.parse_filters('"mindspore/pkg" "unused-import\n"mindspore/tests"\n')
        self.assertEqual(rules, [('mindspore/pkg', 'unused-import'), ('mindspore/tests', '*')])
        with self.assertRaises(tasktool.CheckError):
            tasktool.parse_filters('unknown three fields')

    def test_remote_pagination_and_failure_are_explicit(self):
        with patch.object(remote_readback, 'get', side_effect=[[{'sha': 'x'}] * 100, [{'sha': 'y'}]]):
            self.assertEqual(len(remote_readback.get_all('example/ms', 'pulls/1/commits')), 101)
        with patch.object(remote_readback, 'get', return_value={'error': 'not an array'}):
            with self.assertRaises(remote_readback.RemoteError):
                remote_readback.get_all('example/ms', 'pulls/1/files')


class ContractAcceptance(unittest.TestCase):
    """Offline ContractAcceptance contract checks."""
    def test_metadata_only_and_scoped_api_failure_are_separate(self):
        """Test metadata only and scoped api failure are separate."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def make(name, content):
                path = root / name
                path.write_text(content)
                return {'path': name, 'sha256': tasktool.quality_contracts.sha(path)}
            baseline = make('baseline.jsonl', json.dumps({
                'case': 'Case.empty', 'status': 'passed'}) + '\n')
            compare = make('compare.jsonl', json.dumps({
                'case': 'Case.empty', 'status': 'metadata_only', 'events': [{
                    'status': 'metadata_only', 'execution': {
                        'public_api': True, 'actual_entry': 'mindspore.mint.empty_strided'},
                    'comparisons': [{'passed': True, 'dtype_check': 'passed',
                                     'shape_check': 'passed', 'numerical_validation': False,
                                     'validation_limit': 'uninitialized_output'}]}]}) + '\n')
            junit = make('junit.xml', '<testsuite><testcase name="core"/>'
                         '<testcase name="cpu"><failure message="Invalid sync host to device"/>'
                         '</testcase></testsuite>')
            unaffected = make('unaffected.xml', '<testsuite><testcase name="core"/></testsuite>')
            condition = {'dtype': 'float32', 'device': 'CPU'}
            task = {'operator': 'mint.empty_strided', 'public_mechanism_status': 'scoped_deferred',
                    'public_mechanism_cases': [{'id': 'cpu', 'condition': condition}],
                    'tests': {'pta': {'effective_checks': 1},
                              'api': {'verdict': 'passed_with_deferred', 'effective_checks': 1}}}
            spec = {'status': 'reviewed', 'kind': 'contract', 'raw_reports': [compare],
                    'contract_baseline': baseline, 'api_junit': junit,
                    'api_unaffected_junit': unaffected, 'whole_suite_passed': False,
                    'exceptions': [], 'api_deferred': [{'id': 'cpu', 'case': 'cpu',
                        'condition': condition, 'error_signature': 'Invalid sync host to device'}]}
            result = tasktool.quality_contracts.validate_acceptance(root, task, spec)
            self.assertEqual(result['metadata_checks'], 1)
            self.assertEqual(result['numerical_checks'], 0)
            spec['api_deferred'][0]['error_signature'] = 'different failure'
            with self.assertRaisesRegex(ValueError, 'signature changed'):
                tasktool.quality_contracts.validate_acceptance(root, task, spec)


if __name__ == '__main__':
    unittest.main(verbosity=2)
