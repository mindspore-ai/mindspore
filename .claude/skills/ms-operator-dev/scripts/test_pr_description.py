"""Offline behavioral checks for fixed templates and upstream-success denominators."""
import copy
import hashlib
import json
import shutil
from pathlib import Path
import tempfile
import unittest

import pr_description as description


TEMPLATE = '''**What type of PR is this?**

**What does this PR do / why do we need it**:

**Which issue(s) this PR fixes**:

**Test Plan and Test result**:

**Self-checklist**:

- [ ] **设计**：保留原清单
- [ ] **测试**：测试覆盖
'''


def reference(path, kind='json', **kwargs):
    """Bind the fixture bytes just like an actual original report."""
    value = {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'format': kind}
    value.update(kwargs)
    return value


def fixture(root, route='native', mode='new'):
    """Use case identities, including an upstream failure and an MS failure."""
    original = Path(root) / 'description-upstream.json'
    mapped = Path(root) / 'description-mapped.json'
    original.write_text(json.dumps({'rows': [{'case': 'a', 'status': 'passed'},
                                            {'case': 'b', 'status': 'passed'},
                                            {'case': 'c', 'status': 'failure'}]}))
    mapped.write_text(json.dumps({'rows': [{'case': 'a', 'status': 'passed'},
                                          {'case': 'b', 'status': 'failed'},
                                          {'case': 'c', 'status': 'failed'}]}))
    data = {'schema': 1, 'route': route, 'purpose': '新增批量计算接口。',
            'api': {key: '相同' for key in description.API[route]},
            'implementation': {key: '已实现' for key in description.IMPLEMENTATION[route]},
            'differences': [{'id': 'D1', 'condition': '特殊输入', 'upstream': '返回输出',
                             'current': '错误', 'reason': '尚未支持该输入'}],
            'documentation': {key: '不涉及' for key in description.DOCS},
            'environment': {key: '1.0.0' for key in description.ENVIRONMENT[route]}, 'results': [],
            'checklist': {'设计': False, '测试': False}}
    data['api']['上游依据'] = 'PyTorch 2.8.0 / torch_npu 2.8.0'
    data['api']['上游接口'] = ['torch.example(self, other, *, alpha=1)']
    api_key = 'MindSpore 接口' if route == 'native' else 'MSAdapter 接口'
    data['api'][api_key] = ['mindspore.mint.example(self, other, *, alpha=1)']
    if mode == 'repair':
        data['api']['修改前接口'] = '无'
    if route == 'thirdparty':
        data['test_sources'] = {key: 'tests/msadapter/st/thirdparty/example/test_example.py'
                                for key in description.TEST_SOURCES}
        data['cpu_diagnostic'] = '未执行'
    for chip in ('A2', 'A5'):
        for suite in description.SUITES[route]:
            if chip == 'A2':
                row = {'chip': chip, 'suite': suite, 'state': '未验证', 'reason': '未分配设备'}
            else:
                row = {'chip': chip, 'suite': suite, 'state': '已执行', 'reports': [reference(mapped)],
                       'issues': [{'cases': ['::b'], 'category': '产品', 'condition': '特殊输入',
                                   'reason': '见 D1', 'resolution': '待修复'}]}
                if suite in ('PTA 对拍', 'MindsporeOpTest', '上游用例对拍'):
                    row['upstream_reports'] = [reference(original)]
                else:
                    row['issues'][0]['cases'].append('::c')
            data['results'].append(row)
    return data


class FixedDescription(unittest.TestCase):
    """Verify conclusions and source integrity, not merely headings/wording."""

    def setUp(self):
        """Create isolated original report fixtures."""
        self.root = Path(tempfile.mkdtemp(prefix='fixed-pr-test-'))
        self.addCleanup(shutil.rmtree, self.root)
        self.data = fixture(self.root)

    def render(self, data=None):
        """Generate the current description fixture."""
        return description.render(data or self.data, TEMPLATE, '12', root=self.root)

    def test_upstream_failure_is_excluded_but_ms_failure_stays_in_denominator(self):
        """Verify upstream failure is excluded but ms failure stays in denominator."""
        body, _ = self.render()
        self.assertIn('| A5 | PTA 对拍 | 2 | 1 | 1 | 0 | 1/2（50.00%） |', body)
        self.assertIn('原测失败 1 项', body)
        self.assertNotIn('1/3', body.split('### 2. 测试结果')[1].split('| A5 | MS 原生回归')[0])

    def test_missing_ms_observation_does_not_shrink_the_denominator(self):
        """Verify missing ms observation does not shrink the denominator."""
        path = self.root / 'description-mapped.json'
        value = json.loads(path.read_text())
        value['rows'][1]['status'] = 'no_target_call'
        path.write_text(json.dumps(value))
        for row in self.data['results']:
            if row['state'] == '已执行':
                row['reports'] = [reference(path)]
                if len(row['issues'][0]['cases']) == 2:
                    row['issues'] = [dict(row['issues'][0], cases=[identity]) for identity in ('::b', '::c')]
        body, _ = self.render()
        self.assertIn('| A5 | PTA 对拍 | 2 | 1 | 0 | 1 | 1/2（50.00%） |', body)

    def test_missing_failure_reason_is_rejected(self):
        """Verify missing failure reason is rejected."""
        self.data['results'][-1]['issues'] = []
        with self.assertRaisesRegex(ValueError, 'every failed'):
            self.render()

    def test_duplicate_case_is_not_new_coverage(self):
        """Verify duplicate case is not new coverage."""
        self.data['results'][-1]['reports'] *= 2
        with self.assertRaisesRegex(ValueError, 'duplicate original report'):
            self.render()

    def test_case_scope_mismatch_and_changed_report_are_rejected(self):
        """Verify case scope mismatch and changed report are rejected."""
        row = self.data['results'][4]
        original = self.root / 'description-upstream.json'
        value = json.loads(original.read_text())
        value['rows'].pop()
        original.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, 'case report changed'):
            self.render()
        row['upstream_reports'] = [reference(original)]
        with self.assertRaisesRegex(ValueError, 'case scope differs'):
            self.render()

    def test_unverified_chip_is_not_zero_percent_or_zero_over_zero(self):
        """Verify unverified chip is not zero percent or zero over zero."""
        body, _ = self.render()
        self.assertIn('| A2 | PTA 对拍 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |', body)
        self.assertNotIn('0/0', body)

    def test_junit_errors_are_not_empty_passed_runs(self):
        """Verify junit errors are not empty passed runs."""
        path = self.root / 'collect.xml'
        path.write_text('<testsuite errors="1" tests="0"/>')
        row = self.data['results'][-1]
        row['reports'] = [reference(path, 'junit')]
        with self.assertRaisesRegex(ValueError, 'collection errors'):
            self.render()

    def test_invalid_signature_and_draft_prose_are_rejected(self):
        """Verify invalid signature and draft prose are rejected."""
        original = copy.deepcopy(self.data)
        self.data['api']['MindSpore 接口'] = ['mindspore.mint.example(self, scalar|scalars|other)，无alpha']
        with self.assertRaisesRegex(ValueError, 'invalid public signature'):
            self.render()
        self.data = original
        self.data['purpose'] = '待正式发布后补链'
        with self.assertRaisesRegex(ValueError, 'unfinished/internal'):
            self.render()

    def test_no_source_commit_as_release_and_no_free_extra_sections(self):
        """Verify no source commit as release and no free extra sections."""
        self.data['api']['上游依据'] = 'PyTorch ' + 'a' * 40
        with self.assertRaisesRegex(ValueError, 'actual release'):
            self.render()
        self.data['api']['上游依据'] = 'PyTorch 2.8.0'
        self.data['remaining_differences'] = 'repeated text'
        with self.assertRaisesRegex(ValueError, 'unexpected/missing'):
            self.render()

    def test_api_outer_junit_does_not_double_count_scenarios(self):
        """Verify api outer junit does not double count scenarios."""
        path = self.root / 'api.json'
        path.write_text(json.dumps({'rows': [{'case': 'edge', 'status': 'deferred_mismatch'}]}))
        xml = self.root / 'api.xml'
        xml.write_text('<testsuite tests="2" failures="1"><testcase name="test_edge[edge]">'
                       '<failure/></testcase><testcase name="test_core_api"/></testsuite>')
        ref = reference(path, 'api', verification=reference(xml, 'junit'))
        rows = description.cases(self.root, [ref], {})
        self.assertEqual(len(rows), 1)
        path.write_text(json.dumps({'rows': [{'case': 'core', 'status': 'passed'}]}))
        rows = description.cases(self.root, [reference(path, 'api', verification=reference(xml, 'junit'))], {})
        self.assertEqual(len(rows), 2)
        self.assertEqual(sum(row['status'] in description.FAILED for row in rows.values()), 1)

    def test_namespace_cannot_duplicate_an_original_execution(self):
        """Verify namespace cannot duplicate an original execution."""
        path = self.root / 'description-mapped.json'
        with self.assertRaisesRegex(ValueError, 'duplicate original report'):
            description.cases(self.root, [reference(path, namespace='one'), reference(path, namespace='two')], {})

    def test_verified_test_shas_remain_internal(self):
        """Verify verified test shas remain internal."""
        refs = {'pta': {'url': 'https://github.com/fixture/pta/pull/12', 'commit': 'a' * 40}}
        body, bindings = description.render(self.data, TEMPLATE, '12', root=self.root, test_prs=refs)
        self.assertIn(refs['pta']['url'], body)
        self.assertNotIn('a' * 40, body)
        self.assertIn('| MindsporeOpTest | 无修改 |', body)
        self.assertIn(str(self.root / 'description-upstream.json'), bindings)

    def test_thirdparty_uses_repo_tests_and_has_no_native_support_rows(self):
        """Verify thirdparty uses repo tests and has no native support rows."""
        data = fixture(self.root, 'thirdparty')
        body, _ = self.render(data)
        self.assertIn('tests/msadapter/st/thirdparty/example/test_example.py', body)
        for marker in ('对拍测试仓 PR', '| PyNative |', '| KBK', '| 一阶反向 |', '| 高阶反向 |', '性能验证'):
            self.assertNotIn(marker, body)

    def test_generated_body_already_matches_publication_normalization(self):
        """The real publication sanitizer must not rewrite either template."""
        from github_delivery_pr import sanitize_pr_body
        for route in ('native', 'thirdparty'):
            data = fixture(self.root, route)
            body, _ = self.render(data)
            self.assertEqual(sanitize_pr_body(body, '12'), body)

    def test_rendered_body_has_no_unregistered_section(self):
        """Verify rendered body has no unregistered section."""
        body, _ = self.render()
        with self.assertRaisesRegex(ValueError, 'headings/order'):
            description.validate_body(body + '\n### 私自增加的章节\n重复内容\n', 'native')

    def test_original_no_target_is_excluded_independently_of_ms_status(self):
        """Verify original no target is excluded independently of ms status."""
        path = self.root / 'description-upstream.json'
        value = json.loads(path.read_text())
        value['rows'][1]['target_called'] = False
        path.write_text(json.dumps(value))
        for row in self.data['results']:
            if row.get('upstream_reports'):
                row['upstream_reports'] = [reference(path)]
                row['issues'] = []
        body, _ = self.render()
        self.assertIn('| A5 | PTA 对拍 | 1 | 1 | 0 | 0 | 1/1（100.00%） |', body)

    def test_dangling_difference_reference_is_rejected(self):
        """Verify dangling difference reference is rejected."""
        self.data['differences'] = []
        with self.assertRaisesRegex(ValueError, 'missing behavior difference'):
            self.render()

    def test_atk_skip_and_truncation_are_not_full_pass(self):
        """Verify atk skip and truncation are not full pass."""
        path = self.root / 'atk.log'
        for raw in ('✓ id=0 shape=()\n- skip id=1 dtype=float64\n== 结果: 1/1 PASS (skip 1) ==',
                    '✓ id=0 shape=()\n',
                    '✓ id=0 shape=()\n== 结果: 2/2 PASS (skip 0) =='):
            path.write_text(raw)
            with self.assertRaisesRegex(ValueError, 'complete, all-pass'):
                description.cases(self.root, [reference(path, 'atk_log')], {})

    def test_truncated_junit_is_not_full_pass(self):
        """Verify truncated junit is not full pass."""
        path = self.root / 'truncated.xml'
        path.write_text('<testsuite tests="2" failures="0"><testcase name="a"/></testsuite>')
        with self.assertRaisesRegex(ValueError, 'summary differs'):
            description.cases(self.root, [reference(path, 'junit')], {})

    def test_failed_atk_log_cannot_hide_upstream_or_ms_failure(self):
        """Verify failed atk log cannot hide upstream or ms failure."""
        path = self.root / 'atk.log'
        path.write_text('✓ id=0 passed\n✗ id=1 failed\n')
        with self.assertRaisesRegex(ValueError, 'separate original upstream'):
            description.cases(self.root, [reference(path, 'atk_log')], {})


if __name__ == '__main__':
    unittest.main()
