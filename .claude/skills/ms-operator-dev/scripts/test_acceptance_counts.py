"""Acceptance regressions: empty outputs never inflate numerical precision."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from contextlib import ExitStack
import unittest

import quality_contracts as quality


class AcceptanceCounts(unittest.TestCase):
    """Offline AcceptanceCounts contract checks."""
    def setUp(self):
        self.temp = ExitStack()
        self.addCleanup(self.temp.close)
        self.root = Path(self.temp.enter_context(tempfile.TemporaryDirectory()))
        self.task = {'operator': 'mint.op', 'tests': {'pta': {'effective_checks': 1}}}
        self.spec = {'status': 'reviewed', 'kind': 'numerical', 'whole_suite_passed': True,
                     'target_public_only': True, 'count_unit': 'numeric_checks'}

    def compare(self, **kwargs):
        c = {'passed': True, 'dtype_check': 'passed', 'shape_check': 'passed',
             'numerical_validation': True, 'pta_dtype': 'int64', 'ms_dtype': 'int64',
             'pta_shape': [1], 'ms_shape': [1]}
        c.update(kwargs)
        return c

    def event(self, comparison):
        return {'status': 'passed', 'comparisons': [comparison],
                'execution': {'public_api': True, 'actual_entry': 'mindspore.mint.op'}}

    def ref(self, name, rows):
        p = self.root / name
        p.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        return {'path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}

    def check(self, events):
        self.spec['raw_reports'] = [self.ref('methods.jsonl', [{'case': 'T.test_op', 'status': 'passed',
                                                             'events': events}])]
        return quality.validate_acceptance(self.root, self.task, self.spec)

    def empty(self, **kwargs):
        c = self.compare(numerical_validation=False, validation_limit='empty_output',
                         pta_shape=[0, 2], ms_shape=[0, 2])
        c.update(kwargs)
        return self.event(c)

    def test_empty_counts_only_metadata(self):
        self.spec['count_unit'] = 'target_checks'
        result = self.check([self.empty()])
        self.assertEqual((result['numerical_checks'], result['empty_metadata_checks']), (0, 1))

    def test_numeric_default_cannot_call_metadata_precision(self):
        with self.assertRaisesRegex(ValueError, 'count differs'):
            self.check([self.empty()])

    def test_method_unit_is_explicit(self):
        self.spec['count_unit'] = 'passed_methods'
        result = self.check([self.empty(), self.event(self.compare())])
        self.assertEqual((result['passed_methods'], result['numerical_checks']), (1, 1))

    def test_operator_may_already_carry_public_namespace(self):
        self.task['operator'] = 'mindspore.mint.op'
        result = self.check([self.event(self.compare())])
        self.assertEqual(result['numerical_checks'], 1)

    def test_fake_empty_dtype_and_shape_failures_are_rejected(self):
        self.spec['count_unit'] = 'target_checks'
        for change in ({'pta_shape': [1], 'ms_shape': [1]}, {'ms_shape': [0, 3]},
                       {'ms_dtype': 'int32'}, {'passed': False}, {'dtype_check': 'failed'}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.check([self.empty(**change)])

    def test_unverified_comparison_cannot_hide_inside_passed(self):
        with self.assertRaises(ValueError):
            self.check([self.event(self.compare()), self.event(self.compare(passed=False))])

    def test_out_exclusion_needs_evidence_and_never_counts_as_pass(self):
        """Test out exclusion needs evidence and never counts as pass."""
        self.spec['scope_note'] = 'out is outside this phase'
        e = {'status': 'excluded_out', 'kwargs': {'out': {'tensor': True}},
             'execution': {'public_api': True, 'actual_entry': 'mindspore.mint.op'},
             'reason': 'out= explicitly outside phase-one scope'}
        r = self.check([self.event(self.compare()), e])
        self.assertEqual((r['numerical_checks'], r['excluded_out_calls'], r['whole_call_coverage']), (1, 1, False))
        for bad in (dict(e, kwargs={'out': None}), dict(e, status='mismatch'),
                    dict(e, comparisons=[self.compare()])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.check([self.event(self.compare()), bad])

    def test_sparse_tracing_out_has_exact_observer_signature(self):
        e = {'status': 'excluded_out', 'phase': 'pta_tracing', 'error': 'out= outside phase-one scope'}
        self.assertTrue(quality.authorized_out(e))
        self.assertFalse(quality.authorized_out(dict(e, phase='comparison')))
        self.assertFalse(quality.authorized_out(dict(e, status='blocked')))

    def test_frozen_legacy_assertion_requires_matching_type_phase_and_entry(self):
        """Test frozen legacy assertion requires matching type phase and entry."""
        contract = {'expected_types': ['RuntimeError'], 'pattern': None,
                    'type_matches': True, 'message_matches': True, 'phase_matches': True}
        negative = {'status': 'rejected', 'error': 'invalid dimension', 'phase': 'forward',
                    'exception_mro': ['RuntimeError', 'Exception'],
                    'execution': {'public_api': True, 'actual_entry': 'mindspore.mint.op'}}
        event = {'status': 'both_raised', 'pta_error': 'invalid dimension', 'difference': None,
                 'phase': 'isolated_exception_check', 'exception_contract': contract,
                 'negative_check': negative,
                 'execution': {'public_api': True, 'actual_entry': 'mindspore.mint.op'}}
        result = self.check([self.event(self.compare()), event])
        self.assertEqual(result['expected_exception_checks'], 1)
        negative['exception_mro'] = ['ValueError']
        with self.assertRaises(ValueError):
            self.check([self.event(self.compare()), event])

    def test_upstream_supplement_is_separate_from_effective_scope(self):
        """Test upstream supplement is separate from effective scope."""
        passed = {'case': 'T.good', 'status': 'passed', 'events': [self.event(self.compare())]}
        failed = {'case': 'T.upstream', 'status': 'upstream_failure', 'events': [self.event(self.compare())]}
        baseline = self.ref('original.jsonl', [{'case': 'T.upstream', 'status': 'failure', 'errors': ['original']}])
        self.spec.update(whole_suite_passed=False, raw_reports=[self.ref('after.jsonl', [passed, failed])],
                         exceptions=[{'case': 'T.upstream', 'category': 'upstream_failure',
                                      'raw_status': 'upstream_failure', 'baseline': baseline, 'evidence': [baseline]}])
        result = quality.validate_acceptance(self.root, self.task, self.spec)
        self.assertEqual((result['numerical_checks'], result['supplemental_numerical_checks']), (1, 1))
        changed = copy.deepcopy(failed)
        changed['events'].append({'status': 'mismatch', 'error': 'real dtype failure'})
        self.spec['raw_reports'] = [self.ref('after.jsonl', [passed, changed])]
        with self.assertRaises(ValueError):
            quality.validate_acceptance(self.root, self.task, self.spec)


class ContractAcceptanceCounts(unittest.TestCase):
    """Factory metadata accepts complete API results without inventing deferments."""
    def setUp(self):
        self.temp = ExitStack()
        self.addCleanup(self.temp.close)
        self.root = Path(self.temp.enter_context(tempfile.TemporaryDirectory()))
        self.baseline = {'case': 'Case.empty', 'status': 'passed'}
        self.row = {'case': 'Case.empty', 'status': 'metadata_only', 'events': [{
            'status': 'metadata_only', 'execution': {
                'public_api': True, 'actual_entry': 'mindspore.mint.empty_strided'},
            'comparisons': [{'passed': True, 'dtype_check': 'passed',
                             'shape_check': 'passed', 'numerical_validation': False,
                             'validation_limit': 'uninitialized_output'}]}]}
        self.task = {'operator': 'mint.empty_strided',
                     'public_mechanism_status': 'existing_sufficient', 'public_mechanism_cases': [],
                     'tests': {'pta': {'effective_checks': 1},
                               'api': {'verdict': 'passed', 'effective_checks': 2}}}
        self.spec = {'status': 'reviewed', 'kind': 'contract', 'exceptions': []}

    def ref(self, name, text):
        path = self.root / name
        path.write_text(text)
        return {'path': name, 'sha256': quality.sha(path)}

    def check(self):
        self.spec['contract_baseline'] = self.ref('baseline.jsonl', json.dumps(self.baseline) + '\n')
        self.spec['raw_reports'] = [self.ref('metadata.jsonl', json.dumps(self.row) + '\n')]
        return quality.validate_acceptance(self.root, self.task, self.spec)

    def deferred(self):
        condition = {'device': 'CPU', 'dtype': 'float32'}
        self.task.update(public_mechanism_status='scoped_deferred',
                         public_mechanism_cases=[{'id': 'cpu', 'condition': condition}])
        self.task['tests']['api'].update(verdict='passed_with_deferred', effective_checks=1)
        self.spec.update(whole_suite_passed=False,
                         api_deferred=[{'id': 'cpu', 'case': 'cpu', 'condition': condition,
                                        'error_signature': 'unsupported CPU'}],
                         api_junit=self.ref('api.xml', '<testsuite><testcase name="core"/>'
                             '<testcase name="cpu"><failure message="unsupported CPU"/>'
                             '</testcase></testsuite>'),
                         api_unaffected_junit=self.ref('unaffected.xml',
                             '<testsuite><testcase name="core"/></testsuite>'))

    def test_complete_api_pass_accepts_metadata_without_deferments(self):
        for explicit_empty in (False, True):
            with self.subTest(explicit_empty=explicit_empty):
                if explicit_empty:
                    self.spec['api_deferred'] = []
                result = self.check()
                self.assertEqual((result['methods'], result['metadata_checks'],
                                  result['numerical_checks'], result['deferred_ids']), (1, 1, 0, []))
                self.assertFalse(result['whole_suite_passed'])

    def test_incomplete_api_result_is_rejected(self):
        for verdict, checks in [('failed', 2), ('pending', 2), ('passed_with_deferred', 2),
                                ('passed', 0), ('passed', -1), ('passed', True),
                                ('passed', 1.5), ('passed', '2')]:
            with self.subTest(verdict=verdict, checks=checks):
                self.task['tests']['api'].update(verdict=verdict, effective_checks=checks)
                with self.assertRaises(ValueError):
                    self.check()

    def test_planned_public_case_cannot_disappear_without_api_failure(self):
        self.task['public_mechanism_cases'] = [{'id': 'cpu'}]
        with self.assertRaises(ValueError):
            self.check()

    def test_metadata_still_requires_baseline_public_entry_and_exact_count(self):
        """Test metadata still requires baseline public entry and exact count."""
        original = copy.deepcopy(self.row)
        changes = [({'public_api': False}, None),
                   ({'actual_entry': 'mindspore.ops.empty'}, None),
                   ({}, {'passed': False}), ({}, {'dtype_check': 'failed'}),
                   ({}, {'shape_check': 'failed'}), ({}, {'numerical_validation': True}),
                   ({}, {'validation_limit': 'accuracy'})]
        for execution, comparison in changes:
            with self.subTest(execution=execution, comparison=comparison):
                self.row = copy.deepcopy(original)
                event = self.row['events'][0]
                event['execution'].update(execution)
                event['comparisons'][0].update(comparison or {})
                with self.assertRaises(ValueError):
                    self.check()
        self.row = original
        self.baseline['status'] = 'failed'
        with self.assertRaisesRegex(ValueError, 'passing original PTA baseline'):
            self.check()
        self.baseline['status'] = 'passed'
        self.task['tests']['pta']['effective_checks'] = 2
        with self.assertRaisesRegex(ValueError, 'metadata check count differs'):
            self.check()

    def test_scoped_api_failure_still_requires_matching_raw_evidence(self):
        self.deferred()
        result = self.check()
        self.assertEqual((result['deferred_ids'], result['api_passed_cases'],
                          result['api_failed_cases']), (['cpu'], 1, 1))
        self.spec['api_deferred'][0]['error_signature'] = 'different failure'
        with self.assertRaisesRegex(ValueError, 'signature changed'):
            self.check()

    def test_declared_api_deferment_still_requires_scoped_plan(self):
        self.deferred()
        self.task['public_mechanism_status'] = 'existing_sufficient'
        with self.assertRaisesRegex(ValueError, 'reviewed scoped decision'):
            self.check()


if __name__ == '__main__':
    unittest.main()
