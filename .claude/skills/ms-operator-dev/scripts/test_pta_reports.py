"""Exercise real report shapes across acceptance, repair pairing and PR rendering."""
import json
from pathlib import Path
import tempfile
import unittest

import paired_results
import pr_description
import pta_reports
import quality_contracts
import test_acceptance_counts
from test_paired_results import make_pair
from test_pr_description import TEMPLATE, fixture, reference


class PtaReportContracts(unittest.TestCase):
    """Reject aggregates and mixed evidence roles without changing passing criteria."""

    def setUp(self):
        """Create a single explicit runtime source scope."""
        self.source = {'file': 'case.py', 'upstream_sha256': 'source-hash',
                       'selected_tests': ['TestExample.test_value'],
                       'runtime_methods': ['TestExample.test_value_npu_float32']}

    def test_baseline_and_mapped_manifests_are_not_interchangeable(self):
        """A current mapped manifest is not an independent original baseline."""
        mapped = {'files': [self.source], 'adapter_sha256': {'common/case.py': 'hash'}}
        self.assertEqual(pta_reports.manifest_records(mapped, 'mapped'), [self.source])
        with self.assertRaisesRegex(ValueError, 'run pta-parity baseline'):
            pta_reports.manifest_records(mapped, 'baseline')
        with self.assertRaisesRegex(ValueError, 'missing nonempty files'):
            pta_reports.manifest_records({'jobs': [self.source]}, 'mapped')

    def test_baseline_files_accept_selected_tests_and_keep_version_check(self):
        """Accept current baseline exports and normalize selected_tests to methods."""
        manifest = {'schema_version': 1, 'report_kind': 'pta_baseline', 'files': [self.source]}
        self.assertEqual(pta_reports.manifest_records(manifest, 'baseline'), [self.source])
        manifest['files'] = [{key: value for key, value in self.source.items() if key != 'runtime_methods'}]
        records = pta_reports.manifest_records(manifest, 'baseline')
        self.assertEqual(records[0]['runtime_methods'], self.source['selected_tests'])
        manifest['schema_version'] = 2
        with self.assertRaisesRegex(ValueError, 'schema_version'):
            pta_reports.manifest_records(manifest, 'baseline')

    def test_aggregates_and_junit_cannot_be_promoted_to_method_evidence(self):
        """Even all-completed counters do not prove individual comparisons."""
        for value in [{'status': 'completed', 'numerically_validated_forward_comparisons': 20},
                      [{'file': 'case.py', 'status': 'completed', 'observed_methods': 20}],
                      {'run_complete': True, 'numeric_forward_comparisons': 20}]:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'method|insufficient'):
                pta_reports.method_rows(json.dumps(value), 'mapped')
        with self.assertRaisesRegex(ValueError, 'api_junit/native_junit'):
            pta_reports.method_rows('<testsuite tests="1"/>', 'mapped')
        with self.assertRaisesRegex(ValueError, 'events/comparisons'):
            pta_reports.method_rows('{"case":"test","status":"passed"}', 'mapped')

    def test_json_and_jsonl_keep_exact_method_identity_and_roles(self):
        """Structured JSON preserves records; it does not invent missing events."""
        row = {'source': 'case.py', 'case': 'T.test', 'status': 'passed', 'events': []}
        for raw in (json.dumps(row), json.dumps([row]), json.dumps({'rows': [row]})):
            self.assertEqual(pta_reports.method_rows(raw, 'mapped'), [row])
        with self.assertRaisesRegex(ValueError, 'independent PTA baseline'):
            pta_reports.method_rows(json.dumps(row), 'baseline')
        with self.assertRaisesRegex(ValueError, 'duplicate source/case'):
            pta_reports.method_rows(json.dumps(row) + '\n' + json.dumps(row), 'mapped')

    def test_parameterized_mapped_cases_need_the_actual_collection(self):
        """Static method names cannot stand in for expanded device/dtype cases."""
        row = {'source': 'case.py', 'case': '__main__.TestExample.test_value_npu_float32',
               'source_method': 'TestExample.test_value', 'upstream_sha256': 'source-hash'}
        with self.assertRaisesRegex(ValueError, 'collection reference'):
            pta_reports.manifest_source([self.source], row, 'mapped')
        collection = [{'id': row['case'], 'source_method': row['source_method'], 'selected': True}]
        self.assertEqual(pta_reports.manifest_source([self.source], row, 'mapped', collection), self.source)
        collection[0]['selected'] = False
        with self.assertRaisesRegex(ValueError, 'collected instance'):
            pta_reports.manifest_source([self.source], row, 'mapped', collection)

    def test_acceptance_rejects_aggregate_even_after_scope_review(self):
        """Reviewed status cannot turn a summary into numerical evidence."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / 'summary.json'
            path.write_text(json.dumps([{'file': 'case.py', 'status': 'completed'}]))
            spec = {'status': 'reviewed', 'kind': 'numerical', 'raw_reports': [reference(path)]}
            with self.assertRaisesRegex(ValueError, 'case/status'):
                quality_contracts.validate_acceptance(root, {'operator': 'mint.op'}, spec)

    def test_baseline_files_without_adapter_is_read_but_methods_must_match(self):
        """A current baseline export is readable; a wrong method still fails."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({'files': [self.source]}))
            original = root / 'original.json'
            original.write_text(json.dumps([{'source': 'case.py', 'case': 'T.test', 'status': 'passed'}]))
            spec = {'status': 'reviewed', 'kind': 'numerical', 'original_reports': [
                reference(original, manifest=reference(manifest))]}
            with self.assertRaisesRegex(ValueError, 'case differs'):
                quality_contracts.validate_acceptance(root, {'operator': 'mint.op'}, spec)

    def test_baseline_files_with_selected_tests_bind_methods(self):
        """selected_tests-only baseline exports bind the current PTA method scope."""
        manifest = {'files': [{key: value for key, value in self.source.items()
                               if key != 'runtime_methods'}]}
        records = pta_reports.manifest_records(manifest, 'baseline')
        method = self.source['selected_tests'][0]
        row = {'source': 'case.py', 'case': method, 'status': 'passed'}
        self.assertEqual(pta_reports.manifest_source(records, row, 'baseline'), records[0])

    def test_manifest_source_matches_source_aliases(self):
        """Aliases resolve to the same logical source record."""
        record = dict(self.source, source_aliases=['legacy/case.py'])
        row = {'source': 'legacy/case.py', 'case': self.source['runtime_methods'][0], 'status': 'passed'}
        self.assertEqual(pta_reports.manifest_source([record], row, 'baseline')['file'], 'case.py')

    def test_method_json_runs_through_acceptance_and_fixed_renderer(self):
        """Exercise upstream and owned cases with complete, bound raw evidence."""
        for origin in ('op_plugin', 'parity'):
            with self.subTest(origin=origin), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                data = fixture(root)
                methods = ['TestExample.test_one', 'TestExample.test_two']
                job = dict(self.source, source_repo=origin, selected_tests=methods, runtime_methods=methods)
                baseline_manifest = root / 'baseline-manifest.json'
                # Old jobs and explicitly versioned baseline exports remain readable.
                value = ({'jobs': [job]} if origin == 'op_plugin' else
                         {'schema_version': 1, 'report_kind': 'pta_baseline', 'files': [job]})
                baseline_manifest.write_text(json.dumps(value))
                original = root / 'baseline-methods.json'
                original.write_text(json.dumps({'rows': [
                    {'source': job['file'], 'case': method, 'status': 'passed'} for method in methods]}))
                mapped = root / 'mapped-methods.json'
                event = test_acceptance_counts.AcceptanceCounts.event(
                    self, test_acceptance_counts.AcceptanceCounts.compare(self))
                mapped.write_text(json.dumps({'schema_version': 1, 'report_kind': 'pta_mapped', 'rows': [
                    {'source': job['file'], 'case': method, 'status': 'passed',
                     'upstream_sha256': job['upstream_sha256'], 'events': [event]} for method in methods]}))
                task = {'operator': 'mint.op', 'tests': {'pta': {'effective_checks': 2}}}
                spec = {'status': 'reviewed', 'kind': 'numerical', 'raw_reports': [reference(mapped)],
                        'whole_suite_passed': True, 'target_public_only': True, 'count_unit': 'numeric_checks'}
                assessed = quality_contracts.validate_acceptance(root, task, spec)
                self.assertEqual((assessed['methods'], assessed['numerical_checks']), (2, 2))
                for result in data['results']:
                    if result['chip'] == 'A5' and result['suite'] == 'PTA 对拍':
                        result.update(reports=[reference(mapped)], target='mindspore.mint.op', issues=[],
                                      upstream_reports=[reference(original, manifest=reference(baseline_manifest))])
                body, _ = pr_description.render(data, TEMPLATE, '12', root=root)
                self.assertIn('| A5 | PTA 对拍 | 2 | 2 | 0 | 0 | 2/2（100.00%） |', body)
                self.assertEqual('测试仓自有对拍用例' in body, origin == 'parity')

    def test_complete_manifests_reject_clipped_method_reports(self):
        """A passing subset cannot claim the full runtime or collection scope."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            method = self.source['runtime_methods'][0]
            original_manifest = root / 'original-manifest.json'
            original_manifest.write_text(json.dumps({'jobs': [dict(
                self.source, runtime_methods=[method, 'TestExample.test_value_npu_float16'])]}))
            original = root / 'original.json'
            original.write_text(json.dumps([{'source': 'case.py', 'case': method, 'status': 'passed'}]))
            original_ref = reference(original, manifest=reference(original_manifest))
            spec = {'status': 'reviewed', 'kind': 'numerical', 'original_reports': [original_ref]}
            with self.assertRaisesRegex(ValueError, 'complete manifest'):
                quality_contracts.validate_acceptance(root, {'operator': 'mint.op'}, spec)
            with self.assertRaisesRegex(ValueError, 'complete collection/manifest'):
                pr_description.cases(root, [original_ref], {})
            mapped_manifest = root / 'mapped-manifest.json'
            mapped_manifest.write_text(json.dumps({'files': [self.source]}))
            mapped = root / 'mapped.json'
            event = test_acceptance_counts.AcceptanceCounts.event(
                self, test_acceptance_counts.AcceptanceCounts.compare(self))
            mapped.write_text(json.dumps([{'source': 'case.py', 'case': method, 'status': 'passed',
                'upstream_sha256': self.source['upstream_sha256'],
                'source_method': self.source['selected_tests'][0], 'events': [event]}]))
            collection = root / 'collection.json'
            collection.write_text(json.dumps([{'id': case, 'selected': True,
                'source_method': self.source['selected_tests'][0]}
                for case in (method, 'TestExample.test_value_npu_float16')]))
            mapped_ref = reference(mapped, manifest=reference(mapped_manifest), collection=reference(collection))
            spec = {'status': 'reviewed', 'kind': 'numerical', 'raw_reports': [mapped_ref]}
            with self.assertRaisesRegex(ValueError, 'complete collection/manifest'):
                quality_contracts.validate_acceptance(root, {'operator': 'mint.op'}, spec)
            with self.assertRaisesRegex(ValueError, 'complete collection/manifest'):
                pr_description.cases(root, [mapped_ref], {}, manifest_role='mapped')

    def test_single_method_json_checks_version_and_role(self):
        """A single record has the same explicit version checks as an envelope."""
        row = {'source': 'case.py', 'case': 'T.test', 'status': 'passed', 'events': []}
        with self.assertRaisesRegex(ValueError, 'schema_version'):
            pta_reports.method_rows(json.dumps(dict(row, schema_version=2)), 'mapped')
        with self.assertRaisesRegex(ValueError, 'report_kind'):
            pta_reports.method_rows(json.dumps(dict(row, report_kind='pta_baseline')), 'mapped')

    def test_pairing_accepts_explicit_method_json_and_rejects_mapped_original(self):
        """The repair gate also reads method JSON, but still needs a real baseline."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task = {'operator': 'mint.fixture', 'base_commit': 'base'}
            directories = make_pair(root, task, 'head')
            after = Path(directories['after'])
            path = after / 'test_x.py.jsonl'
            row = json.loads(path.read_text())
            path.unlink()
            (after / 'test_x.py.methods.json').write_text(json.dumps({'rows': [row]}))
            result = paired_results.compute(task['operator'], **directories)
            self.assertEqual((result['total'], result['before'], result['after']), (1, 0, 1))
            mapped = json.loads((after / 'run_manifest.json').read_text())
            (Path(directories['original']) / 'run_manifest.json').write_text(json.dumps(mapped))
            with self.assertRaisesRegex(ValueError, 'independent PTA baseline'):
                paired_results.compute(task['operator'], **directories)
