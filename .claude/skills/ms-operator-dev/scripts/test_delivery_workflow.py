"""Standalone publication gates; synthetic Git/report fixtures, no NPU or network."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import delivery_workflow as workflow
import github_delivery_issue as issues
import github_delivery_pr as prs
import operator_task as tool
import test_operator_task as fixtures
from test_pr_description import fixture as description_fixture, reference as description_reference
ISSUE = dict(fixtures.ISSUE, html_url='https://example.invalid/issues/I12')


class DeliveryWorkflow(unittest.TestCase):
    """Exercise standalone release using synthetic evidence and mocked GitHub."""
    setUp = fixtures.TaskChecks.setUp
    tearDown = fixtures.TaskChecks.tearDown
    git = fixtures.TaskChecks.git
    write = fixtures.TaskChecks.write
    persist = fixtures.TaskChecks.persist
    ready = fixtures.TaskChecks.ready
    execute = fixtures.TaskChecks.execute
    ref = fixtures.TaskChecks.ref
    quality_fixture = fixtures.TaskChecks.quality_fixture
    remote = fixtures.TaskChecks.remote

    def reviewed(self):
        """Verify reviewed."""
        report = self.directory / 'independent-review.md'
        report.write_text('Synthetic independent source review; no real operator accuracy claim.\n', encoding='utf-8')
        workflow.record_review(argparse.Namespace(task=str(self.path), developer='fixture-developer-session',
            reviewer='fixture-reviewer-session', report=str(report), verdict='passed', unresolved=[]))
        self.task = json.loads(self.path.read_text(encoding='utf-8'))
        return report

    def prepared(self):
        """Prepare valid synthetic reports, review and generated PR for gate tests."""
        self.ready()
        for kind, spec in self.task['tests'].items():
            report = self.directory / (kind + '-original.json')
            tool.save(report, {'effective_checks': 1, 'count_unit': 'target_checks', 'verdict': 'passed',
                               'rows': [{'case': 'fixture', 'status': 'passed'}]})
            spec['result_report'] = self.ref(report)
        self.task['workflow_contract'] = {'delivery_gate': 1}
        self.persist()
        self.reviewed()
        source = self.directory / 'pr-materials.json'
        tool.save(source, {'api': {}, 'delivery': {'functional_differences': 'fixture changed behavior',
                                                  'remaining_differences': 'fixture has no further differences',
                                                  'comparison_method': 'Use recorded inputs and original threshold.',
                                                  'description': description_fixture(
                                                      self.directory, mode=self.task['mode'])}})
        materials = json.loads(source.read_text())
        materials['delivery']['description']['checklist'] = {'接口': False}
        for row in materials['delivery']['description']['results']:
            suite_kind = {'PTA 对拍': 'pta', 'MindsporeOpTest': 'atk', 'MS 原生回归': 'native', '公开 API': 'api'}[row['suite']]
            if row['chip'] == 'A2':
                row.clear()
                row.update(chip='A2', suite={'pta': 'PTA 对拍', 'atk': 'MindsporeOpTest', 'native': 'MS 原生回归',
                                            'api': '公开 API'}[suite_kind], state='已执行',
                           reports=[description_reference(self.directory / (suite_kind + '-original.json'))])
                if suite_kind in ('pta', 'atk'):
                    row['upstream_reports'] = list(row['reports'])
                if suite_kind == 'pta' and self.task['mode'] == 'repair':
                    row.update(upstream_reports=[description_reference(
                                   self.directory / 'original/0/methods.jsonl', 'jsonl',
                                   manifest=description_reference(self.directory / 'original/run_manifest.json'))],
                               reports=[description_reference(self.directory / 'after/test_x.py.jsonl', 'jsonl')],
                               target='mindspore.' + self.task['operator'])
            else:
                row.clear()
                row.update(chip='A5', suite={'pta': 'PTA 对拍', 'atk': 'MindsporeOpTest', 'native': 'MS 原生回归',
                                            'api': '公开 API'}[suite_kind], state='未验证', reason='未分配设备')
        if self.task['mode'] == 'repair':
            self.task['quality']['acceptance']['raw_reports'] = [self.ref(self.directory / 'after/test_x.py.jsonl')]
            self.task['quality']['acceptance']['original_reports'] = next(
                r['upstream_reports'] for r in materials['delivery']['description']['results']
                if r['chip'] == 'A2' and r['suite'] == 'PTA 对拍')
        self.task['quality']['acceptance']['original_atk_reports'] = next(
            r['upstream_reports'] for r in materials['delivery']['description']['results']
            if r['chip'] == 'A2' and r['suite'] == 'MindsporeOpTest')
        self.task['environment'] = {'chip': 'A2'}
        self.persist()
        tool.save(source, materials)
        self.args = argparse.Namespace(task=str(self.path), materials=str(source), context=None, output=None,
                                       replace_body_sha256=tool.digest(self.directory / 'pr.md'))
        workflow.render(self.args)
        return source

    def test_new_tasks_enable_gates_without_requiring_scheduler(self):
        """Verify new tasks enable gates without requiring scheduler."""
        directory = self.root / 'new-evidence'
        with contextlib.redirect_stdout(io.StringIO()):
            tool.init(argparse.Namespace(repo=str(self.repo), base='target', operator='mint.new', mode='new',
                      directory=str(directory), target_repo='example/ms', target_branch='next_gen'))
        contract = json.loads((directory / 'task.json').read_text(encoding='utf-8'))['workflow_contract']
        self.assertEqual(contract['delivery_gate'], 1)

    def test_shared_render_produces_valid_body_and_binds_original_results(self):
        """Verify shared render produces valid body and binds original results."""
        self.prepared()
        task = json.loads(self.path.read_text(encoding='utf-8'))
        body = (self.directory / 'pr.md').read_text(encoding='utf-8')
        tool.validate_pr_body(task, body)
        workflow.validate_generated(self.path, task)
        workflow.validate_review(self.path, task)
        facts = json.loads((self.directory / 'acceptance-facts.json').read_text(encoding='utf-8'))
        self.assertEqual({c['count_unit'] for c in facts['categories']}, {'target_checks'})
        self.assertTrue(all(Path(c['summary']).name.endswith('-original.json') for c in facts['categories']))
        self.assertTrue(list((self.directory / 'audit').glob('pr-before-*.md')))

    def test_description_cannot_select_unbound_case_reports(self):
        """Verify description cannot select unbound case reports."""
        source = self.prepared()
        material = json.loads(source.read_text())
        row = next(r for r in material['delivery']['description']['results']
                   if r['chip'] == 'A2' and r['suite'] == '公开 API')
        fake = self.directory / 'unbound-passed.json'
        tool.save(fake, {'rows': [{'case': 'invented', 'status': 'passed'}]})
        row['reports'] = [description_reference(fake)]
        tool.save(source, material)
        with self.assertRaisesRegex(ValueError, 'complete bound case report scope|outside the bound task'):
            workflow.render(self.args)

    def test_description_cannot_omit_a_frozen_report_or_replace_original_pta(self):
        """Verify description cannot omit a frozen report or replace original pta."""
        source = self.prepared()
        material = json.loads(source.read_text())
        row = next(r for r in material['delivery']['description']['results']
                   if r['chip'] == 'A2' and r['suite'] == 'PTA 对拍')
        original = json.loads(json.dumps(row))
        row['reports'] = []
        tool.save(source, material)
        with self.assertRaisesRegex(ValueError, 'complete bound case report scope'):
            workflow.render(self.args)
        row.update(original)
        arbitrary = self.directory / 'fabricated-upstream.json'
        tool.save(arbitrary, {'rows': [{'case': 'fixture', 'status': 'failed'}]})
        row['upstream_reports'] = [description_reference(arbitrary)]
        tool.save(source, material)
        with self.assertRaisesRegex(ValueError, 'frozen original PTA'):
            workflow.render(self.args)

    def test_description_cannot_relabel_hardware_or_hide_required_results(self):
        """Verify description cannot relabel hardware or hide required results."""
        source = self.prepared()
        material = json.loads(source.read_text())
        row = next(r for r in material['delivery']['description']['results']
                   if r['chip'] == 'A2' and r['suite'] == '公开 API')
        row.clear()
        row.update(chip='A2', suite='公开 API', state='未验证', reason='pretend missing')
        tool.save(source, material)
        with self.assertRaisesRegex(ValueError, 'cannot hide required'):
            workflow.render(self.args)

    def test_manual_body_edit_is_preserved_and_rejected(self):
        """Verify manual body edit is preserved and rejected."""
        self.prepared()
        body = self.directory / 'pr.md'
        body.write_text(body.read_text(encoding='utf-8') + '\nmanual change\n', encoding='utf-8')
        before = body.read_bytes()
        with self.assertRaisesRegex(ValueError, 'outside its source'):
            workflow.validate_generated(self.path, json.loads(self.path.read_text(encoding='utf-8')))
        self.args.replace_body_sha256 = None
        with self.assertRaisesRegex(ValueError, 'edited outside'):
            workflow.render(self.args)
        self.assertEqual(body.read_bytes(), before)

    def test_both_test_pr_links_follow_the_complete_template(self):
        """Both repositories remain separate PRs at the end of the operator body."""
        source = self.prepared()
        original = (self.directory / 'pr.md').read_text(encoding='utf-8')
        materials = json.loads(source.read_text(encoding='utf-8'))
        references = {
            'pta': {'url': 'https://github.com/fixture/pta/pull/12', 'commit': 'a' * 40},
            'atk': {'url': 'https://github.com/fixture/atk/merge_requests/34', 'commit': 'b' * 40},
        }
        materials['delivery']['test_prs'] = references
        tool.save(source, materials)
        workflow.render(self.args)
        body = (self.directory / 'pr.md').read_text(encoding='utf-8')
        self.assertEqual(body.split('### 对拍测试仓 PR')[0], original.split('### 对拍测试仓 PR')[0])
        footer = body.split('### 对拍测试仓 PR')[1]
        for item in references.values():
            self.assertIn(item['url'], footer)
            self.assertNotIn(item['commit'], footer)
        tool.validate_pr_body(self.task, body)
        workflow.validate_generated(self.path, json.loads(self.path.read_text(encoding='utf-8')))

    def test_invalid_test_pr_reference_does_not_replace_the_body(self):
        """Missing real PR identity or a full verified SHA cannot become a footer."""
        source = self.prepared()
        original = (self.directory / 'pr.md').read_bytes()
        materials = json.loads(source.read_text(encoding='utf-8'))
        invalid = [
            {'pta': {'url': 'https://github.com/fixture/pta', 'commit': 'a' * 40}},
            {'atk': {'url': 'https://github.com/fixture/atk/pull/1', 'commit': 'abc123'}},
            {'pta': {'url': 'https://github.com/fixture/pta/pull/1?access_token=secret',
                     'commit': 'a' * 40}},
            {'other': {'url': 'https://github.com/fixture/pta/pull/1', 'commit': 'a' * 40}},
            {'pta': None},
            [],
        ]
        for references in invalid:
            with self.subTest(references=references):
                materials['delivery']['test_prs'] = references
                tool.save(source, materials)
                with self.assertRaisesRegex(ValueError, 'test PR|test_prs'):
                    workflow.render(self.args)
                self.assertEqual((self.directory / 'pr.md').read_bytes(), original)

    def test_changed_test_pr_metadata_requires_rerender_without_new_tests(self):
        """Reference updates invalidate the body binding and reuse existing evidence."""
        source = self.prepared()
        materials = json.loads(source.read_text(encoding='utf-8'))
        materials['delivery']['test_prs'] = {
            'pta': {'url': 'https://github.com/fixture/pta/pull/12', 'commit': 'a' * 40}}
        tool.save(source, materials)
        workflow.render(self.args)
        materials['delivery']['test_prs']['pta']['url'] = 'https://github.com/fixture/pta/pull/13'
        tool.save(source, materials)
        task = json.loads(self.path.read_text(encoding='utf-8'))
        with self.assertRaisesRegex(ValueError, 'input changed'):
            workflow.validate_generated(self.path, task)
        workflow.render(self.args)
        workflow.validate_generated(self.path, task)
        body = (self.directory / 'pr.md').read_text(encoding='utf-8')
        self.assertIn('https://github.com/fixture/pta/pull/13', body)
        self.assertNotIn('https://github.com/fixture/pta/pull/12', body)

    def test_preview_never_replaces_body_or_receipt(self):
        """Verify preview never replaces body or receipt."""
        self.prepared()
        receipt = (self.directory / 'rendered-pr.json').read_bytes()
        body = (self.directory / 'pr.md').read_bytes()
        self.args.output = str(self.directory / 'preview.md')
        workflow.render(self.args)
        self.assertEqual((self.directory / 'pr.md').read_bytes(), body)
        self.assertEqual((self.directory / 'rendered-pr.json').read_bytes(), receipt)

    def test_declared_counts_cannot_replace_original_report_counts(self):
        """Verify declared counts cannot replace original report counts."""
        self.prepared()
        self.task['tests']['pta']['effective_checks'] = 999
        self.persist()
        with self.assertRaisesRegex(ValueError, 'declared count differs'):
            workflow.render(self.args)

    def test_unsupported_or_empty_count_report_is_rejected(self):
        """Verify unsupported or empty count report is rejected."""
        self.prepared()
        report = self.directory / 'pta-original.json'
        tool.save(report, {'effective_checks': 0, 'count_unit': 'target_checks', 'verdict': 'passed'})
        self.task['tests']['pta'].update(effective_checks=0, result_report=self.ref(report))
        self.persist()
        with self.assertRaisesRegex(ValueError, 'no effective checks'):
            workflow.render(self.args)

    def test_missing_review_and_self_review_do_not_pass(self):
        """Verify missing review and self review do not pass."""
        with self.assertRaisesRegex(ValueError, 'missing or unresolved'):
            workflow.validate_review(self.path, self.task)
        report = self.directory / 'review.md'
        report.write_text('fixture', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'distinct actual'):
            workflow.record_review(argparse.Namespace(task=str(self.path), developer='same', reviewer='same',
                report=str(report), verdict='passed', unresolved=[]))

    def test_changed_code_invalidates_review_but_prose_only_change_does_not(self):
        """Verify changed code invalidates review but prose only change does not."""
        self.reviewed()
        self.write('notes.rst', 'documentation-only fixture')
        self.git('add', '.')
        self.git('commit', '--amend', '--no-edit')
        workflow.validate_review(self.path, self.task)
        self.write('op.txt', 'different implementation')
        self.git('add', '.')
        self.git('commit', '--amend', '--no-edit')
        with self.assertRaisesRegex(ValueError, 'final code changes'):
            workflow.validate_review(self.path, self.task)

    def test_uncommitted_code_change_invalidates_review(self):
        """An unstaged implementation change cannot retain old review approval."""
        self.reviewed()
        self.write('op.txt', 'uncommitted different code')
        with self.assertRaisesRegex(ValueError, 'final code changes'):
            workflow.validate_review(self.path, self.task)

    def test_host_commit_preserves_review_of_declared_new_files(self):
        """The same reviewed worktree content stays valid when the host commits it."""
        self.task['scope']['new_op.py'] = 'synthetic new source'
        self.write('new_op.py', 'VALUE = 1\n')
        self.persist()
        self.reviewed()
        before = self.task['code_review']['source']
        self.git('add', '.')
        self.git('commit', '--amend', '--no-edit')
        workflow.validate_review(self.path, self.task)
        self.assertEqual(workflow.code_identity(self.task), before)

    def test_remote_branch_advance_is_not_overwritten(self):
        """Reject an unreviewed remote head before invoking Git push."""
        self.task['delivery'].update(issue='12', pr_title='离线测试')
        self.persist()
        body = (self.directory / 'pr.md').read_text(encoding='utf-8').replace('Fixes #I12', 'Fixes #12')
        (self.directory / 'pr.md').write_text(body, encoding='utf-8')
        tool.save(self.directory / 'published-pr-state.json', {'number': 7, 'body': body, 'head': 'a' * 40})
        remote = {'number': 7, 'body': body, 'head': {'sha': 'b' * 40}}
        with patch('delivery_evidence.validate_publication_gate'), \
                patch.object(prs, 'token', return_value='offline-fixture'), \
                patch.object(prs, 'fork_name', return_value='fixture/ms'), \
                patch.object(prs, 'matching_prs', return_value=[remote]), patch.object(prs, 'push') as push:
            with self.assertRaisesRegex(prs.PullRequestError, 'advanced outside this task'):
                prs.ensure_pr(self.path)
        push.assert_not_called()

    def test_modified_reviewer_report_is_rejected(self):
        """Verify modified reviewer report is rejected."""
        report = self.reviewed()
        report.write_text('changed review after recording', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'missing or changed'):
            workflow.validate_review(self.path, self.task)

    def test_missing_lint_never_calls_publication_backend(self):
        """Verify missing lint never calls publication backend."""
        self.prepared()
        for file in (self.directory / 'runs').glob('*-lint.json'):
            file.unlink()
        with patch.object(prs, 'ensure_pr') as publish, \
                patch('remote_readback.fetch_issue') as remote, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(workflow.publish(argparse.Namespace(task=str(self.path))), 1)
        publish.assert_not_called()
        remote.assert_not_called()

    def test_successful_publish_uses_existing_evidence_without_running_tests(self):
        """Verify successful publish uses existing evidence without running tests."""
        self.prepared()
        remote = self.remote()
        remote['pr']['body'] = (self.directory / 'pr.md').read_text(encoding='utf-8')
        with patch.object(prs, 'ensure_pr', return_value={'html_url': 'https://example.invalid/pr/7'}) as publish, \
                patch('remote_readback.fetch_issue', return_value=ISSUE), \
                patch('remote_readback.fetch_pr', return_value=remote), \
                patch.object(tool, 'run', side_effect=AssertionError('publication must not execute tests')), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(workflow.publish(argparse.Namespace(task=str(self.path))), 0)
        publish.assert_called_once()
        record = json.loads((self.directory / 'publication.json').read_text(encoding='utf-8'))
        self.assertEqual(record['status'], 'delivered')

    def test_failed_remote_verification_is_not_reported_as_delivered(self):
        """Verify failed remote verification is not reported as delivered."""
        self.prepared()
        remote = self.remote()
        remote['pr']['body'] = 'wrong remote body'
        with patch.object(prs, 'ensure_pr', return_value={'html_url': 'https://example.invalid/pr/7'}) as publish, \
                patch('remote_readback.fetch_issue', return_value=ISSUE), \
                patch('remote_readback.fetch_pr', return_value=remote), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(workflow.publish(argparse.Namespace(task=str(self.path))), 1)
        publish.assert_called_once()
        status = json.loads((self.directory / 'publication.json').read_text(encoding='utf-8'))['status']
        self.assertEqual(status, 'published_unverified')

    def test_issue_creation_before_tests_uses_target_template_and_does_not_fabricate_review(self):
        """Verify issue creation before tests uses target template and does not fabricate review."""
        self.task['delivery']['issue'] = ''
        self.persist()
        (self.directory / 'pr.md').unlink()
        (self.directory / 'issue.md').write_text(ISSUE['title'] + '\n' + ISSUE['body'], encoding='utf-8')
        with patch.object(issues, 'token', return_value='offline-fixture-token'), \
                patch.object(issues, 'request_json', side_effect=[
                    {'total_count': 0, 'incomplete_results': False, 'items': []},
                    {'number': 'I12'}, ISSUE]) as request:
            issues.ensure_issue(self.path)
        self.assertEqual(request.call_count, 3)
        updated = json.loads(self.path.read_text(encoding='utf-8'))
        self.assertEqual(updated['delivery']['issue'], 'I12')
        self.assertNotIn('code_review', updated)

    def test_backend_itself_refuses_bypassing_publication_command(self):
        """Verify backend itself refuses bypassing publication command."""
        self.prepared()
        with patch.object(prs, 'request_json') as remote, patch.object(prs, 'push') as push:
            with self.assertRaisesRegex(ValueError, 'no publication gate'):
                prs.ensure_pr(self.path)
        remote.assert_not_called()
        push.assert_not_called()

    def test_changed_original_result_report_invalidates_generation(self):
        """Verify changed original result report invalidates generation."""
        self.prepared()
        (self.directory / 'pta-original.json').write_text('{"verdict":"failed"}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'report changed'):
            workflow.pr_render.render(self.directory, output=self.directory / 'preview.md',
                plan_path=self.args.materials, plan_override={'root_cause': {'conclusion': 'fixture'},
                    'delivery': {'functional_differences': 'fixture', 'remaining_differences': 'none'}})

    def test_publication_backend_never_requests_a_draft(self):
        """Verify publication backend never requests a draft."""
        self.task['delivery'].update(issue='12', pr_title='新增离线测试算子')
        self.persist()
        body = (self.directory / 'pr.md').read_text(encoding='utf-8').replace('Fixes #I12', 'Fixes #12')
        (self.directory / 'pr.md').write_text(body, encoding='utf-8')
        detail = {'number': 7, 'title': '新增离线测试算子', 'body': body, 'draft': False, 'state': 'open',
                  'html_url': 'https://example.invalid/pr/7',
                  'head': {'sha': self.git('rev-parse', 'HEAD'), 'repo': {'full_name': 'fixture/ms'}},
                  'base': {'ref': 'next_gen'}}
        with patch('delivery_evidence.validate_publication_gate'), \
                patch.object(prs, 'token', return_value='offline-fixture-token'), \
                patch.object(prs, 'fork_name', return_value='fixture/ms'), \
                patch.object(prs, 'matching_prs', return_value=[]), patch.object(prs, 'push'), \
                patch.object(prs, 'request_json', side_effect=[{'number': 7}, detail]) as request:
            prs.ensure_pr(self.path)
        self.assertIs(request.call_args_list[0].kwargs['payload']['draft'], False)
