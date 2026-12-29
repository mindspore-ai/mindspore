"""Offline GitHub PR update/readback regressions using the real HTTP request encoder."""
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

import github_delivery_issue as issues
import github_delivery_pr as prs


COMMIT = 'a' * 40
TITLE = '修复公开机制 & 保留 + 字符'
BODY = '背景：中文 & = + % / ? #\n第一行\n第二行\\n保留字面转义\nFixes #12\n'
REPO = 'mindspore-ai/mindspore'


def detail():
    """A complete, explicitly bound existing GitHub PR identity."""
    return {'number': 7, 'state': 'open', 'title': '原标题', 'body': '原正文', 'draft': False,
            'node_id': 'PR_node7', 'html_url': 'https://github.com/mindspore-ai/mindspore/pull/7',
            'head': {'sha': COMMIT, 'ref': 'fix/shared', 'repo': {'full_name': 'author/ms'}},
            'base': {'ref': 'next_gen', 'repo': {'full_name': REPO}}}


class Remote:
    """Decode Request bytes and emulate ignored, failed or concurrent updates."""
    def __init__(self, json_applies=True):
        self.pr = detail()
        self.json_applies = json_applies
        self.requests = []
        self.gets = 0
        self.graphql = 0
        self.before_get = {}
        self.errors = {}
        self.partial_json = None

    def open(self, request, timeout):
        """No sockets: exercise request_json's exact body and error handling."""
        self.assert_timeout(timeout)
        method = request.get_method()
        content_type = request.get_header('Content-type')
        if request.full_url == 'https://api.github.com/graphql':
            self.requests.append((method, content_type, json.loads(request.data)))
            self.graphql += 1
            self.assert_headers(request)
            if 'application/json' in self.errors:
                raise self.errors['application/json']
            self.pr['draft'] = False
            return io.BytesIO(json.dumps({'data': {'markPullRequestReadyForReview': {
                'pullRequest': {'isDraft': False}}}}).encode())
        self.assert_headers(request)
        payload = None
        if request.data is not None:
            if content_type != 'application/json':
                raise AssertionError('unexpected content type: ' + str(content_type))
            payload = json.loads(request.data)
        self.requests.append((method, content_type, copy.deepcopy(payload)))
        if method == 'GET':
            self.gets += 1
            if self.gets in self.before_get:
                self.before_get[self.gets](self.pr)
            if ('GET', self.gets) in self.errors:
                raise self.errors[('GET', self.gets)]
        elif method == 'PATCH':
            fields = payload if self.partial_json is None else {
                key: value for key, value in payload.items() if key in self.partial_json}
            if self.json_applies:
                self.pr.update({key: value for key, value in fields.items() if key != 'description'})
            if content_type in self.errors:
                raise self.errors[content_type]
        else:
            raise AssertionError('existing PR update must never create another PR')
        return io.BytesIO(json.dumps(self.pr, ensure_ascii=False).encode())

    def assert_headers(self, request):
        if request.full_url not in ('https://api.github.com/graphql',) and \
                not request.full_url.startswith('https://api.github.com/repos/'):
            raise AssertionError('unexpected GitHub endpoint: ' + request.full_url)
        if 'secret-fixture' in request.full_url:
            raise AssertionError('credentials must not appear in URLs')
        if not request.get_header('Authorization', '').startswith('Bearer '):
            raise AssertionError('missing Authorization header')
        if request.full_url != 'https://api.github.com/graphql' and \
                request.get_header('X-github-api-version') != '2022-11-28':
            raise AssertionError('missing GitHub API version header')

    @staticmethod
    def assert_timeout(timeout):
        if timeout != 20:
            raise AssertionError('transport lost its bounded request timeout')

    def writes(self):
        """Return observable writes, including exact media types and fields."""
        return [row for row in self.requests if row[0] != 'GET']


class ExistingPRUpdate(unittest.TestCase):
    """Protect PR identity, reviewed metadata and bounded writes."""
    def setUp(self):
        self.remote = Remote()
        self.opener = patch.object(issues.urllib.request, 'build_opener', return_value=self.remote)
        self.build = self.opener.start()
        self.addCleanup(self.opener.stop)

    def update(self, previous=None):
        """Invoke the shared update helper with a verified baseline."""
        return prs.update_existing_pr(REPO, '7', 'secret-fixture',
                                      fork='author/ms', branch='fix/shared', base='next_gen',
                                      commit=COMMIT, title=TITLE, body=BODY,
                                      previous=previous or detail())

    def test_json_success_writes_once_and_reads_back(self):
        result = self.update()
        self.assertEqual(result['body'], BODY)
        self.assertEqual(result['title'], TITLE)
        self.assertIs(result['draft'], False)
        self.assertEqual([x[1] for x in self.remote.writes()], ['application/json'])
        self.assertEqual(self.remote.gets, 2)
        self.build.assert_called_with(issues.NoRedirect)

    def test_ignored_json_is_not_success_and_is_not_retried_as_form(self):
        self.remote.json_applies = False
        with self.assertRaises(prs.PullRequestError):
            self.update()
        self.assertEqual(len(self.remote.writes()), 1)
        self.assertEqual(self.remote.requests[-1][0], 'GET')

    def test_partial_json_updates_only_missing_fields_once(self):
        self.remote.partial_json = {'title'}
        with self.assertRaises(prs.PullRequestError):
            self.update()
        self.assertEqual(len(self.remote.writes()), 1)
        self.assertEqual(self.remote.requests[1][2], {'title': TITLE, 'body': BODY})

    def test_already_current_is_read_only(self):
        self.remote.pr.update(title=TITLE, body=BODY, draft=False)
        self.update()
        self.assertEqual(self.remote.writes(), [])

    def test_baseline_from_another_pr_is_rejected_without_requests(self):
        previous = detail()
        previous['number'] = 8
        with self.assertRaises(prs.PullRequestError):
            self.update(previous)
        self.assertEqual(self.remote.requests, [])

    def test_verified_pre_push_baseline_accepts_reviewed_new_head(self):
        previous = detail()
        previous['head']['sha'] = 'b' * 40
        self.assertEqual(self.update(previous)['head']['sha'], COMMIT)

    def test_draft_pr_is_marked_ready_through_graphql(self):
        previous = detail()
        previous['draft'] = True
        self.remote.pr.update(title=TITLE, body=BODY, draft=True)
        result = self.update(previous)
        self.assertIs(result['draft'], False)
        self.assertEqual(self.remote.graphql, 1)
        self.assertEqual(len(self.remote.writes()), 1)

    def test_draft_state_cannot_toggle_externally(self):
        self.remote.pr['draft'] = True
        with self.assertRaises(prs.PullRequestError):
            self.update()
        self.assertEqual(self.remote.writes(), [])

    def test_uncertain_write_applied_is_accepted_only_after_get(self):
        self.remote.errors['application/json'] = TimeoutError('secret-fixture')
        self.assertEqual(self.update()['body'], BODY)
        self.assertEqual(len(self.remote.writes()), 1)
        self.assertEqual(self.remote.requests[-1][0], 'GET')

    def test_uncertain_write_unapplied_stops_after_get(self):
        self.remote.json_applies = False
        self.remote.errors['application/json'] = TimeoutError('secret-fixture')
        with self.assertRaises(prs.PullRequestError):
            self.update()
        self.assertEqual(len(self.remote.writes()), 1)
        self.assertEqual(self.remote.requests[-1][0], 'GET')

    def test_failed_readback_never_retries_a_write(self):
        self.remote.errors[('GET', 2)] = urllib.error.URLError('secret-fixture')
        with self.assertRaises(prs.PullRequestError) as caught:
            self.update()
        self.assertNotIn('secret-fixture', str(caught.exception))
        self.assertEqual(len(self.remote.writes()), 1)

    def test_identity_drift_before_first_write_is_rejected(self):
        """Test identity drift before first write is rejected."""
        for mutate in [lambda p: p['head'].update(sha='b' * 40),
                       lambda p: p['head'].update(ref='other'),
                       lambda p: p['head']['repo'].update(full_name='other/ms'),
                       lambda p: p['base'].update(ref='other'),
                       lambda p: p['base']['repo'].update(full_name='other/ms'),
                       lambda p: p.update(state='closed'), lambda p: p.update(number=8)]:
            with self.subTest(mutate=mutate):
                self.remote.pr = detail()
                self.remote.requests = []
                mutate(self.remote.pr)
                with self.assertRaises(prs.PullRequestError):
                    self.update()
                self.assertEqual(self.remote.writes(), [])

    def test_head_drift_after_write_is_rejected_without_another_write(self):
        self.remote.json_applies = False
        self.remote.before_get[2] = lambda p: p['head'].update(sha='b' * 40)
        with self.assertRaises(prs.PullRequestError):
            self.update()
        self.assertEqual(len(self.remote.writes()), 1)

    def test_external_body_change_before_first_write_is_rejected(self):
        self.remote.pr['body'] = '外部审阅者修改'
        with self.assertRaises(prs.PullRequestError):
            self.update()
        self.assertEqual(self.remote.writes(), [])

    def test_external_title_change_is_not_overwritten(self):
        self.remote.json_applies = False
        self.remote.before_get[2] = lambda p: p.update(title='外部修改标题')
        with self.assertRaises(prs.PullRequestError):
            self.update()
        self.assertEqual(len(self.remote.writes()), 1)

    def test_identity_is_rechecked_immediately_before_readback(self):
        self.remote.json_applies = False
        self.remote.before_get[2] = lambda p: p.update(state='closed')
        with self.assertRaises(prs.PullRequestError):
            self.update()
        self.assertEqual(len(self.remote.writes()), 1)

    def test_ensure_pr_reuses_existing_pr_and_full_gate(self):
        """The existing PR is updated once, read back, and recorded."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task_path = root / 'task.json'
            (root / 'pr.md').write_text(BODY, encoding='utf-8')
            task_path.write_text(json.dumps({'target_repo': REPO, 'repo': directory,
                'target_branch': 'next_gen', 'base_commit': 'c' * 40,
                'delivery': {'pr_body': 'pr.md', 'pr_title': TITLE, 'issue': '12',
                             'expected_pr_head': COMMIT}}), encoding='utf-8')
            with patch('delivery_evidence.validate_publication_gate') as gate, \
                    patch.object(prs, 'token', return_value='secret-fixture'), \
                    patch.object(prs, 'fork_name', return_value='author/ms'), \
                    patch.object(prs, 'git', side_effect=lambda _, *args: (
                        COMMIT if args[0] == 'rev-parse' else 'fix/shared')), \
                    patch.object(prs, 'matching_prs', return_value=[detail()]), patch.object(prs, 'push'):
                result = prs.ensure_pr(task_path)
            gate.assert_called_once_with(task_path)
            self.assertEqual(result['number'], 7)
            self.assertEqual(result['body'], BODY)
            self.assertEqual(len(self.remote.writes()), 1)
            self.assertEqual(json.loads((root / 'published-pr-state.json').read_text())['number'], '7')

    def test_auth_failure_is_redacted(self):
        self.remote.json_applies = False
        self.remote.errors['application/json'] = urllib.error.HTTPError(
            'https://api.github.com/repos/x/y?access_token=secret-fixture',
            403, 'secret-fixture', {}, None)
        with self.assertRaises(prs.PullRequestError) as caught:
            self.update()
        self.assertNotIn('secret-fixture', str(caught.exception))
        self.assertEqual(len(self.remote.writes()), 1)

    def test_redirect_handler_never_follows_token_bearing_redirect(self):
        with self.assertRaises(issues.IssueError) as caught:
            issues.NoRedirect().redirect_request(None, None, 302, 'moved', {},
                                                 'https://example.invalid/?secret-fixture')
        self.assertNotIn('secret-fixture', str(caught.exception))


if __name__ == '__main__':
    unittest.main()
