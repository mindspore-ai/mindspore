"""Portable inputs and preflight regression; no framework, NPU, or network required."""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import doctor
import lint_gates
import operator_config as config
import operator_task
import remote_readback
import test_repositories


class PortableConfig(unittest.TestCase):
    """Exercise config resolution and standalone preflight in temporary inputs."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.file = self.root / 'configuration/config.json'
        self.file.parent.mkdir()
        self.repo = self.root / 'source'
        self.repo.mkdir()
        self.environment = patch.dict(os.environ, {'HOME': str(self.root / 'home')}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def save(self, data):
        self.file.write_text(json.dumps({'schema_version': 1, **data}))

    def skill(self, folder, name, content=''):
        file = self.repo / folder / 'SKILL.md'
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text('---\nname: "' + name + '"\n---\n' + content)
        return file

    def test_absent_default_does_not_require_machine_config(self):
        self.assertEqual(config.load(), ({}, None))

    def test_explicit_missing_config_does_not_fall_back(self):
        with self.assertRaisesRegex(ValueError, 'does not exist'):
            config.load(self.file)

    def test_environment_and_explicit_config_precedence(self):
        self.save({'python': 'python3'})
        other = self.root / 'other.json'
        other.write_text('{"schema_version":1,"python":"python310"}')
        with patch.dict(os.environ, {'MS_OPERATOR_CONFIG': str(self.file)}):
            self.assertEqual(config.load()[0]['python'], 'python3')
            self.assertEqual(config.load(other)[0]['python'], 'python310')

    def test_relative_environment_and_home_paths(self):
        self.save({'paths': {'mindspore': '../source', 'cann_env': '${CANN_BASE}/env.sh'},
                   'test_repositories': {'pta_root': '~/pta', 'atk_root': ''}})
        with patch.dict(os.environ, {'CANN_BASE': str(self.root / 'cann')}):
            data, _ = config.load(self.file)
        self.assertEqual(data['paths']['mindspore'], str(self.repo))
        self.assertEqual(data['paths']['cann_env'], str(self.root / 'cann/env.sh'))
        self.assertEqual(data['test_repositories']['pta_root'], str(self.root / 'home/pta'))

    def test_undefined_path_variable_is_not_a_literal_directory(self):
        self.save({'paths': {'mindspore': '${UNCONFIGURED_MS}/source'}})
        with self.assertRaisesRegex(ValueError, 'undefined'):
            config.load(self.file)

    def test_invalid_types_and_unknown_tool_names_fail(self):
        for data in ({'lint': {'tools': {'cppchek': ['cppcheck']}}},
                     {'lint': {'tools': {'cppcheck': 'cppcheck --version'}}},
                     {'lint': {'tools': []}}, {'credentials': {'token_env': 'BAD=NAME'}},
                     {'repository': {'not_a_rule': 'file'}}, {'unknown': 'field'}):
            with self.subTest(data=data):
                self.save(data)
                with self.assertRaises(ValueError):
                    config.load(self.file)

    def test_token_value_cannot_be_stored_in_unified_config(self):
        self.save({'credentials': {'access_token': 'fixture-token'}})
        with self.assertRaisesRegex(ValueError, 'references only'):
            config.load(self.file)

    def test_tool_argv_paths_resolve_without_rewriting_module_names(self):
        self.save({'lint': {'tools': {'pylint': ['../bin/python', '-m', 'pylint'],
                                     'cppcheck': ['cppcheck']}}})
        data, _ = config.load(self.file)
        self.assertEqual(data['lint']['tools']['pylint'], [str(self.root / 'bin/python'), '-m', 'pylint'])
        self.assertEqual(data['lint']['tools']['cppcheck'], ['cppcheck'])

    def test_configured_tool_python_environment_is_resolved(self):
        self.save({'lint': {'tools': {'pylint': ['${LINT_PYTHON}', '-m', 'pylint']}}})
        with patch.dict(os.environ, {'LINT_PYTHON': str(self.root / 'lint/python')}):
            data, _ = config.load(self.file)
        self.assertEqual(data['lint']['tools']['pylint'][0], str(self.root / 'lint/python'))

    def test_virtual_environment_interpreter_keeps_its_environment(self):
        environment = self.root / 'venv'
        subprocess.run([sys.executable, '-m', 'venv', '--without-pip', str(environment)], check=True)
        executable = environment / 'bin/python'
        self.save({'python': str(executable)})
        data, _ = config.load(self.file)
        prefix = subprocess.check_output([data['python'], '-c', 'import sys; print(sys.prefix)'], text=True).strip()
        self.assertEqual(prefix, str(environment))

    def test_skill_discovery_supports_another_agent_directory(self):
        file = self.skill('.agents/skills/renamed-directory', 'ms-pylint-fix')
        self.assertEqual(config.find_skill(self.repo, 'ms-pylint-fix'), file.relative_to(self.repo).as_posix())

    def test_skill_name_in_body_is_not_frontmatter(self):
        self.skill('.claude/skills/wrong', 'different-skill', 'name: ms-document\n')
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            config.find_skill(self.repo, 'ms-document')

    def test_ambiguous_skill_needs_explicit_choice(self):
        first = self.skill('.agents/skills/one', 'ms-document')
        self.skill('.claude/skills/two', 'ms-document')
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            config.find_skill(self.repo, 'ms-document')
        chosen = config.find_skill(self.repo, 'ms-document', str(first))
        self.assertEqual(chosen, first.relative_to(self.repo).as_posix())

    def test_repository_paths_are_relative_to_checkout(self):
        """Templates must stay in the Git checkout used for the baseline."""
        task = {'repo': str(self.repo), 'repository_options': {'pr_template': '.custom/pr.md'}}
        self.assertEqual(config.template_file(task, 'pr_template', 'unused'), '.custom/pr.md')
        task['repository_options']['pr_template'] = '../outside.md'
        with self.assertRaisesRegex(ValueError, 'target Git checkout'):
            config.template_file(task, 'pr_template', 'unused')

    def test_structured_policy_works_without_english_sentence(self):
        """Use a reviewed policy and invalidate it when its source skill changes."""
        skill = self.skill('.agents/skills/check', 'ms-pylint-fix', '规则由开发者审阅。\n')
        policy = self.repo / 'policy.json'
        policy.write_text(json.dumps({'schema_version': 1,
            'source_skill_sha256': hashlib.sha256(skill.read_bytes()).hexdigest(),
            'excluded_symbols': ['no-member']}))
        task = {'repo': str(self.repo), 'repository_options': {'pylint_policy': 'policy.json'}}
        self.assertEqual(config.pylint_exclusions(task, skill), {'no-member'})
        skill.write_text(skill.read_text() + '规则发生变化。\n')
        with self.assertRaisesRegex(ValueError, 'does not match'):
            config.pylint_exclusions(task, skill)

    def test_unrecognized_policy_text_fails_without_guessing(self):
        skill = self.skill('.agents/skills/check', 'ms-pylint-fix', 'changed format\n')
        with self.assertRaisesRegex(ValueError, 'hash-bound'):
            config.pylint_exclusions({'repo': str(self.repo)}, skill)

    def test_task_uses_snapshot_after_config_changes(self):
        self.save({'lint': {'tools': {'cppcheck': ['cppcheck-original']}}})
        data, source = config.load(self.file)
        task = {}
        config.bind(task, data, source)
        self.save({'lint': {'tools': {'cppcheck': ['cppcheck-new']}}})
        data['lint']['tools']['cppcheck'][0] = 'mutated'
        self.assertEqual(task['lint_tools']['cppcheck'], ['cppcheck-original'])
        self.assertEqual(task['configuration']['resolved']['lint']['tools']['cppcheck'], ['cppcheck-original'])

    def test_changed_task_tool_settings_invalidate_old_lint_receipt(self):
        task = {'repo': str(self.repo)}
        record, commands, _ = lint_gates.run(self.root / 'task.json', task, [], sys.executable,
                                            None, None, None, None)
        lint_gates.validate(record, [], commands, task)
        task['lint_tools'] = {'cppcheck': ['different-checker']}
        with self.assertRaisesRegex(ValueError, 'configuration changed'):
            lint_gates.validate(record, [], commands, task)

    def test_task_init_freezes_the_selected_configuration(self):
        """New task creation snapshots the selected paths and tool settings."""
        self.save({'python': sys.executable, 'skills': {'document': '.agents/skills/doc/SKILL.md'}})
        for argv in (['init', '-q'], ['config', 'user.email', 'fixture@example.invalid'],
                     ['config', 'user.name', 'Fixture']):
            subprocess.run(['git', '-C', str(self.repo), *argv], check=True, capture_output=True)
        (self.repo / 'op.txt').write_text('old\n')
        subprocess.run(['git', '-C', str(self.repo), 'add', '.'], check=True)
        subprocess.run(['git', '-C', str(self.repo), 'commit', '-qm', 'initial fixture'], check=True)
        directory = self.root / 'task'
        args = argparse.Namespace(config=str(self.file), repo=str(self.repo), base='HEAD', mode='repair',
                                  operator='mint.fixture', directory=str(directory),
                                  target_repo='example/ms', target_branch='target')
        with contextlib.redirect_stdout(io.StringIO()):
            operator_task.init(args)
        task = json.loads((directory / 'task.json').read_text())
        self.assertEqual(task['python'], sys.executable)
        self.assertEqual(task['skill_locations']['document'], '.agents/skills/doc/SKILL.md')
        self.assertEqual(task['configuration']['sha256'], hashlib.sha256(self.file.read_bytes()).hexdigest())

    def test_test_root_update_preserves_other_configuration(self):
        self.save({'lint': {'tools': {'cppcheck': ['configured-checker']}},
                   'test_repositories': {'pta_root': '', 'atk_root': ''}})
        pta = self.root / 'pta'
        pta.mkdir()
        test_repositories.configure(self.file, {'pta_root': '../pta'})
        data = json.loads(self.file.read_text())
        self.assertEqual(data['lint']['tools']['cppcheck'], ['configured-checker'])
        self.assertEqual(data['test_repositories']['pta_root'], '../pta')
        self.assertTrue(test_repositories.check(self.file, ['pta'])['paths_valid'])

    def test_unified_test_roots_and_explicit_legacy_override(self):
        self.save({'test_repositories': {'pta_root': '../source', 'atk_root': '../source'}})
        legacy = self.root / 'legacy.json'
        legacy.write_text(json.dumps({'schema_version': 1, 'pta_root': str(self.repo)}))
        with patch.dict(os.environ, {'MS_OPERATOR_CONFIG': str(self.file)}):
            self.assertEqual(test_repositories.config_path(), self.file)
            self.assertEqual(test_repositories.config_path(str(legacy)), legacy)
            self.assertEqual(test_repositories.check(self.file, ['pta'])['repositories']['pta'], str(self.repo))

    def test_github_credentials_follow_configured_environment(self):
        self.save({'credentials': {'token_env': 'OPERATOR_FIXTURE_TOKEN'}})
        with patch.dict(os.environ, {'MS_OPERATOR_CONFIG': str(self.file), 'OPERATOR_FIXTURE_TOKEN': 'fixture-value'}):
            self.assertEqual(remote_readback.token(), 'fixture-value')

    def test_github_credentials_follow_configured_file(self):
        token_file = self.file.parent / 'credential.json'
        token_file.write_text('{"access_token":"fixture-file-value"}')
        self.save({'credentials': {'token_env': 'NO_TOKEN', 'token_file': 'credential.json'}})
        with patch.dict(os.environ, {'MS_OPERATOR_CONFIG': str(self.file)}):
            self.assertEqual(remote_readback.token(), 'fixture-file-value')

    def test_invalid_credential_file_fails_preflight_cleanly(self):
        token_file = self.file.parent / 'credential.json'
        token_file.write_text('{"access_token":null}')
        self.save({'paths': {'mindspore': '../source'}, 'credentials': {'token_file': 'credential.json'}})
        data, source = config.load(self.file)
        with patch.object(doctor, 'invoke', return_value='fixture command metadata'):
            report = doctor.check(data, source, ('delivery',))
        self.assertFalse(report['passed'])
        item = next(item for item in report['checks'] if item['check'] == 'delivery_credentials')
        self.assertIn('string access_token', item['detail'])

    def test_doctor_missing_tools_fail_without_running_device_code(self):
        self.save({'paths': {'mindspore': '../source'}})
        data, source = config.load(self.file)
        with patch.object(doctor, 'invoke', side_effect=FileNotFoundError('tool missing')):
            report = doctor.check(data, source, ('lint',))
        self.assertFalse(report['passed'])
        self.assertFalse(report['device_initialized'])
        self.assertFalse(report['network_checked'])
        self.assertTrue(any(row['check'] == 'tool.cppcheck' and row['status'] == 'failed' for row in report['checks']))

    def test_doctor_does_not_rewrite_config_or_expose_token(self):
        """Credential preflight reports references and leaves configuration intact."""
        self.save({'paths': {'mindspore': '../source'}, 'credentials': {'token_env': 'OPERATOR_FIXTURE_TOKEN'}})
        data, source = config.load(self.file)
        before = self.file.read_bytes()
        with patch.dict(os.environ, {'OPERATOR_FIXTURE_TOKEN': 'fixture-hidden-value'}), \
             patch.object(doctor, 'invoke', return_value='fixture command metadata'):
            report = doctor.check(data, source, ('delivery',))
        self.assertTrue(report['passed'])
        self.assertEqual(self.file.read_bytes(), before)
        self.assertNotIn('fixture-hidden-value', json.dumps(report))
        self.assertFalse(report['network_checked'])

    def test_doctor_rejects_plain_upstream_directory_as_parity_framework(self):
        self.save({'paths': {'mindspore': '../source'},
                   'test_repositories': {'pta_root': '../source'}})
        data, source = config.load(self.file)
        with patch.object(doctor, 'invoke', return_value='fixture metadata'):
            report = doctor.check(data, source, ('tests',), kinds=('pta',))
        row = next(row for row in report['checks'] if row['check'] == 'tests.pta')
        self.assertEqual(row['status'], 'failed')
        self.assertIn('PTA framework', row['detail'])

    def parity_fixture(self, layout='standalone'):
        """Parity fixture."""
        root = self.root / 'parity-assets'
        module = root / ('pta_parity' if layout == 'standalone' else 'tests/st/pta_parity')
        for rel in ('README.md', 'coverage/operator_registry.json', 'tools/run_suite.py',
                    'tools/run_pta_baseline.py', 'tools/summarize_suite.py'):
            file = module / rel
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text('{}')
        pta = root / 'third_party/torch_npu'
        op_plugin = pta / 'third_party/op-plugin'
        op_plugin.mkdir(parents=True)
        for repository in (pta, op_plugin):
            (repository / '.git').write_text('fixture metadata; git calls are mocked\n')
        cann = self.root / 'cann-env.sh'
        cann.write_text('exit 99 # preflight must never source this file\n')
        paths = {'mindspore': str(self.repo), 'cann_env': str(cann)}
        if layout == 'legacy':
            paths.update(pta_source=str(pta), op_plugin_source=str(op_plugin))
        self.save({'paths': paths, 'test_repositories': {'pta_root': str(root)}})
        return root, module

    def test_doctor_accepts_standalone_and_uses_its_bundled_sources(self):
        """Test doctor accepts standalone and uses its bundled sources."""
        root, module = self.parity_fixture()
        data, source = config.load(self.file)
        with patch.object(doctor, 'invoke', return_value='fixture-commit'):
            report = doctor.check(data, source, ('tests',), kinds=('pta',))
        self.assertTrue(report['passed'], report)
        rows = {row['check']: row for row in report['checks']}
        self.assertEqual(rows['tests.pta']['detail']['layout'], 'standalone')
        self.assertEqual(rows['tests.pta']['detail']['module'], str(module))
        self.assertEqual(rows['pta_source']['detail']['path'], str(root / 'third_party/torch_npu'))
        self.assertFalse(report['device_initialized'])

    def test_doctor_keeps_frozen_legacy_layout_usable(self):
        _, module = self.parity_fixture('legacy')
        data, source = config.load(self.file)
        with patch.object(doctor, 'invoke', return_value='fixture-commit'):
            report = doctor.check(data, source, ('tests',), kinds=('pta',))
        self.assertTrue(report['passed'], report)
        row = next(row for row in report['checks'] if row['check'] == 'tests.pta')
        self.assertEqual(row['detail']['layout'], 'legacy')
        self.assertEqual(row['detail']['module'], str(module))

    def test_doctor_rejects_incomplete_or_ambiguous_framework(self):
        """Test doctor rejects incomplete or ambiguous framework."""
        root, module = self.parity_fixture()
        (module / 'tools/run_suite.py').unlink()
        data, source = config.load(self.file)
        with patch.object(doctor, 'invoke', return_value='fixture-commit'):
            report = doctor.check(data, source, ('tests',), kinds=('pta',))
        row = next(row for row in report['checks'] if row['check'] == 'tests.pta')
        self.assertEqual(row['status'], 'failed')
        (root / 'tests/st/pta_parity').mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, 'exactly one supported layout'):
            test_repositories.pta_layout(root)

    def test_doctor_honors_invalid_explicit_test_override_without_fallback(self):
        self.parity_fixture()
        data, source = config.load(self.file)
        with patch.dict(os.environ, {'MS_OPERATOR_TEST_CONFIG': str(self.root / 'absent.json')}), \
             patch.object(doctor, 'invoke', return_value='fixture-commit'):
            report = doctor.check(data, source, ('tests',), kinds=('pta',))
        row = next(row for row in report['checks'] if row['check'] == 'tests.pta')
        self.assertEqual(row['status'], 'failed')

    def test_doctor_reads_default_legacy_test_config_without_migrating_it(self):
        """Test doctor reads default legacy test config without migrating it."""
        root, _ = self.parity_fixture()
        legacy = Path.home() / '.config/mindspore-pta-operator/test-repositories.json'
        legacy.parent.mkdir(parents=True)
        legacy.write_text(json.dumps({'schema_version': 1, 'pta_root': str(root)}))
        before = legacy.read_bytes()
        stream = io.StringIO()
        with patch.object(doctor, 'invoke', return_value='fixture-commit'), contextlib.redirect_stdout(stream):
            doctor.main(['--stage', 'tests', '--kind', 'pta', '--repo', str(self.repo)])
        report = json.loads(stream.getvalue())
        row = next(row for row in report['checks'] if row['check'] == 'tests.pta')
        self.assertEqual(row['status'], 'passed')
        self.assertEqual(row['detail']['configuration'], str(legacy))
        self.assertEqual(before, legacy.read_bytes())
        self.assertFalse((legacy.parent / 'config.json').exists())

    def test_doctor_still_rejects_a_different_pinned_test_revision(self):
        self.parity_fixture()
        data, source = config.load(self.file)
        data['revisions'] = {'pta_tests': 'expected-commit'}
        with patch.object(doctor, 'invoke', return_value='different-commit'):
            report = doctor.check(data, source, ('tests',), kinds=('pta',))
        row = next(row for row in report['checks'] if row['check'] == 'tests.pta')
        self.assertEqual(row['status'], 'failed')
        self.assertIn('pinned revision', row['detail'])

    def test_doctor_does_not_count_the_parent_repo_as_an_uninitialized_submodule(self):
        root, _ = self.parity_fixture()
        (root / 'third_party/torch_npu/.git').unlink()
        data, source = config.load(self.file)
        with patch.object(doctor, 'invoke', return_value='parent-repo-commit'):
            report = doctor.check(data, source, ('tests',), kinds=('pta',))
        row = next(row for row in report['checks'] if row['check'] == 'pta_source')
        self.assertEqual(row['status'], 'failed')
        self.assertIn('not initialized', row['detail'])


if __name__ == '__main__':
    unittest.main()
