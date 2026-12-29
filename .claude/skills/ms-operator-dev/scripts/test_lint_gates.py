"""Offline regression for omitted checks, false success, and repository filters."""
from pathlib import Path
import sys
import tempfile
from contextlib import ExitStack
import unittest
from unittest.mock import patch

import lint_gates as gates
import operator_task as tasktool


class AdditionalLint(unittest.TestCase):
    """Offline AdditionalLint contract checks."""
    def setUp(self):
        self.temp = ExitStack()
        self.addCleanup(self.temp.close)
        self.root = Path(self.temp.enter_context(tempfile.TemporaryDirectory()))
        self.repo = self.root / 'repo'
        self.repo.mkdir()
        self.task = {'repo': str(self.repo), 'base_commit': 'a' * 40}
        self.path = self.root / 'task.json'
        self.outputs = {}
        for name in ('cpplint', 'cppcheck'):
            self.write('.jenkins/check/config/filter_' + name + '.txt', '')
        self.write('.jenkins/check/config/whitelizard.txt', '')

    def write(self, name, text):
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def command(self, path, argv, repo):
        """Return fake tool output for the lint contract checks."""
        del path, repo
        if '--version' in argv or argv[-1] == 'version':
            name = ('cppcheck' if argv[0] == 'cppcheck' else 'cpplint' if 'cpplint' in argv
                    else 'lizard' if 'lizard' in argv
                    else 'cmakelint' if '-c' in argv else 'markdownlint')
            rc, output = 0, gates.TOOL_VERSIONS[name]
        elif argv[0] == 'cppcheck':
            rc, output = self.outputs.get('cppcheck', (0, '<?xml version="1.0"?><results><errors/></results>'))
        elif 'cpplint' in argv:
            rc, output = self.outputs.get('cpplint', (0, ''))
        elif 'lizard' in argv:
            rc, output = self.outputs.get('lizard', (0, ''))
        else:
            rc, output = self.outputs.get('other', (0, ''))
        return {'argv': argv, 'log': output, 'exit_code': rc}

    def run_checks(self, files, command=None):
        return gates.run(self.path, self.task, files, sys.executable, command or self.command,
                         lambda item: item['log'], tasktool.parse_filters, tasktool.pylint_findings)[0]

    def test_cppcheck_zero_exit_with_style_finding_fails(self):
        self.outputs['cppcheck'] = (0, '<?xml version="1.0"?><results><errors>'
            '<error id="useStlAlgorithm" msg="Use an algorithm"><location file="op.cc" line="3"/></error>'
            '</errors></results>')
        result = self.run_checks(['op.cc'])
        self.assertEqual(result['local_checks']['cppcheck']['status'], 'failed')

    def test_cppcheck_invalid_or_missing_xml_fails(self):
        self.outputs['cppcheck'] = (0, 'tool did not produce a report')
        self.assertEqual(self.run_checks(['op.cc'])['local_checks']['cppcheck']['status'], 'failed')

    def test_cpplint_include_order_is_active(self):
        self.outputs['cpplint'] = (1, 'op.cc:3: Wrong order [build/include_order] [4]')
        result = self.run_checks(['op.cc'])
        self.assertEqual(result['local_checks']['cpplint']['status'], 'failed')

    def test_lizard_warning_blocks_and_keeps_threshold_details(self):
        self.outputs['lizard'] = (1, 'op.cc:3: warning: ns::Bad has 112 NLOC, 27 CCN, 500 token, '
                                     '3 PARAM, 120 length, 0 ND\n')
        row = self.run_checks(['op.cc'])['local_checks']['lizard']
        self.assertEqual(row['status'], 'failed')
        self.assertEqual(row['findings'][0]['nloc'], 112)
        self.assertEqual(row['findings'][0]['ccn'], 27)
        self.assertEqual(row['findings'][0]['function'], 'ns::Bad')

    def test_lizard_clean_scan_passes_and_whitelist_is_normalized(self):
        self.write('.jenkins/check/config/whitelizard.txt',
                   '# legacy\nmindspore/mindspore/ops/op.cc:Legacy\nFuncOnly\n')
        self.assertEqual(gates.lizard_whitelist(self.repo, self.task),
                         '# legacy\nmindspore/ops/op.cc:Legacy\nFuncOnly\n')
        row = self.run_checks(['op.cc'])['local_checks']['lizard']
        self.assertEqual(row['status'], 'passed')
        self.assertEqual(row['findings'], [])

    def test_lizard_unparsed_failure_is_not_a_clean_scan(self):
        self.outputs['lizard'] = (1, 'internal tool error')
        self.assertEqual(self.run_checks(['op.cc'])['local_checks']['lizard']['status'], 'failed')

    def test_existing_exact_filter_keeps_raw_nonzero_and_passes(self):
        self.outputs['cpplint'] = (1, 'op.cc:3: Legacy indent [whitespace/indent] [3]')
        self.write('.jenkins/check/config/filter_cpplint.txt', '"mindspore/op.cc" "whitespace/indent"\n')
        row = self.run_checks(['op.cc'])['local_checks']['cpplint']
        self.assertEqual(row['status'], 'passed')
        self.assertEqual(len(row['filtered']), 1)

    def test_tool_failure_without_findings_is_not_a_clean_scan(self):
        self.outputs['cpplint'] = (1, 'internal tool error')
        self.assertEqual(self.run_checks(['op.cc'])['local_checks']['cpplint']['status'], 'failed')

    def test_missing_tool_fails(self):
        def missing(path, argv, repo):
            del path, repo
            return {'argv': argv, 'log': 'executable unavailable', 'exit_code': 127}
        result = self.run_checks(['op.cc'], command=missing)
        for name in ('cpplint', 'cppcheck', 'lizard'):
            self.assertEqual(result['local_checks'][name]['status'], 'failed')

    def test_missing_version_and_uncovered_checks_cannot_be_accepted(self):
        with self.assertRaisesRegex(ValueError, 'policy missing'):
            gates.validate({'passed': True}, ['op.cc'])
        record = self.run_checks(['op.cc'])
        del record['local_checks']['cpplint']
        with self.assertRaisesRegex(ValueError, 'cpplint'):
            gates.validate(record, ['op.cc'])

    def test_scopes_include_aggregate_files_and_new_cmake_markdown(self):
        files = ['first.cc', 'second.h', 'source.py', 'CMakeLists.txt', 'design.md', 'tests/st/test_op.py']
        scope = gates.scopes(files)
        self.assertEqual(scope['cpplint'], ['first.cc', 'second.h'])
        self.assertEqual(scope['lizard'], ['first.cc', 'second.h', 'source.py'])
        self.assertEqual(scope['cmakelint'], ['CMakeLists.txt'])
        self.assertEqual(scope['markdownlint'], ['design.md'])
        self.assertEqual(scope['test_design'], ['tests/st/test_op.py'])

    def test_legacy_unterminated_category_keeps_exact_filter(self):
        rows = gates.check_filters('"mindspore/op.cc" "runtime/references', tasktool.parse_filters)
        self.assertEqual(rows, [('mindspore/op.cc', 'runtime/references')])

    def test_unknown_markdown_rule_cannot_be_silently_ignored(self):
        with self.assertRaisesRegex(ValueError, 'unsupported Markdown'):
            gates.markdown_args("all\nunknown_ruby_call 'MD012'\n")

    def test_python_and_cpp_missing_test_comments_are_detected(self):
        self.write('tests/test_op.py', 'def test_bad():\n    """Feature: sampling"""\n    pass\n')
        self.write('tests/test_op.cc', 'TEST_F(TestOp, Bad) {\n}\n')
        with patch.object(gates, 'added_lines', return_value={1, 2}):
            found = gates.test_findings(self.repo, 'base', ['tests/test_op.py', 'tests/test_op.cc'])
        self.assertEqual(len(found), 2)
        self.assertEqual(found[0]['missing'], ['Description', 'Expectation'])
        self.assertEqual(found[1]['missing'], list(gates.LABELS))

    def test_unchanged_legacy_test_is_not_checked_as_new_work(self):
        self.write('tests/test_op.py', 'def test_legacy():\n    pass\n\nOTHER = 1\n')
        with patch.object(gates, 'added_lines', return_value={4}):
            self.assertEqual(gates.test_findings(self.repo, 'base', ['tests/test_op.py']), [])

    def test_cmake_and_markdown_failed_scan_blocks(self):
        self.write('.jenkins/rules/markdownlint/markdownlint_mindspore.rb', "all\nexclude_rule 'MD013'\n")
        self.outputs['other'] = (1, 'lint finding')
        result = self.run_checks(['CMakeLists.txt', 'design.md'])
        for name in ('cmakelint', 'markdownlint'):
            self.assertEqual(result['local_checks'][name]['status'], 'failed')


class AscendPlatformMarks(unittest.TestCase):
    """Check new Ascend ST metadata without importing MindSpore or using a device."""

    def findings(self, marks, filename='tests/st/ops/test_example.py', previous=()):
        """Exercise the source policy against a newly added test function."""
        source = (marks + '\n' if marks else '') + (
            'def test_example():\n'
            '    """Feature: operator\nDescription: platform selection\nExpectation: collected\n    """\n'
            '    pass\n')
        tree = gates.ast.parse(source)
        with patch.object(gates, '_base_test_names', return_value=set(previous)):
            return gates.ascend_platform_findings('repo', 'base', filename, tree, set(range(1, 20)))

    def test_new_ascend_mark_must_be_910b(self):
        """Reject the generic Ascend tag for a new Ascend method."""
        found = self.findings("@arg_mark(plat_marks=['platform_ascend'])")
        self.assertEqual(found[0]['code'], 'ASCEND_PLATFORM_MARK')
        self.assertEqual(self.findings("@arg_mark(plat_marks=['platform_ascend910b'])"), [])

    def test_a5_or_310p_tag_cannot_replace_the_ci_tag(self):
        """Use the A2 CI tag even when the current run targets A5."""
        for tag in ('platform_ascend950', 'platform_ascend310p'):
            with self.subTest(tag=tag):
                self.assertTrue(self.findings('@arg_mark(plat_marks=[' + repr(tag) + '])'))

    def test_ascend_directory_new_test_cannot_omit_platform(self):
        """Detect a missing platform decorator in an explicit Ascend ST directory."""
        self.assertTrue(self.findings('', 'tests/st/ops/ascend/test_example.py'))

    def test_existing_methods_keep_historical_labels(self):
        """Do not impose the new-case convention on an existing method's edit."""
        self.assertEqual(self.findings("@arg_mark(plat_marks=['platform_ascend'])",
                                       previous=('test_example',)), [])

    def test_cpu_gpu_and_multi_platform_labels_are_preserved(self):
        """Do not turn CPU/GPU tests into Ascend tests or drop their tags."""
        self.assertEqual(self.findings("@arg_mark(plat_marks=['cpu_linux', 'platform_gpu'])"), [])
        self.assertEqual(self.findings("@arg_mark(plat_marks=['cpu_linux', 'platform_ascend910b'])"), [])

    def test_platform_inheritance_and_thirdparty_st_are_supported(self):
        """Honor static module/class marks and the MSAdapter ST layout."""
        self.assertEqual(self.findings('@pytest.mark.platform_ascend910b',
                                       'tests/msadapter/st/thirdparty/lib/test_example.py'), [])
        source = ('pytestmark = [pytest.mark.platform_ascend910b]\n'
                  'class TestOp:\n    def test_example(self):\n        pass\n')
        with patch.object(gates, '_base_test_names', return_value=set()):
            self.assertEqual(gates.ascend_platform_findings('repo', 'base', 'tests/st/test_op.py',
                                                           gates.ast.parse(source), {3}), [])
        source = ('class TestOp:\n    pytestmark = [pytest.mark.platform_ascend910b]\n'
                  '    def test_example(self):\n        pass\n')
        with patch.object(gates, '_base_test_names', return_value=set()):
            self.assertEqual(gates.ascend_platform_findings('repo', 'base', 'tests/st/ascend/test_op.py',
                                                           gates.ast.parse(source), {3}), [])

    def test_baseline_method_identity_keeps_class_scope(self):
        """An old short name in another class does not hide a new test method."""
        source = ('class TestNew:\n'
                  '    @arg_mark(plat_marks=["platform_ascend"])\n'
                  '    def test_example(self):\n        pass\n')
        with patch.object(gates, '_base_test_names', return_value={'TestOld.test_example'}):
            found = gates.ascend_platform_findings('repo', 'base', 'tests/st/test_op.py',
                                                   gates.ast.parse(source), {2, 3})
        self.assertEqual(found[0]['test'], 'TestNew.test_example')


if __name__ == '__main__':
    unittest.main()
