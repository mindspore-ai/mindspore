#!/usr/bin/env python3
"""Read-only preflight. Never builds, sources scripts, contacts GitHub, or initializes devices."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys

import lint_gates
import operator_config as config
import test_repositories


def invoke(argv):
    result = subprocess.run(argv, capture_output=True, text=True, timeout=15, check=False)
    text = (result.stdout + result.stderr).strip()
    if result.returncode:
        raise ValueError('command failed: ' + argv[0])
    return text


def check(data, source, stages, repo_override=None, kinds=('pta', 'atk'), test_config_override=None):
    """Check declared prerequisites without changing configuration or executing work."""
    rows = []
    def verify(name, action):
        try:
            result = action()
            rows.append({'check': name, 'status': 'passed', 'detail': result})
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            rows.append({'check': name, 'status': 'failed', 'detail': str(exc)})

    def directory(value, label):
        if not value or not Path(value).is_dir():
            raise ValueError('configure an existing directory: ' + label)
        return Path(value).resolve()

    def file(value, label):
        if not value or not Path(value).is_file():
            raise ValueError('configure an existing file: ' + label)
        return str(Path(value).resolve())

    paths = data.get('paths', {})
    repo = Path(repo_override or paths.get('mindspore') or '.')
    task = {'repo': str(repo.resolve())}
    config.bind(task, data, source)
    python = data.get('python') or sys.executable
    verify('python>=3.10', lambda: invoke([python, '-c',
        'import sys; assert sys.version_info >= (3,10); print(sys.version.split()[0])']))
    verify('git', lambda: invoke(['git', '--version']))
    verify('bash', lambda: invoke(['bash', '--version']).splitlines()[0])
    def linux_proc():
        if platform.system() != 'Linux':
            raise ValueError('Linux is required for runtime proof')
        return file('/proc/self/maps', 'Linux /proc/self/maps')
    verify('linux_proc', linux_proc)

    def checkout():
        configured = repo_override or paths.get('mindspore')
        root = directory(configured, 'paths.mindspore / --repo')
        return invoke(['git', '-C', str(root), 'rev-parse', '--show-toplevel'])
    verify('mindspore_checkout', checkout)
    if paths.get('build_checkout'):
        verify('build_checkout', lambda: str(directory(paths['build_checkout'], 'paths.build_checkout')))

    if 'lint' in stages:
        verify('pylint_skill', lambda: config.find_skill(repo, 'ms-pylint-fix', data.get('skills', {}).get('pylint')))
        verify('document_skill', lambda: config.find_skill(repo, 'ms-document', data.get('skills', {}).get('document')))
        for name in config.REPO_DEFAULTS:
            verify('resource.' + name, lambda name=name: file(repo / config.repo_file(task, name), name))
        verify('clang_config', lambda: file(repo / '.clang-format', '.clang-format'))
        def policy():
            location = config.find_skill(repo, 'ms-pylint-fix', data.get('skills', {}).get('pylint'))
            symbols = config.pylint_exclusions(task, repo / location)
            return {'source': location, 'excluded_symbols': sorted(symbols)}
        verify('pylint_policy', policy)
        for name, default in lint_gates.tool_commands(python).items():
            def version(name=name, default=tuple(default)):
                argv = list(data.get('lint', {}).get('tools', {}).get(name, default))
                text = invoke(argv + (['version'] if name == 'markdownlint' else ['--version']))
                lint_gates.verify_version(task, name, text)
                return text
            verify('tool.' + name, version)

    if 'tests' in stages:
        test_config = test_repositories.selected_config(source, test_config_override)
        try:
            test_roots = test_repositories.check(test_config, kinds)
        except (ValueError, OSError) as exc:
            test_roots = {'repositories': {}, 'errors': {kind: str(exc) for kind in kinds}}
        parity = {}
        for kind in kinds:
            def test_asset(kind=kind):
                if kind in test_roots['errors']:
                    raise ValueError(test_roots['errors'][kind])
                root = directory(test_roots['repositories'].get(kind), 'test_repositories.' + kind + '_root')
                result = {'path': str(root), 'configuration': str(test_config)}
                if kind == 'pta':
                    result.update(test_repositories.pta_layout(root))
                    parity.update(result)
                elif not list(root.glob('README*')):
                    raise ValueError('ATK checkout has no README; verify the selected repository')
                commit = invoke(['git', '-C', str(root), 'rev-parse', 'HEAD'])
                expected = data.get('revisions', {}).get(kind + '_tests')
                if expected and expected != commit:
                    raise ValueError('test asset commit differs from the pinned revision: ' + kind)
                result['commit'] = commit
                return result
            verify('tests.' + kind, test_asset)
        if 'pta' in kinds:
            source_paths = dict(paths)
            if parity.get('layout') == 'standalone':
                bundled = Path(parity['path']) / 'third_party/torch_npu'
                if not source_paths.get('pta_source'):
                    source_paths['pta_source'] = str(bundled)
                if not source_paths.get('op_plugin_source'):
                    source_paths['op_plugin_source'] = str(Path(source_paths['pta_source']) / 'third_party/op-plugin')
            for name in ('pta_source', 'op_plugin_source'):
                def revision(name=name):
                    root = directory(source_paths.get(name), 'paths.' + name)
                    if not (root / '.git').exists():
                        raise ValueError('source checkout is not initialized: ' + str(root))
                    commit = invoke(['git', '-C', str(root), 'rev-parse', 'HEAD'])
                    expected = data.get('revisions', {}).get(name)
                    if expected and expected != commit:
                        raise ValueError('source commit differs from the pinned revision: ' + name)
                    return {'path': str(root), 'commit': commit}
                verify(name, revision)
        verify('cann_env', lambda: file(paths.get('cann_env'), 'paths.cann_env'))

    if 'delivery' in stages:
        def credentials():
            value, reference = config.credential_token(data)
            if not value:
                raise ValueError('configure GitHub token environment or token file; do not store the token in config')
            return {'provider': 'GitHub', 'source': reference, 'network_verified': False}
        verify('delivery_credentials', credentials)
    return {'configuration': str(source) if source else None, 'checks': rows,
            'passed': all(row['status'] == 'passed' for row in rows),
            'preflight_only': True, 'device_initialized': False, 'network_checked': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--repo')
    parser.add_argument('--stage', choices=('analysis', 'lint', 'tests', 'delivery', 'all'), default='analysis')
    parser.add_argument('--kind', choices=('pta', 'atk'), action='append')
    args = parser.parse_args(argv)
    try:
        data, source = config.load(args.config)
        stages = ('analysis', 'lint', 'tests', 'delivery') if args.stage == 'all' else (args.stage,)
        report = check(data, source, stages, args.repo, tuple(dict.fromkeys(args.kind or ('pta', 'atk'))),
                       test_config_override=args.config)
    except (ValueError, OSError, TypeError) as exc:
        report = {'passed': False, 'error': str(exc), 'preflight_only': True, 'device_initialized': False}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['passed'] else 2


if __name__ == '__main__':
    sys.exit(main())
