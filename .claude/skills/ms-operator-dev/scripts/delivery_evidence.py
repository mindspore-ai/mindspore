"""Read-only source, review, generator and publication-gate bindings."""
import hashlib
import json
import os
from pathlib import Path

from evidence_io import digest
import pr_render
import operator_config
from pr_render import task_material


def changed_files(task):
    """Keep both sides of renames in review scope."""
    raw = pr_render.git(task['repo'], 'diff', '--no-renames', '--name-only', '-z',
                        task['base_commit'])
    return sorted(p for p in raw.split('\0') if p)


def source_snapshot(repo):
    """Observe source without executing any operator code."""
    return {'commit': pr_render.git(repo, 'rev-parse', 'HEAD'),
            'tree': pr_render.git(repo, 'rev-parse', 'HEAD^{tree}'),
            'tracked_dirty': bool(pr_render.git(repo, 'status', '--porcelain', '--untracked-files=no'))}


def require(value, message):
    """Verify require."""
    if not value:
        raise ValueError(message)



def code_identity(task):
    """Bind actual code content, including declared files before the host commit."""
    candidates = set(changed_files(task)) | set(task.get('scope', {}))
    files = sorted(p for p in candidates if Path(p).suffix.lower() not in ('.md', '.rst')
                   and not (p.startswith('docs/') and Path(p).suffix.lower() in ('.png', '.jpg', '.svg', '.webp')))
    base = {}
    if files:
        raw = pr_render.git(task['repo'], 'ls-tree', '-z', task['base_commit'], '--', *files)
        for row in raw.split('\0'):
            if row:
                metadata, name = row.split('\t', 1)
                mode, _, oid = metadata.split()
                base[name] = (mode, oid)
    kind = 'sha256' if len(task['base_commit']) == 64 else 'sha1'
    records = {}
    for name in files:
        path = Path(task['repo']) / name
        if path.is_symlink():
            value = os.fsencode(os.readlink(path))
            mode = '120000'
            hasher = hashlib.new(kind, usedforsecurity=False)
            hasher.update(b'blob ' + str(len(value)).encode() + b'\0' + value)
            current = (mode, hasher.hexdigest())
        elif path.is_file():
            before = path.stat()
            hasher = hashlib.new(kind, usedforsecurity=False)
            hasher.update(b'blob ' + str(before.st_size).encode() + b'\0')
            with path.open('rb') as stream:
                for block in iter(lambda stream=stream: stream.read(1024 * 1024), b''):
                    hasher.update(block)
            after = path.stat()
            require((before.st_size, before.st_mtime_ns, before.st_ctime_ns) ==
                    (after.st_size, after.st_mtime_ns, after.st_ctime_ns), 'source changed while recording review')
            current = ('100755' if before.st_mode & 0o111 else '100644', hasher.hexdigest())
        else:
            require(not path.exists(), 'review scope must contain files, not directories')
            current = None
        if base.get(name) != current:
            records[name] = {'base': base.get(name), 'current': current}
    return {'operator': task['operator'], 'base': task['base_commit'], 'files': sorted(records),
            'sha256': pr_render.fingerprint(records)}


def validate_review(path, task):
    """Verify validate review."""
    review = task.get('code_review', {})
    require(review.get('status') == 'passed', 'independent code review is missing or unresolved')
    require(review.get('developer') and review.get('reviewer') and review['developer'] != review['reviewer'],
            'independent reviewer identity must differ from developer')
    require(not review.get('unresolved'), 'independent review has unresolved blocking findings')
    require(review.get('source') == code_identity(task), 'independent review does not match final code changes')
    ref = review.get('report', {})
    report = (path.parent / ref.get('path', '')).resolve()
    require(report.is_file() and report.read_text(encoding='utf-8').strip() and ref.get('sha256') == digest(report),
            'independent reviewer report is missing or changed')



def validate_generated(path, task):
    """Reject stale generator inputs and unregistered body edits."""
    receipt_file = path.parent / 'rendered-pr.json'
    require(receipt_file.is_file(), 'generate PR with operator_task.py render before publication')
    receipt = json.loads(receipt_file.read_text(encoding='utf-8'))
    require(receipt.get('generator_sha256') == digest(Path(pr_render.__file__)), 'PR generator changed; rerender only')
    require(receipt.get('source_tree') == pr_render.git(task['repo'], 'rev-parse', 'HEAD^{tree}'),
            'generated PR belongs to a different source tree')
    for key, file in (('plan_sha256', receipt.get('plan_path')),
                      ('facts_sha256', path.parent / 'acceptance-facts.json')):
        require(file and Path(file).is_file() and digest(file) == receipt.get(key),
                'generated PR input changed: ' + key)
    require(receipt.get('task_material_fingerprint') == pr_render.fingerprint(task_material(task)),
            'PR material inputs changed; rerender without rebuilding or retesting')
    if receipt.get('context_path'):
        context = Path(receipt['context_path'])
        require(context.is_file() and digest(context) == receipt.get('context_sha256'),
                'PR environment context changed')
    require(receipt.get('description_schema') == 1, 'rerender with the fixed PR template')
    for name, expected in receipt.get('description_sources', {}).items():
        require(Path(name).is_file() and digest(name) == expected,
                'PR template/case evidence changed; rerender: ' + name)
    require(receipt.get('description_sources'), 'fixed PR source bindings are missing')
    material = json.loads(Path(receipt['plan_path']).read_text(encoding='utf-8'))
    context = {}
    if receipt.get('context_path'):
        context = json.loads(Path(receipt['context_path']).read_text(encoding='utf-8'))
    if material['delivery']['description'].get('route') == 'native':
        pr_render.validate_description_sources(path.parent, task, material['delivery']['description'], context)
    import pr_description
    template = pr_render.git(task['repo'], 'show', task['base_commit'] + ':' +
                             operator_config.template_file(task, 'pr_template',
                                                                       '.gitcode/PULL_REQUEST_TEMPLATE.zh-CN.md'))
    generated, _ = pr_description.render(material['delivery']['description'], template,
                                         str(task['delivery']['issue']), task['mode'],
                                         Path(receipt['plan_path']).parent, material['delivery'].get('test_prs'))
    body = (path.parent / task['delivery']['pr_body']).read_text(encoding='utf-8')
    require(body == generated, 'PR body changed outside its source; differs from fixed template and case reports')
    require(hashlib.sha256(body.encode()).hexdigest() == receipt.get('sha256'),
            'PR body changed outside its source; reconcile materials and rerender')



def validate_publication_gate(path):
    """The bundled GitHub backend also refuses a call without the current gate."""
    path = Path(path).resolve()
    task = json.loads(path.read_text(encoding='utf-8'))
    require(task.get('schema_version') == 1, 'unsupported task schema')
    if task.get('kind') == 'public_feature':
        # Select the public gate only after the delivery adapters have initialized.
        import public_feature  # pylint: disable=cyclic-import
        public_feature.validate_publication_gate(path, task)
        return
    validate_review(path, task)
    validate_generated(path, task)
    gate = path.parent / 'publication.json'
    require(gate.is_file(), 'use operator_task.py publish; no publication gate exists')
    record = json.loads(gate.read_text(encoding='utf-8'))
    require(record.get('status') == 'ready' and record.get('source') == source_snapshot(task['repo']),
            'publication gate is stale or already consumed')
    ref = record.get('pre_push', {})
    report = Path(ref.get('path', ''))
    require(report == path.parent / 'check-pre-push.json' and report.is_file() and
            digest(report) == ref.get('sha256'), 'pre-push gate report changed')
    require(json.loads(report.read_text(encoding='utf-8')).get('automated_checks_passed') is True,
            'pre-push gate did not pass')
