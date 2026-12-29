"""Standalone release preparation, review binding and gated GitHub publication."""
import argparse
import json
from pathlib import Path
import time
from xml.etree import ElementTree

from evidence_io import digest
import pr_render
from delivery_evidence import require, code_identity, validate_review, validate_generated






def record_review(args):
    """Record the actual independent response against the current code changes."""
    import operator_task as tool
    path, task = tool.load_task(args.task)
    require(args.developer.strip() and args.reviewer.strip() and args.developer.strip() != args.reviewer.strip(),
            'independent review requires distinct actual developer and reviewer session identities')
    report = Path(args.report).resolve()
    require(report.is_file() and report.read_text(encoding='utf-8').strip(), 'independent reviewer report is missing')
    require(args.verdict != 'passed' or not args.unresolved, 'passed review cannot retain blocking findings')
    task['code_review'] = {'status': args.verdict, 'developer': args.developer.strip(),
                           'reviewer': args.reviewer.strip(),
                           'source': code_identity(task), 'report': {'path': str(report), 'sha256': digest(report)},
                           'unresolved': args.unresolved, 'recorded_at': time.time()}
    tool.save(path, task)
    return 0








def _category(path, task, kind, current):
    """Use an original typed JSON summary or JUnit; never derive accuracy from exit 0."""
    import operator_task as tool
    spec = task['tests'][kind]
    tool.validate_receipt(path, task, kind, current)
    require(spec.get('verdict') in ('passed', 'passed_with_deferred'), 'unresolved test category: ' + kind)
    ref = spec.get('result_report', {})
    source = (path.parent / ref.get('path', '')).resolve()
    require(source.is_file() and digest(source) == ref.get('sha256'), 'bind the original result_report for ' + kind)
    if source.suffix == '.xml':
        cases = list(ElementTree.parse(source).getroot().iter('testcase'))
        require(cases and not any(c.find('failure') is not None or c.find('error') is not None for c in cases),
                'JUnit contains failures: ' + kind)
        require(not any(int(node.get(k, '0')) for node in ElementTree.parse(source).getroot().iter()
                        for k in ('errors', 'failures')), 'JUnit has failed collection/suites: ' + kind)
        n = sum(c.find('skipped') is None for c in cases)
        unit = 'passed_tests'
        verdict = 'passed'
    else:
        summary = json.loads(source.read_text(encoding='utf-8'))
        n, unit, verdict = summary.get('effective_checks'), summary.get('count_unit'), summary.get('verdict')
        require(verdict == spec['verdict'], 'test verdict differs from original summary: ' + kind)
    require(spec.get('effective_checks') == n, 'declared count differs from original result report: ' + kind)
    require(isinstance(n, int) and not isinstance(n, bool) and n > 0, 'no effective checks in original report: ' + kind)
    units = ('numeric_checks', 'target_checks', 'passed_methods', 'passed_tests', 'contract_checks', 'mixed_checks')
    require(unit in units,
            'original result report lacks a count unit: ' + kind)
    return {'category': kind, 'effective_checks': n, 'count_unit': unit, 'verdict': verdict,
            'summary': str(source), 'sha256': digest(source)}


def render(args):
    """Generate the fixed PR body from canonical materials and bound original reports."""
    import operator_task as tool
    path, task = tool.load_task(args.task)
    require(task.get('workflow_contract', {}).get('material_schema') != 2,
            'scheduler-managed records must use the host shared renderer and frozen facts')
    materials = Path(args.materials).resolve()
    plan = json.loads(materials.read_text(encoding='utf-8'))
    require(isinstance(plan, dict), 'PR materials must be a JSON object')
    require(isinstance(plan.get('delivery', {}).get('description'), dict),
            'fill delivery.description using the fixed native or thirdparty PR template')
    if not task.get('workflow_contract', {}).get('material_schema') == 2:
        # Reuse existing analysis rather than ask the developer to copy root-cause text.
        plan.setdefault('root_cause', {'conclusion': task['analysis']['root_cause_or_plan']})
        plan.setdefault('backward', task['analysis']['backward'])
    current = tool.snapshot(task['repo'])
    categories = [_category(path, task, kind, current) for kind in ('pta', 'atk', 'native', 'api')
                  if kind in task['tests'] and task['tests'][kind].get('required') is not False]
    facts = {'schema': 2, 'task': task['operator'], 'commit': current['commit'],
             'artifact': None, 'categories': categories}
    facts['fingerprint'] = pr_render.fingerprint(facts)
    tool.save(path.parent / 'acceptance-facts.json', facts)
    context = json.loads(Path(args.context).read_text(encoding='utf-8')) if args.context else {}
    pr_render.render(path.parent, context=context, output=args.output, plan_override=plan, plan_path=materials,
                     replace_sha256=getattr(args, 'replace_body_sha256', None))
    if not args.output and args.context:
        receipt = path.parent / 'rendered-pr.json'
        saved = json.loads(receipt.read_text(encoding='utf-8'))
        saved.update(context_path=str(Path(args.context).resolve()), context_sha256=digest(args.context))
        tool.save(receipt, saved)
    return 0


def create_issue(args):
    """Verify create issue."""
    from github_delivery_issue import ensure_issue
    ensure_issue(Path(args.task).resolve())
    return 0




def publish(args):
    """Precheck -> one bounded publication -> live readback; never runs operator tests."""
    import fcntl
    import operator_task as tool
    from github_delivery_pr import ensure_pr
    path, task = tool.load_task(args.task)
    with (path.parent / 'publication.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(task.get('task_kind') != 'thirdparty', 'thirdparty publication retains its explicit manual protocol')
        validate_review(path, task)
        validate_generated(path, task)
        before = tool.snapshot(task['repo'])
        rc = tool.check(argparse.Namespace(task=str(path), stage='pre-push'))
        if rc:
            return rc
        _, latest = tool.load_task(path)
        validate_review(path, latest)
        validate_generated(path, latest)
        require(before == tool.snapshot(task['repo']), 'source changed during publication precheck')
        gate = path.parent / 'check-pre-push.json'
        record = {'status': 'ready', 'source': before,
                  'pre_push': {'path': str(gate), 'sha256': digest(gate)}, 'created_at': time.time()}
        tool.save(path.parent / 'publication.json', record)
        try:
            result = ensure_pr(path)
        except (ValueError, OSError) as exc:
            record.update(status='publication_unverified', error=str(exc))
            tool.save(path.parent / 'publication.json', record)
            raise
        record.update(status='published_unverified', pr_url=result.get('html_url'))
        tool.save(path.parent / 'publication.json', record)
        rc = tool.check(argparse.Namespace(task=str(path), stage='delivered'))
        if rc == 0:
            record['status'] = 'delivered'
        tool.save(path.parent / 'publication.json', record)
        return rc
