"""Shared PR renderer for standalone and scheduler tasks; no opdev dependency."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import uuid

import operator_config
from evidence_io import digest
from method_results import public_entry


def fingerprint(value):
    """Verify fingerprint."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def save(path, value):
    """Verify save."""
    path = Path(path)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.render.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def git(repo, *args):
    """Verify git."""
    completed = subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, check=False)
    if completed.returncode:
        raise ValueError('git failed while preparing PR: ' + ' '.join(args[:2]))
    return completed.stdout.rstrip('\n')


CHANGE_TITLES = {
    'repair': ('接口变更', '功能差异', '实现与剩余差异', '执行模式支持', '文档主要变更'),
    'new': ('算子定义与接口', '实现与功能差异', '执行模式支持', '文档主要变更'),
}
TEST_TITLES = ('环境与基线', '对拍方法', '验证硬件与结果', '新增用例与存量回归')


def change_sections(mode):
    """Verify change sections."""
    return tuple('### ' + str(i) + '. ' + title for i, title in enumerate(CHANGE_TITLES[mode], 1))


def test_sections():
    """Verify sections."""
    return tuple('### ' + str(i) + '. ' + title for i, title in enumerate(TEST_TITLES, 1))



def task_material(task):
    """Verify task material."""
    return {k: task.get(k) for k in ('operator', 'mode', 'base_commit', 'api_changed', 'docs',
            'public_mechanism_status', 'public_mechanism_cases', 'tests', 'analysis', 'quality')}


def _text(value):
    """Verify  text."""
    if isinstance(value, list):
        return '\n'.join('- ' + _text(x) for x in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _cell(value):
    """Verify  cell."""
    return _text(value).replace('|', '\\|').replace('\n', '；')


def test_pr_footer(semantic, table_only=False):
    """Compatibility entry point; the fixed renderer owns the footer format."""
    from pr_description import test_pr_footer as render_footer
    return render_footer(semantic, table_only=table_only)


def validate_description_sources(root, task, description, context):
    """Do not let new presentation fields select different tests or hardware."""
    from pr_description import ensure
    import delivery_protocol
    quality = delivery_protocol.quality_view(root, task)
    acceptance = quality.get('acceptance', {})
    chips = quality.get('chip_coverage', {}).get('validation_chips', [])
    actual_chip = context.get('chip') or task.get('environment', {}).get('chip')
    if not actual_chip and len(chips) == 1:
        actual_chip = chips[0]
    if not chips and actual_chip:
        chips = [actual_chip]
    suites = {'PTA 对拍': 'pta', 'MindsporeOpTest': 'atk', 'MS 原生回归': 'native', '公开 API': 'api'}
    for name, version in context.get('versions', {}).items():
        label = 'Driver' if name == 'driver' else name
        if label in description['environment']:
            ensure(description['environment'][label] == str(version),
                   'description release version differs from execution context')
    if actual_chip and context.get('chip_model'):
        ensure(description['environment'][actual_chip + ' 实际芯片'] == context['chip_model'],
               'description chip model differs from execution context')
    used = {}
    def collect(value, allowed):
        if isinstance(value, dict):
            if value.get('path') and value.get('sha256'):
                path = (root / value['path']).resolve()
                ensure(path.is_file() and digest(path) == value['sha256'], 'bound task report changed')
                allowed[str(path)] = value['sha256']
                if path.suffix == '.json':
                    child = json.loads(path.read_text(encoding='utf-8'))
                    if isinstance(child, dict) and child.get('source_report'):
                        collect(child['source_report'], allowed)
            else:
                for item in value.values():
                    collect(item, allowed)
        elif isinstance(value, list):
            for item in value:
                collect(item, allowed)
    def leaf(reference):
        path = (root / reference['path']).resolve()
        if path.suffix == '.json':
            value = json.loads(path.read_text(encoding='utf-8'))
            if isinstance(value, dict) and value.get('source_report'):
                return leaf(value['source_report'])
        return str(path)
    for row in description['results']:
        kind = suites[row['suite']]
        chip_evidence = (task.get('quality', {}).get('chip_reports', {}).get(row['chip'], {}).get(kind))
        if row['chip'] == actual_chip and task['tests'].get(kind, {}).get('required') is not False:
            ensure(row['state'] == '已执行', 'description cannot hide required executed task results')
        if row['state'] != '已执行':
            continue
        ensure(row['chip'] in chips, 'description claims tests on an unvalidated chip')
        allowed = {}
        collect(task['tests'][kind].get('result_report', {}), allowed)
        complete = {leaf(task['tests'][kind]['result_report'])}
        if chip_evidence is not None:
            ensure(isinstance(chip_evidence, dict) and chip_evidence.get('reports'),
                   'chip report evidence must name its case reports: ' + row['chip'])
            collect(chip_evidence['reports'], allowed)
            complete = {leaf(report) for report in chip_evidence['reports']}
        if kind == 'pta':
            if chip_evidence is not None:
                originals = chip_evidence.get('upstream_reports', [])
                ensure(originals and row['upstream_reports'] == originals,
                       'chip PTA evidence must bind its own original reports: ' + row['chip'])
                for original in row['upstream_reports']:
                    transcript_rows = chip_evidence.get('evidence_grade') == 'transcript_derived_aggregate'
                    ensure(original.get('format') in ('jsonl', 'json')
                           and (original.get('manifest') or transcript_rows),
                           'original PTA methods need method JSON/JSONL and their independent baseline manifest '
                           '(or an explicitly declared transcript-derived aggregate)')
            else:
                collect(acceptance.get('raw_reports', []), allowed)
                complete = {str((root / item['path']).resolve()) for item in acceptance['raw_reports']}
                originals = acceptance.get('original_reports', [])
                ensure(originals, 'bind the complete original PTA reports in quality.acceptance.original_reports')
                ensure(row['upstream_reports'] == originals, 'description must use the frozen original PTA reports')
                for original in row['upstream_reports']:
                    ensure(original.get('format') in ('jsonl', 'json') and original.get('manifest'),
                           'original PTA methods need method JSON/JSONL and their independent baseline manifest')
            if row.get('target'):
                ensure(row['target'] == public_entry(task['operator']),
                       'description target differs from task operator')
        elif kind in ('api', 'native'):
            collect(acceptance.get(kind + '_junit', {}), allowed)
            if kind == 'api' and acceptance.get('api_junit') and chip_evidence is None:
                ensure(len(row['reports']) == 1 and row['reports'][0].get('format') == 'api',
                       'API scenario ledger must bind its original JUnit verification without double counting')
                verify = row['reports'][0].get('verification', {})
                expected = acceptance['api_junit']
                ensure(verify.get('format') == 'junit' and verify.get('path') == expected.get('path')
                       and verify.get('sha256') == expected.get('sha256'), 'API original JUnit verification changed')
            for report in row['reports']:
                if Path(report['path']).suffix == '.json':
                    ensure(report.get('key', 'rows') == 'rows' and report.get('format') in ('json', 'api'),
                           'canonical case ledger must use its full rows array')
        if kind == 'atk':
            if chip_evidence is not None:
                frozen = chip_evidence.get('upstream_reports', [])
                ensure(frozen and row['upstream_reports'] == frozen,
                       'chip ATK evidence must bind its own original reports: ' + row['chip'])
            else:
                primary = Path(next(iter(complete)))
                original = json.loads(primary.read_text(encoding='utf-8')) if primary.suffix == '.json' else {}
                if isinstance(original, dict) and isinstance(original.get('rows'), list):
                    frozen = acceptance.get('original_atk_reports', [])
                    ensure(frozen and row['upstream_reports'] == frozen,
                           'bind the original ATK case reports before rendering')
                else:
                    receipts = sorted((root / 'runs').glob('*-atk.json'))
                    ensure(receipts, 'missing ATK execution receipt')
                    receipt = json.loads(receipts[-1].read_text(encoding='utf-8'))
                    complete = set()
                    for command in receipt['commands']:
                        log = (root / command['log']).resolve()
                        ensure(log.is_file() and digest(log) == command['log_sha256'], 'bound ATK log changed')
                        allowed[str(log)] = command['log_sha256']
                        complete.add(str(log))
                    ensure(row['upstream_reports'] == row['reports'],
                           'all-pass ATK transcript must bind both real executions')
        selected = {str((root / report['path']).resolve()) for report in row['reports']}
        ensure(selected == complete, 'description must include the complete bound case report scope: ' + row['suite'])
        for report in row['reports']:
            path = str((root / report['path']).resolve())
            ensure(allowed.get(path) == report['sha256'],
                   'description case report is outside the bound task: ' + row['suite'])
            previous = used.setdefault((kind, path), row['chip'])
            ensure(previous == row['chip'], 'same execution report reused for A2 and A5')


def render(root, skill=None, context=None, *, output=None, plan_override=None, plan_path=None, replace_sha256=None):
    """Generate the fixed PR body from canonical materials and bound original reports."""
    root = Path(root)
    skill = Path(skill) if skill else Path(__file__).resolve().parents[1]
    context = context or {}
    task = json.loads((root / 'task.json').read_text(encoding='utf-8'))
    plan_file = Path(plan_path) if plan_path else root / 'implementation-plan.json'
    plan = plan_override if plan_override is not None else json.loads(plan_file.read_text(encoding='utf-8'))
    semantic = plan.get('delivery', {})
    facts = json.loads((root / 'acceptance-facts.json').read_text(encoding='utf-8'))
    identity = {k: v for k, v in facts.items() if k != 'fingerprint'}
    if facts.get('fingerprint') != fingerprint(identity):
        raise ValueError('acceptance facts changed after execution')
    if facts.get('commit') != git(task['repo'], 'rev-parse', 'HEAD'):
        raise ValueError('acceptance facts belong to a different source commit')
    if context.get('artifact') and facts.get('artifact') != context['artifact']:
        raise ValueError('acceptance facts belong to a different artifact')
    for category in facts['categories']:
        if digest(category['summary']) != category['sha256']:
            raise ValueError('acceptance category report changed')
    description = semantic.get('description')
    if not isinstance(description, dict):
        raise ValueError('fill delivery.description using the fixed PR material schema; '
                         'legacy prose cannot be rendered')
    expected_route = 'thirdparty' if task.get('task_kind') == 'thirdparty' else 'native'
    if description.get('route') != expected_route:
        raise ValueError('PR description route differs from task kind')
    if expected_route == 'native':
        validate_description_sources(root, task, description, context)
    template_path = operator_config.template_file(task, 'pr_template', '.gitcode/PULL_REQUEST_TEMPLATE.zh-CN.md')
    template = git(task['repo'], 'show', task['base_commit'] + ':' + template_path)
    issue = str(task['delivery'].get('issue', ''))
    import pr_description
    body, description_sources = pr_description.render(description, template, issue, task['mode'],
                                                       plan_file.resolve().parent, semantic.get('test_prs'))
    destination = Path(output) if output is not None else root / task['delivery']['pr_body']
    receipt_path = root / 'rendered-pr.json'
    if output is None and destination.exists():
        receipt = json.loads(receipt_path.read_text(encoding='utf-8')) if receipt_path.exists() else {}
        expected = receipt.get('sha256')
        old_body = re.sub(r'^Fixes #' + re.escape(issue) + r'[ \t]*$',
                          'Fixes #' + str(receipt.get('issue', '')),
                          destination.read_text(encoding='utf-8'), flags=re.M)
        issue_only = (issue != str(receipt.get('issue', ''))
                      and hashlib.sha256(old_body.encode()).hexdigest() == expected)
        if expected != digest(destination) and not issue_only:
            if replace_sha256 != digest(destination):
                raise ValueError('PR was edited outside its semantic source; '
                                 'preserve it and reconcile before rendering')
            archive = root / 'audit' / ('pr-before-' + replace_sha256 + '.md')
            archive.parent.mkdir(exist_ok=True)
            archive.write_bytes(destination.read_bytes())
    destination.write_text(body, encoding='utf-8')
    if output is None:
        save(receipt_path, {'sha256': digest(destination), 'plan_sha256': digest(plan_file),
                            'plan_path': str(plan_file.resolve()),
                            'source_tree': git(task['repo'], 'rev-parse', 'HEAD^{tree}'),
                            'generator_sha256': digest(__file__),
                            'template_sha256': hashlib.sha256(template.encode()).hexdigest(),
                            'facts_sha256': digest(root / 'acceptance-facts.json'),
                            'task_material_fingerprint': fingerprint(task_material(task)), 'issue': issue,
                            'description_schema': 1, 'description_sources': description_sources})
    return body
