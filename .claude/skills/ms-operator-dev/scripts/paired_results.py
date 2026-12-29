"""Recompute a repair PR's method counts from independent PTA and two mapped runs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from evidence_io import digest
from quality_contracts import evidence
from method_results import public_entry, target_pass
from pta_reports import manifest_records, method_rows


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def unique(rows, key):
    result = {}
    for row in rows:
        identity = key(row)
        ensure(identity not in result, f'duplicate method/file: {identity}')
        result[identity] = row
    return result



def compute(operator, original, before, after):
    """Compute accepted method counts from the original paired reports."""
    original, before, after = map(Path, (original, before, after))
    ensure(before.resolve() != after.resolve(), 'before and after must be distinct runs')
    hashes = {}
    def read(root, name, lines=False, role="mapped"):
        path = root / name
        hashes[str(path.resolve())] = digest(path)
        with path.open() as stream:
            return method_rows(stream.read(), role, str(path)) if lines else json.load(stream)

    def read_methods(root, names, role):
        existing = [name for name in names if (root / name).is_file()]
        ensure(len(existing) == 1, 'provide exactly one genuine method report: ' + str(root / names[0]))
        return read(root, existing[0], True, role=role)

    manifests = [read(p, 'run_manifest.json') for p in (before, after)]
    for manifest in manifests:
        manifest_records(manifest, 'mapped')
    for field in ('files', 'adapter_sha256', 'comparison_mode', 'comparison_policy', 'initial_seed',
                  'requested_operators'):
        ensure(field in manifests[0] and field in manifests[1], 'mapped manifest missing comparison field: ' + field)
        ensure(manifests[0][field] == manifests[1][field], 'different comparison scope: ' + field)
    ensure(manifests[0]['requested_operators'] == [operator], 'expected one matching operator')
    jobs = unique(manifest_records(read(original, 'run_manifest.json'), 'baseline',
                                   str(original / 'run_manifest.json')), lambda r: r['file'])
    sources = unique(manifest_records(manifests[0], 'mapped'), lambda r: r['file'])
    ensure(sources.keys() == jobs.keys(), 'source file set differs from original PTA')
    baseline = unique(read(original, 'baseline_methods.json'), lambda r: (r['file'], r['method']))
    ensure(set(baseline) == {(name, m) for name, j in jobs.items() for m in j['runtime_methods']},
           'original PTA methods differ from the collected plan')
    raw = {}
    counts = Counter()
    exclusions = []
    methods = []
    for name, spec in sorted(sources.items()):
        job = jobs[name]
        ensure(not job.get('source_methods_not_instantiated'), 'PTA method not collected: ' + name)
        for field in ('upstream_sha256', 'source_repo', 'upstream', 'selected_tests'):
            ensure(job[field] == spec[field], 'original PTA scope mismatch: ' + name)
        key = Path(name).name if name.startswith('test_base_ops/') else name.replace('/', '__')
        runs = []
        for root in (before, after):
            rows = unique(read_methods(root, (key + '.jsonl', key + '.methods.json'), 'mapped'),
                          lambda r: r['case'].removeprefix('__main__.'))
            ensure(set(rows) == set(job['runtime_methods']), 'missing/extra mapped method: ' + name)
            ensure(all(r['source'] == name and r['upstream_sha256'] == spec['upstream_sha256']
                       for r in rows.values()), 'mapped source identity differs')
            runs.append(rows)
        ensure(len(job['runtime_methods']) == len(runs[0]), 'duplicate planned method')
        for method in sorted(runs[0]):
            entry = baseline[name, method]
            path = entry['evidence'] + '/methods.jsonl'
            if path not in raw:
                raw[path] = unique(read_methods(original, (path, entry['evidence'] + '/methods.json'), 'baseline'),
                                   lambda r: (r['source'], r['case']))
            original_row = raw[path][name, method]
            status = original_row['status']
            ensure(status == entry['pta_status'], 'original PTA status differs from raw record')
            a, b = (run[method] for run in runs)
            if status != 'passed':
                ensure(status in ('failure', 'error', 'skipped', 'expected_failure'),
                       'unclassified original PTA status: ' + status)
                exclusions.append([name, method, 'pta_' + status])
                counts['pta_' + status] += 1
                continue
            if original_row.get('target_called') is False:
                exclusions.append([name, method, 'no_target_call'])
                counts['no_target_call'] += 1
                continue
            outcomes = []
            for r in (a, b):
                ensure(r['status'] not in ('process_failure', 'needs_fresh_process', 'upstream_failure',
                                           'upstream_skip'), 'unreliable mapped execution: ' + method)
                ensure(r['status'] in ('passed', 'parity_failure', 'metadata_only', 'no_target_call',
                                       'excluded_out', 'excluded_unmapped'), 'unknown mapped status: ' + r['status'])
                outcomes.append(target_pass(r, public_entry(operator)))
            methods.append([name, method, *outcomes])
    total = len(methods)
    ensure(total, 'no comparable methods')
    return {'before': sum(m[2] for m in methods), 'after': sum(m[3] for m in methods),
            'total': total, 'excluded': dict(counts), 'methods': methods,
            'excluded_methods': exclusions, 'sha256': hashes}


def cell(result):
    return '修复前 {before}/{total}，修复后 {after}/{total}'.format(**result)


def verify(root, task, body, tree):
    """Verify paired report identities and declared acceptance counts."""
    fixed = '### 3. 本 PR 后仍存在的行为差异' in body
    section = body.split('### 3. 验证硬件与结果\n', 1)[-1].split('### 4. 新增用例与存量回归', 1)[0]
    if fixed:
        section = body.split('### 2. 测试结果\n', 1)[-1].split('### 3. 失败与未完成原因', 1)[0]
    reports = {}
    for chip in ('A2', 'A5'):
        pattern = r'^\|\s*' + chip + (r'\s*\|\s*PTA 对拍\s*\|[^\n]+' if fixed else r'\s*\|[^\n]+')
        rows = re.findall(pattern, section, re.M)
        ensure(len(rows) == 1, 'expected one result row for ' + chip)
        cells = rows[0].strip('|').split('|')
        ensure(len(cells) >= 3, 'missing PTA column')
        value = cells[2].strip()
        receipt = root / ('pta-pair-' + chip + '.json')
        if not receipt.exists():
            ensure(re.fullmatch(r'(未验证|未执行|未要求|不适用)(?:（[^）]+）)?', value),
                   'missing paired PTA evidence for ' + chip)
            continue
        d = json.loads(receipt.read_text(encoding="utf-8"))
        ensure((d['operator'], d['chip'], d['base'], d['tree']) ==
               (task['operator'], chip, task['base_commit'], tree), 'stale paired PTA receipt')
        result = compute(task['operator'], **d['directories'])
        ensure(result == d['result'], 'paired PTA reports changed after recording')
        if chip == task.get('environment', {}).get('chip'):
            approved_ids = set()
            references = task['quality']['acceptance']['raw_reports']
            for reference, report in zip(references, evidence(root, references)):
                for row in method_rows(report.read_text(encoding='utf-8'), 'mapped', str(report),
                                       reference.get('key', 'rows')):
                    approved_ids.add((row['source'], row['case'].removeprefix('__main__.')))
            paired_ids = {(r[0], r[1]) for r in result['methods'] + result['excluded_methods']}
            ensure(paired_ids == approved_ids, 'paired method IDs differ from task acceptance reports')
        expected = cell(result)
        if fixed:
            ensure(len(cells) == 7, 'fixed result row needs seven columns')
            total, passed, failed, unfinished = map(int, (c.strip() for c in cells[2:6]))
            ensure((total, passed) == (result['total'], result['after']) and passed + failed + unfinished == total,
                   'fixed repair result differs from paired original methods')
        else:
            ensure(value in (expected, f"同一组 {result['total']} 个 PTA 有效方法，" + expected),
                   f'{chip} result must read: {expected}')
        reports[chip] = result
    if task['tests']['pta'].get('required') is not False:
        ensure(reports, 'required repair PTA result lacks paired evidence')
        chip = task.get('environment', {}).get('chip')
        if chip in ('A2', 'A5'):
            ensure(chip in reports, 'missing paired evidence for task hardware: ' + chip)
    if len(reports) == 2:
        ensure(reports['A2']['sha256'] != reports['A5']['sha256'], 'same runs claimed for both chips')
    if len(reports) == 1:
        result = next(iter(reports.values()))
        for stage, count, total in re.findall(r'(?:修改|修复)(前|后)(?:通过)?\s*(\d+)/(\d+)', section):
            actual = result['before' if stage == '前' else 'after']
            ensure((int(count), int(total)) == (actual, result['total']), 'conflicting PTA result in prose')
    return reports


def main():
    # The standalone CLI adapter is loaded only when this command is invoked.
    from operator_task import git, load_task, save  # pylint: disable=cyclic-import
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('task', 'original', 'before', 'after'):
        parser.add_argument('--' + arg, type=Path, required=True)
    parser.add_argument('--chip', choices=('A2', 'A5'), required=True)
    args = parser.parse_args()
    path, task = load_task(args.task)
    directories = {k: str(getattr(args, k).resolve()) for k in ('original', 'before', 'after')}
    result = compute(task['operator'], **directories)
    save(path.parent / f'pta-pair-{args.chip}.json',
         {'operator': task['operator'], 'base': task['base_commit'],
          'head': git(task['repo'], 'rev-parse', 'HEAD'),
          'tree': git(task['repo'], 'rev-parse', 'HEAD^{tree}'),
          'chip': args.chip, 'directories': directories, 'result': result})
    print(cell(result))


if __name__ == '__main__':
    main()
