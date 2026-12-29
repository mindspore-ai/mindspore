"""Check declared operator evidence; never infer semantic correctness from prose."""
import hashlib
import json
from pathlib import Path
import re
from xml.etree import ElementTree

import execution_contracts
import delivery_protocol
from evidence_io import digest
from method_results import public_entry
from pta_reports import aliases, expected_scope, manifest_records, manifest_source, method_rows


ERROR = re.compile(r'\[ERROR\]|^Traceback \(most recent call last\):')


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return digest(path)


def artifact(root, ref):
    require(isinstance(ref, dict) and ref.get('path') and ref.get('sha256'), 'evidence needs path and sha256')
    path = (root / ref['path']).resolve()
    require(not (path.parent == root.resolve() and re.fullmatch(r'check-[\w-]+\.json', path.name)),
            'checker output cannot serve as evidence for its own check')
    require(path.is_file() and sha(path) == ref['sha256'], 'missing or changed evidence: ' + str(path))
    return path


def bound_method_rows(root, reference, role, scope=None):
    """Verify referenced bytes and optional source/collection before acceptance."""
    path = artifact(root, reference)
    rows = method_rows(path.read_text(encoding='utf-8'), role, str(path), reference.get('key', 'rows'))
    if reference.get('manifest'):
        manifest = json.loads(artifact(root, reference['manifest']).read_text(encoding='utf-8'))
        records = manifest_records(manifest, role, reference['manifest']['path'])
        collection = (json.loads(artifact(root, reference['collection']).read_text(encoding='utf-8'))
                      if reference.get('collection') else None)
        for row in rows:
            manifest_source(records, row, role, collection)
        if scope is not None:
            scope.update(expected_scope(records, role, rows, collection))
    return rows


def evidence(root, refs):
    require(isinstance(refs, list) and refs, 'record concrete evidence files')
    return [artifact(root, item) for item in refs]


def blank():
    return {
        'behavior_contract': {'status': 'pending', 'cases': []},
        'execution_modes': {'status': 'pending', 'rows': []},
        'build_provenance': {'status': 'pending', 'source_tree': '', 'inputs': [], 'generation': 'pending',
                             'generated': [], 'artifacts': [], 'runtime_reports': [], 'probes': []},
        'chip_coverage': {'status': 'pending', 'implementation_chips': ['A2', 'A5'],
                          'validation_chips': [], 'exclusions': [], 'branches': []},
        'support_matrix': {'status': 'pending', 'rows': []},
        'output_memory': {'status': 'pending', 'reason': '', 'inference': '', 'allocation': '',
                          'write_type': '', 'size_update': '', 'copy_size': '', 'evidence': []},
        'acceptance': {'status': 'pending', 'kind': 'numerical', 'raw_reports': [],
                       'exceptions': [], 'whole_suite_passed': None},
        'documentation': {'status': 'pending', 'skill': {}, 'english': [], 'chinese': [],
                          'checks': {key: {'status': 'pending', 'evidence': []}
                                     for key in ('source_format', 'dtype_support', 'bilingual', 'examples')},
                          'build': {'status': 'not_run', 'reason': ''}},
        'logs': {'status': 'pending', 'files': [], 'findings': []},
        'retrospective': {'status': 'pending', 'events': [], 'user_summary': ''},
    }


def validate_behavior_contract(root, spec):
    """Check behavioral boundaries against the frozen upstream evidence."""
    require(spec.get('status') == 'reviewed' and spec.get('cases'),
            'PTA behavior contract not reviewed')
    identities = set()
    for case in spec['cases']:
        require(isinstance(case, dict), 'invalid PTA behavior case')
        require(all(case.get(key) for key in ('feature', 'chip', 'input', 'pta_observation',
                                              'ms_target', 'change', 'source')),
                'PTA behavior case needs feature/chip/input/observation/target/change/source')
        require(case.get('validation') in ('runtime', 'source_only'),
                'PTA behavior case must distinguish runtime from source-only evidence')
        if case['validation'] == 'runtime':
            require(case.get('pta_result') in ('accepted', 'rejected'),
                    'runtime PTA case must record accepted or rejected result')
        else:
            require(case.get('pta_result') == 'unverified' and case.get('reason'),
                    'source-only PTA case must remain unverified with reason')
        identity = (case['feature'], case['chip'], case['input'])
        require(identity not in identities, 'duplicate PTA behavior case')
        identities.add(identity)
        evidence(root, case.get('evidence'))


def validate_matrix(root, spec):
    """Verify declared support dimensions and their source evidence."""
    require(spec.get('status') == 'reviewed' and spec.get('rows'), 'support matrix not reviewed')
    identities = set()
    for row in spec['rows']:
        identity = (row.get('chip'), row.get('dtype'))
        require(all(identity) and identity not in identities, 'missing/duplicate chip-dtype row')
        identities.add(identity)
        for key in ('forward', 'backward'):
            require(row.get(key) in ('supported', 'unsupported', 'not_in_scope'), 'unknown support: ' + key)
        require(row.get('validation') in ('runtime', 'source_only', 'not_run'), 'missing validation state')
        evidence(root, row.get('sources'))
        if row['validation'] == 'runtime':
            evidence(root, row.get('tests'))
        else:
            require(row.get('reason'), 'explain source-only or untested matrix row')


def validate_chip_coverage(root, task, spec, complete=False):
    """Separate implementation targets from available test hardware, without NPU work."""
    require(spec.get('status') == 'reviewed', 'chip coverage not reviewed')
    targets = spec.get('implementation_chips')
    runtime = spec.get('validation_chips')
    require(isinstance(targets, list) and targets and all(isinstance(x, str) and x.strip() for x in targets)
            and len(set(targets)) == len(targets), 'declare unique implementation_chips')
    require(isinstance(runtime, list) and all(isinstance(x, str) and x.strip() for x in runtime)
            and len(set(runtime)) == len(runtime) and set(runtime) <= set(targets),
            'validation_chips must be available implementation targets, not replacement scope')
    excluded = set()
    for item in spec.get('exclusions', []):
        chip = item.get('chip')
        require(chip and chip not in targets and chip not in excluded and item.get('reason'),
                'invalid or conflicting implementation chip exclusion')
        evidence(root, item.get('approval'))
        excluded.add(chip)
    for chip in ('A2', 'A5'):
        require(chip in targets or chip in excluded,
                chip + ' implementation cannot be omitted without explicit user approval')
    # Frozen PTA source entries include common paths even where no chip-specific if exists.
    evidence(root, spec.get('pta_entries'))
    evidence(root, spec.get('scope_basis'))
    branches = spec.get('branches')
    require(isinstance(branches, list) and branches, 'enumerate PTA common and chip-specific branches')
    ids, covered = set(), set()
    for row in branches:
        ident = row.get('id')
        chips = row.get('chips')
        require(isinstance(ident, str) and ident.strip() and ident not in ids, 'missing/duplicate PTA branch id')
        ids.add(ident)
        require(isinstance(chips, list) and chips and all(isinstance(c, str) for c in chips)
                and len(set(chips)) == len(chips) and set(chips) <= set(targets) | excluded,
                'PTA branch must name declared implementation chips')
        covered.update(chips)
        require(row.get('condition') and row.get('ms_plan'), 'PTA branch needs condition and MS mapping plan')
        evidence(root, row.get('pta_sources'))
        state = row.get('implementation')
        require(state in ('planned', 'implemented', 'existing', 'blocked', 'excluded'),
                'separate planned/implemented/existing/blocked/excluded branch state')
        if state in ('implemented', 'existing'):
            evidence(root, row.get('ms_sources'))
        elif state == 'planned':
            require(not complete, 'PTA branch implementation still planned: ' + ident)
        elif state == 'blocked':
            cases = {c['id']: c for c in task.get('public_mechanism_cases', [])}
            require(row.get('public_case') in cases and row.get('reason')
                    and task.get('public_mechanism_status') in ('blocked', 'scoped_deferred'),
                    'blocked branch needs a concrete declared public mechanism dependency')
            if complete:
                require(task.get('public_mechanism_status') == 'scoped_deferred',
                        'core public mechanism blocker cannot be delivered')
        else:
            require(row.get('reason'), 'excluded branch needs reason and explicit user approval')
            evidence(root, row.get('approval'))
    require(set(targets) <= covered, 'implementation chip has no PTA-to-MS branch mapping')
    return {row['id']: row for row in branches}


def validate_target_matrix(root, task, quality):
    """Verify observed target cases cover the reviewed support dimensions."""
    branches = validate_chip_coverage(root, task, quality.get('chip_coverage', {}), complete=True)
    spec = quality['support_matrix']
    validate_matrix(root, spec)
    coverage = quality['chip_coverage']
    targets = set(coverage['implementation_chips'])
    runtime = set(coverage['validation_chips'])
    mapped = set()
    for row in spec['rows']:
        chip = row['chip']
        require(chip in targets, 'matrix chip outside implementation scope')
        ids = row.get('branches')
        require(isinstance(ids, list) and ids and len(set(ids)) == len(ids)
                and all(ident in branches and chip in branches[ident]['chips'] for ident in ids),
                'matrix row needs matching PTA branch ids')
        mapped.update((chip, ident) for ident in ids)
        if row['validation'] == 'runtime':
            require(chip in runtime, 'runtime matrix row has no matching validation hardware')
        if any(row[key] == 'supported' for key in ('forward', 'backward')):
            require(all(branches[i]['implementation'] in ('implemented', 'existing') for i in ids),
                    'missing or deferred implementation cannot be reported supported')
        require(not all(row[key] == 'not_in_scope' for key in ('forward', 'backward'))
                or all(branches[i]['implementation'] == 'excluded' for i in ids),
                'target branch cannot be out of scope without explicit approval')
    expected = {(chip, ident) for ident, branch in branches.items() for chip in branch['chips'] if chip in targets}
    require(expected <= mapped, 'support matrix omits implementation chip or PTA branch')


def tensor_dtypes(value):
    if isinstance(value, dict):
        if 'dtype' in value and ('shape' in value or value.get('tensor')):
            yield str(value['dtype'])
        for key, child in value.items():
            if key not in ('error', 'traceback'):
                yield from tensor_dtypes(child)
    elif isinstance(value, list):
        for child in value:
            yield from tensor_dtypes(child)


def validate_contract_acceptance(root, task, spec):
    """Check uninitialized-output metadata and local API failures separately."""
    require(not spec.get('exceptions'), 'contract acceptance needs dedicated API deferment evidence')
    baseline = artifact(root, spec['contract_baseline'])
    original = {row['case'].removeprefix('__main__.'): row
                for row in method_rows(baseline.read_text(encoding='utf-8'), 'baseline', str(baseline))}
    metadata = 0
    methods = 0
    frozen_mapped = set()
    observed_mapped = set()
    for reference in spec.get('raw_reports', []):
        for row in bound_method_rows(root, reference, 'mapped', frozen_mapped):
            ident = (row.get('source', ''), row['case'].removeprefix('__main__.'))
            require(ident not in observed_mapped, 'duplicate method evidence')
            observed_mapped.add(ident)
            name = row['case'].removeprefix('__main__.')
            require(original.get(name, {}).get('status') == 'passed',
                    'contract method lacks passing original PTA baseline: ' + name)
            require(row.get('status') == 'metadata_only' and row.get('events'),
                    'uninitialized output must remain metadata only: ' + name)
            methods += 1
            for event in row['events']:
                execution = event.get('execution') or {}
                require(event.get('status') == 'metadata_only' and
                        execution.get('public_api') is True and
                        execution.get('actual_entry') == public_entry(task['operator']),
                        'metadata check is outside target public entry: ' + name)
                for comparison in event.get('comparisons', []):
                    require(comparison.get('passed') is True and
                            comparison.get('dtype_check') == 'passed' and
                            comparison.get('shape_check') == 'passed' and
                            comparison.get('numerical_validation') is False and
                            comparison.get('validation_limit') == 'uninitialized_output',
                            'metadata check must not claim uninitialized value accuracy')
                    metadata += 1
    require(not frozen_mapped or observed_mapped == frozen_mapped,
            'mapped method scope differs from complete collection/manifest')
    require(methods and metadata == task['tests']['pta']['effective_checks'],
            'PTA metadata check count differs from raw target evidence')
    if spec.get('api_deferred'):
        api = validate_api_deferments(root, task, spec)
    else:
        api_result = task['tests'].get('api', {})
        checks = api_result.get('effective_checks')
        # Exact JSON integers exclude booleans and subclass-specific behavior.
        # pylint: disable-next=unidiomatic-typecheck
        require(api_result.get('verdict') == 'passed' and type(checks) is int and checks > 0,
                'complete contract API acceptance must pass with effective checks')
        api = {'deferred_ids': []}
    require(set(api['deferred_ids']) == {item['id'] for item in task.get('public_mechanism_cases', [])},
            'planned public-mechanism deferments lack API failures')
    return {'methods': methods, 'metadata_checks': metadata, 'numerical_checks': 0,
            'whole_suite_passed': False, **api}


def validate_api_deferments(root, task, spec):
    """Verify local API failures without adding them to the original PTA method scope."""
    planned = {item['id']: item for item in task.get('public_mechanism_cases', [])}
    listed = spec.get('api_deferred', [])
    require(task.get('public_mechanism_status') == 'scoped_deferred' and planned and listed,
            'API contract deferments require a reviewed scoped decision')
    source = ElementTree.parse(artifact(root, spec['api_junit'])).getroot()
    unaffected = ElementTree.parse(artifact(root, spec['api_unaffected_junit'])).getroot()
    failed = {}
    passing_names = set()
    all_names = set()
    passed = 0
    for case in source.iter('testcase'):
        name = case.get('name', '')
        require(name and name not in all_names, 'duplicate API case; use qualified case identity')
        all_names.add(name)
        errors = [item for item in case if item.tag in ('failure', 'error')]
        if errors:
            require(name and name not in failed and len(errors) == 1,
                    'invalid original API failure identity')
            failed[name] = (errors[0].get('message') or '') + '\n' + (errors[0].text or '')
        elif not any(item.tag == 'skipped' for item in case):
            passed += 1
            passing_names.add(name)
    declared = {}
    ids = set()
    for item in listed:
        ident, name, signature = item.get('id'), item.get('case'), item.get('error_signature')
        require(ident in planned and name and name not in declared and signature and
                item.get('condition') == planned[ident]['condition'],
                'unplanned or changed API contract deferment')
        declared[name] = item
        ids.add(ident)
    require(passed and ids <= set(planned) and set(declared) == set(failed),
            'original API failures differ from scoped plan')
    for name, item in declared.items():
        require(item['error_signature'] in failed[name], 'API failure signature changed: ' + name)
    unaffected_names = [case.get('name') for case in unaffected.iter('testcase')]
    require(len(unaffected_names) == passed and set(unaffected_names) == passing_names and
            all(name not in failed for name in unaffected_names) and
            all(not any(child.tag in ('failure', 'error', 'skipped') for child in case)
                for case in unaffected.iter('testcase')),
            'unaffected API rerun does not match passing core')
    require(task['tests']['api']['verdict'] == 'passed_with_deferred' and
            task['tests']['api']['effective_checks'] > 0 and
            spec.get('whole_suite_passed') is False,
            'API partial result must not claim full-suite pass')
    return {'deferred_ids': sorted(ids), 'api_passed_cases': passed, 'api_failed_cases': len(failed)}


def validate_native_deferments(root, task, spec):
    """Supplemental native evidence stays outside the original PTA method set."""
    local_spec = dict(spec)
    for key in ('junit', 'unaffected_junit', 'deferred'):
        local_spec['api_' + key] = spec['native_' + key]
    local_task = dict(task, tests={**task['tests'], 'api': task['tests']['native']})
    result = validate_api_deferments(root, local_task, local_spec)
    def read_evidence(ref):
        path = Path(ref['path']).resolve()
        if not path.is_file() or digest(path) != ref.get('sha256'):
            raise ValueError('native baseline evidence missing or changed')
        return path
    baseline = spec.get('native_baseline') or {}
    manifest_path = read_evidence(baseline['manifest'])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get('commit') != task['base_commit']:
        raise ValueError('native baseline is not the unmodified task base')
    runtime = json.loads(read_evidence(baseline['runtime']).read_text(encoding="utf-8"))
    baseline_artifact = manifest_path.parent
    if runtime.get('origin_error') or runtime.get('artifact') != str(
        baseline_artifact) or not runtime.get('loaded_artifacts'):
        raise ValueError('native baseline lacks verified runtime origin')
    for loaded in runtime['loaded_artifacts']:
        path = Path(loaded['path']).resolve()
        if not path.is_relative_to(baseline_artifact / 'runtime'):
            raise ValueError('native baseline loaded another artifact')
        record = manifest['files'].get(str(path.relative_to(baseline_artifact / 'runtime')), {})
        if record.get('sha256') != loaded.get('sha256') or digest(path) != loaded['sha256']:
            raise ValueError('native baseline library hash differs from manifest')
    before = {}
    for case in ElementTree.parse(read_evidence(baseline['junit'])).iter('testcase'):
        name = case.get('name', '')
        if not name or name in before:
            raise ValueError('ambiguous native baseline testcase')
        before[name] = case
    after = list(ElementTree.parse(artifact(root, spec['native_junit'])).iter('testcase'))
    if set(before) != {case.get('name') for case in after}:
        raise ValueError('native baseline and current test scope differ')
    for item in spec['native_deferred']:
        case = before[item['case']]
        errors = [x for x in case if x.tag in ('failure', 'error')]
        if not errors:
            if case.find('skipped') is not None:
                raise ValueError('native regression or untested base cannot be deferred: ' + item['case'])
            execution_contracts.kbk_regression_case(root, task, item['id'])
            rows = task.get('quality', {}).get('execution_modes', {}).get('rows', [])
            matches = [requirement for row in rows if row.get('mode') == 'KBK'
                       for requirement in row.get('requirements', [])
                       if requirement.get('deferred_id') == item['id'] and
                       requirement.get('selector', {}).get('kind') == 'junit' and
                       requirement['selector'].get('name') == item['case'] and
                       requirement['selector'].get('classname') == case.get('classname') and
                       requirement.get('report') == spec['native_junit']]
            require(len(matches) == 1, 'KBK regression needs its exact execution-mode failure')
            continue
        signature = item.get('baseline_error_signature')
        if not signature or not any(signature in ((x.get('message') or '') + '\n' + (x.text or '')) for x in errors):
            raise ValueError('native baseline failure signature not reviewed')
    return {'deferred_ids': result['deferred_ids'],
            'native_passed_cases': result['api_passed_cases'], 'native_failed_cases': result['api_failed_cases']}


def authorized_out(event):
    """Only the frozen observer's evidenced exclusion; never hide target failures."""
    if event.get('status') != 'excluded_out' or event.get('comparisons'):
        return False
    kwargs = event.get('kwargs')
    if isinstance(kwargs, dict):
        return kwargs.get('out') is not None and event.get('reason') == 'out= explicitly outside phase-one scope'
    return (kwargs is None and event.get('phase') == 'pta_tracing' and
            event.get('error') == 'out= outside phase-one scope')


def comparison_counts(event):
    """Canonical comparisons only. Empty values prove metadata, not precision."""
    numeric = metadata = 0
    for value in event.get('comparisons', []):
        require(value.get('passed') is True and value.get('dtype_check') == 'passed' and
                value.get('shape_check') == 'passed', 'failed comparison inside passed event')
        if value.get('numerical_validation') is True:
            require(not (isinstance(value.get('pta_shape'), list) and 0 in value['pta_shape']),
                    'empty output cannot claim numerical precision')
            numeric += 1
        elif value.get('validation_limit') == 'empty_output':
            shape = value.get('pta_shape')
            require(isinstance(shape, list) and shape == value.get('ms_shape') and
                    # Exact JSON integers exclude booleans and subclass-specific behavior.
                    # pylint: disable-next=unidiomatic-typecheck
                    all(type(dim) is int and dim >= 0 for dim in shape) and 0 in shape and
                    bool(value.get('pta_dtype')) and value['pta_dtype'] == value.get('ms_dtype') and
                    value.get('numerical_validation') is False,
                    'invalid empty-output metadata evidence')
            metadata += 1
        else:
            require(False, 'unverified comparison inside passed event')
    return numeric, metadata


def source_assertion(event, contract, negative, operator):
    """Check that a rejected call matches a real upstream exception contract."""
    if event.get('exception_source') == 'source_assertion':
        return True
    # Frozen adapter/negative.py's source-assertion branch predates the explicit tag.
    # Its pta_call branch has contract.source=pta_call; do not reinterpret that branch.
    if event.get('exception_source') is not None or contract.get('source') is not None:
        return False
    expected = contract.get('expected_types')
    execution = negative.get('execution') or {}
    if (not isinstance(expected, list) or not expected or
            not all(isinstance(name, str) and name for name in expected) or
            not set(expected).intersection(negative.get('exception_mro', [])) or
            execution.get('public_api') is not True or
            execution.get('actual_entry') != public_entry(operator)):
        return False
    pattern = contract.get('pattern')
    return pattern is None or (isinstance(pattern, str) and
                               re.search(pattern, str(negative.get('error', ''))) is not None)


def optimizer_metadata(event, operator):
    """Validate observed constructor metadata without calling it numerical precision."""
    execution = event.get('execution') or {}
    forward = event.get('forward') or {}
    require(event.get('phase') == 'constructor' and execution.get('phase') == 'constructor' and
            execution.get('entry_kind') == 'optimizer' and execution.get('public_api') is True and
            execution.get('actual_entry') == public_entry(operator) and forward.get('passed') is True and
            forward.get('numerical_validation') is False and
            forward.get('validation_limit') == 'optimizer_constructor_contract',
            'unverified optimizer constructor metadata')
    checks = event.get('contract_checks')
    require(isinstance(checks, list) and checks, 'constructor lacks recorded contract comparisons')
    def checked(item):
        require(isinstance(item, dict) and item.get('passed') is True, 'failed constructor contract comparison')
        if 'children' in item:
            require(isinstance(item['children'], list), 'invalid constructor comparison tree')
            return sum(checked(child) for child in item['children'])
        if item.get('kind') != 'scalar':
            require(item.get('dtype_check') == 'passed' and item.get('shape_check') == 'passed',
                    'constructor tensor metadata mismatch')
        return 1
    require(sum(checked(item) for item in checks + event.get('comparisons', [])) > 0,
            'constructor comparison tree has no checked leaves')


def constructor_exception(event, operator):
    """Require the real source assertion and native constructor rejection evidence."""
    execution = event.get('execution') or {}
    negative = event.get('negative_check') or {}
    contract = event.get('exception_contract') or {}
    expected = contract.get('expected_types')
    mro = negative.get('exception_mro')
    pattern = contract.get('pattern')
    forward = event.get('forward') or {}
    errors = [event.get('pta_error'), negative.get('error')]
    valid_messages = (all(isinstance(error, str) and error for error in errors) and
                      (pattern is None or (isinstance(pattern, str) and
                       all(re.search(pattern, error) is not None for error in errors))))
    return (event.get('phase') == 'constructor' and execution.get('phase') == 'constructor' and
            execution.get('entry_kind') == 'optimizer' and event.get('exception_source') == 'source_assertion' and
            negative.get('phase') == 'constructor' and negative.get('execution') == execution and
            execution.get('actual_entry') == public_entry(operator) and execution.get('public_api') is True and
            isinstance(expected, list) and bool(expected) and
             all(isinstance(name, str) and name for name in expected) and
            isinstance(mro, list) and bool(mro) and all(isinstance(name, str) and name for name in mro) and
            bool(set(expected).intersection(mro)) and valid_messages and forward.get('passed') is True and
            forward.get('numerical_validation') is False and
            forward.get('validation_limit') == 'source_constructor_exception')


def validate_acceptance(root, task, spec):
    """Verify raw method outcomes and explicitly scoped exceptions."""
    require(spec.get('status') == 'reviewed', 'acceptance scope not reviewed; classify the actual report '
            'type and review its scope before setting quality.acceptance.status=reviewed')
    frozen_originals = set()
    observed_originals = set()
    for reference in spec.get('original_reports', []):
        require(reference.get('format') in ('jsonl', 'json') and reference.get('manifest'),
                'original_reports need independent PTA method JSON/JSONL and baseline manifest')
        for row in bound_method_rows(root, reference, 'baseline', frozen_originals):
            ident = (row.get('source', ''), row['case'].removeprefix('__main__.'))
            require(ident not in observed_originals, 'duplicate original method evidence')
            observed_originals.add(ident)
    require(observed_originals == frozen_originals, 'original method scope differs from complete manifest')
    if spec.get('kind') == 'contract':
        return validate_contract_acceptance(root, task, spec)
    if spec.get('kind') == 'mixed_contract':
        require(spec.get('count_unit') == 'passed_methods' and spec.get('target_public_only') is True,
                'mixed contracts require passed_methods and exact public target checks')
    scoped = {item['id']: item for item in task.get('public_mechanism_cases', [])}
    api = validate_api_deferments(root, task, spec) if spec.get('api_deferred') else {}
    native = validate_native_deferments(root, task, spec) if spec.get('native_deferred') else {}
    observed_deferments = set(api.get('deferred_ids', [])) | set(native.get('deferred_ids', []))
    rows = {}
    frozen_mapped = set()
    for reference in spec.get('raw_reports', []):
        for row in bound_method_rows(root, reference, 'mapped', frozen_mapped):
            name = row['case'].removeprefix('__main__.')
            ident = (row.get('source', ''), name)
            require(ident not in rows, 'duplicate method evidence: ' + repr(ident))
            rows[ident] = row
    require(rows, 'no observed methods')
    require(not frozen_mapped or rows.keys() == frozen_mapped,
            'mapped method scope differs from complete collection/manifest')
    require(not frozen_originals or rows.keys() == frozen_originals,
            'original/mapped method scope differs from complete manifest')
    originals = {}
    original_scope = set()
    if spec.get('kind') == 'mixed_contract':
        for reference in spec.get('original_reports', []):
            require(reference.get('format') in ('jsonl', 'json') and reference.get('manifest'),
                    'mixed contracts need frozen original method JSON/JSONL and baseline manifest')
            manifest = json.loads(artifact(root, reference['manifest']).read_text(encoding="utf-8"))
            original_rows = method_rows(artifact(root, reference).read_text(encoding='utf-8'),
                                        'baseline', reference['path'], reference.get('key', 'rows'))
            jobs = manifest_records(manifest, 'baseline', reference['manifest']['path'])
            sources = {original.get('source', '') for original in original_rows}
            for job in jobs:
                for source in sources.intersection(aliases(job)):
                    original_scope.update((source, case.removeprefix('__main__.'))
                                          for case in job['runtime_methods'])
            for original in original_rows:
                case = original['case'].removeprefix('__main__.')
                ident = (original.get('source', ''), case)
                require(ident not in originals, 'duplicate original mixed contract method')
                matched_jobs = [job for job in jobs if ident[0] in aliases(job)]
                require(len(matched_jobs) == 1 and case in matched_jobs[0]['runtime_methods'],
                        'mixed original method differs from manifest')
                require(ident in rows and rows[ident].get('upstream_sha256') == matched_jobs[0]['upstream_sha256'],
                        'mixed original/mapped source changed')
                originals[ident] = original
        require(originals and originals.keys() == rows.keys() == original_scope,
                'mixed original/mapped method scope differs from complete manifest')
    exceptions = spec.get('exceptions', [])
    by_case = {}
    for item in exceptions:
        name = str(item.get('case', '')).removeprefix('__main__.')
        matches = [key for key in rows if key[1] == name and
                   ('source' not in item or key[0] == item['source'])]
        require(len(matches) == 1, 'unknown/ambiguous exception method; specify source: ' + name)
        ident = matches[0]
        require(ident not in by_case, 'duplicate exception method: ' + repr(ident))
        by_case[ident] = item
    numerical = 0
    optimizer_output_by_reference = {}
    expected_exception_checks = 0
    excluded_out = 0
    empty_metadata = supplemental_numeric = supplemental_metadata = 0
    method_passes = 0

    def is_target(event):
        if not spec.get('target_public_only'):
            return True
        execution = event.get('execution') or {}
        return execution.get('public_api') is True and execution.get('actual_entry') == public_entry(task['operator'])

    for ident, row in rows.items():
        name = ident[1]
        if row['status'] == 'passed' or (row['status'] == 'metadata_only' and spec.get('kind') == 'mixed_contract'):
            require(ident not in by_case, 'passing method incorrectly listed as exception')
            require(row.get('events'), 'passing method has no observed API event: ' + name)
            if spec.get('kind') == 'mixed_contract':
                require(row.get('source_status') == 'passed' and originals[ident]['status'] == 'passed',
                        'mixed contract lacks passing original source method: ' + name)
            if row['status'] == 'metadata_only':
                require(all(event.get('status') == 'metadata_only' and is_target(event)
                            for event in row['events']), 'metadata method contains other event kinds')
            method_checks = method_metadata = 0
            method_passes += 1
            observed_calls = 0
            expected_raises = 0
            constructor_contracts = 0
            for event in row.get('events', []):
                if event.get('status') == 'excluded_out':
                    require(authorized_out(event), 'invalid out exclusion in passing method: ' + name)
                    excluded_out += 1
                    continue
                if not is_target(event):
                    continue
                observed_calls += 1
                if event.get('status') == 'both_raised':
                    contract = event.get('exception_contract') or {}
                    negative = event.get('negative_check') or {}
                    constructor = spec.get('kind') == 'mixed_contract' and constructor_exception(
                        event, task['operator'])
                    require(source_assertion(event, contract, negative, task['operator']) and
                            (event.get('phase') == 'isolated_exception_check' or constructor) and
                            bool(event.get('pta_error')) and
                            negative.get('status') == 'rejected' and bool(negative.get('error')) and
                            negative.get('phase') == ('constructor' if constructor else 'forward') and
                            all(contract.get(key) is True for key in
                                ('type_matches', 'message_matches', 'phase_matches')) and
                            event.get('difference') is None and not event.get('comparisons'),
                            'unverified expected exception in passing method: ' + name)
                    expected_raises += 1
                    continue
                if event.get('status') == 'metadata_only':
                    require(spec.get('kind') == 'mixed_contract', 'optimizer metadata requires mixed_contract opt-in')
                    optimizer_metadata(event, task['operator'])
                    constructor_contracts += 1
                    continue
                require(event.get('status') == 'passed', 'hidden failure in passing method: ' + name)
                comparison_event = event
                if spec.get('kind') == 'mixed_contract':
                    execution = event.get('execution') or {}
                    require(execution.get('entry_kind') == 'optimizer' and event.get('phase') == 'step' and
                            execution.get('phase') == 'step', 'unexpected optimizer numerical phase')
                    checks = event.get('comparisons', [])
                    devices = event.get('reference_devices')
                    require(isinstance(devices, list) and devices and
                            all(isinstance(device, str) and device for device in devices),
                            'optimizer step lacks reference devices')
                    require(checks and all(isinstance(check.get('reference_device'), str) and
                            check['reference_device'] in devices for check in checks),
                            'optimizer comparison reference device missing or changed')
                    require(checks and all(check.get('optimizer_stage') in ('before_step', 'after_step') and
                            check.get('passed') is True and check.get('dtype_check') == 'passed' and
                            check.get('shape_check') == 'passed' for check in checks),
                            'optimizer comparisons need verified before/after-step roles')
                    comparison_event = dict(event, comparisons=[check for check in checks
                                            if check['optimizer_stage'] == 'after_step'])
                    require(comparison_event['comparisons'], 'optimizer step lacks output comparisons')
                values, metadata = comparison_counts(comparison_event)
                if spec.get('kind') == 'mixed_contract':
                    numerical_comparisons = (check for check in comparison_event.get('comparisons', [])
                                             if check.get('numerical_validation') is True)
                    for check in numerical_comparisons:
                        device = check['reference_device']
                        optimizer_output_by_reference[device] = optimizer_output_by_reference.get(device, 0) + 1
                method_checks += values
                method_metadata += metadata
            if spec.get('kind') in ('numerical', 'mixed_contract'):
                require(method_checks + method_metadata > 0 or (expected_raises + constructor_contracts > 0 and
                        expected_raises + constructor_contracts == observed_calls),
                        'method has no effective numerical comparison or verified exception: ' + name)
            numerical += method_checks
            empty_metadata += method_metadata
            expected_exception_checks += expected_raises
            continue
        item = by_case.get(ident)
        require(item is not None, 'unclassified non-passing method: ' + name)
        require(item.get('category') in ('declared_unsupported', 'retained_difference',
                                         'shared_mechanism_deferred', 'upstream_failure', 'upstream_skip',
                                         'no_target_call'),
                'invalid exception category')
        require(row['status'] == item.get('raw_status'), 'exception status changed: ' + name)
        evidence(root, item.get('evidence'))
        if item['category'] == 'no_target_call':
            require(row['status'] == 'no_target_call' and row.get('source_status') == 'passed' and
                    row.get('comparison_status') == 'not_observed' and not row.get('events') and
                    bool(item.get('reason')),
                    'no-target-call method must remain explicitly unverified: ' + name)
            baseline = artifact(root, item['baseline'])
            matches = [row for row in method_rows(baseline.read_text(encoding='utf-8'), 'baseline', str(baseline))
                       if row['case'].removeprefix('__main__.') == name and
                       ('source' not in row or row['source'] == ident[0])]
            require(len(matches) == 1 and matches[0]['status'] == 'passed',
                    'no-target-call original PTA method not confirmed: ' + name)
            continue
        if item['category'].startswith('upstream_'):
            baseline = artifact(root, item['baseline'])
            matches = [row for row in method_rows(baseline.read_text(encoding='utf-8'), 'baseline', str(baseline))
                       if row['case'].removeprefix('__main__.') == name and
                       ('source' not in row or row['source'] == ident[0])]
            expected = ('error', 'failure') if item['category'] == 'upstream_failure' else ('skipped',)
            require(len(matches) == 1 and matches[0]['status'] in expected, 'upstream baseline not confirmed')
            declared = item.get('upstream_difference', [])
            require(isinstance(declared, list) and
                    all(isinstance(difference, dict) for difference in declared),
                    'upstream differences must be a list of exact event records')
            observed = set()
            for event in row.get('events', []):
                if event.get('status') == 'excluded_out':
                    require(authorized_out(event), 'invalid out exclusion inside upstream method: ' + name)
                    excluded_out += 1
                    continue
                if event.get('status') in ('passed', 'upstream_error'):
                    continue
                if event.get('status') in ('mismatch', 'blocked'):
                    records = [difference for difference in declared
                               if difference.get('index') == event.get('index')]
                    require(len(records) == 1 and is_target(event),
                            'unclassified target difference inside upstream failure: ' + name)
                    difference = records[0]
                    require(all(difference.get(key) == event.get(key)
                                for key in ('index', 'call', 'status', 'phase')) and
                            bool(difference.get('error_signature')) and
                            difference['error_signature'] in str(event.get('error') or '') and
                            bool(matches[0].get('errors')),
                            'upstream difference does not match original failed method: ' + name)
                    observed.add(event.get('index'))
                    continue
                contract = event.get('exception_contract') or {}
                negative = event.get('negative_check') or {}
                pta_lines = str(event.get('pta_error') or '').splitlines()
                pta_signature = pta_lines[0] if pta_lines else ''
                original_errors = '\n'.join(matches[0].get('errors', []))
                require(event.get('status') == 'both_raised' and
                        event.get('exception_source') == 'pta_call' and
                        event.get('phase') == 'isolated_exception_check' and
                        bool(pta_signature) and pta_signature in original_errors and
                        negative.get('status') == 'rejected' and bool(negative.get('error')) and
                        negative.get('phase') == 'forward' and
                        contract.get('source') == 'pta_call' and
                        contract.get('phase_matches') is True and
                        contract.get('entry_matches') is True and
                        event.get('difference') is None and not event.get('comparisons'),
                        'MS differences inside upstream failure need separate investigation')
                if is_target(event):
                    expected_exception_checks += 1
            require(observed == {difference.get('index') for difference in declared} and
                    len(observed) == len(declared),
                    'declared upstream differences do not match observed events: ' + name)
            if item['category'] == 'upstream_failure':
                for event in row.get('events', []):
                    if event.get('status') == 'passed' and is_target(event):
                        values, metadata = comparison_counts(event)
                        supplemental_numeric += values
                        supplemental_metadata += metadata

        else:
            if item['category'] == 'shared_mechanism_deferred':
                deferred_id = item.get('deferred_id')
                require(task.get('public_mechanism_status') == 'scoped_deferred' and deferred_id in scoped,
                        'unplanned public-mechanism deferment: ' + name)
                require(item.get('condition') == scoped[deferred_id]['condition'],
                        'deferred input condition differs from the reviewed plan: ' + name)
                observed_deferments.add(deferred_id)
            else:
                require(item.get('basis_field') and task.get(item['basis_field']),
                        'exception lacks explicit scope basis')
            condition = item.get('condition', {})
            require(condition and item.get('error_signature'), 'exception needs condition and exact signature')
            failures = []
            for event in row.get('events', []):
                if event.get('status') == 'excluded_out':
                    require(authorized_out(event), 'invalid out exclusion inside deferred method: ' + name)
                    excluded_out += 1
                elif event.get('status') != 'passed':
                    failures.append(event)
            require(failures, 'no failed event for declared difference')
            for event in failures:
                require(item['error_signature'] in json.dumps(event, ensure_ascii=False),
                        'new failure outside declared exception: ' + name)
                require(set(condition) <= {'dtype', 'phase', 'devices', 'kwargs'},
                        'unsupported exception condition')
                if 'dtype' in condition:
                    require(condition['dtype'] in set(tensor_dtypes(event.get('args', []))),
                            'exception input dtype changed: ' + name)
                if 'phase' in condition:
                    require(event.get('phase') == condition['phase'], 'exception phase changed')
                if 'devices' in condition:
                    devices = {str(x.get('ms_device', '')).split(':', maxsplit=1)[0] for x in event.get('inputs', [])}
                    require(devices == set(condition['devices']), 'exception devices changed')
                if 'kwargs' in condition:
                    require(isinstance(condition['kwargs'], dict) and condition['kwargs'] and
                            all(event.get('kwargs', {}).get(k) == v for k, v in condition['kwargs'].items()),
                            'exception keyword arguments changed')
            numerical += sum(bool(c.get('passed') and c.get('numerical_validation') and
                                  c.get('dtype_check') == 'passed' and c.get('shape_check') == 'passed')
                             for event in row.get('events', [])
                             if event.get('status') == 'passed' and is_target(event)
                             for c in event.get('comparisons', []))
    if task.get('public_mechanism_status') == 'scoped_deferred':
        require(observed_deferments == set(scoped), 'planned public-mechanism deferments lack raw failed methods')
    if excluded_out or 'excluded_out_calls' in spec or 'whole_call_coverage' in spec:
        require('excluded_out_calls' not in spec or spec['excluded_out_calls'] == excluded_out,
                'out exclusion count differs from raw events')
        require('whole_call_coverage' not in spec or spec['whole_call_coverage'] is (excluded_out == 0),
                'whole-call coverage claim differs from raw events')
        if excluded_out:
            require(spec.get('scope_note'), 'out exclusions need a scope note')
    whole = (all(row['status'] == 'passed' or (row['status'] == 'metadata_only' and
                 spec.get('kind') == 'mixed_contract') for row in rows.values()) and
             not api.get('deferred_ids') and not native.get('deferred_ids'))
    require(spec.get('whole_suite_passed') is whole, 'whole-suite claim differs from raw results')
    if spec.get('kind') in ('numerical', 'mixed_contract'):
        unit = spec.get('count_unit', 'legacy_numeric_checks')
        require(
            unit in (
                'legacy_numeric_checks',
                'numeric_checks',
                'target_checks',
                'passed_methods'),
         'unknown acceptance count unit')
        reported = numerical + (expected_exception_checks if spec.get('count_expected_exceptions') else 0)
        if unit == 'legacy_numeric_checks':
            reported += supplemental_numeric
        if unit == 'target_checks':
            reported += empty_metadata
        elif unit == 'passed_methods':
            reported = method_passes
        require((numerical + empty_metadata > 0 or (spec.get('kind') == 'mixed_contract' and method_passes > 0))
                and reported == task['tests']['pta']['effective_checks'],
                'effective comparison/exception count differs from raw target evidence')
        if 'expected_exception_checks' in spec:
            require(spec['expected_exception_checks'] == expected_exception_checks,
                    'expected-exception count differs from raw target evidence')
    else:
        require(spec.get('kind') == 'contract', 'unknown acceptance kind')
    return {'methods': len(rows), 'numerical_checks': numerical,
            'optimizer_output_checks_by_reference': optimizer_output_by_reference,
            'empty_metadata_checks': empty_metadata, 'passed_methods': method_passes,
            'supplemental_numerical_checks': supplemental_numeric,
            'supplemental_empty_metadata_checks': supplemental_metadata,
            'expected_exception_checks': expected_exception_checks, 'whole_suite_passed': whole,
            'declared_exceptions': len(exceptions), 'excluded_out_calls': excluded_out,
            'whole_call_coverage': excluded_out == 0, **{k: v for k, v in api.items() if k != 'deferred_ids'},
            **{k: v for k, v in native.items() if k != 'deferred_ids'},
            'deferred_ids': sorted(observed_deferments)}


def validate_documentation(root, task, spec):
    """Check API documentation sources and referenced generated artifacts."""
    required = task['mode'] == 'new' or task['api_changed']
    if spec.get('status') == 'not_applicable':
        require(not required and spec.get('reason'), 'API change requires documentation review')
        return
    require(spec.get('status') == 'reviewed', 'documentation review pending')
    skill = artifact(root, spec['skill'])
    require(
        re.search(
            r'^name:\s*[\"\']?ms-document[\"\']?\s*$',
            skill.read_text(
                encoding="utf-8"),
            re.M),
             'wrong documentation skill')
    for key, language in (('english', 'en'), ('chinese', 'zh')):
        actual = {str(p) for p in evidence(root, spec.get(key))}
        expected = {str((Path(task['repo']) / p).resolve()) for p in task['docs'][language]}
        require(actual == expected, 'documentation file coverage differs: ' + language)
    for key in ('source_format', 'dtype_support', 'bilingual', 'examples'):
        item = spec.get('checks', {}).get(key, {})
        require(item.get('status') == 'passed', 'documentation check incomplete: ' + key)
        evidence(root, item.get('evidence'))
    build = spec.get('build', {})
    require(build.get('status') in ('passed', 'not_run'), 'unknown document build result')
    if build['status'] == 'passed':
        evidence(root, build.get('evidence'))
    else:
        require(build.get('reason'), 'explain unexecuted document build')


def validate_logs(root, task, spec, command_logs):
    """Require concrete resolution or scoped disclosure for observed errors."""
    require(spec.get('status') == 'reviewed', 'execution log review pending')
    files = set(evidence(root, spec.get('files'))) | set(command_logs)
    if spec.get('schema') == 2:
        observed = delivery_protocol.log_groups(files, task['operator'])
        listed = {}
        for item in spec.get('groups', []):
            ident = item.get('id')
            require(ident in observed and ident not in listed, 'unknown or duplicate log group')
            require(item.get('status') in ('explained', 'expected_exception', 'unresolved_reported') and
                    item.get('reason') and item.get('impact'), 'incomplete log group assessment')
            evidence(root, item.get('evidence'))
            listed[ident] = item
        require(set(listed) == set(observed), 'unclassified log group; review current original logs')
        unresolved = []
        for ident, item in listed.items():
            if item['status'] == 'unresolved_reported':
                body = (root / task['delivery']['pr_body']).read_text(encoding="utf-8")
                require(item.get('report_token') and item['report_token'] in body,
                        'unresolved error missing from PR')
                unresolved.append({'id': ident, 'impact': item['impact'],
                                   'occurrences': observed[ident]['occurrences']})
        return unresolved
    classifications = {}
    for item in spec.get('findings', []):
        path = (root / item['path']).resolve()
        key = (path, item['line'])
        require(key not in classifications and path in files, 'duplicate/unknown error classification')
        require(item.get('status') in ('explained', 'expected_exception', 'unresolved_reported'),
                'unclassified execution error')
        require(item.get('reason') and item.get('impact'), 'record error cause/status and impact')
        evidence(root, item.get('evidence'))
        classifications[key] = item
    seen = set()
    unresolved = []
    for path in files:
        for number, line in enumerate(path.read_text(errors='replace', encoding="utf-8").splitlines(), 1):
            if not ERROR.search(line):
                continue
            key = (path, number)
            item = classifications.get(key)
            require(item is not None and hashlib.sha256(line.encode()).hexdigest() == item.get('line_sha256'),
                    'new/changed unclassified error at ' + str(path) + ':' + str(number))
            seen.add(key)
            if item['status'] == 'unresolved_reported':
                body = (root / task['delivery']['pr_body']).read_text(encoding="utf-8")
                require(item.get('report_token') and item['report_token'] in body, 'unresolved error missing from PR')
                unresolved.append({'path': str(path), 'line': number, 'impact': item['impact']})
    require(set(classifications) == seen, 'obsolete error classification')
    return unresolved


def validate(root, task, command_logs, findings=None):
    """Validate the complete quality evidence for this operator task."""
    quality = delivery_protocol.quality_view(root, task)
    require(isinstance(quality, dict), 'missing quality records; populate current skill contract')
    def assess(section, operation, fallback=None):
        try:
            return operation()
        except (KeyError, ValueError, OSError, TypeError) as exc:
            if findings is None:
                raise
            findings.append({'section': section, 'detail': str(exc)})
            return fallback
    assess('behavior_contract', lambda: validate_behavior_contract(root, quality.get('behavior_contract', {})))
    modes = assess(
        'execution_modes',
        lambda: execution_contracts.modes(
            root,
            task,
            quality.get(
                'execution_modes',
                {})),
             {})
    build = assess('build_provenance', lambda: execution_contracts.build(root, quality.get('build_provenance', {})), {})
    assess('support_matrix', lambda: validate_target_matrix(root, task, quality))
    def memory_check():
        memory = quality['output_memory']
        require(memory.get('status') in ('reviewed', 'not_applicable'), 'output memory contract pending')
        if memory['status'] == 'reviewed':
            evidence(root, memory.get('evidence'))
            require(all(memory.get(k) for k in ('inference', 'allocation', 'write_type', 'size_update', 'copy_size')),
                    'output inference/allocation/write/update/copy review incomplete')
        else:
            require(memory.get('reason'), 'explain inapplicable memory review')
    assess('output_memory', memory_check)
    acceptance = assess('acceptance', lambda: validate_acceptance(root, task, quality['acceptance']), {})
    assess('documentation', lambda: validate_documentation(root, task, quality['documentation']))
    unresolved = assess('logs', lambda: validate_logs(root, task, quality['logs'], command_logs), [])
    def retrospective():
        review = quality['retrospective']
        require(review.get('status') == 'complete' and review.get('user_summary') and review.get('events'),
                'finish retrospective and prepare concrete user feedback')
        for item in review['events']:
            require(item.get('category') in ('rule_gap', 'execution_violation', 'environment', 'no_new_gap'),
                    'classify skill gap separately from failure to follow existing rules')
            require(all(item.get(k) for k in ('observed', 'action', 'verification')), 'incomplete retrospective event')
            evidence(root, item.get('evidence'))
        return review['user_summary']
    feedback = assess('retrospective', retrospective, '')
    return {'execution_modes': modes, 'build_provenance': build, 'acceptance': acceptance,
            'unresolved_errors': unresolved,
            'skill_feedback': feedback, 'deferred_cases': [
                item for item in task.get('public_mechanism_cases', [])
                if item['id'] in acceptance.get('deferred_ids', [])],
            'feedback_must_be_in_final_answer': True, 'deferments_must_be_in_final_answer': True}
