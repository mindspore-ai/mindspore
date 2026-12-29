"""Read baseline and mapped PTA evidence without turning aggregates into cases."""
import json


KINDS = {'baseline': 'pta_baseline', 'mapped': 'pta_mapped'}


def require(condition, message):
    """Reject ambiguous evidence before consumers access its fields."""
    if not condition:
        raise ValueError(message)


def aliases(record):
    """Every logical source name a PTA manifest record may be called by."""
    names = {record.get('file'), record.get('upstream')}
    names.update(record.get('source_aliases') or [])
    names.discard(None)
    return names


def manifest_records(manifest, role, label='PTA manifest'):
    """Keep baseline runtime jobs distinct from a mapped static source plan."""
    require(role in KINDS, 'unknown PTA evidence role: ' + str(role))
    require(isinstance(manifest, dict), label + ': expected a manifest object')
    version = manifest.get('schema_version')
    require(version is None or isinstance(version, int) and not isinstance(version, bool) and version == 1,
            label + ': unsupported PTA manifest schema_version')
    kind = manifest.get('report_kind')
    require(kind is None or kind == KINDS[role], label + ': report_kind does not match ' + role)
    if role == 'baseline':
        require('adapter_sha256' not in manifest,
                label + ': files is a mapped plan, not an independent PTA baseline; '
                'run pta-parity baseline --scope-report <mapped-directory> and bind its '
                'run_manifest.json and methods.jsonl to original_reports')
        field = 'jobs' if 'jobs' in manifest else 'files'
    else:
        field = 'files'
    records = manifest.get(field)
    require(isinstance(records, list) and records, label + ': missing nonempty ' + field)
    names = set()
    normalized = []
    for record in records:
        require(isinstance(record, dict), label + ': source record must be an object')
        source = record.get('file') or record.get('upstream')
        require(isinstance(source, str) and source, label + ': source record needs a file identity')
        require(source not in names, label + ': duplicate logical source ' + source)
        names.add(source)
        require(isinstance(record.get('upstream_sha256'), str) and record['upstream_sha256'],
                label + ': source record needs upstream_sha256')
        item = dict(record, file=source)
        if role == 'baseline':
            methods = record.get('runtime_methods') or record.get('selected_tests')
            require(isinstance(methods, list) and methods and
                    all(isinstance(method, str) and method for method in methods) and
                    len(set(methods)) == len(methods),
                    label + ': baseline needs actual runtime_methods or selected_tests methods')
            item['runtime_methods'] = list(methods)
            item.setdefault('selected_tests', list(methods))
        normalized.append(item)
    return normalized


def method_rows(raw, role, label='PTA report', key='rows'):
    """Read genuine method records in JSONL or JSON; reject XML and counters."""
    require(role in KINDS, 'unknown PTA evidence role: ' + str(role))
    require(isinstance(raw, str) and raw.strip(), label + ': empty method evidence')
    require(not raw.lstrip().startswith('<'),
            label + ': XML/JUnit is not PTA method evidence; bind it as api_junit/native_junit, '
            'and provide PTA JSONL or JSON with real case/status/events records')
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        try:
            rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        except json.JSONDecodeError as exc:
            raise ValueError(label + ': invalid PTA method JSON/JSONL') from exc
    else:
        if isinstance(value, dict):
            version = value.get('schema_version')
            require(version is None or isinstance(version, int) and not isinstance(version, bool) and version == 1,
                    label + ': unsupported PTA report schema_version')
            require(value.get('report_kind', KINDS[role]) == KINDS[role],
                    label + ': report_kind does not match ' + role)
            rows = [value] if 'case' in value else value.get(key)
        else:
            rows = value
    require(isinstance(rows, list) and rows,
            label + ': aggregate/result summary is not method evidence; use the runner JSONL '
            'or record real direct-case executions before acceptance/render')
    identities = set()
    for row in rows:
        require(isinstance(row, dict) and isinstance(row.get('case'), str) and row['case'] and
                isinstance(row.get('status'), str) and row['status'],
                label + ': every method needs case/status; file summaries and counters are insufficient')
        require(isinstance(row.get('source', ''), str), label + ': invalid source identity')
        identity = (row.get('source', ''), row['case'].removeprefix('__main__.'))
        require(identity not in identities, label + ': duplicate method: duplicate source/case ' + repr(identity))
        identities.add(identity)
        if role == 'mapped':
            require(isinstance(row.get('events'), list),
                    label + ': mapped method needs actual events/comparisons, not only a pass count')
        else:
            require(not any(field in row for field in ('events', 'comparison_status', 'source_status')),
                    label + ': mapped method records cannot serve as an independent PTA baseline')
    return rows


def manifest_source(records, row, role, collection=None):
    """Bind a method to its actual source and, where needed, collected instance."""
    matches = [record for record in records if row.get('source') in aliases(record)]
    require(len(matches) == 1, 'case differs from PTA manifest source: ' + str(row.get('source')))
    source = matches[0]
    case = row['case'].removeprefix('__main__.')
    if role == 'baseline':
        require(case in source['runtime_methods'], 'case differs from original PTA manifest')
    else:
        require(row.get('upstream_sha256') == source['upstream_sha256'],
                'mapped method source hash differs from manifest')
        if collection is None:
            require(case in source.get('selected_tests', []),
                    'parameterized mapped methods need a SHA-bound collection reference; '
                    'selected_tests cannot substitute for collected runtime methods')
        else:
            require(isinstance(collection, list) and collection and
                    all(isinstance(item, dict) and isinstance(item.get('id'), str) for item in collection),
                    'invalid mapped method collection')
            instances = {item['id'].removeprefix('__main__.'): item for item in collection
                         if item.get('selected', True)}
            require(len(instances) == sum(item.get('selected', True) for item in collection),
                    'duplicate mapped collection instance')
            item = instances.get(case)
            require(item is not None and item.get('source_method') in source.get('selected_tests', []) and
                    row.get('source_method') == item['source_method'],
                    'mapped method differs from its collected instance/source method')
    return source


def expected_scope(records, role, rows, collection=None):
    """Keep the complete frozen scope, even when a report omits passing methods."""
    if role == 'baseline':
        sources = {row.get('source') for row in rows}
        scope = set()
        for record in records:
            names = sources.intersection(aliases(record))
            source = next(iter(names)) if len(names) == 1 else record['file']
            scope.update((source, method.removeprefix('__main__.'))
                         for method in record['runtime_methods'])
        return scope
    if collection is not None:
        sources = {row.get('source') for row in rows}
        require(len(sources) == 1, 'one mapped collection must identify exactly one source file')
        source = next(iter(sources))
        return {(source, item['id'].removeprefix('__main__.'))
                for item in collection if item.get('selected', True)}
    return {(record['file'], method.removeprefix('__main__.'))
            for record in records for method in record.get('selected_tests', [])}
