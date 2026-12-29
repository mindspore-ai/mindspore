"""Shared target-call verification without importing CLI or publication modules."""


def ensure(condition, message):
    """Reject incomplete method evidence."""
    if not condition:
        raise ValueError(message)


def public_entry(name):
    """Return the full public entry, tolerating a task operator that already
    carries the leading 'mindspore.' (the historical convention prepended it)."""
    name = str(name)
    return name if name.startswith('mindspore.') else 'mindspore.' + name


def target_pass(row, target):
    """Verify successful public-target calls and their original contract checks."""
    events = [e for e in row['events'] if target in (
        e.get('execution', {}).get('requested_binding'),
        e.get('execution', {}).get('actual_entry'), e.get('native_binding'))]
    if not events:
        ensure(row['status'] not in ('passed', 'metadata_only'), f"passed without target evidence: {row['case']}")
        return False
    if row['status'] not in ('passed', 'metadata_only'):
        return False
    checked = False
    for e in events:
        if e['status'] == 'both_raised':
            contract = e.get('exception_contract', {})
            ensure(all(contract.get(k) is True for k in ('type_matches', 'message_matches', 'phase_matches'))
                   and e.get('negative_check', {}).get('status') == 'rejected', 'unverified exception')
            checked = True
        elif e['status'] in ('passed', 'metadata_only'):
            execution = e.get('execution', {})
            ensure(execution.get('actual_entry') == target and execution.get('public_api') is True,
                   'passing call lacks target public API execution')
            checks = e.get('comparisons', [])
            ensure(all(c.get('passed') is True for c in checks), 'passing call contains failed checks')
            checked |= bool(checks) or e.get('forward', {}).get('passed') is True
        elif e['status'] not in ('excluded_out', 'excluded_unmapped'):
            raise ValueError('passed method contains unresolved target call: ' + row['case'])
    ensure(checked, 'passed method lacks an effective target check: ' + row['case'])
    return True
