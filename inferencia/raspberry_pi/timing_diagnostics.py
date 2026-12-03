"""Versioned firmware measurements, persisted inside device_summary.

Read-call durations include preemption and all driver work. They cannot by
themselves distinguish I2C bus time from scheduling delays. No timestamps or
quality thresholds are replaced by these measurements.
"""
TRACE_LIMIT = 32
COUNTERS = (
    'slots_polled', 'slots_skipped', 'reads', 'poll_ok', 'poll_timeout',
    'poll_error', 'poll_stopped', 'schedule_late_ge_half_period',
    'slots_with_slow_read', 'retries_max_per_slot', 'interval_count',
    'interval_short', 'interval_long', 'interval_id_gaps', 'trace_total',
    'trace_stored', 'trace_overflow',
)
DURATIONS = (
    'schedule_late_total_us', 'schedule_late_max_us', 'read_call_total_us',
    'read_call_max_us', 'poll_total_us', 'poll_max_us', 'retry_wait_requested_us',
)
EVENT_DURATIONS = ('schedule_late_us', 'read_max_us', 'poll_us')


def _integer(value, low=0, high=2**64-1):
    return type(value) is int and low <= value <= high


def valid_timing_diagnostics(d, fs_hz, target_samples, summary=None):
    if not isinstance(d, dict) or type(d.get('version')) is not int or d['version'] != 1:
        return False
    if type(d.get('fs_hz')) is not int or d['fs_hz'] != fs_hz:
        return False
    if any(not _integer(d.get(k), high=2**32-1) for k in COUNTERS):
        return False
    if any(not _integer(d.get(k)) for k in DURATIONS):
        return False
    if any(not _integer(d.get(k), -2**63, 2**63-1) for k in ('interval_min_us', 'interval_max_us')):
        return False
    events = d.get('trace')
    if not isinstance(events, list) or len(events) > TRACE_LIMIT or d['trace_stored'] != len(events):
        return False
    if d['trace_total'] < len(events) or d['trace_overflow'] != d['trace_total']-len(events):
        return False
    if d['slots_polled'] != sum(d[k] for k in ('poll_ok', 'poll_timeout', 'poll_error', 'poll_stopped')):
        return False
    if d['interval_count'] != max(0, d['poll_ok']-1):
        return False
    if d['interval_short']+d['interval_long'] > d['interval_count'] or d['interval_id_gaps'] > d['interval_count']:
        return False
    if max(d['schedule_late_ge_half_period'], d['slots_with_slow_read']) > d['slots_polled']:
        return False
    if any(d[total] < d[maximum] for total, maximum in (
        ('schedule_late_total_us', 'schedule_late_max_us'),
        ('read_call_total_us', 'read_call_max_us'), ('poll_total_us', 'poll_max_us'),
    )):
        return False
    if d['interval_count'] and d['interval_min_us'] > d['interval_max_us']:
        return False
    for e in events:
        if not isinstance(e, dict) or not _integer(e.get('sample_id'), 0, target_samples-1):
            return False
        if not _integer(e.get('previous_sample_id'), -1, target_samples-1):
            return False
        if e.get('result') not in ('ok', 'timeout', 'stopped', 'error', 'missed_deadline'):
            return False
        if any(not _integer(e.get(k)) for k in EVENT_DURATIONS):
            return False
        if not _integer(e.get('retries'), high=2**32-1) or not _integer(e.get('interval_us'), -2**63, 2**63-1):
            return False
    if summary is not None:
        if any(d[key] != summary[other] for key, other in (
            ('poll_ok', 'acquired'), ('poll_timeout', 'not_ready'),
            ('slots_skipped', 'missed_deadlines'),
        )):
            return False
        if d['poll_error'] > summary['sensor_errors']:
            return False
        if d['slots_polled']-d['poll_stopped']+d['slots_skipped'] != summary['attempted']:
            return False
    return True
