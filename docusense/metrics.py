"""Bounded, content-free request metrics for the one-instance admin dashboard."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import json
from math import ceil


ANSWER_ROUTES = frozenset(('/api/v1/ask', '/api/v1/chats/{chat_id}/messages'))
STAGES = frozenset(('store_init', 'ingestion', 'parse', 'embed_documents', 'upsert',
                    'verify', 'delete', 'retrieval', 'embed_query', 'vector_search',
                    'rerank', 'model', 'persistence'))
RETENTION_DAYS = 30
MAX_EVENTS = 20_000


def percentile(values, percent):
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[max(0, ceil(percent / 100 * len(ordered)) - 1)], 2)


def is_answer_request(row):
    # The chat messages route also serves GET history and must not skew answer latency.
    return row['method'] == 'POST' and row['route'] in ANSWER_ROUTES


class MetricsStore:
    def __init__(self, repository):
        self.repository = repository

    def record(self, event):
        # Only registered API route templates; never persist raw URLs or bodies.
        route = event['route']
        if not route.startswith('/api/v1/') or route.startswith('/api/v1/observability'):
            return
        values = (event['timestamp'], event['request_id'], event['method'], route,
                  event['status_code'], event['duration_ms'],
                  json.dumps({k: v for k, v in event['timings_ms'].items() if k in STAGES}),
                  json.dumps([s for s in event['failed_stages'] if s in STAGES]),
                  event.get('answer_status'), event.get('retrieval_mode'),
                  event.get('model_calls'), event.get('model_error_kind'),
                  event.get('retrieval_error_kind'))
        with self.repository.connect() as db:
            db.execute('''INSERT INTO request_metrics
                (timestamp, request_id, method, route, status_code, duration_ms,
                 timings_ms, failed_stages, answer_status, retrieval_mode, model_calls,
                 model_error_kind, retrieval_error_kind)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''', values)
            # Prune periodically so normal requests do one bounded write.
            if db.execute('SELECT last_insert_rowid()').fetchone()[0] % 100 == 0:
                cutoff = (datetime.now(timezone.utc) - timedelta(days=RETENTION_DAYS)).isoformat()
                db.execute('DELETE FROM request_metrics WHERE timestamp < ?', (cutoff,))
                db.execute('''DELETE FROM request_metrics WHERE id NOT IN
                              (SELECT id FROM request_metrics ORDER BY id DESC LIMIT ?)''', (MAX_EVENTS,))

    def summary(self, days=7, now=None):
        if days not in (1, 7, 30):
            raise ValueError('Metrics window must be 1, 7 or 30 days.')
        now = now or datetime.now(timezone.utc)
        cutoff = (now - timedelta(days=days)).isoformat()
        with self.repository.connect() as db:
            records = db.execute('''SELECT timestamp, request_id, method, route, status_code,
                duration_ms, timings_ms, failed_stages, answer_status, retrieval_mode,
                model_calls, model_error_kind, retrieval_error_kind
                FROM request_metrics WHERE timestamp >= ? ORDER BY id DESC LIMIT ?''',
                (cutoff, MAX_EVENTS)).fetchall()
        rows = [dict(r) for r in records]
        answers = [r for r in rows if is_answer_request(r)]
        stage_values = defaultdict(list)
        route_values = defaultdict(list)
        bucket = defaultdict(lambda: {'requests': 0, 'errors': 0, 'answers': 0})
        for row in rows:
            route_values[row['route']].append(row)
            stamp = row['timestamp'][:13] if days == 1 else row['timestamp'][:10]
            bucket[stamp]['requests'] += 1
            bucket[stamp]['errors'] += int(row['status_code'] >= 500)
            bucket[stamp]['answers'] += int(is_answer_request(row))
            for stage, value in json.loads(row['timings_ms']).items():
                if stage in STAGES and isinstance(value, (float, int)):
                    stage_values[stage].append(value)
        routes = [{'route': route, 'requests': len(items),
                   'errors_5xx': sum(r['status_code'] >= 500 for r in items),
                   'p95_ms': percentile([r['duration_ms'] for r in items], 95)}
                  for route, items in route_values.items()]
        stages = [{'stage': stage, 'samples': len(values),
                   'mean_ms': round(sum(values) / len(values), 2),
                   'p95_ms': percentile(values, 95)}
                  for stage, values in stage_values.items()]
        return {
            'window_days': days, 'retention_days': RETENTION_DAYS,
            'requests': len(rows), 'errors_4xx': sum(400 <= r['status_code'] < 500 for r in rows),
            'errors_5xx': sum(r['status_code'] >= 500 for r in rows),
            'answer_requests': len(answers),
            'answer_p50_ms': percentile([r['duration_ms'] for r in answers], 50),
            'answer_p95_ms': percentile([r['duration_ms'] for r in answers], 95),
            'model_calls': sum(r['model_calls'] or 0 for r in rows),
            'answer_outcomes': dict(Counter(r['answer_status'] for r in answers if r['answer_status'])),
            'retrieval_modes': dict(Counter(r['retrieval_mode'] for r in rows if r['retrieval_mode'])),
            'model_errors': dict(Counter(r['model_error_kind'] for r in rows if r['model_error_kind'])),
            'retrieval_errors': dict(Counter(r['retrieval_error_kind'] for r in rows if r['retrieval_error_kind'])),
            'routes': sorted(routes, key=lambda r: -r['requests']),
            'stages': sorted(stages, key=lambda s: -s['mean_ms']),
            'trend': [{'period': stamp, **bucket[stamp]} for stamp in sorted(bucket)],
            'recent': [{k: r[k] for k in ('timestamp', 'request_id', 'method', 'route',
                                          'status_code', 'duration_ms', 'answer_status',
                                          'retrieval_mode', 'model_calls', 'model_error_kind',
                                          'retrieval_error_kind')}
                       | {'timings_ms': json.loads(r['timings_ms']),
                          'failed_stages': json.loads(r['failed_stages'])}
                       for r in rows[:30]],
        }
