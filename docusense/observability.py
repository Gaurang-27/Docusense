"""Request-scoped, content-free telemetry for the local API."""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import json
import logging
import time
from uuid import uuid4


LOGGER = logging.getLogger('docusense.events')
_CURRENT = ContextVar('docusense_request_telemetry', default=None)
_STAGES = frozenset({'store_init', 'ingestion', 'parse', 'embed_documents', 'upsert', 'verify',
                     'delete', 'retrieval', 'embed_query', 'vector_search',
                     'rerank', 'model', 'persistence'})
_OUTCOMES = frozenset({'answered', 'partial', 'uncited', 'no_evidence'})
_MODES = frozenset({'vector', 'reranked', 'empty', 'fallback:model_unavailable',
                    'fallback:api_or_response_error'})


def configure_logging():
    if not LOGGER.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter('%(message)s'))
        LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False


def begin_request():
    state = {'request_id': str(uuid4()), 'timings_ms': {}, 'failed_stages': []}
    token = _CURRENT.set(state)
    return state, token


def end_request(token):
    _CURRENT.reset(token)


@contextmanager
def timed(stage):
    if stage not in _STAGES:
        raise ValueError('Unknown telemetry stage.')
    start = time.perf_counter()
    try:
        yield
    except Exception:
        state = _CURRENT.get()
        if state is not None and stage not in state['failed_stages']:
            state['failed_stages'].append(stage)
        raise
    finally:
        state = _CURRENT.get()
        if state is not None:
            durations = state['timings_ms']
            durations[stage] = round(durations.get(stage, 0) +
                                     (time.perf_counter() - start) * 1000, 2)


def answer_outcome(value):
    state = _CURRENT.get()
    if state is not None and value in _OUTCOMES:
        state['answer_status'] = value


def model_call():
    state = _CURRENT.get()
    if state is not None:
        state['model_calls'] = state.get('model_calls', 0) + 1


def _error_kind(error):
    """Classify by exception type/status alone, never its message or body."""
    status = getattr(error, 'status_code', None)
    if type(status) is not int:
        status = getattr(error, 'code', None)
    if type(status) is not int:
        status = None
    name = type(error).__name__.lower()
    if status == 429 or any(term in name for term in ('ratelimit', 'resourceexhausted', 'toomanyrequests')):
        kind = 'rate_limit'
    elif status in (401, 403):
        kind = 'access_denied'
    elif status == 400:
        kind = 'invalid_request'
    elif status == 404:
        kind = 'model_unavailable'
    elif 'timeout' in name:
        kind = 'timeout'
    elif 'connection' in name:
        kind = 'connection'
    elif (isinstance(status, int) and 500 <= status <= 599) or 'serviceunavailable' in name:
        kind = 'provider_error'
    else:
        kind = 'unknown'
    return kind


def model_error(error):
    state = _CURRENT.get()
    if state is not None:
        state['model_error_kind'] = _error_kind(error)


def retrieval_error(error):
    state = _CURRENT.get()
    if state is not None:
        state['retrieval_error_kind'] = _error_kind(error)


def retrieval_mode(value):
    state = _CURRENT.get()
    if state is not None and value in _MODES:
        state['retrieval_mode'] = value


def log_request(state, *, method, route, status_code, duration_ms):
    # Callers pass only the registered route template, never the request URL,
    # query, headers, body, exception or document-derived source names.
    event = {'event': 'http_request', 'timestamp': datetime.now(timezone.utc).isoformat(),
             'request_id': state['request_id'],
             'method': method, 'route': route, 'status_code': status_code,
             'duration_ms': round(duration_ms, 2), 'timings_ms': state['timings_ms'],
             'failed_stages': state['failed_stages']}
    for key in ('answer_status', 'retrieval_mode', 'model_calls', 'model_error_kind',
                'retrieval_error_kind'):
        if key in state:
            event[key] = state[key]
    LOGGER.info(json.dumps(event, separators=(',', ':'), sort_keys=True))
    return event
