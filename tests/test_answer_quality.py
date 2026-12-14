import json
from pathlib import Path
from types import SimpleNamespace

from docusense.answer import AnswerService, NO_CITED_ANSWER, PROMPT_VERSION, _missing_requirements
from docusense.rag import source_chunks
from docusense.service import SOURCE_TYPES
from docusense.observability import begin_request, end_request


def sources(*names):
    result = []
    for name in names:
        path = Path('tests/fixtures/corpus') / name
        _, chunks = source_chunks(path, name, 'owner', SOURCE_TYPES[path.suffix])
        chunks[0].metadata['revision'] = 'rev'
        result.append(chunks[0])
    return result


def service_with_outputs(documents, outputs):
    calls = []
    responses = iter(outputs)
    def invoke(prompt):
        calls.append(prompt)
        value = next(responses)
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(content=json.dumps(value) if isinstance(value, dict) else value)
    service = AnswerService(SimpleNamespace(search=lambda q: documents), SimpleNamespace(),
                            lambda settings: SimpleNamespace(invoke=invoke))
    return service, calls


def claim(text, *ids):
    return {'text': text, 'sources': list(ids)}


def response(*claims):
    return {'abstain': False, 'claims': list(claims)}


def test_structured_claims_render_two_independent_citations():
    service, calls = service_with_outputs(sources('travel.md', 'security.md'), [response(
        claim('Expense claims must be submitted within 30 days after travel', 1),
        claim('Customer data backups are retained for 35 days', 2))])
    result = service.ask('Compare the travel claim deadline and backup retention.')
    assert result.status == 'answered'
    assert '[1]' in result.text and '[2]' in result.text
    assert [c['source_name'] for c in result.citations] == ['travel.md', 'security.md']
    assert len(calls) == 1 and 'Return only a JSON object' in calls[0]


def test_old_cap_missing_decision_gets_one_repair_using_same_evidence():
    first = response(claim('Domestic hotel reimbursement is capped at $180 per night', 1))
    fixed = response(claim('No, the archived $140 cap is superseded and must not be used for current claims', 1),
                     claim('Domestic hotel reimbursement is capped at $180 per night', 1))
    service, calls = service_with_outputs(sources('travel.md'), [first, fixed])
    state, token = begin_request()
    try:
        result = service.ask('Should I use the archived $140 hotel cap?')
    finally:
        end_request(token)
    assert result.status == 'answered' and result.text.startswith('No,')
    assert '$140' in result.text and '$180' in result.text
    assert len(result.citations) == 1 and len(calls) == 2
    assert state['model_calls'] == 2 and 'model' in state['timings_ms']
    assert 'Missing question parts' in calls[1] and 'Yes or No' in calls[1]
    assert calls[0].split('Excerpts (JSON): ', 1)[1] == calls[1].split('Excerpts (JSON): ', 1)[1]


def test_live_old_cap_decision_repairs_missing_replacement():
    # Captured from both live v5 variants: hotels/capped/used in the excerpt.
    first = response(claim('No, you should not use the archived $140 hotel cap', 1))
    fixed = response(claim('No, the archived $140 cap is superseded and must not be used for current claims', 1),
                     claim('Domestic hotel reimbursement is capped at $180 per night', 1))
    service, calls = service_with_outputs(sources('travel.md'), [first, fixed])
    result = service.ask('Should I use the archived $140 hotel cap?')
    assert result.status == 'answered'
    assert result.text.startswith('No,') and '$140' in result.text and '$180' in result.text
    assert 'superseded' in result.text and result.text.count('[1]') == 2
    assert result.citations[0]['source_name'] == 'travel.md' and len(calls) == 2
    assert 'current replacement cap' in calls[1]


def test_failed_repair_keeps_direct_answer_but_marks_missing_details_partial():
    first = response(claim('No, you should not use the archived $140 hotel cap', 1))
    service, calls = service_with_outputs(sources('travel.md'), [first, RuntimeError('offline')])
    result = service.ask('Should I use the archived $140 hotel cap?')
    assert result.status == 'partial' and result.text.startswith('No,')
    assert len(result.citations) == 1 and len(calls) == 2


def test_inflection_matching_still_rejects_wrong_amount():
    first = response(claim('No, you should not use the archived $190 hotel cap', 1))
    service, calls = service_with_outputs(sources('travel.md'), [first, first])
    result = service.ask('Should I use the archived $190 hotel cap?')
    assert result.status == 'uncited' and result.citations == [] and len(calls) == 2


def test_superseded_policy_paraphrase_from_saved_development_response():
    # The provider returned this exact claim for the nonreserved travel case.
    supported = response(claim('The old 60-day expense deadline is no longer current', 1))
    service, calls = service_with_outputs(sources('travel.md'), [supported, supported])
    result = service.ask('Is the old 60-day expense deadline still current?')
    assert result.status == 'partial'
    assert 'no longer current [1]' in result.text
    assert len(result.citations) == 1 and len(calls) == 2


def test_combined_old_and_current_claim_gets_bounded_separation_feedback():
    path = Path('tests/fixtures/holdout_corpus/operations.txt')
    _, docs = source_chunks(path, path.name, 'owner', SOURCE_TYPES[path.suffix])
    docs[0].metadata['revision'] = 'rev'
    first = response(claim('No, the old 60‑minute first‑call target no longer applies; '
                           'the current target is 15 minutes for FR‑73 freezer alarms', 1))
    fixed = response(claim('No, the old 60-minute first-call target was superseded', 1),
                     claim('Call the on-duty facilities technician within 15 minutes of an FR-73 alert', 1))
    service, calls = service_with_outputs([docs[0]], [first, fixed])
    result = service.ask('Does the old 60-minute first-call target still apply to FR-73 freezer alarms?')
    assert result.status == 'answered'
    assert '60-minute' in result.text and '15 minutes' in result.text
    assert len(calls) == 2 and 'separate short claims' in calls[1]


def test_supported_partial_repair_beats_initially_empty_candidate():
    path = Path('tests/fixtures/holdout_corpus/operations.txt')
    _, docs = source_chunks(path, path.name, 'owner', SOURCE_TYPES[path.suffix])
    docs[0].metadata['revision'] = 'rev'
    first = response(claim('The old 90-minute target no longer applies', 1))
    second = response(claim('The old 60‑minute first‑call target no longer applies to FR‑73 freezer alarms', 1),
                      claim('The current first‑call target for FR‑73 freezer alarms is 15 minutes', 1))
    service, calls = service_with_outputs([docs[0]], [first, second])
    result = service.ask('Does the old 60-minute first-call target still apply to FR-73 freezer alarms?')
    assert result.status == 'partial'
    assert '15 minutes [1]' in result.text and '90-minute' not in result.text
    assert len(result.citations) == 1 and len(calls) == 2


def test_excluding_another_rule_does_not_prove_no_chat_retention():
    from langchain_core.documents import Document
    snippet = ('Calibration certificates are retained for 31 months; the period does not apply '
               'to private chats. The packet rule does not set a retention period for chat transcripts.')
    metadata = {'document_id': 'd', 'revision': 'r', 'chunk_id': 'd:0',
                'source': 'rules.md', 'page': 0}
    unsupported = response(claim('Private chat transcripts are not subject to a retention period', 1))
    service, calls = service_with_outputs([Document(page_content=snippet, metadata=metadata)],
                                          [unsupported, unsupported])
    result = service.ask('Exactly how long are private chat transcripts retained?')
    assert result.status == 'uncited' and result.citations == []
    assert len(calls) == 2 and 'does not prove that no other rule applies' in calls[0]

    explicit = Document(page_content='Private chat transcripts are not subject to any retention period.',
                        metadata=metadata)
    service, _ = service_with_outputs([explicit], [unsupported])
    assert service.ask('Exactly how long are private chat transcripts retained?').status == 'answered'


def test_policy_status_paraphrase_needs_actual_supersession_and_matching_number():
    misleading = response(claim('The old 90-day expense deadline is no longer current', 1))
    service, _ = service_with_outputs(sources('travel.md'), [misleading, misleading])
    assert service.ask('Is the old 90-day expense deadline still current?').status == 'uncited'
    from langchain_core.documents import Document
    doc = Document(page_content='The old 60-day expense deadline is still current.',
                   metadata={'document_id': 'd', 'revision': 'r', 'chunk_id': 'd:0',
                             'source': 'status.md', 'page': 0})
    supported = response(claim('The old 60-day expense deadline is no longer current', 1))
    service, _ = service_with_outputs([doc], [supported, supported])
    assert service.ask('Is the old 60-day expense deadline still current?').status == 'uncited'
    unrelated = Document(page_content=('The 60-day expense deadline is still current. '
                'The archived hotel rule was superseded.'), metadata=doc.metadata)
    service, _ = service_with_outputs([unrelated], [supported, supported])
    assert service.ask('Is the old 60-day expense deadline still current?').status == 'uncited'


def test_old_deadline_repair_includes_current_period():
    first = response(claim('The old 60-day expense deadline is no longer current', 1))
    fixed = response(
        claim('The archived 60-day travel policy was superseded', 1),
        claim('Expense claims must be submitted within 30 days after travel', 1))
    service, calls = service_with_outputs(sources('travel.md'), [first, fixed])
    result = service.ask('Is the old 60-day expense deadline still current?')
    assert result.status == 'answered' and '30 days' in result.text
    assert len(calls) == 2 and 'current replacement period' in calls[1]


def test_failed_old_deadline_repair_keeps_cited_partial_answer():
    first = response(claim('The old 60-day expense deadline is no longer current', 1))
    service, calls = service_with_outputs(sources('travel.md'), [first, RuntimeError('offline')])
    result = service.ask('Is the old 60-day expense deadline still current?')
    assert result.status == 'partial' and 'no longer current' in result.text
    assert len(result.citations) == 1 and len(calls) == 2


def test_old_deadline_repair_ignores_unrelated_period_and_accepts_hyphen():
    question = 'Is the old 60-day expense deadline still current?'
    answer = 'The old 60-day expense deadline is no longer current [1].'
    unrelated = [{'text': ('The archived expense deadline was 60 days. It was superseded. '
                           'Backup snapshots are retained for 35 days.'), 'number': 1}]
    assert _missing_requirements(question, answer, unrelated) == []
    relevant = [{'text': ('Expense claims must be submitted within 30 days after travel. '
                          'The archived policy allowed 60 days. It was superseded.'), 'number': 1}]
    complete = 'The old 60-day expense deadline is no longer current [1]. The current rule is 30-day submission [1].'
    assert _missing_requirements(question, complete, relevant) == []


def test_live_style_prose_is_repaired_into_sourced_claims():
    first = ('No, the archived $140 hotel cap is superseded and must not be used for current claims. '
             'The current policy caps domestic hotels at $180 per night. [1]')
    fixed = response(claim('No, the archived $140 cap is superseded and must not be used for current claims', 1),
                     claim('Domestic hotel reimbursement is capped at $180 per night', 1))
    service, calls = service_with_outputs(sources('travel.md'), [first, fixed])
    result = service.ask('Should I use the archived $140 hotel cap?')
    assert result.status == 'answered' and result.text.startswith('No,')
    assert '$140' in result.text and '$180' in result.text and len(calls) == 2


def test_missing_second_question_part_gets_one_repair():
    first = response(claim('Expense claims must be submitted within 30 days after travel', 1))
    fixed = response(first['claims'][0], claim('Customer data backups are retained for 35 days', 2))
    service, calls = service_with_outputs(sources('travel.md', 'security.md'), [first, fixed])
    result = service.ask('Compare the travel claim deadline and backup retention.')
    assert result.status == 'answered' and '35 days' in result.text
    assert len(calls) == 2 and 'backup retention' in calls[1]


def test_numeric_comparison_repairs_ratio_only_using_existing_citations():
    path = Path('tests/fixtures/corpus/people.csv')
    _, people = source_chunks(path, path.name, 'owner', SOURCE_TYPES[path.suffix])
    for doc in people[:2]:
        doc.metadata['revision'] = 'rev'
    first = response(claim('Ada has twice as many seats as Bo', 1, 2))
    repaired = response(claim('Ada has 20 seats', 1), claim('Bo has 10 seats', 2))
    service, calls = service_with_outputs(people[:2], [first, repaired])
    result = service.ask("Compare Ada's and Bo's seat counts.")
    assert result.status == 'answered' and '20 seats' in result.text and '10 seats' in result.text
    assert len(calls) == 2 and 'actual numeric values' in calls[1]


def test_failed_numeric_comparison_repair_retains_supported_partial_ratio():
    path = Path('tests/fixtures/corpus/people.csv')
    _, people = source_chunks(path, path.name, 'owner', SOURCE_TYPES[path.suffix])
    for doc in people[:2]:
        doc.metadata['revision'] = 'rev'
    first = response(claim('Ada has twice as many seats as Bo', 1, 2))
    service, calls = service_with_outputs(people[:2], [first, RuntimeError('offline')])
    result = service.ask("Compare Ada's and Bo's seat counts.")
    assert result.status == 'partial' and 'twice as many' in result.text
    assert len(result.citations) == 2 and len(calls) == 2


def test_failed_optional_repair_keeps_supported_partial_answer():
    first = response(claim('Domestic hotel reimbursement is capped at $180 per night', 1))
    service, calls = service_with_outputs(sources('travel.md'), [first, RuntimeError('provider secret')])
    result = service.ask('Should I use the archived $140 hotel cap?')
    assert result.status == 'partial' and '$180' in result.text and '$140' not in result.text
    assert len(calls) == 2 and 'secret' not in result.text


def test_invalid_citation_never_displayed_even_if_repair_fails():
    first = response(claim('Domestic hotel reimbursement is capped at $180 per night', 1),
                     claim('The limit is $999', 99))
    service, calls = service_with_outputs(sources('travel.md'), [first, RuntimeError('offline')])
    result = service.ask('What is the current domestic hotel cap?')
    assert result.status == 'partial' and '$180' in result.text
    assert '[99]' not in result.text and '$999' not in result.text
    assert len(result.citations) == 1 and len(calls) == 2


def test_no_valid_claim_after_repair_returns_uncited():
    bad = response(claim('The hotel cap is $999', 99))
    service, calls = service_with_outputs(sources('travel.md'), [bad, bad])
    result = service.ask('What is the hotel cap?')
    assert result.status == 'uncited' and result.text == NO_CITED_ANSWER
    assert result.citations == [] and len(calls) == 2


def test_repaired_answer_is_persisted_through_chat_api(tmp_path, setup_store):
    from test_api_stage1 import stage1_client
    from test_chats import new_chat, send
    output = iter([
        response(claim('Domestic hotel reimbursement is capped at $180 per night', 1)),
        response(claim('No, the archived $140 cap is superseded and must not be used for current claims', 1),
                 claim('Domestic hotel reimbursement is capped at $180 per night', 1)),
    ])
    prompts = []
    def invoke(prompt):
        prompts.append(prompt)
        return SimpleNamespace(content=json.dumps(next(output)))
    client, _, _, auth = stage1_client(tmp_path, setup_store,
        lambda settings: SimpleNamespace(invoke=invoke))
    admin = auth('admin@example.test', 'admin-password-123')
    user = auth('alice@example.test', 'alice-password-123')
    path = Path('tests/fixtures/corpus/travel.md')
    assert client.post('/api/v1/documents', headers=admin,
        files={'file': (path.name, path.read_bytes(), 'text/markdown')}).status_code == 201
    chat_id = new_chat(client, user)
    sent = send(client, user, chat_id, 'Should I use the archived $140 hotel cap?')
    assert sent.status_code == 200, sent.text
    answer = sent.json()
    assert answer['status'] == 'answered' and answer['answer'].startswith('No,')
    assert len(answer['citations']) == 1 and answer['citations'][0]['source_name'] == 'travel.md'
    assert len(prompts) == 2
    saved = client.get(f'/api/v1/chats/{chat_id}/messages', headers=user).json()[1]
    assert saved['content'] == answer['answer'] and saved['answer_status'] == 'answered'
    assert saved['prompt_version'] == PROMPT_VERSION
