from pathlib import Path
from types import SimpleNamespace
import json

from docusense.answer import AnswerService, NO_EVIDENCE, NO_CITED_ANSWER, _supported_sentences
from docusense.rag import source_chunks
from test_api_stage1 import stage1_client


def _upload(client, headers, name, content):
    result = client.post('/api/v1/documents', headers=headers,
                         files={'file': (name, content, 'application/octet-stream')})
    assert result.status_code == 201, result.text
    return result.json()['document']


def test_csv_row_citation_preview_and_retirement(tmp_path, setup_store):
    answers = iter(['Ada owns the east region with 20 seats [1].',
                    'Ada owns 40 seats [1].'])
    client, _, _, auth = stage1_client(tmp_path, setup_store,
        lambda settings: SimpleNamespace(invoke=lambda prompt: SimpleNamespace(content=next(answers))))
    admin = auth('admin@example.test', 'admin-password-123')
    user = auth('alice@example.test', 'alice-password-123')
    document = _upload(client, admin, 'teams.csv', b'name,region,seats\nAda,east,20\nBo,west,10\n')
    assert document['mime_type'] == 'text/csv' and document['chunk_count'] == 2
    result = client.post('/api/v1/ask', headers=user, json={'question': 'Who owns east?'}).json()
    assert result['status'] == 'answered' and result['citations'][0]['locator_type'] == 'row'
    assert result['citations'][0]['page'] == 2
    citation = result['citations'][0]
    preview_url = f"/api/v1/documents/{document['document_id']}/preview"
    params = {'chunk_id': citation['chunk_id'], 'revision': citation['revision']}
    preview = client.get(preview_url, headers=user, params=params)
    assert preview.status_code == 200
    assert preview.json()['excerpt'] == 'name: Ada | region: east | seats: 20'
    assert preview.json()['page'] == 2 and preview.json()['locator_type'] == 'row'
    assert client.get(preview_url, params=params).status_code == 401
    assert client.get(preview_url, headers=user,
                      params=params | {'chunk_id': 'made-up'}).status_code == 404
    unsupported = client.post('/api/v1/ask', headers=user, json={'question': 'How many seats?'}).json()
    assert unsupported['status'] == 'uncited' and unsupported['answer'] == NO_CITED_ANSWER
    assert unsupported['citations'] == []
    assert client.delete(f"/api/v1/documents/{document['document_id']}", headers=admin).status_code == 204
    assert client.get(preview_url, headers=user, params=params).status_code == 404


def test_text_markdown_and_pdf_locators(tmp_path, setup_store):
    client, _, _, auth = stage1_client(tmp_path, setup_store)
    admin = auth('admin@example.test', 'admin-password-123')
    user = auth('bob@example.test', 'bob-password-123')
    for name, data, kind, location in (
        ('notes.txt', b'Overview\n\nPolicy begins on line three.', 'line', 1),
        ('guide.md', b'# Guide\n\nVacation allowance is 20 days.', 'line', 1),
        ('sample.pdf', Path('data/sample.pdf').read_bytes(), 'page', 1),
    ):
        row = _upload(client, admin, name, data)
        hits = client.get('/api/v1/search', headers=user, params={'q': 'policy'}).json()
        hit = next(item for item in hits if item['document_id'] == row['document_id'])
        assert hit['locator_type'] == kind
        preview = client.get(f"/api/v1/documents/{row['document_id']}/preview", headers=user,
            params={'chunk_id': hit['chunk_id'], 'revision': row['active_revision']}).json()
        assert preview['page'] == location
        assert preview['excerpt'] == hit['text'][:1500]
        assert client.post(f"/api/v1/documents/{row['document_id']}/reindex", headers=admin).status_code == 200


def test_structured_input_limits_and_utf8(tmp_path, setup_store):
    client, repo, _, auth = stage1_client(tmp_path, setup_store)
    admin = auth('admin@example.test', 'admin-password-123')
    for name, data in (
        ('binary.txt', b'hello\x00secret'), ('encoded.md', b'\xff\xfe'),
        ('wide.csv', b'a,b\none,two,three\n'),
        ('oversized.csv', b'x\n' + b'a' * (2 * 1024 * 1024)),
    ):
        result = client.post('/api/v1/documents', headers=admin,
                             files={'file': (name, data, 'application/octet-stream')})
        assert result.status_code in (400, 413), result.text
    assert repo.documents() == []
    assert client.post('/api/v1/documents', headers=auth('bob@example.test', 'bob-password-123'),
        files={'file': ('safe.txt', b'secret', 'text/plain')}).status_code == 403


def test_each_sentence_requires_real_support_and_missing_evidence_abstains():
    from langchain_core.documents import Document
    evidence = [Document(page_content='Full-time employees receive 20 days of paid annual leave. '
                       'Sick leave is capped at 10 days per calendar year.',
                       metadata={'document_id': 'd', 'revision': 'r', 'chunk_id': 'd:000000',
                                 'source': 'policy.pdf', 'page': 0})]
    class Docs:
        def search(self, query):
            return evidence if query != 'nothing' else []
    outputs = iter([
        'Full-time employees receive 20 days of paid annual leave [1]. Sick leave is capped at 10 days [1].',
        'Full-time employees receive 20 days of paid annual leave [1]. The company offers 80 days of travel leave [1].',
        'Full-time employees receive 20 days of paid annual leave [99].',
        'Full-time employees receive 20 days of paid annual leave [1]. Uncited claim.',
    ])
    service = AnswerService(Docs(), SimpleNamespace(),
        lambda settings: SimpleNamespace(invoke=lambda prompt: SimpleNamespace(content=next(outputs))))
    assert service.ask('Leave?').status == 'answered'
    partially_supported = service.ask('Leave?')
    assert partially_supported.status == 'partial'
    assert '80 days' not in partially_supported.text
    assert partially_supported.citations[0]['number'] == 1
    rejected = service.ask('Leave?')
    assert rejected.status == 'uncited' and rejected.citations == []
    partially_cited = service.ask('Leave?')
    assert partially_cited.status == 'partial'
    assert 'Uncited claim' not in partially_cited.text
    assert service.ask('nothing').text == NO_EVIDENCE


def test_csv_multiline_quoted_row_has_starting_physical_line(tmp_path):
    file = tmp_path / 'example.csv'
    file.write_bytes(b'name,notes\nAda,"first\nsecond"\nBo,third\n')
    _, chunks = source_chunks(file, 'example.csv', 'owner', 'text/csv')
    assert [c.metadata['page'] + 1 for c in chunks] == [2, 4]


def test_reviewed_claim_examples():
    cases = json.loads(Path('tests/fixtures/stage3_grounding_cases.json').read_text())['cases']
    for case in cases:
        assert _supported_sentences(case['answer'], [{'text': case['excerpt']}]) is case['supported'], case['id']


def test_live_style_uncited_sentences_are_omitted_but_cited_facts_survive():
    corpus = []
    for name in ('travel.md', 'security.md'):
        path = Path('tests/fixtures/corpus') / name
        from docusense.service import SOURCE_TYPES
        _, chunks = source_chunks(path, name, 'owner', SOURCE_TYPES[path.suffix])
        chunks[0].metadata['revision'] = 'current'
        corpus.append(chunks[0])
    outputs = iter([
        'No, the archived $140 hotel cap is superseded and must not be used for current claims. '
        'The current policy caps domestic hotels at $180 per night. [1]',
        'Travel expense claims must be submitted within 30 days after travel. [1]  \n'
        'Customer data backups are retained for 35 days. [2]  \n'
        'Thus, the backup retention period is five days longer than the travel claim deadline. [1][2]',
        'Travel claims must be submitted within 30 days after travel [1]. '
        'Customer data backups are retained for 35 days [2]. Invented 90-day rule [99].',
    ])
    service = AnswerService(SimpleNamespace(search=lambda question: corpus), SimpleNamespace(),
        lambda settings: SimpleNamespace(invoke=lambda prompt: SimpleNamespace(content=next(outputs))))
    first = service.ask('Cap?')
    assert first.status == 'partial' and '$180' in first.text and '$140' not in first.text
    assert [c['source_name'] for c in first.citations] == ['travel.md']
    second = service.ask('Compare?')
    assert second.status == 'partial' and '30 days' in second.text and '35 days' in second.text
    assert 'five days longer' not in second.text
    assert [c['source_name'] for c in second.citations] == ['travel.md', 'security.md']
    third = service.ask('Compare?')
    assert third.status == 'partial' and '90-day' not in third.text and '[99]' not in third.text
