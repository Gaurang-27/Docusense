"""Shared-collection workflow, independent of the HTTP framework and provider SDKs."""
from functools import cached_property
from pathlib import Path

from .config import DocuSenseError
from .document_manager import connect_document_manager
from .rag import digest, source_chunks, TEXT_LIMIT
from .rag import configured_retriever
from .observability import retrieval_mode, timed
from .repository import COLLECTION_OWNER

MAX_PDF_BYTES = 25 * 1024 * 1024
SOURCE_TYPES = {'.pdf': 'application/pdf', '.txt': 'text/plain',
                '.md': 'text/markdown', '.csv': 'text/csv'}


class DocumentService:
    def __init__(self, repository, settings, store_factory=connect_document_manager, *, collection_owner=COLLECTION_OWNER):
        self.repository, self.settings, self.store_factory = repository, settings, store_factory
        self.collection_owner = collection_owner

    @cached_property
    def store(self):
        with timed('store_init'):
            return self.store_factory(self.settings, self.collection_owner)

    def ingest_pdf(self, content: bytes, filename: str, user_id: str):
        return self.ingest(content, filename, user_id)

    def ingest(self, content: bytes, filename: str, user_id: str):
        source_name = Path(filename).name
        mime_type = SOURCE_TYPES.get(Path(source_name).suffix.lower())
        if not mime_type or source_name in ('.', '..') or len(source_name) > 255:
            raise ValueError('Upload a PDF, TXT, MD or CSV with a valid filename.')
        limit = MAX_PDF_BYTES if mime_type == 'application/pdf' else TEXT_LIMIT
        if len(content) > limit:
            raise ValueError('Document exceeds the upload size limit.')
        if mime_type == 'application/pdf' and not content.startswith(b'%PDF-'):
            raise ValueError('Invalid PDF file header.')
        if mime_type != 'application/pdf':
            if b'\x00' in content:
                raise ValueError('Invalid text document.')
            try:
                content.decode('utf-8-sig')
            except UnicodeDecodeError:
                raise ValueError('Text documents must use UTF-8 encoding.') from None
        doc_id = digest(content)
        existing = self.repository.document(doc_id)
        if existing and existing['status'] == 'active':
            published = self.store.manifest.documents(self.collection_owner)
            if any(r['document_id'] == doc_id and r['revision'] == existing['active_revision'] for r in published):
                return existing, True
        destination = self.settings.state_dir / 'uploads' / self.collection_owner
        path = destination / f'{doc_id}{Path(source_name).suffix.lower()}'
        try:
            destination.mkdir(parents=True, exist_ok=True, mode=0o700)
            if not path.exists():
                path.write_bytes(content)
                path.chmod(0o600)
        except OSError:
            raise DocuSenseError('Cannot save the document. Check local storage permissions.') from None
        self.repository.pending_document(doc_id, doc_id, source_name, str(path), user_id, mime_type)
        try:
            with timed('ingestion'):
                result = self.store.ingest_source(path, source_name, mime_type, reindex=bool(existing))
                published = next(r for r in self.store.manifest.documents(self.collection_owner)
                                 if r['document_id'] == doc_id)
                self.repository.activate_document(doc_id, published['revision'], result.chunk_count)
        except Exception:
            if not existing or existing['status'] != 'active':
                self.repository.status_document(doc_id, 'failed')
            raise
        return self.repository.document(doc_id), result.duplicate

    def reindex(self, document_id):
        row = self.repository.document(document_id)
        if not row or row['status'] != 'active':
            raise KeyError(document_id)
        path = Path(row['stored_path'])
        with timed('ingestion'):
            result = self.store.ingest_source(path, row['source_name'], row['mime_type'], reindex=True)
            published = next(r for r in self.store.manifest.documents(self.collection_owner)
                             if r['document_id'] == document_id)
            self.repository.activate_document(document_id, published['revision'], result.chunk_count)
        return self.repository.document(document_id)

    def delete(self, document_id):
        row = self.repository.document(document_id)
        if not row or row['status'] not in ('active', 'delete_pending'):
            raise KeyError(document_id)
        self.repository.status_document(document_id, 'delete_pending')
        with timed('delete'):
            self.store.delete_document(document_id)
        self.repository.status_document(document_id, 'deleted')

    def search(self, question: str):
        with timed('retrieval'):
            allowed = self.repository.allowed_revisions()
            if not allowed:
                retrieval_mode('empty')
                return []
            if self.settings.rerank_enabled:
                # The same revision allowlist is enforced before ranking.
                retriever = configured_retriever(self.store, self.settings)
                docs = self.store.retrieve(question, top_k=self.settings.candidate_k,
                                           allowed_revisions=allowed)
                return retriever.rank(question, docs)
            docs = self.store.retrieve(question, top_k=self.settings.top_k,
                                       allowed_revisions=allowed)
            retrieval_mode('vector' if docs else 'empty')
            return docs

    def preview(self, document_id: str, chunk_id: str, revision: str):
        row = self.repository.document(document_id)
        if not row or row['status'] != 'active' or row['active_revision'] != revision:
            raise KeyError(document_id)
        published = self.store.manifest.documents(self.collection_owner)
        if not any(r['document_id'] == document_id and r['revision'] == revision for r in published):
            raise KeyError(document_id)
        parsed_id, chunks = source_chunks(Path(row['stored_path']), row['source_name'],
                                          self.collection_owner, row['mime_type'])
        if parsed_id != document_id:
            raise DocuSenseError('Stored document does not match its published version.')
        chunk = next((c for c in chunks if c.metadata['chunk_id'] == chunk_id), None)
        if chunk is None:
            raise KeyError(chunk_id)
        return {'document_id': document_id, 'revision': revision,
                'chunk_id': chunk_id, 'source_name': row['source_name'],
                'page': chunk.metadata['page'] + 1,
                'locator_type': chunk.metadata['locator_type'],
                'excerpt': chunk.page_content[:1500]}


def public_document(row):
    return {key: row[key] for key in ('document_id', 'source_name', 'mime_type', 'status',
                                      'active_revision', 'chunk_count', 'created_at', 'updated_at')}
