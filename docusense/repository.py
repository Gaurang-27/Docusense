"""Single-instance SQLite state. The vector manifest remains the publication ledger."""
from contextlib import contextmanager, closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import uuid

COLLECTION_ID = 'shared'
COLLECTION_OWNER = 'collection-shared-v1'
MIGRATIONS = Path(__file__).with_name('migrations')


def now():
    return datetime.now(timezone.utc).isoformat()


class Repository:
    def __init__(self, path: Path, *, collection_owner=COLLECTION_OWNER):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self.connect() as db:
            version = db.execute('PRAGMA user_version').fetchone()[0]
            for migration in sorted(MIGRATIONS.glob('*.sql')):
                number = int(migration.name.split('_', 1)[0])
                if number > version:
                    db.executescript(migration.read_text())
                    db.execute(f'PRAGMA user_version={number}')
            db.execute('INSERT OR IGNORE INTO collections VALUES (?, ?, ?, ?)',
                       (COLLECTION_ID, 'Shared knowledge', collection_owner, now()))
        self.path.chmod(0o600)

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA foreign_keys=ON')
            with db:
                yield db

    def create_user(self, email, password_hash, role):
        if role not in ('admin', 'user'):
            raise ValueError('Invalid role')
        email = email.lower().strip()
        if len(email) > 254 or '@' not in email or any(c.isspace() for c in email):
            raise ValueError('Invalid email')
        user_id = uuid.uuid4().hex
        with self.connect() as db:
            db.execute('INSERT INTO users VALUES (?, ?, ?, ?, 1, ?)',
                       (user_id, email, password_hash, role, now()))
        return self.user_by_id(user_id)

    def user_by_email(self, email):
        with self.connect() as db:
            row = db.execute('SELECT * FROM users WHERE email=?', (email.lower().strip(),)).fetchone()
        return dict(row) if row else None

    def user_by_id(self, user_id):
        with self.connect() as db:
            row = db.execute('SELECT * FROM users WHERE id=?', (user_id,)).fetchone()
        return dict(row) if row else None

    def document(self, document_id):
        with self.connect() as db:
            row = db.execute('SELECT * FROM documents WHERE collection_id=? AND document_id=?',
                             (COLLECTION_ID, document_id)).fetchone()
        return dict(row) if row else None

    def documents(self, *, active_only=True):
        with self.connect() as db:
            rows = db.execute('SELECT * FROM documents WHERE collection_id=?' +
                              (" AND status='active'" if active_only else '') +
                              ' ORDER BY created_at DESC', (COLLECTION_ID,)).fetchall()
        return [dict(row) for row in rows]

    def pending_document(self, document_id, sha256, source_name, stored_path, uploaded_by,
                         mime_type='application/pdf'):
        existing = self.document(document_id)
        if existing and existing['status'] == 'active':
            return existing
        stamp = now()
        with self.connect() as db:
            db.execute('''INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, 'pending', NULL, 0, ?, ?, ?)
                ON CONFLICT(collection_id, document_id) DO UPDATE SET
                    source_name=excluded.source_name, stored_path=excluded.stored_path,
                    mime_type=excluded.mime_type,
                    status='pending', updated_at=excluded.updated_at''',
                (COLLECTION_ID, document_id, sha256, source_name, mime_type, stored_path,
                 uploaded_by, stamp, stamp))
        return self.document(document_id)

    def activate_document(self, document_id, revision, count):
        with self.connect() as db:
            db.execute("UPDATE documents SET status='active', active_revision=?, chunk_count=?, updated_at=? "
                       'WHERE collection_id=? AND document_id=?',
                       (revision, count, now(), COLLECTION_ID, document_id))

    def status_document(self, document_id, status):
        if status not in ('failed', 'delete_pending', 'deleted'):
            raise ValueError('Invalid status')
        with self.connect() as db:
            db.execute('UPDATE documents SET status=?, updated_at=? WHERE collection_id=? AND document_id=?',
                       (status, now(), COLLECTION_ID, document_id))

    def allowed_revisions(self):
        return {(row['document_id'], row['active_revision']) for row in self.documents()
                if row['active_revision']}

    def create_chat(self, user_id, title='New chat'):
        chat_id = uuid.uuid4().hex
        stamp = now()
        with self.connect() as db:
            db.execute('INSERT INTO chats VALUES (?, ?, ?, ?, ?, NULL)',
                       (chat_id, user_id, title, stamp, stamp))
        return self.chat(chat_id, user_id)

    def chats(self, user_id):
        with self.connect() as db:
            rows = db.execute('SELECT * FROM chats WHERE user_id=? AND deleted_at IS NULL '
                              'ORDER BY updated_at DESC, rowid DESC', (user_id,)).fetchall()
        return [dict(row) for row in rows]

    def chat(self, chat_id, user_id):
        with self.connect() as db:
            row = db.execute('SELECT * FROM chats WHERE id=? AND user_id=? AND deleted_at IS NULL',
                             (chat_id, user_id)).fetchone()
        return dict(row) if row else None

    def rename_chat(self, chat_id, user_id, title):
        with self.connect() as db:
            changed = db.execute('UPDATE chats SET title=?, updated_at=? '
                                 'WHERE id=? AND user_id=? AND deleted_at IS NULL',
                                 (title, now(), chat_id, user_id)).rowcount
        return self.chat(chat_id, user_id) if changed else None

    def delete_chat(self, chat_id, user_id):
        stamp = now()
        with self.connect() as db:
            changed = db.execute('UPDATE chats SET deleted_at=?, updated_at=? '
                                 'WHERE id=? AND user_id=? AND deleted_at IS NULL',
                                 (stamp, stamp, chat_id, user_id)).rowcount
        return bool(changed)

    def recent_turns(self, chat_id, user_id, limit=5):
        if not self.chat(chat_id, user_id):
            return None
        with self.connect() as db:
            rows = db.execute('''SELECT question.content AS question, answer.content AS answer
                FROM messages AS answer JOIN messages AS question ON answer.reply_to=question.id
                WHERE answer.chat_id=? AND answer.role='assistant'
                ORDER BY answer.rowid DESC LIMIT ?''', (chat_id, limit)).fetchall()
        return [dict(row) for row in reversed(rows)]

    def _citations(self, db, message_id):
        rows = db.execute('''SELECT c.ordinal AS number, c.document_id, c.revision, c.chunk_id,
                c.source_name, c.page, c.locator_type, c.quoted_snippet AS snippet,
                CASE WHEN d.status='active' AND d.active_revision=c.revision THEN 1 ELSE 0 END AS current
            FROM citations c LEFT JOIN documents d ON d.collection_id=? AND d.document_id=c.document_id
            WHERE c.message_id=? ORDER BY c.ordinal''', (COLLECTION_ID, message_id)).fetchall()
        return [dict(row) | {'current': bool(row['current'])} for row in rows]

    def messages(self, chat_id, user_id, *, limit=50, offset=0):
        if not self.chat(chat_id, user_id):
            return None
        with self.connect() as db:
            rows = db.execute('''SELECT * FROM (
                SELECT rowid AS sort_order, * FROM messages WHERE chat_id=?
                ORDER BY rowid DESC LIMIT ? OFFSET ?
                ) ORDER BY sort_order ASC''', (chat_id, limit, offset)).fetchall()
            result = []
            for row in rows:
                message = dict(row)
                del message['sort_order']
                result.append(message | {'citations': self._citations(db, row['id'])})
            return result

    def exchange_by_request(self, chat_id, user_id, request_id):
        if not self.chat(chat_id, user_id):
            return None
        with self.connect() as db:
            question = db.execute('SELECT * FROM messages WHERE chat_id=? AND role=\'user\' AND request_id=?',
                                  (chat_id, request_id)).fetchone()
            if not question:
                return None
            answer = db.execute('SELECT * FROM messages WHERE reply_to=? AND role=\'assistant\'',
                                (question['id'],)).fetchone()
            if not answer:
                return None
            return {'request_id': request_id, 'user_message': dict(question) | {'citations': []},
                    'assistant_message': dict(answer) | {'citations': self._citations(db, answer['id'])}}

    def save_exchange(self, chat_id, user_id, request_id, question, answer, model, latency_ms):
        """Commit both messages, citations and chat timestamp together."""
        stamp = now()
        user_message_id, assistant_message_id = uuid.uuid4().hex, uuid.uuid4().hex
        with self.connect() as db:
            chat = db.execute('SELECT * FROM chats WHERE id=? AND user_id=? AND deleted_at IS NULL',
                              (chat_id, user_id)).fetchone()
            if not chat:
                raise KeyError(chat_id)
            first_message = not db.execute('SELECT 1 FROM messages WHERE chat_id=? LIMIT 1', (chat_id,)).fetchone()
            db.execute('INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                       (user_message_id, chat_id, 'user', question, stamp, None, None, None, None,
                        None, request_id, None))
            db.execute('INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                       (assistant_message_id, chat_id, 'assistant', answer.text, stamp,
                        answer.prompt_version, 'empty' if answer.status == 'no_evidence' else 'vector',
                        answer.status, model, latency_ms, None, user_message_id))
            for citation in answer.citations:
                db.execute('''INSERT INTO citations
                    (id, message_id, document_id, revision, chunk_id, source_name, page,
                     quoted_snippet, ordinal, locator_type) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                           (uuid.uuid4().hex, assistant_message_id, citation['document_id'],
                            citation.get('revision'), citation['chunk_id'], citation['source_name'],
                            citation['page'], citation['snippet'], citation['number'],
                            citation.get('locator_type', 'page')))
            title = ' '.join(question.split())[:60] if first_message and chat['title'] == 'New chat' else chat['title']
            db.execute('UPDATE chats SET title=?, updated_at=? WHERE id=?', (title, stamp, chat_id))
        return self.exchange_by_request(chat_id, user_id, request_id)
