"""Local identities with Argon2id hashes and short-lived Fernet bearer tokens."""
import json
import os
from pathlib import Path

from cryptography.exceptions import InvalidKey
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives.kdf.argon2 import Argon2id

TOKEN_TTL_SECONDS = 8 * 60 * 60


def hash_password(password: str) -> str:
    if not 12 <= len(password) <= 1024:
        raise ValueError('Password must be between 12 and 1024 characters.')
    return Argon2id(salt=os.urandom(16), length=32, iterations=3, lanes=4,
                    memory_cost=64 * 1024).derive_phc_encoded(password.encode())


def verify_password(password: str, encoded: str) -> bool:
    try:
        Argon2id.verify_phc_encoded(password.encode(), encoded)
        return True
    except (InvalidKey, ValueError):
        return False


class TokenSigner:
    def __init__(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            with open(path, 'xb') as file:
                os.chmod(path, 0o600)
                file.write(Fernet.generate_key())
        except FileExistsError:
            pass
        if path.stat().st_mode & 0o077:
            raise ValueError('Token key permissions must be private.')
        self.fernet = Fernet(path.read_bytes())

    def issue(self, user_id: str) -> str:
        return self.fernet.encrypt(json.dumps({'sub': user_id}, separators=(',', ':')).encode()).decode()

    def subject(self, token: str) -> str | None:
        try:
            data = json.loads(self.fernet.decrypt(token.encode(), ttl=TOKEN_TTL_SECONDS))
            return data['sub'] if isinstance(data['sub'], str) else None
        except (InvalidToken, ValueError, KeyError, TypeError):
            return None
