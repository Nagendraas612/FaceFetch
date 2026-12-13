"""
encryption.py
Application-level encryption for biometric data and Google refresh tokens.

Face encodings and refresh tokens are encrypted with Fernet (AES-128-CBC +
HMAC) before they are stored in MongoDB or the local JSON fallback, so a
database leak does not expose usable biometric data or account tokens.

Set ENCRYPTION_KEY in the environment (generate one with:
    python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
).
In production the key is required. In development a temporary key is
generated if none is set, which means stored data cannot be read after a
restart until a real key is configured.

WARNING: losing ENCRYPTION_KEY makes stored Face DNA and refresh tokens
unreadable. Back it up somewhere safe, outside the repository.

Values written before encryption existed (plain lists / plain strings) are
still readable: the decrypt helpers pass them through unchanged, and
database.migrate_plain_data() rewrites them in encrypted form.
"""

import json
import logging
import os

from cryptography.fernet import Fernet, InvalidToken
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
IS_PRODUCTION = ENVIRONMENT.lower() in ("production", "prod")

_PREFIX = "enc:v1:"

_key = os.getenv("ENCRYPTION_KEY", "")
if not _key:
    if IS_PRODUCTION:
        raise EnvironmentError(
            "ENCRYPTION_KEY must be set in production. Generate one with: "
            'python -c "from cryptography.fernet import Fernet; '
            'print(Fernet.generate_key().decode())"'
        )
    _key = Fernet.generate_key().decode()
    logger.warning(
        "No ENCRYPTION_KEY set - using a temporary key. Stored Face DNA and "
        "tokens will be unreadable after a restart. Set ENCRYPTION_KEY in .env."
    )

try:
    _fernet = Fernet(_key.encode())
except Exception as exc:
    raise EnvironmentError(
        "ENCRYPTION_KEY is not a valid Fernet key. Generate one with: "
        'python -c "from cryptography.fernet import Fernet; '
        'print(Fernet.generate_key().decode())"'
    ) from exc


def is_encrypted(value) -> bool:
    """True if the stored value is in encrypted (enc:v1:...) form."""
    return isinstance(value, str) and value.startswith(_PREFIX)


def encrypt_text(plain: str) -> str:
    """Encrypt a string for storage. Already-encrypted values pass through."""
    if plain is None:
        return None
    if is_encrypted(plain):
        return plain
    token = _fernet.encrypt(plain.encode()).decode()
    return _PREFIX + token


def decrypt_text(value):
    """
    Decrypt a stored string. Plain (pre-encryption) values are returned
    unchanged so old records keep working until they are migrated.
    """
    if value is None or not is_encrypted(value):
        return value
    try:
        return _fernet.decrypt(value[len(_PREFIX):].encode()).decode()
    except InvalidToken:
        logger.error(
            "Could not decrypt a stored value - ENCRYPTION_KEY may have changed."
        )
        return None


def encrypt_json(data) -> str:
    """Encrypt any JSON-serialisable value (e.g. a face encoding) for storage."""
    return encrypt_text(json.dumps(data))


def decrypt_json(value):
    """
    Decrypt a stored JSON value. Old plain values (list/dict already parsed
    by MongoDB or the JSON fallback) are returned unchanged.
    """
    if value is None or isinstance(value, (list, dict)):
        return value
    plain = decrypt_text(value)
    if plain is None:
        return None
    try:
        return json.loads(plain)
    except (json.JSONDecodeError, TypeError):
        logger.error("Stored encrypted value did not contain valid JSON.")
        return None
