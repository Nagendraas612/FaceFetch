"""Test setup: stub face_recognition (dlib) so tests run fast anywhere."""
import os
import sys
import types

import numpy as np
import pytest

# Deterministic test environment, set before app modules are imported.
os.environ.setdefault("ENVIRONMENT", "development")
os.environ.setdefault("SESSION_SECRET", "test-session-secret")
os.environ.setdefault(
    "ENCRYPTION_KEY", "dGVzdC1rZXktdGVzdC1rZXktdGVzdC1rZXktdGVzdCE="
)
# The key above must be a valid Fernet key; replace with a generated one
# if it is not, keeping tests self-contained.
try:
    from cryptography.fernet import Fernet

    Fernet(os.environ["ENCRYPTION_KEY"].encode())
except Exception:
    os.environ["ENCRYPTION_KEY"] = Fernet.generate_key().decode()

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# --- face_recognition stub -------------------------------------------------
_stub = types.ModuleType("face_recognition")


def _face_distance(known_encodings, candidate):
    return np.array(
        [float(np.linalg.norm(np.array(k) - np.array(candidate))) for k in known_encodings]
    )


_stub.face_distance = _face_distance
_stub.face_locations = lambda *a, **k: []
_stub.face_encodings = lambda *a, **k: []
sys.modules.setdefault("face_recognition", _stub)


@pytest.fixture
def local_db(tmp_path, monkeypatch):
    """Point the local JSON fallback at a temp file; Mongo stays 'down'."""
    import database

    monkeypatch.setattr(database, "_FALLBACK_FILE", tmp_path / "local_data.json")
    monkeypatch.setattr(database, "_mongo_available", False)
    return database
