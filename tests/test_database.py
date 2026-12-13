import asyncio
import json


def run(coro):
    return asyncio.get_event_loop_policy().new_event_loop().run_until_complete(coro)


def test_face_encoding_encrypted_on_disk_and_loadable(local_db):
    encoding = [0.01 * i for i in range(128)]
    run(local_db.save_face_encoding("user1", "selfie.jpg", encoding, "default"))
    raw = json.loads(local_db._FALLBACK_FILE.read_text())
    stored = raw["user1"]["references"][0]["encoding"]
    assert isinstance(stored, str) and stored.startswith("enc:v1:")
    loaded = run(local_db.load_face_encodings("user1", "default"))
    assert loaded == [encoding]


def test_refresh_token_encrypted_on_disk(local_db):
    run(local_db.save_refresh_token("user1", "secret-token"))
    raw = json.loads(local_db._FALLBACK_FILE.read_text())
    assert "secret-token" not in json.dumps(raw)
    assert run(local_db.get_refresh_token("user1")) == "secret-token"


def test_old_plain_data_still_loads_and_migrates(local_db):
    old = {
        "user1": {
            "references": [
                {"ref_id": "a" * 24, "filename": "old.jpg",
                 "encoding": [0.1, 0.2], "profile_name": "default"}
            ],
            "refresh_token": "plain-old-token",
        }
    }
    local_db._FALLBACK_FILE.write_text(json.dumps(old))
    assert run(local_db.load_face_encodings("user1")) == [[0.1, 0.2]]
    assert run(local_db.get_refresh_token("user1")) == "plain-old-token"

    run(local_db.migrate_plain_data())
    raw_text = local_db._FALLBACK_FILE.read_text()
    assert "plain-old-token" not in raw_text
    raw = json.loads(raw_text)
    assert raw["user1"]["references"][0]["encoding"].startswith("enc:v1:")
    # Still readable after migration
    assert run(local_db.load_face_encodings("user1")) == [[0.1, 0.2]]
    assert run(local_db.get_refresh_token("user1")) == "plain-old-token"


def test_cached_encodings_encrypted(local_db):
    encs = [[0.1, 0.2], [0.3, 0.4]]
    run(local_db.save_cached_encodings("file1", "2026-01-01", encs))
    raw_text = local_db._FALLBACK_FILE.read_text()
    assert "0.1" not in raw_text
    assert run(local_db.get_cached_encodings("file1", "2026-01-01")) == encs
