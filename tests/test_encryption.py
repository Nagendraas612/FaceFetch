import encryption


def test_text_round_trip():
    stored = encryption.encrypt_text("refresh-token-123")
    assert stored.startswith("enc:v1:")
    assert "refresh-token-123" not in stored
    assert encryption.decrypt_text(stored) == "refresh-token-123"


def test_encrypt_is_idempotent():
    once = encryption.encrypt_text("abc")
    assert encryption.encrypt_text(once) == once


def test_plain_values_pass_through_for_migration():
    assert encryption.decrypt_text("old-plain-token") == "old-plain-token"
    assert encryption.decrypt_json([0.1, 0.2, 0.3]) == [0.1, 0.2, 0.3]
    assert encryption.decrypt_text(None) is None


def test_json_round_trip():
    encoding = [0.01 * i for i in range(128)]
    stored = encryption.encrypt_json(encoding)
    assert isinstance(stored, str) and stored.startswith("enc:v1:")
    assert encryption.decrypt_json(stored) == encoding
