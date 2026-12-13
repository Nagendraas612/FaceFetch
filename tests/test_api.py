import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import main

client = TestClient(main.app, raise_server_exceptions=False)


def test_debug_endpoint_removed():
    assert client.get("/debug/face-status").status_code == 404


def test_dev_bypass_disabled_by_default():
    assert client.get("/auth/bypass", follow_redirects=False).status_code == 403


def test_protected_endpoints_require_login():
    assert client.get("/my-encodings").status_code == 401
    assert client.delete("/my-encodings").status_code == 401


def test_home_page_branding():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "FaceFetch" in resp.text
    assert "EventAI" not in resp.text


def test_sanitize_filename_blocks_traversal():
    assert main._sanitize_filename("../../etc/passwd") == "passwd"
    assert "/" not in main._sanitize_filename("a/b/c.jpg")


def test_scan_params_clamped_and_validated():
    tol, model, up = main._validate_scan_params(9.9, "hog", 99)
    assert tol == main.TOLERANCE_MAX and model == "hog" and up == 2
    with pytest.raises(HTTPException):
        main._validate_scan_params(0.5, "bogus-model", 1)


def test_rate_limit_blocks_after_max():
    store = {}
    from collections import defaultdict

    store = defaultdict(list)
    for _ in range(3):
        main._check_rate_limit(store, "u1", 3, 60)
    with pytest.raises(HTTPException) as exc:
        main._check_rate_limit(store, "u1", 3, 60)
    assert exc.value.status_code == 429
