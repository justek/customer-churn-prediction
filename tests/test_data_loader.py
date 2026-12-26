"""Testy pobierania danych (bez dostępu do sieci: urlopen jest podmieniony)."""
import io
from urllib.error import HTTPError

import pytest

from src import data_loader


def _fake_urlopen(responses):
    """Zwraca kolejne odpowiedzi; wyjątek z listy jest rzucany zamiast odpowiedzi."""
    calls = iter(responses)

    def fake(request, timeout=None):
        item = next(calls)
        if isinstance(item, Exception):
            raise item
        return io.BytesIO(item)
    return fake


def _http_429():
    return HTTPError("https://example.com/data.csv", 429, "Too Many Requests", {}, None)


def test_download_retries_after_temporary_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(data_loader, "urlopen", _fake_urlopen([_http_429(), _http_429(), b"a,b\n1,2\n"]))
    monkeypatch.setattr(data_loader.time, "sleep", lambda s: None)
    dest = tmp_path / "raw" / "data.csv"
    assert data_loader.download_data("https://example.com/data.csv", dest) == dest
    assert dest.read_bytes() == b"a,b\n1,2\n"
    assert not dest.with_suffix(".csv.part").exists()


def test_download_gives_clear_error_and_leaves_no_partial_file(tmp_path, monkeypatch):
    monkeypatch.setattr(data_loader, "urlopen", _fake_urlopen([_http_429()] * 3))
    monkeypatch.setattr(data_loader.time, "sleep", lambda s: None)
    dest = tmp_path / "data.csv"
    with pytest.raises(RuntimeError, match="po 3 próbach"):
        data_loader.download_data("https://example.com/data.csv", dest, retries=3)
    assert not dest.exists() and not dest.with_suffix(".csv.part").exists()


def test_download_skips_existing_file(tmp_path, monkeypatch):
    dest = tmp_path / "data.csv"
    dest.write_text("już jest")
    monkeypatch.setattr(data_loader, "urlopen", _fake_urlopen([]))   # wywołanie = błąd StopIteration
    assert data_loader.download_data("https://example.com/data.csv", dest) == dest
    assert dest.read_text() == "już jest"
