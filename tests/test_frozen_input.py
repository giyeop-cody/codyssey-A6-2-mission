"""Verify reproducible stock input without touching real caches or the network."""
import pytest
from src import ts_data

def test_fetch_restores_frozen_input_without_network(tmp_path, monkeypatch):
    target = tmp_path / 'data' / 'aapl_daily.csv'
    monkeypatch.setattr(ts_data, 'DATA', target)
    frame = ts_data.fetch()
    frozen = ts_data.ROOT / 'fixtures' / 'aapl_daily.csv'
    assert target.read_bytes() == frozen.read_bytes()
    assert len(frame) == 1255
    assert ts_data.split_indices(len(frame)) == ((0, 878), (878, 1003), (1003, 1255))

def test_fetch_rejects_corrupted_fixture_before_creating_cache(tmp_path, monkeypatch):
    fixture = tmp_path / 'fixtures' / 'aapl_daily.csv'
    fixture.parent.mkdir()
    fixture.write_text('date,close\n2026-01-01,1\n', encoding='utf-8')
    target = tmp_path / 'data' / 'aapl_daily.csv'
    monkeypatch.setattr(ts_data, 'ROOT', tmp_path)
    monkeypatch.setattr(ts_data, 'DATA', target)
    with pytest.raises(ValueError, match='hash mismatch'):
        ts_data.fetch()
    assert not target.exists()
