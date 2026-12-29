import sys
from datetime import date
from unittest.mock import Mock

import pytest

from fingpt.FinGPT_Forecaster import sosovalue_prices
from fingpt.FinGPT_Forecaster.backtest import load_prices, make_cases


@pytest.fixture
def get(monkeypatch):
    monkeypatch.setenv("SOSO_API_KEY", "test-only")
    request = Mock()
    monkeypatch.setattr(sosovalue_prices.requests, "get", request)
    return request


def response(*bars, **pagination):
    result = Mock(status_code=200)
    result.json.return_value = {"code": 0, "data": {"candles": list(bars)}, "pagination": pagination}
    return result


def test_export_for_weekly_backtest(get, tmp_path, monkeypatch):
    path = tmp_path / "prices.csv"
    monkeypatch.setattr(sys, "argv", [
        "sosovalue_prices.py", "--symbol", "AAPL", "--output", str(path),
        "--start", "2025-01-03", "--end", "2025-01-17",
    ])
    get.side_effect = [
        response({"trade_date": "2025-01-03", "close": "99.0050"}, next_cursor="2025-01-10"),
        response({"trade_date": "2025-01-10", "close": "100"},
                 {"trade_date": "2025-01-17", "close": "101"}),
    ]
    sosovalue_prices.main()
    first, second = get.call_args_list
    assert first.args[0].endswith("/AAPL.US/candles")
    assert first.kwargs["headers"] == {"x-soso-api-key": "test-only"}
    assert first.kwargs["allow_redirects"] is False
    assert first.kwargs["params"]["adjust"] == "unadjusted"
    assert second.kwargs["params"]["from"] == "2025-01-10"
    assert "2025-01-03,99.0050" in path.read_text()
    cutoff = date(2025, 1, 10)
    case, = make_cases(load_prices(path), cutoff, cutoff, lookback_weeks=1)
    assert case[1][-1] == (cutoff, 100)
    assert case[2] == date(2025, 1, 17)
    assert case[3] == pytest.approx(1)
    with pytest.raises(SystemExit):
        sosovalue_prices.main()
    assert get.call_count == 2


@pytest.mark.parametrize("change", [
    {"close": "NaN"}, {"close": "0"}, {"close": True}, {"trade_date": "2025-01-02"},
    {"trade_date": "2025-02-31"}, {"provisional": True}, {"trade_date": "2025-01-03"},
])
def test_reject_bad_or_duplicate_bars(get, change):
    bar = {"trade_date": "2025-01-03", "close": "99"}
    get.return_value = response(bar, {**bar, "trade_date": "2025-01-10", **change})
    with pytest.raises((ValueError, RuntimeError)):
        sosovalue_prices.daily_closes("AAPL", date(2025, 1, 3), date(2025, 1, 17))


@pytest.mark.parametrize("page", [
    response(), response({"trade_date": "2025-01-03", "close": "99"}, has_more=True),
    response({"trade_date": "2025-01-03", "close": "99"}, next_cursor="2025-01-03"),
    Mock(status_code=302),
])
def test_reject_incomplete_download(get, page):
    get.return_value = page
    with pytest.raises((ValueError, RuntimeError)):
        sosovalue_prices.daily_closes("AAPL", date(2025, 1, 3), date(2025, 1, 17))
    get.assert_called_once()


def test_missing_key_skips_request(get, monkeypatch):
    monkeypatch.delenv("SOSO_API_KEY")
    with pytest.raises(ValueError, match="SOSO_API_KEY"):
        sosovalue_prices.daily_closes("AAPL", date(2025, 1, 3), date(2025, 1, 17))
    get.assert_not_called()


@pytest.mark.parametrize("error", [{"code": 400003}, {"warnings": ["limited history"]}])
def test_failed_download_leaves_no_file_or_response_details(get, tmp_path, monkeypatch, capsys, error):
    path = tmp_path / "prices.csv"
    monkeypatch.setattr(sys, "argv", [
        "sosovalue_prices.py", "--symbol", "AAPL", "--output", str(path),
        "--start", "2025-01-03", "--end", "2025-01-17",
    ])
    get.return_value = response({"trade_date": "2025-01-03", "close": "99"})
    get.return_value.json.return_value.update(error, message="private response details")
    with pytest.raises(SystemExit):
        sosovalue_prices.main()
    assert not path.exists()
    stderr = capsys.readouterr().err
    assert "private response details" not in stderr
    assert "test-only" not in stderr
