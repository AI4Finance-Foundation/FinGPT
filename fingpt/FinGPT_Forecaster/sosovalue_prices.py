"""Export unadjusted US daily closes to a new Forecaster backtest CSV."""

import argparse
import csv
import math
import os
import re
from datetime import date
from pathlib import Path

import requests


def _page(symbol, start, end, key):
    try:
        response = requests.get(
            f"https://openapi.sosovalue.com/openapi/v3/instruments/{symbol}.US/candles",
            params={
                "interval": "1d", "price_type": "official_close", "adjust": "unadjusted",
                "from": start.isoformat(), "to": end.isoformat(), "order": "asc", "limit": 2000,
            },
            headers={"x-soso-api-key": key},
            timeout=15,
            allow_redirects=False,
        )
        if response.status_code != 200:
            raise RuntimeError(f"SoSoValue returned HTTP {response.status_code}.")
        page = response.json()
    except (requests.RequestException, ValueError):
        raise RuntimeError("Could not retrieve the SoSoValue daily candles.") from None
    if not isinstance(page, dict) or str(page.get("code")) != "0" or page.get("warnings"):
        raise RuntimeError("SoSoValue reported an error or warning. Check access and coverage.")
    return page


def daily_closes(symbol, start, end):
    """Return session dates and original price strings for an inclusive date range."""
    if not re.fullmatch(r"[A-Z][A-Z0-9]*(?:[.-][A-Z])?", symbol) or start > end:
        raise ValueError("Use a US ticker such as AAPL and an ascending date range.")
    key = os.environ.get("SOSO_API_KEY", "").strip()
    if not key or not key.isascii() or not key.isprintable():
        raise ValueError("Set SOSO_API_KEY to download daily closes.")

    prices = {}
    while True:
        page = _page(symbol, start, end, key)
        try:
            candles = page["data"]["candles"]
            if not isinstance(candles, list):
                raise TypeError
            if not candles:
                raise ValueError
            for bar in candles:
                if bar.get("provisional", False) is not False:
                    raise RuntimeError("Unfinalized close. Retry after daily reconciliation.")
                day = date.fromisoformat(bar["trade_date"])
                if not start <= day <= end or day in prices:
                    raise ValueError
                # Match load_prices' numeric domain but preserve the original decimal text.
                close = bar["close"]
                if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", close) or not 0 < float(close) < math.inf:
                    raise ValueError
                prices[day] = close
            pagination = page.get("pagination") or {}
            cursor = pagination.get("next_cursor")
            if not cursor:
                if pagination.get("has_more"):
                    raise ValueError
                return prices
            # The ascending cursor is already the next inclusive lower bound.
            next_day = date.fromisoformat(cursor)
            if not max(prices) < next_day <= end:
                raise ValueError
            start = next_day
        except (AttributeError, KeyError, TypeError, ValueError):
            raise ValueError("Invalid or missing daily candles or date cursor.") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", required=True, type=str.upper, help="US ticker, e.g. AAPL")
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new file to preserve the previous snapshot.")
    try:
        prices = daily_closes(args.symbol, args.start, args.end)
        with args.output.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["date", "close"])
            writer.writerows(sorted(prices.items()))
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
