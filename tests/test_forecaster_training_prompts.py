import sys
from pathlib import Path

import pandas as pd
import pytest

for dependency in ("datasets", "finnhub", "openai", "yfinance"):
    pytest.importorskip(dependency)

FORECASTER_DIR = Path(__file__).resolve().parents[1] / "fingpt" / "FinGPT_Forecaster"
if str(FORECASTER_DIR) not in sys.path:
    sys.path.insert(0, str(FORECASTER_DIR))


@pytest.mark.parametrize(
    "symbol, prompt_kind, with_basics, asset",
    [
        ("AAPL", "company", True, "stock"),
        ("ADS.DE", "company", True, "stock"),
        ("BTC-USD", "crypto", False, "cryptocurrency"),
    ],
)
def test_training_prompt_names_the_asset_type(tmp_path, monkeypatch, symbol, prompt_kind, with_basics, asset):
    # data.py builds its OpenAI client on import; no request is made here.
    monkeypatch.setenv("OPENAI_KEY", "test-key")
    from data import create_dataset
    from market_sentiment import dataset_csv_path
    from prompt import PROMPT_END

    prompt = PROMPT_END[prompt_kind].format(
        start_date="2023-01-15", end_date="2023-01-22", symbol=symbol, prediction="down by 2-3%"
    )
    csv_file = dataset_csv_path(symbol, str(tmp_path), "2023-01-01", "2023-02-01", with_basics=with_basics)
    pd.DataFrame(
        {"prompt": [prompt] * 2, "answer": ["[Prediction & Analysis]:\nDemand is slowing."] * 2}
    ).to_csv(csv_file.replace(".csv", "_gpt-4.csv"), index=False)

    dataset = create_dataset(
        [symbol], str(tmp_path), "2023-01-01", "2023-02-01", train_ratio=0.5, with_basics=with_basics
    )

    for split in ("train", "test"):
        assert (
            f"make your prediction of the {symbol} {asset} price movement for next week (2023-01-15 to 2023-01-22)"
            in dataset[split][0]["prompt"]
        )
