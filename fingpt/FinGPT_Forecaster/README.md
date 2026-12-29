---
title: FinGPT Forecaster
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 3.50.2
app_file: app.py
pinned: true
license: mit
python_version: "3.10"
---

![title](figs/title.png)

## What is FinGPT-Forecaster?
- FinGPT-Forecaster takes market news and optional basic financials related to the specified company from the past few weeks as input and responds with the company's **positive developments** and **potential concerns**. Then it gives out a **prediction** of stock price movement for the coming week and its **analysis** summary.
- FinGPT-Forecaster is finetuned on Llama-2-7b-chat-hf with LoRA on the past year's DOW30 market data. But also has shown great generalization ability on other ticker symbols.
- FinGPT-Forecaster is an easy-to-deploy junior robo-advisor, a milestone towards our goal.

## Try out the demo!

Try our demo at <https://huggingface.co/spaces/FinGPT/FinGPT-Forecaster>

![demo_interface](figs/interface.png)

Enter the following inputs:

1) ticker symbol (e.g. AAPL, MSFT, NVDA, RELIANCE, or TCS)
2) market (`US`, `INDIA_NSE`, or `INDIA_BSE`)
3) the day from which you want the prediction to happen (yyyy-mm-dd)
4) the number of past weeks where market news are retrieved
5) whether to add latest basic financials as additional information
6) whether to add optional structured market sentiment signals (requires `ADANOS_API_KEY`)

Then, click Submit！You'll get a response like this

![demo_response](figs/response.png)

This is just a demo showing what this model is capable of. Results inferred from randomly chosen news can be strongly biased. The optional Adanos market sentiment overlay helps reduce this by adding structured cross-source signals for recent windows.
For more detailed and customized usage, scroll down and continue your reading.

For the current status and a leakage-safe experiment design for reinforcement
learning on stock prices, see the [RLSP guide](./RLSP_GUIDE.md). The released
Forecaster is a supervised LoRA model; no validated RLSP trainer is included.

### Indian Market Symbols

The Forecaster resolves Indian symbols for each data provider. Enter `RELIANCE`
with market `INDIA_NSE` or `INDIA_BSE`; the price lookup uses `RELIANCE.NS`
or `RELIANCE.BO`, while news and company lookups use `NSE:RELIANCE` or
`BSE:RELIANCE`. The same conversion applies to symbols such as `TCS`.

## HuggingFace Space Environment Variables

For HuggingFace Space deployment, set these secrets in your Space settings:

- `HF_TOKEN`: Your HuggingFace access token (required for accessing Llama-2 model)
- `FINNHUB_API_KEY`: Your Finnhub API key (required for market data)
- `ADANOS_API_KEY`: Your Adanos API key (optional, for market sentiment enrichment)

## Deploy FinGPT-Forecaster

We have released our FinGPT-Forecaster trained on DOW30 market data from 2022-12-30 to 2023-9-1 on HuggingFace: [fingpt-forecaster_dow30_llama2-7b_lora](https://huggingface.co/FinGPT/fingpt-forecaster_dow30_llama2-7b_lora)

### Run with Docker

Docker Desktop users can build and run the Forecaster with:

```bash
docker build --platform linux/amd64 -t fingpt-forecaster .
docker run --rm --platform linux/amd64 \
    --env-file .env \
    -p 7860:7860 \
    fingpt-forecaster
```

Open <http://localhost:7860> after the container starts. The `.env` file must define `HF_TOKEN` and `FINNHUB_API_KEY`; it is excluded from the Docker build context.

We have most of the key requirements in `requirements.txt`. Before you start, do `pip install -r requirements.txt`. Then you can refer to `demo.ipynb` for our deployment and evaluation script.

First let's load the model:

```
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch


base_model = AutoModelForCausalLM.from_pretrained(
    'meta-llama/Llama-2-7b-chat-hf',
    trust_remote_code=True,
    device_map="auto",
    torch_dtype=torch.float16,   # optional if you have enough VRAM
    offload_folder="offload/",   # required for proper model loading with device_map
)
tokenizer = AutoTokenizer.from_pretrained('meta-llama/Llama-2-7b-chat-hf')

model = PeftModel.from_pretrained(base_model, 'FinGPT/fingpt-forecaster_dow30_llama2-7b_lora', offload_folder="offload/")
model = model.eval()
```

Then you are ready to go, prepare your prompt with news & stock price movements in llama format (which we'll mention in the next section), and generate your own forecasting results!
```
B_INST, E_INST = "[INST]", "[/INST]"
B_SYS, E_SYS = "<<SYS>>\n", "\n<</SYS>>\n\n"

prompt = B_INST + B_SYS + {SYSTEM_PROMPT} + E_SYS + {YOUR_PROMPT} + E_INST
inputs = tokenizer(
    prompt, return_tensors='pt'
)
inputs = {key: value.to(model.device) for key, value in inputs.items()}
        
res = model.generate(
    **inputs, max_length=4096, do_sample=True,
    eos_token_id=tokenizer.eos_token_id,
    use_cache=True
)
output = tokenizer.decode(res[0], skip_special_tokens=True)
answer = re.sub(r'.*\[/INST\]\s*', '', output, flags=re.DOTALL) # don't forget to import re
```

## Data Preparation
Company profile & Market news & Basic financials & Stock prices are retrieved using **yfinance & finnhub**.
Structured market sentiment is available as an optional prompt enhancer using **Adanos**.

### Required API Keys for Data Preparation

If you want to prepare your own training data using `prepare_data.ipynb`, you will need:

1. **Finnhub API Key**: Required for fetching company news and basic financials
   - Sign up at https://finnhub.io/
   - Set via environment variable: `export FINNHUB_API_KEY=your_key_here`

2. **OpenAI API Key**: Required for GPT-4 analysis to generate training labels
   - Sign up at https://platform.openai.com/
   - Set via environment variable: `export OPENAI_API_KEY=your_key_here`

**Note**: The `prepare_data.ipynb` notebook now includes API key validation and error handling to prevent the "num_rows is zero" issue. Make sure to set these environment variables before running the notebook.

## Optional Adanos Market Sentiment

FinGPT-Forecaster can optionally enrich recent-window prompts with structured market sentiment from Reddit, X, Finance News, and Polymarket.

Set the following environment variable before running the Gradio app or the online inference helper:

```bash
export ADANOS_API_KEY=your_api_key
```

What gets added to the prompt:

- average sentiment score across available sources
- source coverage
- source alignment
- per-source sentiment and activity counts

Notes:

- the integration is strictly optional; without `ADANOS_API_KEY` the Forecaster behaves exactly as before
- it is intended for live/recent-window inference, not long-range historical backfills
- recent-window availability depends on the public Adanos historical window for the selected account tier

For offline data preparation, the same enrichment can be enabled in the dataset pipeline:

```bash
python data_pipeline.py --index_name dow --with_market_sentiment
```

Prompts used are organized as below:

```
SYSTEM_PROMPT = "You are a seasoned stock market analyst. Your task is to list the positive developments and potential concerns for companies based on relevant news and basic financials from the past weeks, then provide an analysis and prediction for the companies' stock price movement for the upcoming week. Your answer format should be as follows:\n\n[Positive Developments]:\n1. ...\n\n[Potential Concerns]:\n1. ...\n\n[Prediction & Analysis]:\n...\n"

prompt = """
[Company Introduction]:

{name} is a leading entity in the {finnhubIndustry} sector. Incorporated and publicly traded since {ipo}, the company has established its reputation as one of the key players in the market. As of today, {name} has a market capitalization of {marketCapitalization:.2f} in {currency}, with {shareOutstanding:.2f} shares outstanding. {name} operates primarily in the {country}, trading under the ticker {ticker} on the {exchange}. As a dominant force in the {finnhubIndustry} space, the company continues to innovate and drive progress within the industry.

From {startDate} to {endDate}, {name}'s stock price {increase/decrease} from {startPrice} to {endPrice}. Company news during this period are listed below:

[Headline]: ...
[Summary]: ...

[Headline]: ...
[Summary]: ...

Some recent basic financials of {name}, reported at {date}, are presented below:

[Basic Financials]:
{attr1}: {value1}
{attr2}: {value2}
...

Based on all the information before {curday}, let's first analyze the positive developments and potential concerns for {symbol}. Come up with 2-4 most important factors respectively and keep them concise. Most factors should be inferred from company-related news. Then make your prediction of the {symbol} stock price movement for next week ({period}). Provide a summary analysis to support your prediction.

"""
```
## Train your own FinGPT-Forecaster



**Disclaimer: Nothing herein is financial advice, and NOT a recommendation to trade real money. Please use common sense and always first consult a professional before trading or investing.**

## Historical backtest

Run the price-only backtest from the repository root. Provide an archived daily
CSV with `date,close` columns, ISO dates, and closes as known at the time. Use a
range after the checkpoint's training period for an out-of-sample evaluation,
and keep a copy of the input CSV with the results. The Llama 2 base model
requires Hugging Face access and an authenticated session.

```sh
python fingpt/FinGPT_Forecaster/backtest.py \
  --prices aapl.csv --symbol AAPL --start 2025-01-03 --end 2025-03-28 \
  --base-revision "$BASE_MODEL_COMMIT" --adapter-revision "$ADAPTER_COMMIT" \
  > aapl-backtest.json
```

The CSV needs to cover the three-week default lookback before the first
forecast and at least one week after the last forecast. Include every trading
session in that interval. Each forecast is made as of the end of its cutoff
day, using closes on or before the weekly boundaries. Weekend and holiday
boundaries use the previous trading close. The target is the close on or
before the boundary seven calendar days later.

The report includes each response, parse coverage, binary directional accuracy
(positive versus non-positive returns), and MSE in squared percentage points.
Predicted ranges use their midpoint, and open-ended magnitudes use their stated
bound. MSE therefore measures the error of that numeric conversion. Both
metrics use parseable forecasts only. This evaluates the demo checkpoint with
price history alone. Results from the interactive demo also depend on its
news and fundamentals inputs.

### Optional US price CSV from SoSoValue

If you have [SoSoValue Develop](https://sosovalue.com/developer) access, set
`SOSO_API_KEY` in your local environment. The following command prepares the
`aapl.csv` input for the example above, including its lookback and target week.
It uses your API quota and requires access to the requested history.

```sh
python fingpt/FinGPT_Forecaster/sosovalue_prices.py \
  --symbol AAPL --start 2024-12-12 --end 2025-04-04 --output aapl.csv
```

The exporter requests [daily candles](https://sosovalue.com/developer/docs/reference/v3-candles)
by exchange session date, inclusive of both bounds. It rejects provisional
bars and preserves unadjusted official closes. Check session coverage and
stock splits before scoring, since a split can look like a price move.
Archive each CSV with its retrieval date. A later download may include
corrections, so use contemporaneous snapshots for point-in-time evaluations.
