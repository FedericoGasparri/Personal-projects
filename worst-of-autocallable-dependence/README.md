# When Does Dependence Matter?

Monte Carlo pricing of a worst-of autocallable, the BNP Paribas *3Y Step Down Cash Collect* on
Apple, Microsoft and SAP (ISIN XS3255670237), under alternative dependence models:

* Gaussian, Student-t and Clayton copulas, applied over blocks of 1 to 36 months;
* correlation that depends on the past return of the basket;
* jump diffusions with common and isolated crashes.

Every model reproduces the same single-stock distributions within each comparison, so price
differences measure dependence alone.

📄 [Read the paper](paper/main.pdf)

## Main results (reset three-year contract, EUR per 100)

| Modelling choice | Change in value |
|---|---|
| Smile instead of flat volatility | -4.22 |
| Common instead of mostly isolated crashes | +1.66 |
| Correlation +0.10 | +1.06 |
| Clayton copula, monthly draws | +0.38 |
| State-dependent correlation, historical estimate | +0.19 |
| Student-t copula, monthly draws | -0.02 (not significant) |

The Student-t and Clayton effects rise to +0.61 and +2.38 when one draw covers three years.

## Installation

Python 3.10 or later.

    python -m venv .venv
    .venv\Scripts\activate            (Windows)
    source .venv/bin/activate         (macOS, Linux)
    pip install -r requirements.txt

The first run compiles the simulation kernels and takes a little longer.

The market data are not included (see [Data](#data)). The pricer, the experiments and the tests need them.

## Usage

    python scripts/price_certificate.py                    # price the traded certificate
    python scripts/price_certificate.py --help             # contract, model, barrier, paths
    pytest -q                                              # validation tests, about a minute

    python scripts/run_experiments.py --quick              # all experiments, 100,000 paths
    python scripts/make_figures.py --quick                 # charts from the quick run
    python scripts/run_experiments.py                      # one million paths, as in the paper
    python scripts/make_figures.py
    python scripts/make_tables.py
    cd paper && pdflatex main && pdflatex main             # needs a LaTeX distribution

The full run took about 30 minutes on two cores. Quick results go to `results/quick` and never
overwrite those of the paper. Results are reproducible for a given seed.

## Structure

    woac/data.py          loads data/market_data.xlsx
    woac/market.py        zero curves, forwards with discrete dividends, quanto, credit spread
    woac/localvol.py      SVI fit and Dupire local volatility
    woac/product.py       contract terms and payoff (coupon memory, autocall, barrier)
    woac/copulas.py       samplers, likelihoods, tail dependence
    woac/engine.py        path simulation and pricing; block copulas; state-dependent correlation
    woac/jumps.py         Merton calibration; common and isolated jumps
    woac/estimation.py    historical evidence, bootstrap, crash count
    scripts/              experiments, figures, tables, command-line pricer
    tests/                validation against independent benchmarks
    results/              stored results (JSON) behind every number in the paper
    paper/                LaTeX source, figures and PDF

A good reading order is `product.py`, `market.py`, `localvol.py`, `engine.py`, `copulas.py`, `jumps.py`.

## Data

The market data come from LSEG Workspace under licence and are not included in this repository. The
stored results in `results/` and the paper can be read without them. To run the code, create
`data/market_data.xlsx` with these sheets and columns:

| Sheet | Columns |
|---|---|
| `Prices` | `Date`, `AAPL`, `MSFT`, `SAP`, `EURUSD` |
| `Schedule` | `Number`, `Observation`, `Payment`, `Autocall trigger` |
| `Rates` | `Currency` (USD, EUR), `Maturity`, `Rate` |
| `Vol_AAPL`, `Vol_MSFT`, `Vol_SAP` | `Expiry`, `Forward`, then one column per strike |
| `Dividends` | `Asset`, `Type` (yield or cash), `Ex-date`, `Value` |
| `FX_vol` | `Tenor`, `Volatility` |
| `CDS` | `Tenor`, `Spread` |
| `Quote` | `Bid`, `Ask` |

The loader is `woac/data.py`.

## Limitations

Historical dependence is used for pricing, local volatility understates the forward smile, the jump
model has its own calibration, and some inputs are dated one day apart. See Section 9 of the paper.
Research code, not investment advice.
