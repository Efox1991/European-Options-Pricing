# European Option Pricing

Prices a European call and put using three methods and compares results in a single output table.


## Overview

The script implements Black-Scholes, a binomial tree, and Monte Carlo simulation
to price the same European call and put option. Because all three methods target
the same theoretical price under the same assumptions, the output demonstrates
both the correctness of each implementation and the convergence behaviour of the
numerical methods toward the analytical benchmark.


## Features

- Black-Scholes closed-form pricing for calls and puts
- Cox-Ross-Rubinstein binomial tree with configurable step count
- Monte Carlo simulation under geometric Brownian motion with reported
  standard error per price estimate
- Put-call parity check confirming analytical consistency
- Tabulated comparison of all three methods with differences from benchmark


## Installation

```bash
pip install -r requirements.txt
```

Tested on Python 3.10+.


## Usage

All parameters are defined in the configuration block at the top of the script:

```python
S = 100.0        # Spot price
K = 105.0        # Strike price
R = 0.05         # Risk-free rate (annualised, continuously compounded)
T = 1.0          # Time to expiration in years
SIGMA = 0.2      # Annualised volatility
N_STEPS = 100    # Binomial tree time steps
N_SIMS = 500_000 # Monte Carlo simulation paths
SEED = 42        # Random seed for reproducibility
```

Run the script directly:

```bash
python options_pricer.py
```


## Output

The script prints two sections:

**Put-call parity check** confirms that the Black-Scholes call and put prices
satisfy C - P = S - K * exp(-rT) to floating-point precision.

**Comparison table** shows the call and put price from each method alongside
a notes column reporting the binomial tree difference from Black-Scholes and
the Monte Carlo standard error. Example output at default parameters:

Put-Call Parity Check (Black-Scholes)

C - P         = 0.120910

S - K*exp(rT) = 0.120910

Difference    = 0.00e+00
European Option Pricing Comparison

S=100.0, K=105.0, r=0.05, T=1.0, sigma=0.2

Call Price Put Price                                  Notes

Method

Black-Scholes (analytical)       8.0214    7.9004                   Analytical benchmark

Binomial Tree (n=100)            8.0262    7.9053  Diff vs BS: call +0.0049, put +0.0049

Monte Carlo (n=100,000 sims)     8.0238    7.9092            SE: call 0.0187, put 0.0147

The binomial error of +0.0049 is discretisation error at n=100 steps; it falls
toward zero as N_STEPS increases. The Monte Carlo standard error reflects
sampling noise and falls proportionally to 1 / sqrt(N_SIMS).


## Limitations

- **European options only.** The Black-Scholes formula has no closed form for
  American options with early exercise. The binomial tree can be extended to
  handle these, but that extension is not implemented here.
- **Constant volatility.** All three methods assume sigma is fixed over the
  life of the option. Real markets exhibit a volatility smile and term
  structure that this model ignores.
- **No dividends.** The underlying is assumed to pay no dividends. Continuous
  dividend yield can be incorporated via a straightforward adjustment to the
  drift term, but is outside the scope of this implementation.
- **Log-normal returns.** Geometric Brownian motion underpins all three
  methods. Fat tails and jumps observed in real asset returns are not captured.
- **Single-path Monte Carlo.** The simulation draws terminal prices directly
  from the GBM closed form rather than stepping through time. This is correct
  for European options but cannot be extended to path-dependent payoffs
  (barriers, Asians) without modification.


## Dependencies

- numpy
- scipy
- pandas

See requirements.txt for pinned versions.

## License

MIT
