# Options Pricing & Volatility

A Python implementation of European option pricing, built to work through
derivative pricing theory from first principles and extend it to real market data.

## Implemented

**Black-Scholes** (`black_scholes.py`)
Closed-form pricer for European calls and puts, with all five Greeks derived
analytically. Validated against put-call parity.

**Monte Carlo** (`monte_carlo.py`)
Simulation-based pricer under the risk-neutral measure. Cross-validated against
the closed-form solution, with standard errors reported and O(1/√N) convergence
demonstrated across sample sizes from 10³ to 10⁶.

## In progress

- Implied volatility extraction from live option chains via numerical root-finding
- Volatility surface construction across strike and maturity
- Empirical test of put-call parity on live quotes: where it breaks and why

## Running

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python3 black_scholes.py
python3 monte_carlo.py
```

## Notes

Black-Scholes and Monte Carlo compute the same quantity - the discounted
risk-neutral expectation of the payoff - by different routes: one by evaluating
the integral analytically, the other by sampling. Agreement between them to
within the reported standard error is the correctness check for both.

Greek definitions and notation follow Capiński & Zastawniak,
*Mathematics for Finance: An Introduction to Financial Engineering*.