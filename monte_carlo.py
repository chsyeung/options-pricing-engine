import numpy as np
from black_scholes import bs_call, bs_put
#  importing Phase 1 pricers to cross-validate against them

def mc_price(S, K, T, r, sigma, n_sims=100_000, option_type='call', seed=None):
    """Price a European option by Monte Carlo simulation under the risk-neutral measure."""
    # Risk-neutral valuation: V = exp(-r*T) * E^Q[f(S_T)]
    # Black-Scholes evaluates this expectation analytically;
    # here we estimate it by simulating S_T and averaging the payoffs
    rng = np.random.default_rng(seed)

    # Terminal stock price under Q:
    # S_T = S * exp((r - 0.5*sigma^2)*T + sigma*sqrt(T)*Z),  Z ~ N(0,1)
    # -0.5*sigma^2 is the Ito correction, same term that separates d1 from d2
    # closed form for S_T means no path simulation needed for European payoffs
    Z = rng.standard_normal(n_sims)
    S_T = S * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)

    # call: (S_T - K)+   put: (K - S_T)+
    payoffs = (np.maximum(S_T - K, 0) if option_type == 'call'
               else np.maximum(K - S_T, 0))

    # discounted sample mean is the Monte Carlo estimator of V
    expected_payoff = payoffs.mean()
    price = np.exp(-r * T) * expected_payoff

    # standard error of the estimate, shrinks as 1/sqrt(n_sims)
    # 4x the simulations buys 2x the accuracy
    # ddof=1 for sample sd (Bessel's correction); numpy defaults to ddof=0
    payoff_stderr = payoffs.std(ddof=1) / np.sqrt(n_sims)
    stderr = np.exp(-r * T) * payoff_stderr

    return price, stderr

# ── Cross-validation against Black-Scholes ──────────────────────────────────
if __name__ == '__main__':
    S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2   # at-the-money, 1 year

    for option_type, bs_fn in [('call', bs_call), ('put', bs_put)]:
        exact = bs_fn(S, K, T, r, sigma)
        print(f"{option_type.capitalize()}  (Black-Scholes exact: {exact:.4f})")

        # convergence check: error should fall roughly as 1/sqrt(n)
        # seed varies with n so each row is an independent estimate
        for i, n in enumerate([1_000, 10_000, 100_000, 1_000_000]):
            mc, se = mc_price(S, K, T, r, sigma, n_sims=n,
                              option_type=option_type, seed=1 + i)
            # error should sit within ~2 standard errors of zero if unbiased
            flag = "ok" if abs(mc - exact) < 2 * se else "OUTSIDE 2SE"
            print(f"  n = {n:>9,}   MC = {mc:.4f}   "
                  f"stderr = {se:.4f}   error = {mc - exact:+.4f}   {flag}")
        print()