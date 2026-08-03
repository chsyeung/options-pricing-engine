
import numpy as np
from scipy.stats import norm
#  norm.cdf(x) = Φ(x), cumulative normal, P(X <= x) for standard normal X
#  norm.pdf(x) = φ(x), normal density - used when computing the Greeks

def d1(S, K, T, r, sigma):
    # Black-Scholes d1 = [ln(S/K) + (r + 0.5*sigma^2)*T] / sigma*sqrt(T)
    # T = time remaining to expiry (we assume t = 0, so that T - t = T)
    # Φ(d1) = Δ, how much the option price moves per $1 move in stock price S
    return (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))

def d2(S, K, T, r, sigma):
    # Black-Scholes d2 = d1 - sigma*sqrt(T)
    # Φ(d2) is the risk-neutral probability that the option expires in the 
    # money (S > K at expiry)
    return d1(S, K, T, r, sigma) - sigma * np.sqrt(T)

def bs_call(S, K, T, r, sigma):
    """Price a European call option using Black-Scholes."""  
    D1 = d1(S, K, T, r, sigma)
    D2 = d2(S, K, T, r, sigma)
    # Black-Scholes call price: C = S*Φ(d1) - K*exp(-r*T)*Φ(d2) 
    # S*Φ(d1) : expected value of receiving the stock, weighted by Δ
    # K*exp(-r*T)*Φ(d2) : present value of paying the strike, weighted by 
    # probability of expiring ITM
    return S * norm.cdf(D1) - K * np.exp(-r * T) * norm.cdf(D2)

def bs_put(S, K, T, r, sigma):
    """Price a European put option using Black-Scholes."""
    D1 = d1(S, K, T, r, sigma)
    D2 = d2(S, K, T, r, sigma)
    # Black-Scholes put price: P = K*exp(-r*T)*Φ(-d2) - S*Φ(-d1)
    # K*exp(-r*T)*Φ(-d2): present value of receiving the strike, weighted by 
    # probability of expiring ITM
    # S*Φ(-d1) : expected value of giving up the stock, weighted by Δ
    # Note: Φ(-d2) = 1 - Φ(d2), i.e. probability stock ends below K
    return K * np.exp(-r * T) * norm.cdf(-D2) - S * norm.cdf(-D1)

def bs_greeks(S, K, T, r, sigma, option_type='call'):
    """Return a dictionary of Greeks for a European option."""
    # V = option price, S = stock price
    D1 = d1(S, K, T, r, sigma)
    D2 = d2(S, K, T, r, sigma) 

    # Δ (delta) = dV/dS: sensitivity of option price to a $1 move in S
    # call: Φ(d1), always between 0 and 1
    # put: -Φ(-d1), always between -1 and 0
    delta = norm.cdf(D1) if option_type == 'call' else -norm.cdf(-D1)

    # Γ (gamma) = d^2V/dS^2: rate of change of delta per $1 move in S
    # Γ = φ(d1) / (S * σ * sqrt(T))
    # σ = option volatility 
    # identical for calls and puts by put-call parity
    gamma = norm.pdf(D1) / (S * sigma * np.sqrt(T))

    # ν (vega) = dV/dσ: sensitivity of option price to a 1% move in sigma 
    # ν = S * sqrt(T) * φ(d1) / 100
    # identical for calls and puts by put-call parity 
    # divided by 100 to express per 1% vol move rather than per unit
    vega  = S * np.sqrt(T) * norm.pdf(D1) / 100 

    # θ (theta) = dV/dt: change in option price per  calendar day
    # call: Θ_C = -(S*φ(d1)*σ)/(2*sqrt(T)) - r*K*exp(-r*T)*Φ(d2)
    # put:  Θ_P = Θ_C + r*K*exp(-r*T)  from put-call parity
    # negative for long calls; can be positive for deep ITM European puts
    theta_call = (- (S *  norm.pdf(D1) * sigma) / (2 * np.sqrt(T))
                  - r * K * np.exp(-r * T) * norm.cdf(D2))
    theta = theta_call / 365 if option_type == 'call' else (
            theta_call + r * K * np.exp(-r * T)) / 365   
    # divided by 365 to convert from annual to per calendar day

    # ρ (rho) = dV/dr: sensitivity of option price to a 1% move in r
    # call: ρ_C = T*K*exp(-r*T)*Φ(d2)
    # put:  ρ_P = ρ_C - T*K*exp(-r*T)  from put-call parity
    # calls benefit from higher r (positive), puts are hurt by it (negative)
    # divided by 100 to express per 1% rate move rather than per unit
    rho   = (K * T * np.exp(-r * T) * norm.cdf(D2) / 100
             if option_type == 'call'
             else -K * T * np.exp(-r * T) * norm.cdf(-D2) / 100)

    return {'delta': delta, 'gamma': gamma, 'vega': vega,
            'theta': theta, 'rho': rho}

# ── Validation: put-call parity and Greeks ──────────────────────────────────
if __name__ == '__main__':
    S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2   # at-the-money, 1 year

    call = bs_call(S, K, T, r, sigma)
    put  = bs_put(S, K, T, r, sigma)

    print(f"Call price : {call:.4f}")
    print(f"Put  price : {put:.4f}")
    print(f"Put-Call parity check (should be ~0): "
          f"{call - put - S + K * np.exp(-r * T):.6f}")
    print()
    print("Call Greeks:")
    for name, val in bs_greeks(S, K, T, r, sigma, 'call').items():
        print(f"  {name:6s}: {val:.6f}")