# =============================================================================
# European Option Pricing: Black-Scholes, Binomial Tree, Monte Carlo
# =============================================================================
# Prices a European call and put using three methods, then compares results
# in a single summary table. Black-Scholes provides the analytical benchmark;
# the binomial tree and Monte Carlo are numerical approximations that converge
# toward it as their resolution parameters increase.

import numpy as np
import pandas as pd
from scipy.stats import norm

# =============================================================================
# CONFIGURATION
# All parameters are defined here. Edit this block to reprice different options.
# =============================================================================

S = 100.0        # Current price of the underlying asset
K = 105.0        # Strike price
R = 0.05         # Risk-free interest rate (annualised, continuously compounded)
T = 1.0          # Time to expiration in years
SIGMA = 0.2      # Annualised volatility of the underlying asset
N_STEPS = 100    # Number of time steps for the binomial tree
N_SIMS = 500_000 # Number of simulation paths for Monte Carlo
SEED = 42        # Random seed for reproducibility

# =============================================================================
# VALIDATION
# =============================================================================

def validate_inputs(S, K, r, T, sigma, n_steps, n_sims):
    """
    Validate option pricing inputs before any computation.

    Raises ValueError with a message if any parameter is
    outside its valid range.

    Parameters
    ----------
    S : float
        Spot price of the underlying asset. Must be positive.
    K : float
        Strike price. Must be positive.
    r : float
        Risk-free rate. Negative rates are permitted (e.g. certain FX contexts).
    T : float
        Time to expiration in years. Must be positive.
    sigma : float
        Annualised volatility. Must be positive.
    n_steps : int
        Number of binomial tree steps. Must be a positive integer.
    n_sims : int
        Number of Monte Carlo simulation paths. Must be a positive integer.
    """
    if S <= 0:
        raise ValueError(f"Spot price S must be positive, got {S}.")
    if K <= 0:
        raise ValueError(f"Strike price K must be positive, got {K}.")
    if T <= 0:
        raise ValueError(f"Time to expiration T must be positive, got {T}.")
    if sigma <= 0:
        raise ValueError(f"Volatility sigma must be positive, got {sigma}.")
    if not isinstance(n_steps, int) or n_steps < 1:
        raise ValueError(f"n_steps must be a positive integer, got {n_steps}.")
    if not isinstance(n_sims, int) or n_sims < 1:
        raise ValueError(f"n_sims must be a positive integer, got {n_sims}.")


def validate_price(price, label):
    """
    Check that a computed option price is a finite non-negative number.

    Parameters
    ----------
    price : float
        The computed option price to validate.
    label : str
        A descriptive label used in the error message (e.g. 'BS call').

    Raises ValueError if the price is negative, NaN, or infinite.
    """
    if not np.isfinite(price):
        raise ValueError(f"{label} price is not finite: {price}.")
    if price < 0:
        raise ValueError(f"{label} price is negative: {price}. Check inputs.")


# =============================================================================
# BLACK-SCHOLES (ANALYTICAL)
# =============================================================================

def black_scholes(S, K, r, T, sigma, option_type):
    """
    Price a European option using the Black-Scholes closed-form formula.

    The formula is derived under the assumption of a frictionless market,
    constant volatility, and log-normally distributed asset returns. Because
    it is analytical, it serves as the exact benchmark for the numerical
    methods below (within its own assumptions).

    Parameters
    ----------
    S : float
        Spot price of the underlying asset.
    K : float
        Strike price.
    r : float
        Risk-free interest rate (continuously compounded, annualised).
    T : float
        Time to expiration in years.
    sigma : float
        Annualised volatility of the underlying.
    option_type : str
        Either 'call' or 'put'.

    Returns
    -------
    float
        Option price.
    """
    # d1 and d2 are the standardised distance measures that feed the normal CDF.
    # d1 captures the drift-adjusted log; d2 is d1 shifted down by
    # one standard deviation over the life of the option.
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == 'call':
        # S * N(d1) is the risk-neutral expected asset value conditional on
        # finishing positive; K * exp(-rT) * N(d2) is the discounted
        # strike weighted by the probability of exercise.
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == 'put':
        # Put price derived from the same logic with reversed payoff direction.
        # Put-call parity gives: P = C - S + K*exp(-rT).
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'.")

    return price


# =============================================================================
# BINOMIAL TREE (NUMERICAL)
# =============================================================================

def binomial_tree(S, K, r, T, sigma, n, option_type):
    """
    Price a European option using the Cox-Ross-Rubinstein binomial tree.

    The underlying price evolves on a lattice over n equal time
    steps. At expiry each node holds the option payoff; the tree is then
    rolled back to time zero by risk-neutral discounting. For large n the
    result converges to the Black-Scholes price.

    Parameters
    ----------
    S : float
        Spot price of the underlying asset.
    K : float
        Strike price.
    r : float
        Risk-free interest rate (continuously compounded, annualised).
    T : float
        Time to expiration in years.
    sigma : float
        Annualised volatility.
    n : int
        Number of time steps. Higher values improve accuracy at greater
        computational cost.
    option_type : str
        Either 'call' or 'put'.

    Returns
    -------
    float
        Option price at time zero.
    """
    # Length of each time step
    dt = T / n

    # Up and down factors from CRR parameterisation: u = exp(sigma * sqrt(dt)).
    # This ensures the tree matches the volatility of the underlying.
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u  # The recombining condition: u * d = 1

    # Risk-neutral probability of an up move, derived by requiring the
    # expected return under the risk-neutral measure to equal the risk-free rate.
    p = (np.exp(r * dt) - d) / (u - d)

    # Build the terminal asset price distribution at expiry (step n).
    # At node j, the asset has moved up (n - j) times and down j times.
    j = np.arange(n + 1)
    terminal_prices = S * (u ** (n - j)) * (d ** j)

    # Compute the option payoff at each terminal node
    if option_type == 'call':
        option_values = np.maximum(terminal_prices - K, 0.0)
    elif option_type == 'put':
        option_values = np.maximum(K - terminal_prices, 0.0)
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'.")

    # Discount factor applied at each backward induction step
    discount = np.exp(-r * dt)

    # Backward induction: roll option values from expiry back to time zero.
    # At each step the value at a node is the discounted risk-neutral expectation
    # of its two successor nodes.
    for _ in range(n):
        option_values = discount * (p * option_values[:-1] + (1 - p) * option_values[1:])

    return float(option_values[0])


# =============================================================================
# MONTE CARLO (SIMULATION)
# =============================================================================

def monte_carlo(S, K, r, T, sigma, n_sims, option_type, seed=None):
    """
    Price a European option by simulating terminal asset prices under the
    risk-neutral measure and averaging discounted payoffs.

    Under geometric Brownian motion, the terminal price is:
        S_T = S * exp((r - 0.5 * sigma^2) * T + sigma * sqrt(T) * Z)
    where Z ~ N(0, 1). The 0.5 * sigma^2 drift correction (the Ito term)
    ensures the expectation of S_T equals S * exp(r * T) under the
    risk-neutral measure.

    Parameters
    ----------
    S : float
        Spot price of the underlying asset.
    K : float
        Strike price.
    r : float
        Risk-free interest rate (continuously compounded, annualised).
    T : float
        Time to expiration in years.
    sigma : float
        Annualised volatility.
    n_sims : int
        Number of simulation paths. More paths reduce standard error
        at the cost of computation time.
    option_type : str
        Either 'call' or 'put'.
    seed : int or None
        Random seed for reproducibility. Pass None to disable.

    Returns
    -------
    tuple of (float, float)
        (price, standard_error) where standard_error gives the uncertainty
        in the price estimate due to finite sampling.
    """
    rng = np.random.default_rng(seed)

    # Draw standard normal samples: one per simulation path
    Z = rng.standard_normal(n_sims)

    # Simulate terminal asset prices under the risk-neutral measure.
    # The drift term (r - 0.5 * sigma^2) is the Ito-corrected drift that
    # keeps E[S_T] = S * exp(rT).
    S_T = S * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * Z)

    # Compute payoff at each terminal price
    if option_type == 'call':
        payoffs = np.maximum(S_T - K, 0.0)
    elif option_type == 'put':
        payoffs = np.maximum(K - S_T, 0.0)
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'.")

    # Discount the mean payoff back to present value
    price = np.exp(-r * T) * np.mean(payoffs)

    # Standard error of the mean: measures simulation noise, falls as 1/sqrt(n)
    std_error = np.exp(-r * T) * np.std(payoffs, ddof=1) / np.sqrt(n_sims)

    return price, std_error


# =============================================================================
# RESULTS TABLE
# =============================================================================

def build_results_table(bs_call, bs_put, bin_call, bin_put, mc_call, mc_call_se,
                         mc_put, mc_put_se):
    """
    Assemble a comparison DataFrame from the outputs of all three pricing methods.

    Parameters
    ----------
    bs_call, bs_put : float
        Black-Scholes prices for call and put.
    bin_call, bin_put : float
        Binomial tree prices for call and put.
    mc_call, mc_put : float
        Monte Carlo prices for call and put.
    mc_call_se, mc_put_se : float
        Monte Carlo standard errors for call and put.

    Returns
    -------
    pd.DataFrame
        Rows are methods; columns are Call Price, Put Price, and notes
        where relevant (MC standard error).
    """
    data = {
        "Method":      ["Black-Scholes (analytical)",
                         f"Binomial Tree (n={N_STEPS})",
                         f"Monte Carlo (n={N_SIMS:,} sims)"],
        "Call Price":  [f"{bs_call:.4f}",
                         f"{bin_call:.4f}",
                         f"{mc_call:.4f}"],
        "Put Price":   [f"{bs_put:.4f}",
                         f"{bin_put:.4f}",
                         f"{mc_put:.4f}"],
        "Notes":       ["Analytical benchmark",
                         f"Diff vs BS: call {bin_call - bs_call:+.4f}, put {bin_put - bs_put:+.4f}",
                         f"SE: call {mc_call_se:.4f}, put {mc_put_se:.4f}"],
    }
    return pd.DataFrame(data).set_index("Method")


# =============================================================================
# MAIN
# =============================================================================

def main():
    # --- Validate inputs before any computation ---
    validate_inputs(S, K, R, T, SIGMA, N_STEPS, N_SIMS)

    # --- Black-Scholes ---
    bs_call = black_scholes(S, K, R, T, SIGMA, 'call')
    bs_put  = black_scholes(S, K, R, T, SIGMA, 'put')
    validate_price(bs_call, "BS call")
    validate_price(bs_put,  "BS put")

    # --- Binomial Tree ---
    bin_call = binomial_tree(S, K, R, T, SIGMA, N_STEPS, 'call')
    bin_put  = binomial_tree(S, K, R, T, SIGMA, N_STEPS, 'put')
    validate_price(bin_call, "Binomial call")
    validate_price(bin_put,  "Binomial put")

    # --- Monte Carlo ---
    mc_call, mc_call_se = monte_carlo(S, K, R, T, SIGMA, N_SIMS, 'call', seed=SEED)
    mc_put,  mc_put_se  = monte_carlo(S, K, R, T, SIGMA, N_SIMS, 'put',  seed=SEED)
    validate_price(mc_call, "MC call")
    validate_price(mc_put,  "MC put")

    # --- Print put-call parity check ---
    # For European options: C - P = S - K * exp(-rT)
    # This should hold exactly for BS, and approximately for the numerical methods.
    parity_lhs = bs_call - bs_put
    parity_rhs = S - K * np.exp(-R * T)
    print("Put-Call Parity Check (Black-Scholes)")
    print(f"  C - P        = {parity_lhs:.6f}")
    print(f"  S - K*exp(rT) = {parity_rhs:.6f}")
    print(f"  Difference   = {abs(parity_lhs - parity_rhs):.2e}")
    print()

    # --- Results table ---
    results = build_results_table(bs_call, bs_put, bin_call, bin_put,
                                   mc_call, mc_call_se, mc_put, mc_put_se)
    print("=" * 70)
    print("European Option Pricing Comparison")
    print(f"S={S}, K={K}, r={R}, T={T}, sigma={SIGMA}")
    print("=" * 70)
    print(results.to_string())
    print()
    print("The binomial tree and Monte Carlo prices converge to the")
    print("Black-Scholes price as n_steps and n_sims increase respectively.")


if __name__ == "__main__":
    main()