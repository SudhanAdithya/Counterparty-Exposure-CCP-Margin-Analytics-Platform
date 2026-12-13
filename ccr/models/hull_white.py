"""Hull-White one-factor model in G1++ form (Brigo & Mercurio, ch. 3).

    dx = -a x dt + sigma dW,   x(0) = 0,   r(t) = x(t) + phi(t)

phi is fitted so that the model reproduces the initial discount curve P^M(0, T) exactly.
Closed-form ZCBs make on-path pricing fully vectorised:

    P(t,T) = P^M(0,T)/P^M(0,t) * exp(0.5[V(t,T) - V(0,T) + V(0,t)] - B(t,T) x(t))
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from ccr.marketdata.curves import DiscountCurve, annual_schedule


@dataclass(frozen=True)
class HullWhite:
    a: float
    sigma: float
    curve: DiscountCurve

    # ---- deterministic building blocks
    def B(self, t, T):
        return (1.0 - np.exp(-self.a * (np.asarray(T) - np.asarray(t)))) / self.a

    def V(self, t, T):
        a, s = self.a, self.sigma
        tau = np.asarray(T, float) - np.asarray(t, float)
        return (s * s / (a * a)) * (tau + 2.0 / a * np.exp(-a * tau) - 0.5 / a * np.exp(-2 * a * tau) - 1.5 / a)

    def phi(self, t):
        a, s = self.a, self.sigma
        t = np.asarray(t, float)
        return self.curve.inst_forward(t) + s * s / (2 * a * a) * (1 - np.exp(-a * t)) ** 2

    def phi_integral(self, t):
        """int_0^t phi(u) du = -ln P^M(0,t) + V(0,t)/2."""
        t = np.asarray(t, float)
        return -np.log(self.curve.df(t)) + 0.5 * self.V(0.0, t)

    def zcb_A(self, t: float, T):
        """Deterministic part: P(t,T) = A(t,T) exp(-B(t,T) x)."""
        T = np.asarray(T, float)
        return self.curve.df(T) / self.curve.df(t) * np.exp(0.5 * (self.V(t, T) - self.V(0.0, T) + self.V(0.0, t)))

    def zcb(self, t: float, T, x):
        """P(t,T) on paths. x: [P]; T scalar -> [P]; T array [n] -> [P, n]."""
        T = np.asarray(T, float)
        A = self.zcb_A(t, T)
        B = self.B(t, T)
        x = np.asarray(x, float)
        if T.ndim == 0:
            return A * np.exp(-B * x)
        return A[None, :] * np.exp(-np.outer(x, B))

    def numeraire(self, t, I):
        """Bank account exp(int_0^t r) given I(t) = int_0^t x."""
        return np.exp(self.phi_integral(t) + I)

    # ---- exact transition moments of (x, I = int x, W_fx) over a step dt
    def step_cov(self, dt: float, rho: float = 0.0) -> np.ndarray:
        """Covariance of the step noises (x, I, W_fx). Uses series expansions in u = a*dt where the
        closed forms suffer catastrophic cancellation (lookback dates can be very close together)."""
        a, s = self.a, self.sigma
        u = a * dt
        om1 = -np.expm1(-u)                      # 1 - e^{-u}
        om2 = -np.expm1(-2 * u)                  # 1 - e^{-2u}
        var_x = s * s * om2 / (2 * a)
        # f(u) = u - 2(1-e^-u) + (1-e^-2u)/2 = sum_{n>=3} (-1)^n (2 - 2^{n-1}) u^n / n!
        # g(u) = u - (1-e^-u)               = sum_{n>=2} (-1)^n u^n / n!
        if u < 0.5:
            f = g = 0.0
            fact = 1.0
            for n in range(1, 25):
                fact *= n
                term = (-1) ** n * u ** n / fact
                if n >= 3:
                    f += (2 - 2 ** (n - 1)) * term
                if n >= 2:
                    g += term
        else:
            f = u - 2 * om1 + om2 / 2
            g = u - om1
        var_i = s * s / a ** 3 * f
        cov_xi = s * s / (2 * a * a) * om1 ** 2
        cov_xw = rho * s * om1 / a
        cov_iw = rho * s / a ** 2 * g
        return np.array([[var_x, cov_xi, cov_xw],
                         [cov_xi, var_i, cov_iw],
                         [cov_xw, cov_iw, dt]])

    # ---- analytic options (validation benchmarks)
    def zbp(self, T: float, S: float, X: float) -> float:
        """European put, expiry T, on a ZCB maturing at S, strike X (price at 0)."""
        a, s = self.a, self.sigma
        PT, PS = self.curve.df(T), self.curve.df(S)
        sp = s * np.sqrt((1 - np.exp(-2 * a * T)) / (2 * a)) * self.B(T, S)
        h = np.log(PS / (PT * X)) / sp + 0.5 * sp
        return float(X * PT * norm.cdf(-h + sp) - PS * norm.cdf(-h))

    def zbc(self, T: float, S: float, X: float) -> float:
        a, s = self.a, self.sigma
        PT, PS = self.curve.df(T), self.curve.df(S)
        sp = s * np.sqrt((1 - np.exp(-2 * a * T)) / (2 * a)) * self.B(T, S)
        h = np.log(PS / (PT * X)) / sp + 0.5 * sp
        return float(PS * norm.cdf(h) - X * PT * norm.cdf(h - sp))

    def jamshidian_swaption(self, expiry: float, pay_times, accruals, strike: float,
                            payer: bool = True, notional: float = 1.0) -> float:
        """European swaption on a swap starting at `expiry` (Jamshidian decomposition).

        Payer swaption = sum_i c_i ZBP(T0, T_i, X_i) with c_i = K tau_i (+1 at the last date) and
        X_i = P(T0, T_i; x*) where x* solves sum_i c_i P(T0, T_i; x*) = 1.
        """
        pay_times = np.asarray(pay_times, float)
        c = strike * np.asarray(accruals, float)
        c[-1] += 1.0
        A = self.zcb_A(expiry, pay_times)
        B = self.B(expiry, pay_times)
        f = lambda x: float(np.sum(c * A * np.exp(-B * x)) - 1.0)
        x_star = brentq(f, -2.0, 2.0, xtol=1e-14)
        X = A * np.exp(-B * x_star)
        opt = self.zbp if payer else self.zbc
        return notional * float(sum(ci * opt(expiry, Ti, Xi) for ci, Ti, Xi in zip(c, pay_times, X)))


def bachelier_swaption(annuity: float, fwd: float, strike: float, normal_vol: float,
                       expiry: float, payer: bool = True) -> float:
    sd = normal_vol * np.sqrt(expiry)
    d = (fwd - strike) / sd
    w = 1.0 if payer else -1.0
    return annuity * (w * (fwd - strike) * norm.cdf(w * d) + sd * norm.pdf(d))


def calibrate_sigma(curve: DiscountCurve, a: float, normal_vol: float,
                    expiry: float = 1.0, tenor: int = 10) -> float:
    """Pick sigma so the HW ATM payer swaption price equals the Bachelier price at `normal_vol`."""
    pay, acc = annual_schedule(expiry, expiry + tenor, 1)
    annuity = float(np.sum(acc * curve.df(pay)))
    fwd = float((curve.df(expiry) - curve.df(expiry + tenor)) / annuity)
    target = bachelier_swaption(annuity, fwd, fwd, normal_vol, expiry)

    def err(sig):
        return HullWhite(a, sig, curve).jamshidian_swaption(expiry, pay, acc, fwd) - target

    return float(brentq(err, 1e-5, 0.2, xtol=1e-12))
