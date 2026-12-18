"""
m_check_algebra.py  --  symbolic check of every algebraic step in the theory
===========================================================================
The manuscript and its supplement derive Theorems 1-2, Propositions 1-4 and
Corollaries 1-2 by hand.  This script redoes each algebraic step with SymPy and stops
with a clear error if any step is wrong.  (The probabilistic steps -- ergodicity, the
law of large numbers -- are arguments, not algebra; the simulations check them.)

Checks (each must simplify to exactly zero, or be identically true)
  A1  stationary moments: mu = iota/(1-m) solves mu = m mu + iota; s^2 = mu/(1-m^2) solves
      s^2 = mu + m^2 s^2; Cov(x_t, x_{t+1}) = m(s^2 + mu^2) + iota mu - mu^2 = m s^2;
  A2  Theorem 1, second form: (rho^2 m s^2 + mu_y^2)/(rho^2 s^2 + mu_y + mu_y^2)
      = (m q + 1)/(q + 1 + 1/mu_y) with q = rho^2 s^2/mu_y^2;
  A3  Proposition 1: numerator - denominator of the second form = -(1-m) q - 1/mu_y, and
      lambda = m  <=>  mu_y = m/(1-m);
  A4  closed form (rho = 1, b = 0): lambda_inf = (m + iota(1+m))/(2 - m^2 + iota(1+m)), and
      its value at iota = m is m;
  A5  Proposition 2: d/du (A+u)/(B+u) = (B-A)/(B+u)^2 with B - A = (1-m)(2+m); and
      N'D - ND' = 2 + m^2 + iota(3 + 2m + m^2) for the derivative in m;
  A6  Corollary 1: rho^2 m s^2 / (Var(y) - E y) = m;
  A7  drift inequality: 1 + m x + iota <= (1+m)/2 (1+x)  <=>  x >= 1 + 2 iota/(1-m);
  A8  Theorem 2: E[y_t y_{t+1}] expands to rho^2 m (V + mu^2) + rho(rho iota + b) mu + rho b m mu
      + b(rho iota + b); with b = 0 and iota mu = (1 + G - m) mu^2 it equals
      rho^2 m V + rho^2 (1+G) mu^2, and the per-week ratio equals
      (1 + G + m Q)/(1 + Q + 1/(rho mu));
  A9  Corollary 2: with G = m - 1 + iota/mu, the per-week ratio equals A m + I;
  A10 Corollary 2 at the stationary mean reduces to Theorem 1 (rho general, b = 0);
  A11 Proposition 3: the scaled recursions c' = m c + 1, d' = m c + 1 + m^2 d reproduce
      mu' = iota c', V' = iota d' when mu = iota c, V = iota d;
  A12 Proposition 4: mu*_{t+1}(1 + e_{t+1}) = m_t mu*_t (1 + e_t) + iota gives
      1 + e_{t+1} = (1 - m_{t+1})/(1 - m_t) (1 + m_t e_t);
  A13 identity (2.3), exact form (fourth review): (g1 + ybar^2 (1 + ghat))/(g0 + ybar^2)
      = (1 + ghat + r1 kappa)/(1 + kappa); the sums themselves are checked in s12_checks.py (A1);
  A14 negative-binomial remark: Var(y) = rho^2 s^2 (1 + 1/k) + mu_y + mu_y^2/k.
Run from the project root:  python scripts/m_check_algebra.py
"""
import sys
import sympy as sp

m, io, rho, b, x, k = sp.symbols("m iota rho b x k", positive=True)
mu, V, G, Q, c, d = sp.symbols("mu V G Q c d", positive=True)
m1, e = sp.symbols("m1 e", real=True)
n_ok = 0


def zero(expr, label):
    global n_ok
    # together + cancel puts the expression over one denominator and cancels common
    # factors; for rational functions this decides exactly whether it is zero, and it is
    # far faster than sp.simplify.
    if sp.cancel(sp.together(expr)) != 0:
        sys.exit(f"STOP {label}: does not reduce to zero: {sp.factor(sp.cancel(sp.together(expr)))}")
    n_ok += 1


mu_s = io / (1 - m)
s2 = mu_s / (1 - m ** 2)
zero(mu_s - (m * mu_s + io), "A1 mean")
zero(s2 - (mu_s + m ** 2 * s2), "A1 variance")
zero(m * (s2 + mu_s ** 2) + io * mu_s - mu_s ** 2 - m * s2, "A1 covariance")

muy = rho * mu_s + b
lam1 = (rho ** 2 * m * s2 + muy ** 2) / (rho ** 2 * s2 + muy + muy ** 2)
q = rho ** 2 * s2 / muy ** 2
zero(lam1 - (m * q + 1) / (q + 1 + 1 / muy), "A2")
zero((m * q + 1) - (q + 1 + 1 / muy) - (-(1 - m) * q - 1 / muy), "A3 difference")
# lambda = m  <=>  (m q + 1) - m (q + 1 + 1/mu_y) = 0, and that expression equals
# 1 - m - m/mu_y, whose only root in mu_y is m/(1-m)
my = sp.symbols("my", positive=True)
qq = sp.symbols("qq", positive=True)
zero((m * qq + 1) - m * (qq + 1 + 1 / my) - (1 - m - m / my), "A3 condition")
zero((1 - m - m / my).subs(my, m / (1 - m)), "A3 root")

closed = (m + io * (1 + m)) / (2 - m ** 2 + io * (1 + m))
zero(lam1.subs({rho: 1, b: 0}) - closed, "A4 closed form")
zero(closed.subs(io, m) - m, "A4 value at iota = m")

u, A, B = sp.symbols("u A B")
zero(sp.diff((A + u) / (B + u), u) - (B - A) / (B + u) ** 2, "A5 derivative in u")
zero((2 - m ** 2) - m - (1 - m) * (2 + m), "A5 B - A")
N, D = m + io * (1 + m), 2 - m ** 2 + io * (1 + m)
zero(sp.diff(N, m) * D - N * sp.diff(D, m) - (2 + m ** 2 + io * (3 + 2 * m + m ** 2)), "A5 derivative in m")

zero(rho ** 2 * m * s2 / ((muy + rho ** 2 * s2) - muy) - m, "A6")

zero(((1 + m) / 2 * (1 + x) - (1 + m * x + io)) - (1 - m) / 2 * (x - (1 + 2 * io / (1 - m))), "A7")

Eyy_full = sp.expand((rho * m * (V + mu ** 2)) * rho + rho * (rho * io + b) * mu + rho * b * m * mu + b * (rho * io + b))
X = sp.symbols("X")   # conditional expectation route: E[(rho X + b)(rho(m X + iota) + b)]
Eyy_route = sp.expand((rho * X + b) * (rho * (m * X + io) + b)).subs(X ** 2, V + mu ** 2).subs(X, mu)
zero(Eyy_full - Eyy_route, "A8 expected product")
Eyy0 = rho ** 2 * m * (V + mu ** 2) + rho ** 2 * io * mu
zero(Eyy0.subs(io, (1 + G - m) * mu) - (rho ** 2 * m * V + rho ** 2 * (1 + G) * mu ** 2), "A8 substitution")
Ey2 = rho ** 2 * V + rho * mu + rho ** 2 * mu ** 2
perweek = (rho ** 2 * m * V + rho ** 2 * (1 + G) * mu ** 2) / Ey2
zero(perweek.subs(V, Q * mu ** 2) - (1 + G + m * Q) / (1 + Q + 1 / (rho * mu)), "A8 per-week form")

lam_t = (1 + G + m * Q) / (1 + Q + 1 / (rho * mu))
den = 1 + Q + 1 / (rho * mu)
zero(lam_t.subs(G, m - 1 + io / mu) - ((1 + Q) / den * m + (io / mu) / den), "A9")

Qs = s2 / mu_s ** 2
dec_stat = ((1 + Q) / den * m + (io / mu) / den).subs({Q: Qs, mu: mu_s})
zero(dec_stat - lam1.subs(b, 0), "A10")

zero((m * (io * c) + io) - io * (m * c + 1), "A11 mean")
zero((m * (io * c) + io + m ** 2 * (io * d)) - io * (m * c + 1 + m ** 2 * d), "A11 variance")

mus_t = io / (1 - m); mus_t1 = io / (1 - m1)
lhs_e = (m * mus_t * (1 + e) + io) / mus_t1          # = 1 + e_{t+1}
zero(lhs_e - (1 - m1) / (1 - m) * (1 + m * e), "A12")

g0, g1, yb, gh = sp.symbols("g0 g1 ybar ghat", positive=True)
zero((g1 + yb ** 2 * (1 + gh)) / (g0 + yb ** 2) - (1 + gh + (g1 / g0) * (g0 / yb ** 2)) / (1 + g0 / yb ** 2), "A13")

nu = sp.symbols("nu")
# E[Var(y|x)] + Var(E[y|x]) with Var(y|x) = nu + nu^2/k, nu = rho x + b, E nu = mu_y, Var nu = rho^2 s^2
mu_y, S2 = sp.symbols("mu_y S2", positive=True)
var_nb = (mu_y + (rho ** 2 * S2 + mu_y ** 2) / k) + rho ** 2 * S2
zero(var_nb - (rho ** 2 * S2 * (1 + 1 / k) + mu_y + mu_y ** 2 / k), "A14")
print(f"ALL {n_ok} ALGEBRAIC STEPS VERIFIED (A1-A14)")
