# 🧪 Interactive Quant & ML Labs

Zero-backend, client-side simulators built with pure JavaScript and responsive SVG. Adjust the sliders to build intuition for **Markowitz portfolio theory**, **Black-Scholes Greeks & AAD complexity**, and **XVA / CVA exposure profiles**.

For the underlying papers and textbooks, see **[Quantitative Finance & ML](finance-ml.md)**.

---

## 1. Markowitz Efficient Frontier & Sharpe Ratio

Explore how expected returns, volatilities, correlation ($\rho$), and the risk-free rate ($r_f$) shape the two-asset **Efficient Frontier** (Markowitz, 1952), the **Global Minimum Variance (GMV)** portfolio, the **Tangency (Max Sharpe)** portfolio, and the **Capital Allocation Line (CAL)**:

$$\mu_p = w_A \mu_A + w_B \mu_B, \qquad \sigma_p = \sqrt{w_A^2 \sigma_A^2 + w_B^2 \sigma_B^2 + 2 w_A w_B \rho \sigma_A \sigma_B}, \qquad \text{Sharpe} = \frac{\mu_p - r_f}{\sigma_p}$$

<div id="lab-markowitz" class="lab-panel"></div>

---

## 2. Black-Scholes, Greeks & AAD Complexity

Interactive European Call/Put pricer plotting option price vs. intrinsic payoff and **Delta** ($\Delta$). The bar chart below compares computational cost for $N$ risk factors: **Bump-and-Revalue (Finite Differences)** scales as $O(N)$, while **Reverse-Mode AAD** computes *all* Greeks simultaneously in roughly $4\times$ a single pricing run ($O(1)$ in $N$).

$$C(S, K, T, r, \sigma) = S\,\Phi(d_1) - K e^{-rT}\,\Phi(d_2), \qquad \bar{x}_i = \frac{\partial V}{\partial x_i} \quad \forall i \in \{1, \dots, N\}$$

<div id="lab-bs-aad" class="lab-panel"></div>

---

## 3. Interest Rate Swap Exposure Profile (EE / PFE) & CVA

Stylized analytical simulator illustrating the classic **Interest Rate Swap (IRS) exposure hump** — where duration decay $(T - t)$ competes with variance diffusion $\sqrt{t}$, peaking near $T/3$. Adjust rate volatility, counterparty spread, recovery rate, and PFE quantile to observe unilateral **CVA** impact:

$$\text{CVA} = (1 - R) \int_0^T DF(t)\,\text{EE}(t)\,d\mathbb{P}(\tau \le t), \qquad \lambda \approx \frac{s}{1 - R}$$

<div id="lab-xva-cva" class="lab-panel"></div>
