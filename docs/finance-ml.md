# 📈 Quantitative Finance & ML

Dedicated track curating consecrated classical papers (including Markowitz Mean-Variance / Efficient Frontier, CAPM, Black-Scholes, Kelly, and Black-Litterman), market microstructure and optimal execution research, financial ML and backtesting literature, **XVA (CVA, DVA, FVA, KVA, MVA)**, **Adjoint Algorithmic Differentiation (AAD)**, landmark theses and university lecture notes, essential books, major quant certifications, and official quant docs, datasets, and libraries.

---

!!! tip "Try the Interactive Quant Labs"
    Explore live client-side simulators for the **[Markowitz Efficient Frontier, Black-Scholes Greeks & AAD Complexity, and IRS Exposure / CVA](labs.md)**.

## Key Equations

=== "Markowitz (1952)"
    $$\min_{\mathbf{w}} \; \mathbf{w}^\top \Sigma \mathbf{w} \qquad \text{s.t.} \quad \mathbf{w}^\top \boldsymbol{\mu} = \mu_p, \quad \mathbf{w}^\top \mathbf{1} = 1$$

=== "Black-Scholes PDE (1973)"
    $$\frac{\partial V}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} + r S \frac{\partial V}{\partial S} - r V = 0$$

=== "Unilateral CVA (XVA)"
    $$\text{CVA} = (1 - R) \int_0^T DF(t)\,\text{EE}(t)\,d\mathbb{P}(\tau \le t)$$

=== "Reverse-Mode AAD"
    $$\bar{x}_i = \sum_{j:\, i \to j} \bar{x}_j \frac{\partial x_j}{\partial x_i} \implies \text{cost}(\nabla V) \approx 4 \times \text{cost}(V)$$

---

## Research Papers

### Classical Portfolio Theory, Asset Pricing, Derivatives & Risk

| Year | Paper | Authors | Key Contribution |
| :---: | :--- | :--- | :--- |
| 1952 | **[Portfolio Selection](https://ideas.repec.org/a/bla/jfinan/v7y1952i1p77-91.html)** | Harry Markowitz | Modern Portfolio Theory (MPT), mean-variance optimization, and the **Efficient Frontier** (Nobel Prize 1990). |
| 1956 | **[A New Interpretation of Information Rate](https://doi.org/10.1002/j.1538-7305.1956.tb03809.x)** | John L. Kelly Jr. | The **Kelly Criterion** for optimal geometric growth and position sizing. |
| 1964 | **[Capital Asset Prices: A Theory of Market Equilibrium under Conditions of Risk](https://EconPapers.repec.org/RePEc:bla:jfinan:v:19:y:1964:i:3:p:425-442)** | William F. Sharpe | Capital Asset Pricing Model (**CAPM**) and systematic vs. idiosyncratic risk (Nobel Prize 1990). |
| 1970 | **[Efficient Capital Markets: A Review of Theory and Empirical Work](https://ideas.repec.org/a/bla/jfinan/v25y1970i2p383-417.html)** | Eugene F. Fama | **Efficient Market Hypothesis (EMH)**: weak, semi-strong, and strong forms (Nobel Prize 2013). |
| 1973 | **[The Pricing of Options and Corporate Liabilities](https://www.cs.princeton.edu/courses/archive/fall09/cos323/papers/black_scholes73.pdf)** | Fischer Black & Myron Scholes | **Black-Scholes** PDE and closed-form European option pricing formula (Nobel Prize 1997). |
| 1973 | **[Theory of Rational Option Pricing](https://ideas.repec.org/a/rje/bellje/v4y1973ispringp141-183.html)** | Robert C. Merton | Continuous-time stochastic calculus foundation for derivatives pricing (Nobel Prize 1997). |
| 1982 | **[Autoregressive Conditional Heteroscedasticity (ARCH)](https://EconPapers.repec.org/RePEc:ecm:emetrp:v:50:y:1982:i:4:p:987-1007)** | Robert F. Engle | Time-varying volatility clustering models (Nobel Prize 2003). |
| 1985 | **[Continuous Auctions and Insider Trading](https://EconPapers.repec.org/RePEc:ecm:emetrp:v:53:y:1985:i:6:p:1315-35)** | Albert S. Kyle | Market microstructure theory, information asymmetry, and **Kyle's Lambda** price impact. |
| 1992 | **[Global Portfolio Optimization](https://api.semanticscholar.org/CorpusID:154542150)** | Fischer Black & Robert Litterman | **Black-Litterman Model**: Bayesian blending of market equilibrium with investor views to stabilize Markowitz optimization. |
| 1993 | **[Common Risk Factors in the Returns on Stocks and Bonds](https://EconPapers.repec.org/RePEc:eee:jfinec:v:33:y:1993:i:1:p:3-56)** | Eugene F. Fama & Kenneth R. French | **Fama-French Three-Factor Model** (Market, Size/SMB, Value/HML). |
| 1993 | **[A Closed-Form Solution for Options with Stochastic Volatility](https://academic.oup.com/rfs/article-abstract/6/2/327/1595736)** | Steven L. Heston | The **Heston Model** for stochastic volatility and implied volatility smiles. |
| 1999 | **[Coherent Measures of Risk](https://EconPapers.repec.org/RePEc:bla:mathfi:v:9:y:1999:i:3:p:203-228)** | Artzner, Delbaen, Eber & Heath | Axiomatic risk theory proving why Expected Shortfall (CVaR) is coherent while VaR is not. |

### Market Microstructure & Optimal Execution

| Year | Paper | Authors | Key Contribution |
| :---: | :--- | :--- | :--- |
| 2001 | **[Optimal Execution of Portfolio Transactions](https://doi.org/10.21314/JOR.2001.041)** | Robert Almgren & Neil Chriss | Canonical **Almgren-Chriss** execution frontier balancing market impact vs. timing risk. |
| 2006 | **[Reinforcement Learning for Optimized Trade Execution](https://www.seas.upenn.edu/~mkearns/papers/rlexec.pdf)** | Nevmyvaka, Feng & Kearns | Landmark empirical RL study on real limit-order-book execution. |
| 2008 | **[High-Frequency Trading in a Limit Order Book](https://math.nyu.edu/~avellane/HighFrequencyTrading.pdf)** | Marco Avellaneda & Sasha Stoikov | Classic optimal market-making quote model with inventory risk. |
| 2012 | **[Optimal Execution and Block Trade Pricing: A General Framework](https://arxiv.org/pdf/1210.6372)** | Guéant, Lehalle & Fernandez-Tapia | Mathematical framework for optimal liquidation and block pricing. |
| 2014 | **[The Price Impact of Order Book Events](https://arxiv.org/abs/1011.6402)** | Cont, Kukanov & Stoikov | **Order Flow Imbalance (OFI)** and linear short-term price impact. |
| 2015 | **[Volume Weighted Average Price Optimal Execution](https://arxiv.org/pdf/1509.08503)** | Guéant & Royer | Stochastic optimal control for VWAP execution schedules. |
| 2019 | **[Microstructure in the Machine Age](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3345183)** | Easley, López de Prado, O'Hara & Zhang | ML methods applied to high-frequency market microstructure. |

### Financial Machine Learning, Backtesting & Deep Hedging

| Year | Paper | Authors | Key Contribution |
| :---: | :--- | :--- | :--- |
| 2014 | **[The Probability of Backtest Overfitting (PBO)](https://ssrn.com/abstract=2326253)** | Bailey, Borwein, López de Prado & Zhu | Quantifying false discoveries from repeated strategy backtesting. |
| 2014 | **[The Deflated Sharpe Ratio](https://ssrn.com/abstract=2460551)** | Bailey & López de Prado | Correcting Sharpe ratios for selection bias, multiple testing, and non-normal returns. |
| 2016 | **[Building Diversified Portfolios that Outperform Out-of-Sample (HRP)](https://ssrn.com/abstract=2708678)** | Marcos López de Prado | **Hierarchical Risk Parity**: clustering alternative to unstable Markowitz covariance inversion. |
| 2016 | **[... and the Cross-Section of Expected Returns](https://ssrn.com/abstract=2249340)** | Harvey, Liu & Zhu | Taming the "factor zoo" with stricter multiple-testing hurdles (`t > 3.0`). |
| 2019 | **[Deep Hedging](https://arxiv.org/abs/1802.03042)** | Buehler, Gonon, Teichmann & Wood | Deep reinforcement learning for hedging derivatives under transaction costs and frictions. |
| 2020 | **[Empirical Asset Pricing via Machine Learning](https://www.nber.org/papers/w25398)** | Gu, Kelly & Xiu | Benchmark *Review of Financial Studies* comparison of ML models for equity return prediction. |
| 2023 | **[BloombergGPT: A Large Language Model for Finance](https://arxiv.org/abs/2303.17564)** | Wu et al. | Domain-specific 50B financial LLM pretraining and financial NLP benchmarks. |
| 2024 | **[The Virtue of Complexity in Return Prediction](https://www.nber.org/papers/w30217)** | Kelly, Malamud & Zhou | Theoretical and empirical analysis of high-dimensional return prediction models. |

### XVA & Counterparty Credit Risk (CVA, DVA, FVA, KVA, MVA)

| Year | Paper | Authors | Key Contribution |
| :---: | :--- | :--- | :--- |
| 2010 | **[Funding Beyond Discounting (SSRN Reference)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2727299)** | Vladimir Piterbarg | Launched post-crisis OIS/CSA collateralized discounting and FVA theory (see also Brigo et al.'s [self-financing analysis](https://arxiv.org/abs/1207.2316)). |
| 2011 | **[Partial Differential Equation Representations of Derivatives with Counterparty Risk and Funding Costs](https://ssrn.com/abstract=1605307)** | Christoph Burgard & Mats Kjaer | Derived semi-replication PDEs unifying CVA, DVA, and FVA under counterparty default. |
| 2012 | **[Funding, Collateral and Hedging](https://arxiv.org/abs/1210.3811)** | Pallavicini, Perini & Brigo | Formulated the recursive nonlinear valuation equation (PDE/FBSDE) proving XVA terms are non-additive. |
| 2013 | **[Funding Costs, Funding Strategies](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2027195)** | Christoph Burgard & Mats Kjaer | Showed how bank funding strategies and bond replication determine FVA and balance-sheet P&L. |
| 2014 | **[KVA: Capital Valuation Adjustment](https://arxiv.org/abs/1405.0515)** | Andrew Green, Chris Kenyon & Ian Dennis | Formalized pricing Basel III regulatory capital costs directly into derivatives via KVA. |
| 2014 | **[MVA: Initial Margin Valuation Adjustment by Replication and Regression](https://arxiv.org/abs/1405.0508)** | Andrew Green & Chris Kenyon | Quantified the funding cost of posting mandatory initial margin (IM) via regression/replication. |
| 2016 | **[Capital Valuation Adjustment and Funding Valuation Adjustment](https://arxiv.org/abs/1603.03012)** | Albanese, Caenazzo & Crépey | Unified bilateral portfolio framework connecting FVA, MVA, and KVA under balance-sheet constraints. |
| 2019 | **[Funding Value Adjustments](https://www.nber.org/papers/w23680)** | Leif Andersen, Darrell Duffie & Yang Song | Landmark *Journal of Finance* corporate-finance analysis resolving the FVA shareholder vs. creditor debate. |
| 2020 | **[Deep xVA Solver: A Neural Network-Based Counterparty Credit Risk Management Framework](https://arxiv.org/abs/2005.02633)** | Gnoatto, Picarelli & Reisinger | Applies deep BSDE solvers to high-dimensional nonlinear XVA valuation and hedging. |

### Adjoint Algorithmic Differentiation (AAD) & Fast Greeks

| Year | Paper | Authors | Key Contribution |
| :---: | :--- | :--- | :--- |
| 2006 | **[Smoking Adjoints: Fast Evaluation of Greeks in Monte Carlo Calculations](https://people.maths.ox.ac.uk/gilesm/files/NA-05-15.pdf)** | Mike B. Giles & Paul Glasserman | Foundational paper introducing reverse-mode AAD to finance for `O(1)` Monte Carlo Greeks regardless of parameter count. |
| 2011 | **[Fast Greeks by Algorithmic Differentiation](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1619626)** | Luca Capriotti | Systematic framework applying operator-overloading AAD to derivatives pricing and risk engines. |
| 2011 | **[Real-Time Counterparty Credit Risk Management in Monte Carlo](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1811341)** | Capriotti, Lee & Peacock | Combines AAD with Monte Carlo CVA to compute full portfolio counterparty risk Greeks in real time. |
| 2012 | **[Algorithmic Differentiation: Adjoint Greeks Made Easy](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1890903)** | Luca Capriotti & Mike Giles | Practitioner guide to checkpointing, memory-vs-speed trade-offs, and production AAD implementation. |
| 2017 | **[Automatic Backward Differentiation for American Monte-Carlo Algorithms](https://arxiv.org/abs/1707.04942)** | Christian Fries | Solves AAD through conditional expectations / least-squares regression for callable products and XVA exposure. |
| 2018 | **[Automatic Differentiation in Machine Learning: A Survey](https://arxiv.org/abs/1502.05767)** | Baydin, Pearlmutter, Radul & Siskind | Comprehensive mathematical survey unifying reverse-mode AAD in scientific computing with deep learning backpropagation. |

---

## Landmark Theses, Lecture Notes & Open Courseware

- **PhD Thesis (1900):** **[Théorie de la Spéculation — Louis Bachelier](https://archive.org/details/bachelier-theorie-de-la-speculation)** — Foundational doctoral thesis introducing Brownian motion to financial markets. `Free` `FR`
- **MIT OpenCourseWare:** **[18.S096 — Topics in Mathematics with Applications in Finance](https://ocw.mit.edu/courses/18-s096-topics-in-mathematics-with-applications-in-finance-fall-2013/)** — Full lecture videos, notes, and problem sets on stochastic calculus, portfolio theory, and options. `Free` `EN`
- **Columbia University Lecture Notes:** **[Foundations of Financial Engineering (Martin Haugh)](https://www.columbia.edu/~mh2078/FoundationsFE/FoundationsFE.html)** — Graduate notes covering martingales, arbitrage pricing, risk management, and portfolio optimization. `Free` `EN`
- **ETH Zurich Slide Deck (2017):** **[Machine Learning in Mathematical Finance — Josef Teichmann](https://ethz.ch/content/dam/ethz/special-interest/math/imsf-dam/documents/ETH%20Practitioner%20Seminar%20in%20Financial%20and%20Insurance%20Mathematics/talk_eth_Teichmann_151217.pdf)** — Mathematical finance perspective on deep learning and hedging. `Free` `EN`
- **Open Lectures:** **[QuantEcon](https://quantecon.org/)** — Open-source Python and Julia quantitative economics, time series, and dynamic programming lectures. `Free` `EN`

---

## Books

### Classical Quantitative Finance & Derivatives

<div class="book-grid" markdown="1">

<div class="book-card" markdown="1">
<img class="book-cover" src="https://covers.openlibrary.org/b/isbn/0070248826-M.jpg?default=false" alt="Active Portfolio Management" width="68" loading="lazy">
<div class="book-body" markdown="1">

***Active Portfolio Management*** — Quantitative framework for alpha forecasting, information ratio, and portfolio construction (Grinold & Kahn). [Amazon](https://www.amazon.com/dp/0070248826/) `EN`

</div>
</div>

<div class="book-card" markdown="1">
<img class="book-cover" src="https://covers.openlibrary.org/b/isbn/1119990726-M.jpg?default=false" alt="Expected Returns" width="68" loading="lazy">
<div class="book-body" markdown="1">

***Expected Returns*** — Comprehensive practitioner guide to asset class and factor risk premia (Antti Ilmanen). [Amazon](https://www.amazon.com/dp/1119990726/) `EN`

</div>
</div>

<div class="book-card" markdown="1">
<img class="book-cover" src="https://covers.openlibrary.org/b/id/87764-M.jpg" alt="Options, Futures, and Other Derivatives" width="68" loading="lazy">
<div class="book-body" markdown="1">

***Options, Futures, and Other Derivatives*** — Industry-standard reference on pricing, hedging, and derivatives markets (John C. Hull). [Amazon](https://www.amazon.com/dp/013693997X/) `EN`

</div>
</div>

<div class="book-card" markdown="1">
<img class="book-cover" src="https://covers.openlibrary.org/b/isbn/0691166277-M.jpg?default=false" alt="Quantitative Risk Management" width="68" loading="lazy">
<div class="book-body" markdown="1">

***Quantitative Risk Management*** — Standard graduate reference on market, credit, and extreme value risk (McNeil, Frey & Embrechts). [Amazon](https://www.amazon.com/dp/B00VVV48V4/) · [Tutorial Site](https://qrmtutorial.org/) `EN`

</div>
</div>

<div class="book-card" markdown="1">
<img class="book-cover" src="https://covers.openlibrary.org/b/isbn/9780387401010-M.jpg?default=false" alt="Stochastic Calculus for Finance II: Continuous-Time Models" width="68" loading="lazy">
<div class="book-body" markdown="1">

***Stochastic Calculus for Finance II: Continuous-Time Models*** — Classic graduate textbook on Brownian motion, Itô calculus, and martingale pricing (Steven E. Shreve). [Springer](https://link.springer.com/book/9780387401010) · [Amazon](https://www.amazon.com/dp/0387401016/) `EN`

</div>
</div>

<div class="book-card" markdown="1">
<img class="book-cover" src="https://covers.openlibrary.org/b/isbn/9780471792512-M.jpg?default=false" alt="The Volatility Surface: A Practitioner's Guide" width="68" loading="lazy">
<div class="book-body" markdown="1">

***The Volatility Surface: A Practitioner's Guide*** — Implied volatility modeling, local vs. stochastic volatility, and option smiles (Jim Gatheral). [Wiley](https://www.wiley.com/en-us/The+Volatility+Surface%3A+A+Practitioner%27s+Guide-p-9780471792512) `EN`

</div>
</div>

</div>

### Financial Machine Learning & Python

<div class="book-grid" markdown="1">

<div class="book-card" markdown="1">
<img class="book-cover" src="https://covers.openlibrary.org/b/id/9224592-M.jpg" alt="Advances in Financial Machine Learning" width="68" loading="lazy">
<div class="book-body" markdown="1">

***Advances in Financial Machine Learning*** — Marcos López de Prado's landmark guide to labeling, purging, backtesting, and feature importance for financial data. [Amazon](https://www.amazon.com/dp/B079KLDW21/) `EN`

</div>
</div>

<div class="book-card" markdown="1">
<img class="book-cover" src="https://covers.openlibrary.org/b/id/9233410-M.jpg" alt="Big Data and Machine Learning in Quantitative Investment" width="68" loading="lazy">
<div class="book-body" markdown="1">

***Big Data and Machine Learning in Quantitative Investment*** — Practical essays covering alternative data, NLP, and factor modeling in quant funds. [Amazon](https://www.amazon.com/dp/B07LC5RGK4/) `EN`

</div>
</div>

<div class="book-card" markdown="1">
<img class="book-cover" src="https://covers.openlibrary.org/b/id/9414830-M.jpg" alt="Derivatives Analytics with Python" width="68" loading="lazy">
<div class="book-body" markdown="1">

***Derivatives Analytics with Python*** — Data analysis, simulation, calibration, and hedging for options and derivatives. [Amazon](https://www.amazon.com/dp/B0104CGB1A/) `EN`

</div>
</div>

<div class="book-card" markdown="1">
<img class="book-cover" src="https://covers.openlibrary.org/b/id/11979900-M.jpg" alt="Machine Learning for Algorithmic Trading (Companion Code)" width="68" loading="lazy">
<div class="book-body" markdown="1">

***Machine Learning for Algorithmic Trading (Companion Code)*** — Open-source notebooks covering alpha factors, NLP, deep learning, and backtesting (Stefan Jansen). [GitHub](https://github.com/stefan-jansen/machine-learning-for-trading) `Free` `EN`

</div>
</div>

<div class="book-card" markdown="1">
<img class="book-cover" src="https://covers.openlibrary.org/b/id/14739379-M.jpg" alt="Machine Learning for Asset Managers" width="68" loading="lazy">
<div class="book-body" markdown="1">

***Machine Learning for Asset Managers*** — Portfolio construction, denoising covariance matrices, and clustering techniques (López de Prado). [Amazon](https://www.amazon.com/dp/B08461XP7R/) `EN`

</div>
</div>

<div class="book-card" markdown="1">
<img class="book-cover" src="https://covers.openlibrary.org/b/isbn/3030410676-M.jpg?default=false" alt="Machine Learning in Finance: From Theory to Practice" width="68" loading="lazy">
<div class="book-body" markdown="1">

***Machine Learning in Finance: From Theory to Practice*** — Bridging reinforcement learning, neural networks, and stochastic control for finance. [Amazon](https://www.amazon.com/dp/3030410676/) `EN`

</div>
</div>

<div class="book-card" markdown="1">
<img class="book-cover" src="https://covers.openlibrary.org/b/id/8513533-M.jpg" alt="Python for Finance: Mastering Data-Driven Finance" width="68" loading="lazy">
<div class="book-body" markdown="1">

***Python for Finance: Mastering Data-Driven Finance*** — Classic guide to scientific Python for financial modeling (Yves Hilpisch). [Amazon](https://www.amazon.com/dp/B07L8NMW2P/) `EN`

</div>
</div>

</div>

### XVA, Counterparty Credit Risk & AAD

<div class="book-grid" markdown="1">

<div class="book-card" markdown="1">
<img class="book-cover" src="https://covers.openlibrary.org/b/isbn/9780470748466-M.jpg?default=false" alt="Counterparty Credit Risk, Collateral and Funding" width="68" loading="lazy">
<div class="book-body" markdown="1">

***Counterparty Credit Risk, Collateral and Funding*** — Rigorous multi-asset-class mathematical treatment of CCR, CSA collateral, and nonlinear XVA valuation (Brigo, Morini & Pallavicini). [Wiley](https://www.wiley.com/en-us/Counterparty+Credit+Risk%2C+Collateral+and+Funding%3A+With+Pricing+Cases+For+All+Asset+Classes-p-9780470748466) `EN`

</div>
</div>

<div class="book-card" markdown="1">
<img class="book-cover" src="https://covers.openlibrary.org/b/id/7540911-M.jpg" alt="Counterparty Risk and Funding: A Tale of Two Puzzles" width="68" loading="lazy">
<div class="book-body" markdown="1">

***Counterparty Risk and Funding: A Tale of Two Puzzles*** — Advanced BSDE and martingale formulation of counterparty risk and funding (Crépey, Bielecki & Brigo). [Routledge](https://www.routledge.com/Counterparty-Risk-and-Funding-A-Tale-of-Two-Puzzles/Crepey-Bielecki-Brigo/p/book/9780367740061) `EN`

</div>
</div>

<div class="book-card" markdown="1">
<img class="book-cover" src="https://covers.openlibrary.org/b/id/1659604-M.jpg" alt="Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation (2nd Ed.)" width="68" loading="lazy">
<div class="book-body" markdown="1">

***Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation (2nd Ed.)*** — The mathematical bible of forward/reverse-mode AD, checkpointing, and complexity bounds (Griewank & Walther). [SIAM](https://epubs.siam.org/doi/book/10.1137/1.9780898718645) `EN`

</div>
</div>

<div class="book-card" markdown="1">
<img class="book-cover" src="https://covers.openlibrary.org/b/id/12423384-M.jpg" alt="Modern Computational Finance: AAD and Parallel Simulations" width="68" loading="lazy">
<div class="book-body" markdown="1">

***Modern Computational Finance: AAD and Parallel Simulations*** — Definitive C++ practitioner guide to production AAD, tape design, checkpointing, and parallel Monte Carlo (Antoine Savine). [Wiley](https://www.wiley.com/en-us/Modern+Computational+Finance%3A+AAD+and+Parallel+Simulations-p-9781119539452) · [GitHub (`CompFinance`)](https://github.com/asavine/CompFinance) `EN`

</div>
</div>

<div class="book-card" markdown="1">
<div class="book-cover-fallback"><span>AAD / SIAM</span><span>The Art of Diff. Programs</span></div>
<div class="book-body" markdown="1">

***The Art of Differentiating Computer Programs: An Introduction to Algorithmic Differentiation*** — Practical compiler and software-engineering guide to AD/AAD implementation (Uwe Naumann). [SIAM](https://epubs.siam.org/doi/book/10.1137/1.9781611972078) `EN`

</div>
</div>

<div class="book-card" markdown="1">
<img class="book-cover" src="https://covers.openlibrary.org/b/id/13812416-M.jpg" alt="The xVA Challenge: A Valuation Adjustment Framework for Modern Derivatives Markets (5th Ed.)" width="68" loading="lazy">
<div class="book-body" markdown="1">

***The xVA Challenge: A Valuation Adjustment Framework for Modern Derivatives Markets (5th Ed.)*** — Standard practitioner bible covering CVA, DVA, FVA, MVA, KVA, SIMM, and central clearing (Jon Gregory). [Wiley](https://www.wiley.com/en-us/The+xVA+Challenge%3A+A+Valuation+Adjustment+Framework+for+Modern+Derivatives+Markets%2C+5th+Edition-p-9781394354450) `EN`

</div>
</div>

<div class="book-card" markdown="1">
<img class="book-cover" src="https://covers.openlibrary.org/b/isbn/9781118556788-M.jpg?default=false" alt="XVA: Credit, Funding and Capital Valuation Adjustments" width="68" loading="lazy">
<div class="book-body" markdown="1">

***XVA: Credit, Funding and Capital Valuation Adjustments*** — Practitioner deep dive into pricing, replication, hedging, and capital allocation across the XVA stack (Andrew Green). [Wiley](https://www.wiley.com/en-us/XVA%3A+Credit%2C+Funding+and+Capital+Valuation+Adjustments-p-9781118556788) `EN`

</div>
</div>

<div class="book-card" markdown="1">
<img class="book-cover" src="https://covers.openlibrary.org/b/isbn/1137448199-M.jpg?default=false" alt="XVA Desks — A New Era for Risk Management" width="68" loading="lazy">
<div class="book-body" markdown="1">

***XVA Desks — A New Era for Risk Management*** — Desk-level architecture, governance, and risk management for XVA books (Ignacio Ruiz). [Amazon](https://www.amazon.com/dp/1137448199/) `EN`

</div>
</div>

</div>

---

## Certifications, Degrees & Career Benchmarks

| Credential / Program | Organization | Focus & Ideal Quant Track |
| :--- | :--- | :--- |
| **[Certificate in Quantitative Finance (CQF)](https://www.cqf.com/)** | CQF Institute | Applied quant finance, stochastic calculus, derivatives, and ML in finance |
| **[Chartered Financial Analyst (CFA)](https://www.cfainstitute.org)** | CFA Institute | Gold standard for asset management, portfolio construction, and buy-side quantamental roles |
| **[Financial Risk Manager (FRM)](https://www.garp.org)** | GARP | Industry benchmark for market, credit, liquidity, and quantitative risk management |
| **[Professional Risk Manager (PRM)](https://www.prmia.org)** | PRMIA | Mathematically rigorous quantitative risk management certification |
| **[Chartered Alternative Investment Analyst (CAIA)](https://caia.org)** | CAIA Association | Hedge funds, systematic/managed futures, and alternative investment strategies |
| **[Advanced Risk and Portfolio Management (ARPM)](https://www.arpm.co)** | ARPM | Intensive quantitative risk, portfolio construction, and data science bootcamp/certificate |
| **[MSc in Financial Engineering (MScFE)](https://wqu.org/programs/mscfe)** | WorldQuant University | Tuition-free online Master's integrating stochastic calculus, finance, and ML |
| **[QuantNet MFE Rankings](https://www.quantnet.com)** | QuantNet | Leading benchmark directory for comparing Master of Financial Engineering (MFE) programs |
| **[Machine Learning for Trading Specialization](https://www.coursera.org/specializations/machine-learning-trading)** | Coursera (Google Cloud / NYIF) | Applied ML workflows for systematic trading strategies |

---

## Essential Quant Docs, Datasets & Open-Source Libraries

### Datasets & Research Archives

- **[arXiv Quantitative Finance (`q-fin`)](https://arxiv.org/archive/q-fin)** — Primary open preprint archive for quantitative finance research. `Free`
- **[AQR Research Insights](https://www.aqr.com/Insights)** — Practitioner whitepapers and datasets on factor investing, risk parity, and macro. `Free`
- **[Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)** — Canonical empirical factor return datasets (SMB, HML, Momentum, Industry portfolios). `Free`

### Libraries & Engine Documentation

- **[Awesome Quant](https://github.com/wilsonfreitas/awesome-quant)** — Community directory of quant finance libraries across Python, R, C++, Julia, and Rust.
- **[NautilusTrader](https://nautilustrader.io/)** — High-performance Rust/Python event-driven backtesting and live algorithmic trading engine.
- **[PyPortfolioOpt](https://pyportfolioopt.readthedocs.io/)** — Python library implementing Markowitz efficient frontier, Black-Litterman, and HRP.
- **[QuantConnect / LEAN Docs](https://www.quantconnect.com/docs/)** — Algorithmic trading engine documentation and quantitative research guides.
- **[QuantLib](https://www.quantlib.org/)** — Industry-standard C++/Python library for derivatives pricing, yield curves, and risk.
- **[Riskfolio-Lib](https://github.com/dcajasn/Riskfolio-Lib)** — Portfolio optimization (mean-variance, CVaR, HRP, HERC, factor models).

### XVA & AAD Engines / Libraries

- **[Adept](https://github.com/rjhogan/Adept-2)** — Fast C++ expression-template reverse-mode automatic differentiation library.
- **[CppAD](https://github.com/coin-or/CppAD)** — Mature COIN-OR C++ package for forward and reverse algorithmic differentiation.
- **[Enzyme](https://github.com/EnzymeAD/Enzyme)** — LLVM compiler-level AD/AAD engine differentiating compiled C/C++/Rust/Julia code at IR level.
- **[Open Source Risk Engine (ORE)](https://opensourcerisk.org/)** ([GitHub](https://github.com/OpenSourceRisk/Engine)) — Production-grade C++/Python risk and XVA engine (CVA, DVA, FVA, MVA, KVA, SIMM) built on QuantLib.
- **[XAD](https://github.com/auto-differentiation/xad)** & **[QuantLib-Risks-Cpp](https://github.com/auto-differentiation/QuantLib-Risks-Cpp)** — Open-source C++/Python AAD library with native QuantLib integration for fast Greeks and XVA sensitivities.

---

## Communities, Blogs & Podcasts

- **Blogs & Labs:** **[Bloomberg AI](https://www.techatbloomberg.com/ai/)** · **[Man AHL Technology Group](https://www.man.com/technology)** · **[Insper - Finance Hub](https://www.financehub.community/)** (`PT-BR` / `EN`)
- **GitHub:** **[Finance Hub](https://github.com/Finance-Hub)** — Open-source quantitative finance libraries and notebooks.
- **Meetups & Talks:** **[Thalesians](https://thalesians.com/)** ([Meetup](https://www.meetup.com/thalesians/) · [YouTube](https://www.youtube.com/channel/UCre96Z3bjUBrZWppHIliRVw/videos)) — Global quant finance and AI seminar community.
- **Podcast:** **[AQR - The Curious Investor](https://open.spotify.com/show/1xN5mg9TuhyZ5oYi68bgY5)** — Factor investing, macro research, and quantitative strategy discussions.

---

<details markdown="1">
<summary><strong>Historical / Archived References (2020–2021)</strong></summary>

- **(2019) AI Pioneers in Investment Management** (`cfainstitute.org/-/media/documents/survey/AI-Pioneers-in-Investment-Management.ashx`) — Original PDF URL now returns `404`.
- **(2014) Machine Learning Algorithms with Applications in Finance — Eyal Gofer** (`cs.tau.ac.il/thesis/thesis/Gofer.Eyal-PhD.pdf`) — Original Tel Aviv University PDF URL now returns `404`.

</details>
