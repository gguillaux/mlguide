(function () {
  function normPDF(x) {
    return Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);
  }

  function normCDF(x) {
    const sign = x < 0 ? -1 : 1;
    const ax = Math.abs(x) / Math.sqrt(2);
    const t = 1 / (1 + 0.3275911 * ax);
    const y =
      1 -
      (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
        t) *
        Math.exp(-ax * ax);
    return 0.5 * (1 + sign * y);
  }

  function sliderHtml(id, label, min, max, step, value, fmt) {
    return (
      `<div class="lab-slider">` +
      `<label for="${id}"><span>${label}</span><span class="lab-val" id="${id}-val">${fmt(value)}</span></label>` +
      `<input id="${id}" type="range" min="${min}" max="${max}" step="${step}" value="${value}">` +
      `</div>`
    );
  }

  function statHtml(label, value) {
    return (
      `<div class="lab-stat">` +
      `<div class="lab-stat-label">${label}</div>` +
      `<div class="lab-stat-value">${value}</div>` +
      `</div>`
    );
  }

  /* ------------------------------------------------------------------------
     Lab 1: Markowitz Efficient Frontier & Sharpe Ratio Explorer
     ------------------------------------------------------------------------ */
  function initMarkowitz() {
    const root = document.getElementById("lab-markowitz");
    if (!root || root.dataset.mlgInit === "1") return;
    root.dataset.mlgInit = "1";

    root.innerHTML =
      `<div class="lab-layout">` +
      `<div class="lab-controls">` +
      sliderHtml("mk-muA", "Return μA", 2, 20, 0.5, 8, (v) => `${v}%`) +
      sliderHtml("mk-sigA", "Volatility σA", 5, 40, 0.5, 14, (v) => `${v}%`) +
      sliderHtml("mk-muB", "Return μB", 2, 25, 0.5, 14, (v) => `${v}%`) +
      sliderHtml("mk-sigB", "Volatility σB", 5, 45, 0.5, 24, (v) => `${v}%`) +
      sliderHtml("mk-rho", "Correlation ρ", -0.95, 0.95, 0.05, 0.15, (v) => Number(v).toFixed(2)) +
      sliderHtml("mk-rf", "Risk-Free rf", 0, 8, 0.25, 4, (v) => `${v}%`) +
      `</div>` +
      `<div class="lab-output">` +
      `<div class="lab-chart-wrap" id="mk-chart"></div>` +
      `<div class="lab-metrics" id="mk-metrics"></div>` +
      `</div></div>`;

    const ids = ["mk-muA", "mk-sigA", "mk-muB", "mk-sigB", "mk-rho", "mk-rf"];
    const els = Object.fromEntries(ids.map((id) => [id, root.querySelector(`#${id}`)]));

    function render() {
      const muA = Number(els["mk-muA"].value) / 100;
      const sigA = Number(els["mk-sigA"].value) / 100;
      const muB = Number(els["mk-muB"].value) / 100;
      const sigB = Number(els["mk-sigB"].value) / 100;
      const rho = Number(els["mk-rho"].value);
      const rf = Number(els["mk-rf"].value) / 100;

      root.querySelector("#mk-muA-val").textContent = `${(muA * 100).toFixed(1)}%`;
      root.querySelector("#mk-sigA-val").textContent = `${(sigA * 100).toFixed(1)}%`;
      root.querySelector("#mk-muB-val").textContent = `${(muB * 100).toFixed(1)}%`;
      root.querySelector("#mk-sigB-val").textContent = `${(sigB * 100).toFixed(1)}%`;
      root.querySelector("#mk-rho-val").textContent = rho.toFixed(2);
      root.querySelector("#mk-rf-val").textContent = `${(rf * 100).toFixed(2)}%`;

      const cov = rho * sigA * sigB;
      const pts = [];
      let bestSharpe = -Infinity;
      let tanPt = null;
      for (let i = 0; i <= 120; i += 1) {
        const wA = i / 120;
        const wB = 1 - wA;
        const mu = wA * muA + wB * muB;
        const v = Math.max(0, wA * wA * sigA * sigA + wB * wB * sigB * sigB + 2 * wA * wB * cov);
        const sig = Math.sqrt(v);
        const sharpe = sig > 1e-6 ? (mu - rf) / sig : 0;
        const pt = { wA, wB, mu, sig, sharpe };
        pts.push(pt);
        if (sharpe > bestSharpe) {
          bestSharpe = sharpe;
          tanPt = pt;
        }
      }

      const denom = sigA * sigA + sigB * sigB - 2 * cov;
      const wGmvRaw = denom > 1e-9 ? (sigB * sigB - cov) / denom : 0.5;
      const wGmv = Math.max(0, Math.min(1, wGmvRaw));
      const gmvMu = wGmv * muA + (1 - wGmv) * muB;
      const gmvSig = Math.sqrt(
        Math.max(0, wGmv * wGmv * sigA * sigA + (1 - wGmv) * (1 - wGmv) * sigB * sigB + 2 * wGmv * (1 - wGmv) * cov)
      );

      const effPts = pts.filter((p) => p.mu >= gmvMu - 1e-6).sort((a, b) => a.sig - b.sig);
      const ineffPts = pts.filter((p) => p.mu < gmvMu - 1e-6).sort((a, b) => a.sig - b.sig);

      const W = 560;
      const H = 300;
      const pad = { l: 48, r: 22, t: 20, b: 36 };
      const maxSig = Math.max(sigA, sigB, tanPt.sig) * 1.18;
      const minMu = Math.min(muA, muB, rf) - 0.015;
      const maxMu = Math.max(muA, muB, tanPt.mu, rf + bestSharpe * maxSig * 0.65) * 1.1;

      const x = (s) => pad.l + (s / maxSig) * (W - pad.l - pad.r);
      const y = (m) => H - pad.b - ((m - minMu) / (maxMu - minMu)) * (H - pad.t - pad.b);
      const pathStr = (arr) => arr.map((p, i) => `${i === 0 ? "M" : "L"}${x(p.sig).toFixed(1)},${y(p.mu).toFixed(1)}`).join(" ");

      let grid = "";
      for (let i = 0; i <= 4; i += 1) {
        const gs = (maxSig * i) / 4;
        const gm = minMu + ((maxMu - minMu) * i) / 4;
        grid += `<line x1="${x(gs).toFixed(1)}" y1="${pad.t}" x2="${x(gs).toFixed(1)}" y2="${H - pad.b}" stroke="currentColor" stroke-opacity="0.1"/>`;
        grid += `<text x="${x(gs).toFixed(1)}" y="${H - pad.b + 16}" text-anchor="middle" font-size="10" fill="currentColor" opacity="0.7">${(gs * 100).toFixed(0)}%</text>`;
        grid += `<line x1="${pad.l}" y1="${y(gm).toFixed(1)}" x2="${W - pad.r}" y2="${y(gm).toFixed(1)}" stroke="currentColor" stroke-opacity="0.1"/>`;
        grid += `<text x="${pad.l - 6}" y="${(y(gm) + 3).toFixed(1)}" text-anchor="end" font-size="10" fill="currentColor" opacity="0.7">${(gm * 100).toFixed(1)}%</text>`;
      }

      const calEndSig = Math.min(maxSig, Math.max(tanPt.sig * 1.35, maxSig * 0.9));
      const calEndMu = rf + bestSharpe * calEndSig;

      root.querySelector("#mk-chart").innerHTML =
        `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Markowitz Efficient Frontier chart">` +
        grid +
        `<line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="currentColor" stroke-opacity="0.4"/>` +
        `<line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="currentColor" stroke-opacity="0.4"/>` +
        `<text x="${(pad.l + W - pad.r) / 2}" y="${H - 4}" text-anchor="middle" font-size="11" fill="currentColor" opacity="0.8">Portfolio Volatility (σ)</text>` +
        `<text x="12" y="${(pad.t + H - pad.b) / 2}" text-anchor="middle" font-size="11" fill="currentColor" opacity="0.8" transform="rotate(-90 12 ${(pad.t + H - pad.b) / 2})">Expected Return (μ)</text>` +
        (ineffPts.length > 1 ? `<path d="${pathStr(ineffPts)}" fill="none" stroke="currentColor" stroke-opacity="0.4" stroke-width="2" stroke-dasharray="4 4"/>` : "") +
        (effPts.length > 1 ? `<path d="${pathStr(effPts)}" fill="none" stroke="var(--md-accent-fg-color)" stroke-width="3"/>` : "") +
        `<line x1="${x(0).toFixed(1)}" y1="${y(rf).toFixed(1)}" x2="${x(calEndSig).toFixed(1)}" y2="${y(calEndMu).toFixed(1)}" stroke="#f59e0b" stroke-width="2" stroke-dasharray="6 4"/>` +
        `<circle cx="${x(sigA).toFixed(1)}" cy="${y(muA).toFixed(1)}" r="5" fill="#6366f1"/>` +
        `<text x="${(x(sigA) + 8).toFixed(1)}" y="${(y(muA) + 4).toFixed(1)}" font-size="11" font-weight="600" fill="currentColor">A</text>` +
        `<circle cx="${x(sigB).toFixed(1)}" cy="${y(muB).toFixed(1)}" r="5" fill="#ec4899"/>` +
        `<text x="${(x(sigB) + 8).toFixed(1)}" y="${(y(muB) + 4).toFixed(1)}" font-size="11" font-weight="600" fill="currentColor">B</text>` +
        `<circle cx="${x(gmvSig).toFixed(1)}" cy="${y(gmvMu).toFixed(1)}" r="5.5" fill="#10b981"/>` +
        `<text x="${(x(gmvSig) + 8).toFixed(1)}" y="${(y(gmvMu) + 4).toFixed(1)}" font-size="10" font-weight="600" fill="#10b981">GMV</text>` +
        `<circle cx="${x(tanPt.sig).toFixed(1)}" cy="${y(tanPt.mu).toFixed(1)}" r="6" fill="#f59e0b" stroke="#fff" stroke-width="1.5"/>` +
        `<text x="${(x(tanPt.sig) + 8).toFixed(1)}" y="${(y(tanPt.mu) - 6).toFixed(1)}" font-size="10" font-weight="700" fill="#f59e0b">Max Sharpe</text>` +
        `</svg>`;

      const divGain = Math.min(sigA, sigB) - gmvSig;
      root.querySelector("#mk-metrics").innerHTML =
        statHtml("Max Sharpe", tanPt.sharpe.toFixed(2)) +
        statHtml("Tangency wA / wB", `${(tanPt.wA * 100).toFixed(0)}% / ${(tanPt.wB * 100).toFixed(0)}%`) +
        statHtml("Tangency μ / σ", `${(tanPt.mu * 100).toFixed(1)}% / ${(tanPt.sig * 100).toFixed(1)}%`) +
        statHtml("GMV Vol (Div. Gain)", `${(gmvSig * 100).toFixed(1)}% (-${(divGain * 100).toFixed(1)}%)`);
    }

    ids.forEach((id) => els[id].addEventListener("input", render));
    render();
  }

  /* ------------------------------------------------------------------------
     Lab 2: Black-Scholes Pricing, Greeks & AAD vs. Finite Differences
     ------------------------------------------------------------------------ */
  function initBsAad() {
    const root = document.getElementById("lab-bs-aad");
    if (!root || root.dataset.mlgInit === "1") return;
    root.dataset.mlgInit = "1";

    root.innerHTML =
      `<div class="lab-layout">` +
      `<div class="lab-controls">` +
      `<div class="lab-toggle-group">` +
      `<button type="button" class="lab-toggle-btn active" data-type="call">Call</button>` +
      `<button type="button" class="lab-toggle-btn" data-type="put">Put</button>` +
      `</div>` +
      sliderHtml("bs-S", "Spot S", 50, 150, 1, 100, (v) => `$${v}`) +
      sliderHtml("bs-K", "Strike K", 50, 150, 1, 100, (v) => `$${v}`) +
      sliderHtml("bs-T", "Maturity T", 0.1, 3.0, 0.05, 1.0, (v) => `${Number(v).toFixed(2)}y`) +
      sliderHtml("bs-sig", "Volatility σ", 5, 80, 1, 25, (v) => `${v}%`) +
      sliderHtml("bs-r", "Rate r", 0, 10, 0.25, 4, (v) => `${v}%`) +
      sliderHtml("bs-N", "Risk Factors N (AAD)", 1, 500, 1, 100, (v) => `${v}`) +
      `</div>` +
      `<div class="lab-output">` +
      `<div class="lab-chart-wrap" id="bs-chart"></div>` +
      `<div class="lab-metrics" id="bs-metrics"></div>` +
      `<div class="aad-compare" id="bs-aad-box"></div>` +
      `</div></div>`;

    let optType = "call";
    const btns = Array.from(root.querySelectorAll(".lab-toggle-btn"));
    btns.forEach((b) =>
      b.addEventListener("click", () => {
        optType = b.dataset.type;
        btns.forEach((x) => x.classList.toggle("active", x === b));
        render();
      })
    );

    const ids = ["bs-S", "bs-K", "bs-T", "bs-sig", "bs-r", "bs-N"];
    const els = Object.fromEntries(ids.map((id) => [id, root.querySelector(`#${id}`)]));

    function bs(S, K, T, sig, r, type) {
      const srt = sig * Math.sqrt(T);
      const d1 = (Math.log(S / K) + (r + 0.5 * sig * sig) * T) / srt;
      const d2 = d1 - srt;
      const disc = Math.exp(-r * T);
      const price =
        type === "call" ? S * normCDF(d1) - K * disc * normCDF(d2) : K * disc * normCDF(-d2) - S * normCDF(-d1);
      const delta = type === "call" ? normCDF(d1) : normCDF(d1) - 1;
      const gamma = normPDF(d1) / (S * srt);
      const vega = (S * normPDF(d1) * Math.sqrt(T)) / 100;
      const thetaAnnual =
        type === "call"
          ? -(S * normPDF(d1) * sig) / (2 * Math.sqrt(T)) - r * K * disc * normCDF(d2)
          : -(S * normPDF(d1) * sig) / (2 * Math.sqrt(T)) + r * K * disc * normCDF(-d2);
      const theta = thetaAnnual / 365;
      const rho =
        type === "call" ? (K * T * disc * normCDF(d2)) / 100 : -(K * T * disc * normCDF(-d2)) / 100;
      return { price, delta, gamma, vega, theta, rho };
    }

    function render() {
      const S = Number(els["bs-S"].value);
      const K = Number(els["bs-K"].value);
      const T = Number(els["bs-T"].value);
      const sig = Number(els["bs-sig"].value) / 100;
      const r = Number(els["bs-r"].value) / 100;
      const N = Number(els["bs-N"].value);

      root.querySelector("#bs-S-val").textContent = `$${S}`;
      root.querySelector("#bs-K-val").textContent = `$${K}`;
      root.querySelector("#bs-T-val").textContent = `${T.toFixed(2)}y`;
      root.querySelector("#bs-sig-val").textContent = `${(sig * 100).toFixed(0)}%`;
      root.querySelector("#bs-r-val").textContent = `${(r * 100).toFixed(2)}%`;
      root.querySelector("#bs-N-val").textContent = `${N}`;

      const res = bs(S, K, T, sig, r, optType);

      const sMin = K * 0.5;
      const sMax = K * 1.5;
      const curve = [];
      let maxP = 10;
      for (let i = 0; i <= 80; i += 1) {
        const si = sMin + ((sMax - sMin) * i) / 80;
        const g = bs(si, K, T, sig, r, optType);
        const payoff = optType === "call" ? Math.max(0, si - K) : Math.max(0, K - si);
        curve.push({ si, price: g.price, payoff, delta: g.delta });
        if (g.price > maxP) maxP = g.price;
      }
      maxP *= 1.12;

      const W = 560;
      const H = 270;
      const pad = { l: 46, r: 46, t: 18, b: 36 };
      const x = (s) => pad.l + ((s - sMin) / (sMax - sMin)) * (W - pad.l - pad.r);
      const yP = (p) => H - pad.b - (p / maxP) * (H - pad.t - pad.b);
      const yD = (d) =>
        optType === "call"
          ? H - pad.b - d * (H - pad.t - pad.b)
          : H - pad.b - (d + 1) * (H - pad.t - pad.b);

      const pPath = curve.map((c, i) => `${i === 0 ? "M" : "L"}${x(c.si).toFixed(1)},${yP(c.price).toFixed(1)}`).join(" ");
      const payPath = curve.map((c, i) => `${i === 0 ? "M" : "L"}${x(c.si).toFixed(1)},${yP(c.payoff).toFixed(1)}`).join(" ");
      const dPath = curve.map((c, i) => `${i === 0 ? "M" : "L"}${x(c.si).toFixed(1)},${yD(c.delta).toFixed(1)}`).join(" ");
      const curS = Math.max(sMin, Math.min(sMax, S));

      let grid = "";
      for (let i = 0; i <= 4; i += 1) {
        const gs = sMin + ((sMax - sMin) * i) / 4;
        const gp = (maxP * i) / 4;
        const gd = optType === "call" ? i / 4 : -1 + i / 4;
        grid += `<line x1="${pad.l}" y1="${yP(gp).toFixed(1)}" x2="${W - pad.r}" y2="${yP(gp).toFixed(1)}" stroke="currentColor" stroke-opacity="0.1"/>`;
        grid += `<text x="${pad.l - 6}" y="${(yP(gp) + 3).toFixed(1)}" text-anchor="end" font-size="10" fill="currentColor" opacity="0.7">$${gp.toFixed(0)}</text>`;
        grid += `<text x="${W - pad.r + 6}" y="${(yP(gp) + 3).toFixed(1)}" text-anchor="start" font-size="10" fill="#f59e0b">${gd.toFixed(2)}</text>`;
        grid += `<text x="${x(gs).toFixed(1)}" y="${H - pad.b + 16}" text-anchor="middle" font-size="10" fill="currentColor" opacity="0.7">${gs.toFixed(0)}</text>`;
      }

      root.querySelector("#bs-chart").innerHTML =
        `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Black-Scholes price and Delta chart">` +
        grid +
        `<line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="currentColor" stroke-opacity="0.4"/>` +
        `<line x1="${x(curS).toFixed(1)}" y1="${pad.t}" x2="${x(curS).toFixed(1)}" y2="${H - pad.b}" stroke="currentColor" stroke-opacity="0.45" stroke-dasharray="3 3"/>` +
        `<path d="${payPath}" fill="none" stroke="currentColor" stroke-opacity="0.4" stroke-width="1.8" stroke-dasharray="5 4"/>` +
        `<path d="${pPath}" fill="none" stroke="var(--md-accent-fg-color)" stroke-width="2.8"/>` +
        `<path d="${dPath}" fill="none" stroke="#f59e0b" stroke-width="2"/>` +
        `<text x="${(pad.l + W - pad.r) / 2}" y="${H - 4}" text-anchor="middle" font-size="11" fill="currentColor" opacity="0.8">Spot Price (S) — Teal: Price | Dashed: Payoff | Amber: Delta (Δ)</text>` +
        `</svg>`;

      root.querySelector("#bs-metrics").innerHTML =
        statHtml("Price", `$${res.price.toFixed(2)}`) +
        statHtml("Delta (Δ)", res.delta.toFixed(3)) +
        statHtml("Gamma (Γ)", res.gamma.toFixed(4)) +
        statHtml("Vega (1%)", res.vega.toFixed(3)) +
        statHtml("Theta (/day)", res.theta.toFixed(3)) +
        statHtml("Rho (1%)", res.rho.toFixed(3));

      const fdCost = N + 1;
      const aadCost = 4;
      const maxCost = Math.max(fdCost, aadCost);
      const speedup = (fdCost / aadCost).toFixed(1);
      root.querySelector("#bs-aad-box").innerHTML =
        `<strong>Computational Cost for ${N} Sensitivities (All Greeks Simultaneously):</strong>` +
        `<div class="aad-row">` +
        `<div class="aad-row-label"><span>Bump-and-Revalue (Finite Differences) — O(N)</span><span>${fdCost}× pricing runs</span></div>` +
        `<div class="aad-bar-track"><div class="aad-bar-fill aad-bar-fd" style="width:${(fdCost / maxCost) * 100}%"></div></div>` +
        `</div>` +
        `<div class="aad-row">` +
        `<div class="aad-row-label"><span>Reverse-Mode AAD — O(1) (typical ≈ 4×)</span><span>${aadCost}× pricing runs (~${speedup}× faster)</span></div>` +
        `<div class="aad-bar-track"><div class="aad-bar-fill aad-bar-aad" style="width:${Math.max(2, (aadCost / maxCost) * 100)}%"></div></div>` +
        `</div>`;
    }

    ids.forEach((id) => els[id].addEventListener("input", render));
    render();
  }

  /* ------------------------------------------------------------------------
     Lab 3: IRS Exposure Profile (EE / PFE) & Unilateral CVA Calculator
     ------------------------------------------------------------------------ */
  function initXvaCva() {
    const root = document.getElementById("lab-xva-cva");
    if (!root || root.dataset.mlgInit === "1") return;
    root.dataset.mlgInit = "1";

    root.innerHTML =
      `<div class="lab-layout">` +
      `<div class="lab-controls">` +
      sliderHtml("xva-not", "Notional", 1, 100, 1, 10, (v) => `$${v}M`) +
      sliderHtml("xva-T", "Maturity T", 2, 20, 1, 10, (v) => `${v}y`) +
      sliderHtml("xva-vol", "Rate Vol σr", 20, 150, 5, 75, (v) => `${v} bps`) +
      sliderHtml("xva-spd", "Credit Spread s", 25, 500, 5, 150, (v) => `${v} bps`) +
      sliderHtml("xva-rec", "Recovery R", 0, 70, 5, 40, (v) => `${v}%`) +
      `<div class="lab-toggle-group">` +
      `<button type="button" class="lab-toggle-btn" data-q="95">95%</button>` +
      `<button type="button" class="lab-toggle-btn active" data-q="97.5">97.5%</button>` +
      `<button type="button" class="lab-toggle-btn" data-q="99">99%</button>` +
      `</div>` +
      `</div>` +
      `<div class="lab-output">` +
      `<div class="lab-chart-wrap" id="xva-chart"></div>` +
      `<div class="lab-metrics" id="xva-metrics"></div>` +
      `</div></div>`;

    const zMap = { "95": 1.645, "97.5": 1.96, "99": 2.326 };
    let qKey = "97.5";
    const qBtns = Array.from(root.querySelectorAll(".lab-toggle-btn"));
    qBtns.forEach((b) =>
      b.addEventListener("click", () => {
        qKey = b.dataset.q;
        qBtns.forEach((x) => x.classList.toggle("active", x === b));
        render();
      })
    );

    const ids = ["xva-not", "xva-T", "xva-vol", "xva-spd", "xva-rec"];
    const els = Object.fromEntries(ids.map((id) => [id, root.querySelector(`#${id}`)]));

    function fmtUsd(val) {
      if (val >= 1e6) return `$${(val / 1e6).toFixed(2)}M`;
      if (val >= 1e3) return `$${(val / 1e3).toFixed(1)}k`;
      return `$${val.toFixed(0)}`;
    }

    function render() {
      const notional = Number(els["xva-not"].value) * 1e6;
      const T = Number(els["xva-T"].value);
      const vol = Number(els["xva-vol"].value) / 10000;
      const spd = Number(els["xva-spd"].value) / 10000;
      const R = Number(els["xva-rec"].value) / 100;
      const z = zMap[qKey];

      root.querySelector("#xva-not-val").textContent = `$${els["xva-not"].value}M`;
      root.querySelector("#xva-T-val").textContent = `${T}y`;
      root.querySelector("#xva-vol-val").textContent = `${els["xva-vol"].value} bps`;
      root.querySelector("#xva-spd-val").textContent = `${els["xva-spd"].value} bps`;
      root.querySelector("#xva-rec-val").textContent = `${els["xva-rec"].value}%`;

      const lambda = spd / Math.max(0.05, 1 - R);
      const steps = 60;
      const pts = [];
      let peakEE = 0;
      let peakPFE = 0;
      let cva = 0;
      let prevS = 1;

      for (let i = 0; i <= steps; i += 1) {
        const t = (T * i) / steps;
        const sigmaV = notional * vol * Math.sqrt(t) * (T - t) * 0.65;
        const ee = sigmaV / Math.sqrt(2 * Math.PI);
        const pfe = z * sigmaV;
        const surv = Math.exp(-lambda * t);
        const df = Math.exp(-0.04 * t);
        if (i > 0) {
          cva += (1 - R) * df * ee * (prevS - surv);
        }
        prevS = surv;
        if (ee > peakEE) peakEE = ee;
        if (pfe > peakPFE) peakPFE = pfe;
        pts.push({ t, ee, pfe });
      }

      const W = 560;
      const H = 270;
      const pad = { l: 58, r: 20, t: 18, b: 36 };
      const maxY = Math.max(1000, peakPFE * 1.15);
      const x = (t) => pad.l + (t / T) * (W - pad.l - pad.r);
      const y = (v) => H - pad.b - (v / maxY) * (H - pad.t - pad.b);

      const eePath = pts.map((p, i) => `${i === 0 ? "M" : "L"}${x(p.t).toFixed(1)},${y(p.ee).toFixed(1)}`).join(" ");
      const pfePath = pts.map((p, i) => `${i === 0 ? "M" : "L"}${x(p.t).toFixed(1)},${y(p.pfe).toFixed(1)}`).join(" ");
      const pfeArea = `${pfePath} L${x(T).toFixed(1)},${y(0).toFixed(1)} L${x(0).toFixed(1)},${y(0).toFixed(1)} Z`;

      let grid = "";
      for (let i = 0; i <= 4; i += 1) {
        const gt = (T * i) / 4;
        const gv = (maxY * i) / 4;
        grid += `<line x1="${pad.l}" y1="${y(gv).toFixed(1)}" x2="${W - pad.r}" y2="${y(gv).toFixed(1)}" stroke="currentColor" stroke-opacity="0.1"/>`;
        grid += `<text x="${pad.l - 6}" y="${(y(gv) + 3).toFixed(1)}" text-anchor="end" font-size="10" fill="currentColor" opacity="0.7">${fmtUsd(gv)}</text>`;
        grid += `<text x="${x(gt).toFixed(1)}" y="${H - pad.b + 16}" text-anchor="middle" font-size="10" fill="currentColor" opacity="0.7">${gt.toFixed(0)}y</text>`;
      }

      root.querySelector("#xva-chart").innerHTML =
        `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="IRS Expected Exposure and PFE profile">` +
        grid +
        `<line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="currentColor" stroke-opacity="0.4"/>` +
        `<path d="${pfeArea}" fill="#f59e0b" fill-opacity="0.16"/>` +
        `<path d="${pfePath}" fill="none" stroke="#f59e0b" stroke-width="2" stroke-dasharray="5 4"/>` +
        `<path d="${eePath}" fill="none" stroke="var(--md-accent-fg-color)" stroke-width="3"/>` +
        `<text x="${(pad.l + W - pad.r) / 2}" y="${H - 4}" text-anchor="middle" font-size="11" fill="currentColor" opacity="0.8">Time to Maturity (Years) — Teal: EE | Dashed Amber: PFE ${qKey}%</text>` +
        `</svg>`;

      const cvaBps = (cva / notional) * 10000;
      root.querySelector("#xva-metrics").innerHTML =
        statHtml("Peak EE", fmtUsd(peakEE)) +
        statHtml(`Peak PFE (${qKey}%)`, fmtUsd(peakPFE)) +
        statHtml("Hazard Rate (λ)", `${(lambda * 100).toFixed(2)}%/y`) +
        statHtml("Unilateral CVA", `${fmtUsd(cva)} (${cvaBps.toFixed(1)} bps)`);
    }

    ids.forEach((id) => els[id].addEventListener("input", render));
    render();
  }

  function initLabs() {
    initMarkowitz();
    initBsAad();
    initXvaCva();
  }

  if (window.document$ && typeof window.document$.subscribe === "function") {
    window.document$.subscribe(initLabs);
  } else {
    document.addEventListener("DOMContentLoaded", initLabs);
  }
})();
