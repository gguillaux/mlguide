(function () {
  const CANDIDATE_CHIPS = [
    "Free",
    "Paid",
    "PT-BR",
    "Beginner",
    "Intermediate",
    "Advanced",
    "Anthropic",
    "Hugging Face",
    "Markowitz",
    "XVA",
    "AAD",
    "Transformer",
    "Reasoning",
    "CFA",
    "FRM",
    "CQF",
  ];

  function enhanceTables() {
    const tables = document.querySelectorAll("article table");
    tables.forEach((table) => {
      if (table.dataset.mlgInit === "1" || table.classList.contains("no-enhance")) return;
      const tbody = table.querySelector("tbody");
      const thead = table.querySelector("thead");
      if (!tbody || !thead) return;
      const rows = Array.from(tbody.querySelectorAll("tr"));
      if (rows.length < 4) return;
      table.dataset.mlgInit = "1";

      const fullText = rows.map((r) => r.textContent.toLowerCase()).join("\n");
      const matchingChips = CANDIDATE_CHIPS.filter((c) => fullText.includes(c.toLowerCase())).slice(0, 5);

      const controls = document.createElement("div");
      controls.className = "table-controls";

      const input = document.createElement("input");
      input.type = "search";
      input.className = "table-search";
      input.placeholder = "Filter rows...";
      input.setAttribute("aria-label", "Filter table rows");
      controls.appendChild(input);

      let activeChip = "";
      if (matchingChips.length > 0) {
        const chipWrap = document.createElement("div");
        chipWrap.className = "table-chips";

        const allBtn = document.createElement("button");
        allBtn.type = "button";
        allBtn.className = "table-chip active";
        allBtn.textContent = "All";
        chipWrap.appendChild(allBtn);

        const chipBtns = [allBtn];
        matchingChips.forEach((label) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "table-chip";
          btn.textContent = label;
          btn.addEventListener("click", () => {
            activeChip = label.toLowerCase();
            chipBtns.forEach((b) => b.classList.toggle("active", b === btn));
            applyFilter();
          });
          chipBtns.push(btn);
          chipWrap.appendChild(btn);
        });

        allBtn.addEventListener("click", () => {
          activeChip = "";
          chipBtns.forEach((b) => b.classList.toggle("active", b === allBtn));
          applyFilter();
        });
        controls.appendChild(chipWrap);
      }

      const countEl = document.createElement("span");
      countEl.className = "table-count";
      countEl.textContent = `${rows.length} / ${rows.length}`;
      controls.appendChild(countEl);

      function applyFilter() {
        const q = input.value.trim().toLowerCase();
        let visible = 0;
        Array.from(tbody.querySelectorAll("tr")).forEach((row) => {
          const text = row.textContent.toLowerCase();
          const show = (!q || text.includes(q)) && (!activeChip || text.includes(activeChip));
          row.style.display = show ? "" : "none";
          if (show) visible += 1;
        });
        countEl.textContent = `${visible} / ${rows.length}`;
      }

      input.addEventListener("input", applyFilter);

      const anchor = table.closest(".md-typeset__scrollwrap") || table;
      anchor.parentNode.insertBefore(controls, anchor);

      // Sortable headers
      const headers = Array.from(thead.querySelectorAll("th"));
      headers.forEach((th, colIdx) => {
        th.classList.add("mlg-sortable");
        let dir = 0;
        th.addEventListener("click", () => {
          dir = dir === 1 ? -1 : 1;
          headers.forEach((h) => {
            if (h !== th) h.classList.remove("asc", "desc");
          });
          th.classList.toggle("asc", dir === 1);
          th.classList.toggle("desc", dir === -1);

          const currentRows = Array.from(tbody.querySelectorAll("tr"));
          currentRows.sort((a, b) => {
            const av = (a.children[colIdx]?.textContent || "").trim();
            const bv = (b.children[colIdx]?.textContent || "").trim();
            const an = Number(av);
            const bn = Number(bv);
            if (!Number.isNaN(an) && !Number.isNaN(bn) && av !== "" && bv !== "") {
              return (an - bn) * dir;
            }
            return av.localeCompare(bv, undefined, { numeric: true, sensitivity: "base" }) * dir;
          });
          currentRows.forEach((r) => tbody.appendChild(r));
        });
      });
    });
  }

  function enhanceTaskLists() {
    const lists = document.querySelectorAll("article ul.task-list");
    lists.forEach((list, listIdx) => {
      if (list.dataset.mlgInit === "1") return;
      const checkboxes = Array.from(list.querySelectorAll('input[type="checkbox"]'));
      if (checkboxes.length === 0) return;
      list.dataset.mlgInit = "1";

      const keyBase = `mlg-task::${window.location.pathname}::${listIdx}`;
      const progress = document.createElement("div");
      progress.className = "path-progress";
      progress.innerHTML =
        `<div class="path-progress-header">` +
        `<span class="path-progress-label">0 / ${checkboxes.length} completed (0%)</span>` +
        `<button type="button" class="path-progress-reset">Reset</button>` +
        `</div>` +
        `<div class="path-progress-track"><div class="path-progress-fill"></div></div>`;

      const labelEl = progress.querySelector(".path-progress-label");
      const fillEl = progress.querySelector(".path-progress-fill");
      const resetBtn = progress.querySelector(".path-progress-reset");

      function updateProgress() {
        const done = checkboxes.filter((cb) => cb.checked).length;
        const pct = Math.round((done / checkboxes.length) * 100);
        labelEl.textContent = `${done} / ${checkboxes.length} completed (${pct}%)`;
        fillEl.style.width = `${pct}%`;
      }

      checkboxes.forEach((cb, idx) => {
        cb.disabled = false;
        cb.removeAttribute("disabled");
        const key = `${keyBase}::${idx}`;
        try {
          cb.checked = window.localStorage.getItem(key) === "1";
        } catch (_) {
          // Ignore storage errors (private mode, etc.)
        }
        cb.addEventListener("change", () => {
          try {
            window.localStorage.setItem(key, cb.checked ? "1" : "0");
          } catch (_) {
            // Ignore storage errors
          }
          updateProgress();
        });
      });

      resetBtn.addEventListener("click", () => {
        checkboxes.forEach((cb, idx) => {
          cb.checked = false;
          try {
            window.localStorage.removeItem(`${keyBase}::${idx}`);
          } catch (_) {
            // Ignore storage errors
          }
        });
        updateProgress();
      });

      list.parentNode.insertBefore(progress, list);
      updateProgress();
    });
  }

  function swapToFallback(img) {
    if (img.dataset.mlgFallbackApplied === "1") return;
    img.dataset.mlgFallbackApplied = "1";
    const fallback = document.createElement("div");
    fallback.className = "book-cover-fallback";
    const cat = document.createElement("span");
    cat.textContent = "Book";
    const title = document.createElement("span");
    title.textContent = (img.alt || "Untitled").slice(0, 46);
    fallback.appendChild(cat);
    fallback.appendChild(title);
    img.replaceWith(fallback);
  }

  function enhanceBookCovers() {
    document.querySelectorAll("img.book-cover").forEach((img) => {
      if (img.dataset.mlgInit === "1") return;
      img.dataset.mlgInit = "1";
      img.addEventListener("error", () => swapToFallback(img));
      if (img.complete && img.naturalWidth === 0) {
        swapToFallback(img);
      }
    });
  }

  function initAll() {
    enhanceTables();
    enhanceTaskLists();
    enhanceBookCovers();
  }

  if (window.document$ && typeof window.document$.subscribe === "function") {
    window.document$.subscribe(initAll);
  } else {
    document.addEventListener("DOMContentLoaded", initAll);
  }
})();
