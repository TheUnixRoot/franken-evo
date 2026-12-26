/* franken-evo local web console (vanilla JS, zero CDN/Node build) */
(() => {
  "use strict";

  const state = {
    archive: [],
    pareto: { points: [], frontier_ids: [], frontier: [] },
    elites: null,
    selectedId: null,
  };

  const $ = (id) => document.getElementById(id);

  function fmtNum(v, digits = 2) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return Number(v).toFixed(digits);
  }

  function esc(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function trunc(str, n = 28) {
    const s = String(str ?? "");
    return s.length > n ? s.slice(0, n - 1) + "…" : s;
  }

  function statusClass(st) {
    if (st === "evaluated") return "ok-txt";
    if (st === "killed_g0") return "bad-txt";
    if (st === "killed_g1_lite") return "lite-txt";
    return "warn-txt";
  }

  function statusBadgeHtml(st) {
    if (st === "killed_g1_lite") {
      return `<span class="status-badge badge-lite">${esc(st)}</span>`;
    }
    return `<span class="${statusClass(st)}">${esc(st)}</span>`;
  }

  function roleHtml(roleTag, role) {
    if (role === "seed" || roleTag === "seed") {
      return `<span class="status-badge badge-seed">seed</span>`;
    }
    return esc(roleTag);
  }

  async function fetchJson(url, opts) {
    const res = await fetch(url, opts);
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(`${res.status}: ${txt}`);
    }
    return res.json();
  }

  function showTooltip(ev, html) {
    const tt = $("tooltip");
    tt.innerHTML = html;
    tt.classList.remove("hidden");
    const x = Math.min(window.innerWidth - 290, ev.clientX + 14);
    const y = Math.min(window.innerHeight - 130, ev.clientY + 14);
    tt.style.left = `${x}px`;
    tt.style.top = `${y}px`;
  }

  function hideTooltip() {
    $("tooltip").classList.add("hidden");
  }

  function renderStatus(st) {
    $("runSubtitle").textContent = `${st.config_name} · ${st.stop_reason} · ${fmtNum(st.elapsed_wall_s, 1)}s`;
    $("kpiEval").textContent = st.status_counts.evaluated ?? 0;
    $("kpiKilled").textContent = st.status_counts.killed_g0 ?? 0;
    $("kpiKilledLite").textContent = st.status_counts.killed_g1_lite ?? 0;
    $("kpiOom").textContent = st.status_counts.oom_skipped ?? 0;
    $("kpiBest").textContent = st.best_elite ? `${fmtNum(st.best_elite.score * 100, 1)}%` : "—";
    $("kpiVram").textContent = `${fmtNum(st.peak_vram_mib, 0)} MiB`;
    $("kpiMode").textContent = st.hardware?.recommended_mode || "—";
    $("emptyBanner").classList.toggle("hidden", !st.empty);
  }

  function renderPareto() {
    const container = $("paretoChart");
    const pts = (state.pareto.points || []).filter((p) => p.status === "evaluated");
    if (!pts.length) {
      container.innerHTML = `<div class="muted-note" style="padding:24px">Sin puntos evaluados todavía.</div>`;
      return;
    }

    const W = 640, H = 280, padL = 52, padR = 20, padT = 18, padB = 38;
    const xs = pts.map((p) => Number(p.tok_per_sec) || 0);
    const ys = pts.map((p) => Number(p.score) || 0);
    const xMin = Math.max(0, Math.min(...xs) * 0.9);
    const xMax = Math.max(...xs, xMin + 1) * 1.08;
    const yMin = Math.max(0, Math.min(...ys) - 0.05);
    const yMax = Math.min(1.0, Math.max(...ys, yMin + 0.1) + 0.05);

    const sx = (v) => padL + ((v - xMin) / Math.max(1e-6, xMax - xMin)) * (W - padL - padR);
    const sy = (v) => H - padB - ((v - yMin) / Math.max(1e-6, yMax - yMin)) * (H - padT - padB);

    const frontPts = pts
      .filter((p) => p.on_pareto)
      .sort((a, b) => Number(a.tok_per_sec) - Number(b.tok_per_sec));
    const poly = frontPts.map((p) => `${sx(p.tok_per_sec).toFixed(1)},${sy(p.score).toFixed(1)}`).join(" ");

    let gridLines = "";
    for (let i = 0; i <= 4; i++) {
      const yv = yMin + (i / 4) * (yMax - yMin);
      const yp = sy(yv).toFixed(1);
      gridLines += `<line x1="${padL}" y1="${yp}" x2="${W - padR}" y2="${yp}" stroke="#1d2a3a" stroke-dasharray="3,3" />`;
      gridLines += `<text x="${padL - 8}" y="${Number(yp) + 4}" fill="#8ca0b8" font-size="10" text-anchor="end" font-family="monospace">${(yv * 100).toFixed(0)}%</text>`;

      const xv = xMin + (i / 4) * (xMax - xMin);
      const xp = sx(xv).toFixed(1);
      gridLines += `<text x="${xp}" y="${H - 18}" fill="#8ca0b8" font-size="10" text-anchor="middle" font-family="monospace">${xv.toFixed(1)}</text>`;
    }

    const shapes = pts
      .map((p) => {
        const cx = sx(p.tok_per_sec).toFixed(1);
        const cy = sy(p.score).toFixed(1);
        const isSel = p.genome_id === state.selectedId;
        const isBase = String(p.role_tag).startsWith("base_");
        if (isBase) {
          const fill = p.role_tag.includes("coder") ? "#22d3ee" : "#60a5fa";
          return `<polygon class="pt" data-id="${esc(p.genome_id)}" points="${cx},${Number(cy) - 7} ${Number(cx) + 7},${cy} ${cx},${Number(cy) + 7} ${Number(cx) - 7},${cy}" fill="${fill}" stroke="${isSel ? "#ffffff" : "#0b1117"}" stroke-width="${isSel ? 2.5 : 1.5}" style="cursor:pointer" />`;
        }
        const fill = p.on_pareto ? "#f59e0b" : "#64748b";
        const r = p.on_pareto ? 6 : 4.5;
        return `<circle class="pt" data-id="${esc(p.genome_id)}" cx="${cx}" cy="${cy}" r="${r}" fill="${fill}" stroke="${isSel ? "#ffffff" : "#0b1117"}" stroke-width="${isSel ? 2.5 : 1.2}" style="cursor:pointer" />`;
      })
      .join("");

    container.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}">
        ${gridLines}
        <text x="${(padL + W - padR) / 2}" y="${H - 2}" fill="#8ca0b8" font-size="11" text-anchor="middle">Velocidad (tok/s)</text>
        <text x="14" y="${(padT + H - padB) / 2}" fill="#8ca0b8" font-size="11" text-anchor="middle" transform="rotate(-90 14 ${(padT + H - padB) / 2})">Score G1+G2</text>
        ${frontPts.length > 1 ? `<polyline points="${poly}" fill="none" stroke="#f59e0b" stroke-width="2" stroke-opacity="0.8" />` : ""}
        ${shapes}
      </svg>`;

    const byId = new Map(pts.map((p) => [p.genome_id, p]));
    container.querySelectorAll(".pt").forEach((el) => {
      const id = el.getAttribute("data-id");
      const p = byId.get(id);
      el.addEventListener("mouseenter", (ev) => {
        showTooltip(
          ev,
          `<strong>${esc(p.genome_id)}</strong> (${esc(p.role_tag)})<br>Op: ${esc(trunc(p.mutation_op, 34))}<br>Score: ${(p.score * 100).toFixed(1)}% · ${p.num_layers} capas<br>tok/s: ${fmtNum(p.tok_per_sec)} · VRAM: ${fmtNum(p.peak_vram_mib, 0)} MiB`
        );
      });
      el.addEventListener("mouseleave", hideTooltip);
      el.addEventListener("click", () => selectGenome(id));
    });
  }

  function renderMapElites() {
    const data = state.elites;
    if (!data) return;
    $("elitesBadge").textContent = `${data.occupied_count} / ${data.total_cells} nichos`;

    const grid = $("mapElitesGrid");
    const anatomyLabels = {
      pruned_fast: "Pruned Fast",
      standard: "Standard",
      recurrent_deep: "Recurrent Deep",
    };
    const specLabels = {
      fim_specialist: "FIM Spec.",
      balanced: "Balanced",
      json_formal_specialist: "JSON/Formal",
    };

    let html = `<div></div>`;
    for (const a of data.anatomy_bins) {
      html += `<div class="elites-hdr">${esc(anatomyLabels[a] || a)}</div>`;
    }
    for (const row of data.rows) {
      html += `<div class="elites-row-lbl">${esc(specLabels[row.specialty] || row.specialty)}</div>`;
      for (const cell of row.cells) {
        if (!cell.occupied) {
          html += `<div class="elite-cell"><span class="elite-meta">vacío</span></div>`;
        } else {
          const e = cell.elite;
          const sel = e.genome_id === state.selectedId ? "selected" : "";
          const heat = Math.min(0.45, Math.max(0.08, Number(e.score) * 0.45));
          html += `
            <div class="elite-cell occupied ${sel}" data-id="${esc(e.genome_id)}" style="background:rgba(45,212,191,${heat.toFixed(2)})">
              <div class="elite-score">${(Number(e.score) * 100).toFixed(1)}%</div>
              <div class="elite-meta">${e.num_layers}L · ${fmtNum(e.tok_per_sec, 1)} t/s</div>
              <div class="elite-meta" title="${esc(e.mutation_op)}">${esc(trunc(e.mutation_op, 18))}</div>
            </div>`;
        }
      }
    }
    grid.innerHTML = html;
    grid.querySelectorAll(".elite-cell.occupied").forEach((el) => {
      el.addEventListener("click", () => selectGenome(el.getAttribute("data-id")));
    });
  }

  function renderArchiveTable() {
    const q = ($("archiveFilter").value || "").trim().toLowerCase();
    const tbody = $("archiveTable").querySelector("tbody");
    const rows = state.archive.filter((r) => {
      if (!q) return true;
      return `${r.genome_id} ${r.role || ""} ${r.role_tag} ${r.status} ${r.mutation_op}`.toLowerCase().includes(q);
    });
    tbody.innerHTML = rows
      .map((r) => {
        const sel = r.genome_id === state.selectedId ? "selected-row" : "";
        const isLite = r.status === "killed_g1_lite" && r.g1_lite;
        const scoreCell =
          r.status === "evaluated"
            ? `${(r.score * 100).toFixed(1)}%`
            : isLite
              ? `${r.g1_lite.hits}/${r.g1_lite.total}L`
              : "—";
        const showSub = r.status === "evaluated" || isLite;
        return `
          <tr class="${sel}" data-id="${esc(r.genome_id)}">
            <td>${esc(r.genome_id)}</td>
            <td>${roleHtml(r.role_tag, r.role)}</td>
            <td>${statusBadgeHtml(r.status)}</td>
            <td>${r.num_layers}</td>
            <td class="op-cell" title="${esc(r.mutation_op)}">${esc(trunc(r.mutation_op, 28))}</td>
            <td>${scoreCell}</td>
            <td>${showSub ? `${(r.fim_score * 100).toFixed(0)}%` : "—"}</td>
            <td>${showSub ? `${(r.json_score * 100).toFixed(0)}%` : "—"}</td>
            <td>${showSub ? `${(r.formal_score * 100).toFixed(0)}%` : "—"}</td>
            <td>${fmtNum(r.tok_per_sec, 1)}</td>
            <td>${fmtNum(r.peak_vram_mib, 0)}</td>
            <td>${r.ppl !== null && r.ppl !== undefined ? fmtNum(r.ppl, 2) : "—"}</td>
          </tr>`;
      })
      .join("");
    tbody.querySelectorAll("tr").forEach((tr) => {
      tr.addEventListener("click", () => selectGenome(tr.getAttribute("data-id")));
    });
  }

  function populatePlaygroundSelectors() {
    const baseSel = $("pgBaseSelect");
    const champSel = $("pgChampSelect");
    const evals = state.archive.filter((r) => r.status === "evaluated");
    const bases = evals.filter((r) => String(r.role_tag).startsWith("base_"));
    const prevBase = baseSel.value;
    const prevChamp = champSel.value;
    baseSel.innerHTML = (bases.length ? bases : evals)
      .map((r) => `<option value="${esc(r.genome_id)}">${esc(r.role_tag)} (${esc(r.genome_id)})</option>`)
      .join("");
    champSel.innerHTML = evals
      .map((r) => `<option value="${esc(r.genome_id)}">${esc(trunc(r.mutation_op, 20))} · ${(r.score * 100).toFixed(1)}% (${esc(r.genome_id)})</option>`)
      .join("");
    if (prevBase) baseSel.value = prevBase;
    if (prevChamp) champSel.value = prevChamp;
    else if (state.selectedId) champSel.value = state.selectedId;
  }

  function renderGenomeDetail(detail) {
    const s = detail.summary;
    const g = detail.genome || { steps: [], protected_layers: [], base_num_layers: 0 };
    $("selectedMeta").textContent = `${s.genome_id} · ${s.num_layers} capas · ${trunc(s.mutation_op, 36)}`;
    const stBadge = $("selectedStatus");
    stBadge.textContent = s.status;
    stBadge.className = `badge ${statusClass(s.status)}`;

    // Rayos X de capas
    const protSet = new Set();
    const headCount = (g.protected_layers || []).filter((i) => i < Math.max(1, Math.floor((g.base_num_layers || 1) / 2))).length;
    const tailCount = (g.protected_layers || []).length - headCount;
    for (let i = 0; i < Math.min(headCount, g.steps.length); i++) protSet.add(i);
    for (let i = Math.max(0, g.steps.length - tailCount); i < g.steps.length; i++) protSet.add(i);

    const locs = detail.layer_locations || [];
    $("layerXray").innerHTML = (g.steps || [])
      .map((st, idx) => {
        const isSink = protSet.has(idx);
        const isLoop = Boolean(st.loop_tag);
        let srcCls = "src-m0";
        let srcTxt = `M${st.src_a[0]}:L${st.src_a[1]}`;
        if (st.op === "single" && st.src_a[0] === 1) srcCls = "src-m1";
        else if (st.op !== "single") {
          srcCls = "src-blend";
          srcTxt = `${st.op.toUpperCase()} L${st.src_a[1]} t=${fmtNum(st.blend_t, 2)}`;
        }
        const aaPct = Math.min(100, (Number(st.alpha_attn) / 1.5) * 100);
        const amPct = Math.min(100, (Number(st.alpha_mlp) / 1.5) * 100);
        const loc = locs[idx] ? trunc(locs[idx], 10) : "";
        return `
          <div class="xray-row ${isSink ? "is-sink" : ""} ${isLoop ? "is-loop" : ""}">
            <span>#${idx}</span>
            <span class="src-pill ${srcCls}" title="${esc(srcTxt)}">${esc(srcTxt)}</span>
            <div class="bar-wrap" title="alpha_attn=${fmtNum(st.alpha_attn, 3)}"><span style="width:22px">A</span><div class="bar-track"><div class="bar-fill-attn" style="width:${aaPct}%"></div></div><span>${fmtNum(st.alpha_attn, 2)}</span></div>
            <div class="bar-wrap" title="alpha_mlp=${fmtNum(st.alpha_mlp, 3)}"><span style="width:22px">M</span><div class="bar-track"><div class="bar-fill-mlp" style="width:${amPct}%"></div></div><span>${fmtNum(st.alpha_mlp, 2)}</span></div>
            <span style="text-align:right">${isSink ? '<span class="tag-mini tag-sink">SINK</span>' : ""}${isLoop ? '<span class="tag-mini tag-loop">LOOP</span>' : ""}<span style="color:var(--muted);font-size:9px"> ${esc(loc)}</span></span>
          </div>`;
      })
      .join("");

    // Genealogía
    $("lineageView").innerHTML = (detail.lineage || [])
      .map((n) => {
        const tag = n.role === "seed" ? " [seed]" : "";
        const scoreLbl = n.status === "evaluated" ? `${(n.score * 100).toFixed(0)}%` : n.status;
        return `<button class="lineage-node" type="button" data-id="${esc(n.genome_id)}" title="${esc(n.mutation_op)} (${esc(n.status)})">${esc(n.genome_id)}${tag} · ${esc(trunc(n.mutation_op, 18))} (${esc(scoreLbl)})</button>`;
      })
      .join("");
    $("lineageView").querySelectorAll(".lineage-node").forEach((el) => {
      el.addEventListener("click", () => selectGenome(el.getAttribute("data-id")));
    });

    // Resumen diff vs baselines
    const diffs = detail.diffs_vs_baselines || {};
    const diffParts = Object.entries(diffs).map(
      ([role, d]) => `${role}: Δ=${d.score_delta >= 0 ? "+" : ""}${(d.score_delta * 100).toFixed(1)}% (+${d.gains.length} / -${d.losses.length})`
    );
    const liteInfo = detail.g1_lite
      ? `G1-lite: ${detail.g1_lite.hits}/${detail.g1_lite.total} (${detail.g1_lite.passed ? "PASS" : "KILL"} · ${detail.g1_lite.reason})`
      : "";
    $("diffSummary").textContent = [liteInfo, ...diffParts].filter(Boolean).join("  |  ") || "Sin comparativa contra baselines.";

    // Matriz de gates
    const tbody = $("gateTable").querySelector("tbody");
    const cases = detail.gate_cases || [];
    if (!cases.length) {
      tbody.innerHTML = `<tr><td colspan="5" class="muted-note">Sin resultados G1/G2 (ej. killed_g0: ${esc(s.g0_reason || "—")}).</td></tr>`;
    } else {
      tbody.innerHTML = cases
        .map(
          (c) => `
          <tr>
            <td>${esc(c.gate)}</td>
            <td>${esc(c.id)}</td>
            <td>${esc(c.category)}</td>
            <td class="${c.passed ? "ok-txt" : "bad-txt"}">${c.passed ? "PASS" : "FAIL"}</td>
            <td class="op-cell" title="${esc(c.reason)}">${esc(trunc(c.reason, 44))}</td>
          </tr>`
        )
        .join("");
    }
  }

  async function selectGenome(genomeId) {
    if (!genomeId) return;
    state.selectedId = genomeId;
    if ($("pgChampSelect").querySelector(`option[value="${CSS.escape(genomeId)}"]`)) {
      $("pgChampSelect").value = genomeId;
    }
    renderPareto();
    renderMapElites();
    renderArchiveTable();
    try {
      const detail = await fetchJson(`/api/genome/${encodeURIComponent(genomeId)}`);
      renderGenomeDetail(detail);
    } catch (err) {
      $("selectedMeta").textContent = `Error: ${err.message}`;
    }
  }

  async function loadAll() {
    try {
      const [status, archive, pareto, elites] = await Promise.all([
        fetchJson("/api/status"),
        fetchJson("/api/archive"),
        fetchJson("/api/pareto"),
        fetchJson("/api/elites"),
      ]);
      state.archive = archive.records || [];
      state.pareto = pareto;
      state.elites = elites;
      renderStatus(status);
      populatePlaygroundSelectors();
      if (!state.selectedId) {
        state.selectedId = status.best_elite?.genome_id || state.archive[0]?.genome_id || null;
      }
      renderPareto();
      renderMapElites();
      renderArchiveTable();
      if (state.selectedId) {
        await selectGenome(state.selectedId);
      }
    } catch (err) {
      $("runSubtitle").textContent = `Error al cargar API: ${err.message}`;
    }
  }

  async function runPlayground() {
    const task = $("pgTask").value;
    const champId = $("pgChampSelect").value || state.selectedId;
    const baseId = $("pgBaseSelect").value || null;
    if (!champId) return;
    $("pgRunBtn").disabled = true;
    $("pgBaseOut").textContent = "Ejecutando...";
    $("pgChampOut").textContent = "Ejecutando...";
    try {
      const payload = {
        genome_id: champId,
        baseline_id: baseId,
        task_type: task,
        prefix: $("pgPrefix").value,
        suffix: $("pgSuffix").value,
        prompt: $("pgPrompt").value,
        max_new_tokens: Number($("pgMaxTokens").value) || 64,
      };
      const res = await fetchJson("/api/playground", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      $("pgBaseOut").textContent = res.baseline.output || "(vacío)";
      $("pgBaseStats").textContent = `${fmtNum(res.baseline.tok_per_sec)} t/s · ${res.baseline.valid === null ? "" : res.baseline.valid ? "PASS" : "FAIL"}`;
      $("pgChampOut").textContent = res.champion.output || "(vacío)";
      $("pgChampStats").textContent = `${fmtNum(res.champion.tok_per_sec)} t/s · ${res.champion.valid === null ? "" : res.champion.valid ? "PASS" : "FAIL"}`;
    } catch (err) {
      $("pgBaseOut").textContent = `Error: ${err.message}`;
      $("pgChampOut").textContent = "";
    } finally {
      $("pgRunBtn").disabled = false;
    }
  }

  async function runExport() {
    if (!state.selectedId) return;
    $("expBtn").disabled = true;
    $("expStatus").textContent = "Exportando safetensors con alpha folding...";
    try {
      const res = await fetchJson("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          genome_id: state.selectedId,
          save_dtype: $("expDtype").value,
        }),
      });
      $("expStatus").textContent = `Exportado en: ${res.export_dir} (${res.save_dtype})`;
      $("expGguf").textContent = [
        res.gguf_commands.convert_f16,
        res.gguf_commands.quantize,
        res.gguf_commands.serve_llama_cpp,
      ].join("\n");
      $("expContinue").textContent = JSON.stringify(res.continue_dev_config, null, 2);
    } catch (err) {
      $("expStatus").textContent = `Error en exportación: ${err.message}`;
    } finally {
      $("expBtn").disabled = false;
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    $("refreshBtn").addEventListener("click", loadAll);
    $("archiveFilter").addEventListener("input", renderArchiveTable);
    $("pgTask").addEventListener("change", () => {
      const isFim = $("pgTask").value === "fim";
      $("pgFimInputs").classList.toggle("hidden", !isFim);
      $("pgPromptInput").classList.toggle("hidden", isFim);
    });
    $("pgRunBtn").addEventListener("click", runPlayground);
    $("expBtn").addEventListener("click", runExport);
    document.querySelectorAll("[data-copy]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const target = $(btn.getAttribute("data-copy"));
        if (target && navigator.clipboard) {
          await navigator.clipboard.writeText(target.textContent || "");
          btn.textContent = "Copiado";
          setTimeout(() => (btn.textContent = "Copiar"), 1200);
        }
      });
    });
    loadAll();
  });
})();
