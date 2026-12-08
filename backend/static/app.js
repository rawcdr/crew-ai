(() => {
  const state = {
    health: null,
    agents: [],
    incidents: [],
    events: [],
    predictions: [],
    reports: {},
    presets: {},
    selectedIncidentId: null,
    searchQuery: "",
    timerId: null,
    modalContext: null,
  };

  const CHECKLIST_STORAGE_KEY = "logpulse_action_checklist_v1";

  function readChecklistStore() {
    try {
      return JSON.parse(localStorage.getItem(CHECKLIST_STORAGE_KEY) || "{}");
    } catch (_) {
      return {};
    }
  }

  function isActionDone(scopeKey, actionText) {
    const store = readChecklistStore();
    return Boolean(store[`${scopeKey}::${actionText}`]);
  }

  function setActionDone(scopeKey, actionText, done) {
    const store = readChecklistStore();
    const key = `${scopeKey}::${actionText}`;
    if (done) store[key] = true;
    else delete store[key];
    try {
      localStorage.setItem(CHECKLIST_STORAGE_KEY, JSON.stringify(store));
    } catch (_) {}
  }

  function buildHowToSteps(rec, contextInfo = {}) {
    const txt = (rec.action || "").toLowerCase();
    const entities = (contextInfo.entities || []).slice(0, 3).join(", ");
    const entityNote = entities ? ` (focus on affected entities: ${entities})` : "";

    if (txt.includes("namenode") || txt.includes("datanode") || txt.includes("block") || txt.includes("hdfs") || txt.includes("replication")) {
      return [
        `Check NameNode health and verify replication status on flagged blocks${entityNote} using read-only inspection (e.g., \`hdfs fsck / -files -blocks -locations\`).`,
        "Inspect DataNode Xceiver / PacketResponder logs around the incident timestamp for SocketTimeoutException, Connection reset, or disk I/O stalls.",
        "Confirm under-replicated block queues are draining normally before clearing or re-balancing DataNodes.",
      ];
    }
    if (txt.includes("ras") || txt.includes("bgl") || txt.includes("bluegene") || txt.includes("hardware") || txt.includes("kernel") || txt.includes("ecc")) {
      return [
        `Query hardware RAS and kernel ring buffers on the flagged compute node(s)${entityNote} for corrected/uncorrected ECC or PCIe bus faults.`,
        "Check node thermal, memory dimm error counters, and storage link resets during the flagged 5-minute window.",
        "Cordon or schedule maintenance diagnostics if fatal error density persists across consecutive windows.",
      ];
    }
    if (txt.includes("nova") || txt.includes("libvirt") || txt.includes("openstack") || txt.includes("spawn") || txt.includes("vm") || txt.includes("cinder") || txt.includes("neutron")) {
      return [
        `Inspect \`nova-compute\` and \`libvirtd\` logs on the host running the flagged VM session(s)${entityNote} for block-attach or VIF network timeouts.`,
        "Measure hypervisor CPU steal, host disk I/O wait, and Cinder volume attach latency to verify resource contention.",
        "Validate whether failed VM allocations left stale Neutron ports or orphaned Libvirt domains requiring safe cleanup.",
      ];
    }
    return [
      `Correlate raw log timestamps across affected systems${entityNote} using the Incidents & Evidence Graph timeline.`,
      "Verify whether the flagged metric or template deviation persists in subsequent polling windows.",
      "Apply change-controlled remediation only after confirming root-cause evidence with on-call owners.",
    ];
  }

  function closeActionModal() {
    const overlay = document.getElementById("actionModalOverlay");
    overlay.classList.remove("open");
    overlay.setAttribute("aria-hidden", "true");
    state.modalContext = null;
  }

  function openActionModal(rec, scopeKey, contextInfo = {}) {
    state.modalContext = { rec, scopeKey, contextInfo };
    const overlay = document.getElementById("actionModalOverlay");
    const done = isActionDone(scopeKey, rec.action);

    document.getElementById("modalMetaLabel").textContent = contextInfo.label || "Advisor Remediation Guidance";
    document.getElementById("modalActionTitle").textContent = rec.action;
    document.getElementById("modalWhyBody").textContent =
      rec.rationale || "Recommended based on observed anomaly evidence and incident correlation.";

    const confPct = rec.confidence != null ? `<span class="badge badge-neutral">Confidence: ${(rec.confidence * 100).toFixed(0)}%</span>` : "";
    const etaBadge = rec.expected_recovery_time ? `<span class="badge badge-neutral">ETA: ${esc(rec.expected_recovery_time)}</span>` : "";
    document.getElementById("modalBadges").innerHTML = `
      ${sevBadge(rec.priority === "immediate" ? "critical" : rec.priority)}
      ${etaBadge}
      ${confPct}
      <span class="badge ${done ? "badge-low" : "badge-neutral"}">${done ? "Checked Off" : "Pending Operator Check"}</span>
    `;

    const steps = buildHowToSteps(rec, contextInfo);
    document.getElementById("modalHowList").innerHTML = steps.map((s) => `<li>${esc(s)}</li>`).join("");

    const evWrap = document.getElementById("modalEvidenceWrap");
    const evLines = (contextInfo.evidence || []).slice(0, 4);
    if (evLines.length) {
      evWrap.style.display = "block";
      document.getElementById("modalEvidenceBox").textContent = evLines.join("\n");
    } else {
      evWrap.style.display = "none";
    }

    document.getElementById("modalToggleDoneBtn").textContent = done ? "Mark as Pending" : "Mark Step Completed";
    overlay.classList.add("open");
    overlay.setAttribute("aria-hidden", "false");
  }

  function renderActionChecklist(containerEl, actions, scopeKey, contextInfo = {}) {
    if (!containerEl) return;
    if (!actions || !actions.length) {
      containerEl.innerHTML = `<p class="card-meta">No actionable recommendations listed.</p>`;
      return;
    }

    const draw = () => {
      const doneCount = actions.filter((a) => isActionDone(scopeKey, a.action)).length;
      const itemsHtml = actions
        .map((r, idx) => {
          const done = isActionDone(scopeKey, r.action);
          return `
            <div class="checklist-item ${done ? "is-done" : ""}" data-idx="${idx}">
              <input type="checkbox" class="action-checkbox" data-idx="${idx}" ${done ? "checked" : ""} aria-label="Mark action completed" />
              <div class="checklist-body">
                <div class="checklist-top">
                  <button type="button" class="check-action-btn" data-idx="${idx}">${esc(r.action)}</button>
                  <div style="display:flex; gap:6px; align-items:center; flex-wrap:wrap;">
                    ${sevBadge(r.priority === "immediate" ? "critical" : r.priority)}
                    ${r.expected_recovery_time ? `<span class="badge badge-neutral">ETA: ${esc(r.expected_recovery_time)}</span>` : ""}
                    <button type="button" class="why-how-btn" data-idx="${idx}">Why &amp; How &rarr;</button>
                  </div>
                </div>
                <div class="card-meta" style="margin-top:4px;">${esc(r.rationale)}</div>
              </div>
            </div>
          `;
        })
        .join("");

      containerEl.innerHTML = `
        <div class="checklist-head">
          <span style="font-weight:700; font-size:13px;">Operator Action Checklist</span>
          <span class="badge ${doneCount === actions.length ? "badge-low" : "badge-neutral"}">${doneCount} / ${actions.length} Completed</span>
        </div>
        ${itemsHtml}
      `;

      containerEl.querySelectorAll(".action-checkbox").forEach((chk) => {
        chk.addEventListener("change", (e) => {
          const rec = actions[Number(e.target.dataset.idx)];
          setActionDone(scopeKey, rec.action, e.target.checked);
          draw();
        });
      });

      containerEl.querySelectorAll(".check-action-btn, .why-how-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const rec = actions[Number(btn.dataset.idx)];
          openActionModal(rec, scopeKey, { ...contextInfo, redrawFn: draw });
        });
      });
    };

    draw();
  }

  const TAB_TITLES = {
    overview: ["Platform Overview", "Unified HDFS, BGL & OpenStack anomaly correlation, escalation risk & AI advisor"],
    incidents: ["Incidents & Evidence Graph", "Interactive cross-system root-cause graph, timeline & raw log evidence"],
    tester: ["Live Raw Log Tester", "Paste custom HDFS/BGL/OpenStack logs or click a preset to inspect live routing"],
    advisor: ["Advisor & Natural Language Q&A", "Ask questions across logs & inspect safe remediation playbooks"],
    predictions: ["Predictions & Agent Benchmarks", "BGL 30-min chronological forecaster & specialist model metrics"],
  };

  const esc = (val) =>
    String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  const showToast = (msg) => {
    const el = document.getElementById("toastBanner");
    el.textContent = msg;
    el.style.display = "block";
    clearTimeout(el._hideTimer);
    el._hideTimer = setTimeout(() => {
      el.style.display = "none";
    }, 3200);
  };

  const sevBadge = (sev) => {
    const s = (sev || "low").toLowerCase();
    return `<span class="badge badge-${esc(s)}">${esc(s)}</span>`;
  };

  async function apiJson(url, opts = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...opts,
    });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const body = await res.json();
        detail = body.detail || detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  }

  function switchTab(tabId) {
    document.querySelectorAll(".nav-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === tabId);
    });
    document.querySelectorAll(".view-section").forEach((s) => {
      s.classList.toggle("active", s.id === `tab-${tabId}`);
    });
    const [title, sub] = TAB_TITLES[tabId] || TAB_TITLES.overview;
    document.getElementById("pageTitle").textContent = title;
    document.getElementById("pageSub").textContent = sub;
  }

  function filteredIncidents() {
    const q = state.searchQuery.trim().toLowerCase();
    if (!q) return state.incidents;
    return state.incidents.filter((inc) => {
      const text = [
        inc.incident_id,
        inc.title,
        ...(inc.sources || []),
        ...(inc.entity_ids || []),
        ...(inc.evidence || []),
      ]
        .join(" ")
        .toLowerCase();
      return text.includes(q);
    });
  }

  function renderHeroAndDonut() {
    const incList = filteredIncidents();
    const counts = state.health?.counts || {};
    document.getElementById("heroIncidentsCount").textContent = counts.incidents ?? incList.length;
    document.getElementById("heroEventsCount").textContent = counts.events ?? state.events.length;
    document.getElementById("heroPredCount").textContent = counts.predictions ?? state.predictions.length;

    const sevMap = { critical: 0, high: 0, medium: 0, low: 0 };
    incList.forEach((i) => {
      const k = (i.severity || "low").toLowerCase();
      if (k in sevMap) sevMap[k] += 1;
    });
    document.getElementById("heroSeveritySplit").textContent =
      `C${sevMap.critical}·H${sevMap.high}·M${sevMap.medium}·L${sevMap.low}`;

    const healthyCnt = state.agents.filter((a) => a.status === "healthy").length;
    document.getElementById("heroActiveAgents").textContent = `${healthyCnt}/${state.agents.length}`;
    document.getElementById("heroHeartbeat").textContent =
      state.health?.status === "healthy" ? "Heartbeat healthy" : "Degraded check";

    // Hero Trend SVG: plot top 16 recent/sorted incidents by time as glowing lime curve
    const svg = document.getElementById("heroTrendSvg");
    const sample = [...incList]
      .sort((a, b) => new Date(a.start_time) - new Date(b.start_time))
      .slice(-16);

    if (sample.length === 0) {
      svg.innerHTML = `<text x="320" y="88" fill="#a6ad9f" text-anchor="middle" font-size="13">No incidents persisted yet — click "+ Run Demo Cascade" or test raw logs.</text>`;
    } else {
      const W = 640, H = 112, padX = 24, padY = 16;
      const plotW = W - padX * 2, plotH = H - padY * 2;
      const pts = sample.map((inc, idx) => {
        const x = padX + (sample.length === 1 ? plotW / 2 : (idx / (sample.length - 1)) * plotW);
        const y = padY + (1 - Math.max(0.05, Math.min(1, inc.risk_score || 0.5))) * plotH;
        return { x, y, inc };
      });
      const linePath = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
      const areaPath = `${linePath} L${pts[pts.length - 1].x.toFixed(1)},${H - padY} L${pts[0].x.toFixed(1)},${H - padY} Z`;

      const gridLines = [0.25, 0.5, 0.75]
        .map((r) => {
          const gy = padY + (1 - r) * plotH;
          return `<line x1="${padX}" y1="${gy}" x2="${W - padX}" y2="${gy}" stroke="rgba(255,255,255,0.08)" stroke-dasharray="4 4"/>`;
        })
        .join("");

      const bars = pts
        .map((p) => {
          const col = p.inc.is_synthetic ? "#b9f358" : "#748367";
          return `<rect x="${(p.x - 3).toFixed(1)}" y="${p.y.toFixed(1)}" width="6" height="${(H - padY - p.y).toFixed(1)}" rx="3" fill="${col}" opacity="0.28"/>`;
        })
        .join("");

      const last = pts[pts.length - 1];
      const pillX = Math.min(W - 190, Math.max(20, last.x - 140));
      const pillY = Math.max(8, last.y - 26);
      svg.innerHTML = `
        <defs>
          <linearGradient id="limeGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#b9f358" stop-opacity="0.32"/>
            <stop offset="100%" stop-color="#b9f358" stop-opacity="0.0"/>
          </linearGradient>
        </defs>
        ${gridLines}
        ${bars}
        <path d="${areaPath}" fill="url(#limeGrad)"/>
        <path d="${linePath}" fill="none" stroke="#b9f358" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
        ${pts.map((p) => `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="3.5" fill="#b9f358"/>`).join("")}
        <rect x="${pillX.toFixed(1)}" y="${pillY.toFixed(1)}" width="166" height="22" rx="11" fill="#b9f358"/>
        <text x="${(pillX + 83).toFixed(1)}" y="${(pillY + 15).toFixed(1)}" text-anchor="middle" fill="#161b12" font-size="11" font-weight="700">
          ${esc(last.inc.incident_id)} · Risk ${(last.inc.risk_score * 100).toFixed(0)}%
        </text>
      `;
    }

    // Donut SVG
    const total = incList.length || 0;
    document.getElementById("donutTotalLabel").textContent = `Total: ${total}`;
    const donutSvg = document.getElementById("severityDonutSvg");
    const segs = [
      { key: "critical", label: "Critical", color: "#ef5350", count: sevMap.critical },
      { key: "high", label: "High", color: "#f59e0b", count: sevMap.high },
      { key: "medium", label: "Medium", color: "#b9f358", count: sevMap.medium },
      { key: "low", label: "Low", color: "#22c55e", count: sevMap.low },
    ];
    const R = 64, CX = 90, CY = 90, C = 2 * Math.PI * R;
    let offset = 0;
    const circles =
      total === 0
        ? `<circle cx="${CX}" cy="${CY}" r="${R}" fill="none" stroke="#ecece4" stroke-width="18"/>`
        : segs
            .filter((s) => s.count > 0)
            .map((s) => {
              const len = (s.count / total) * C;
              const str = `<circle cx="${CX}" cy="${CY}" r="${R}" fill="none" stroke="${s.color}" stroke-width="18" stroke-dasharray="${len.toFixed(2)} ${(C - len).toFixed(2)}" stroke-dashoffset="${(-offset).toFixed(2)}" transform="rotate(-90 ${CX} ${CY})"/>`;
              offset += len;
              return str;
            })
            .join("");

    donutSvg.innerHTML = `
      ${circles}
      <text x="${CX}" y="${CY - 2}" text-anchor="middle" font-size="24" font-weight="700" fill="#161b12">${total}</text>
      <text x="${CX}" y="${CY + 16}" text-anchor="middle" font-size="11" fill="#84897e">Incidents</text>
    `;

    document.getElementById("severityLegend").innerHTML = segs
      .map((s) => {
        const pct = total ? Math.round((s.count / total) * 100) : 0;
        return `<div class="legend-row"><span><span class="dot" style="background:${s.color}"></span>${s.label}</span><strong>${s.count} (${pct}%)</strong></div>`;
      })
      .join("");
  }

  function renderOverviewTablesAndRail() {
    const incList = filteredIncidents();
    const tbody = document.getElementById("overviewIncidentsBody");
    const topRows = incList.slice(0, 30);
    if (!topRows.length) {
      tbody.innerHTML = `<tr><td colspan="5" class="card-meta">No matching incidents found.</td></tr>`;
    } else {
      tbody.innerHTML = topRows
        .map((inc) => {
          const snippet = (inc.evidence && inc.evidence[0]) || inc.title || "--";
          const shortSnippet = snippet.length > 96 ? snippet.slice(0, 96) + "..." : snippet;
          const originBadge = inc.is_synthetic
            ? `<span class="badge badge-synth">Synthetic Cascade</span>`
            : `<span class="badge badge-neutral">Real Replay</span>`;
          return `
            <tr class="clickable-row" data-inc="${esc(inc.incident_id)}">
              <td>
                <strong>${esc(inc.incident_id)}</strong>
                <div class="card-meta mono">${esc((inc.entity_ids || []).slice(0, 2).join(", ") || "window")}</div>
              </td>
              <td>
                <div>${esc((inc.datasets || []).join(" + "))}</div>
                <div style="margin-top:3px;">${originBadge}</div>
              </td>
              <td class="mono" style="max-width:340px;">${esc(shortSnippet)}</td>
              <td><strong>${(inc.risk_score * 100).toFixed(1)}%</strong></td>
              <td>${sevBadge(inc.severity)}</td>
            </tr>
          `;
        })
        .join("");

      tbody.querySelectorAll("tr.clickable-row").forEach((tr) => {
        tr.addEventListener("click", () => {
          state.selectedIncidentId = tr.dataset.inc;
          syncIncidentSelectors();
          renderIncidentInspector();
          switchTab("incidents");
        });
      });
    }

    // Right rail Agent Lifecycle
    const lifecycle = document.getElementById("agentLifecycleList");
    const rows = [
      ...state.agents.map((a) => ({
        chip: a.name.toUpperCase().slice(0, 4),
        title: `${a.dataset} Agent`,
        sub: a.processed_ready ? "Checkpoints & artifacts ready" : "Config loaded",
        pill: a.status,
      })),
      {
        chip: "SI",
        title: "Shared Intelligence",
        sub: "Correlation · Risk · RCA · Forecast",
        pill: "healthy",
      },
      {
        chip: "ADV",
        title: "Advisor Agent",
        sub: `${state.health?.advisor_provider || "groq"} · Human-approved`,
        pill: state.health?.advisor_configured ? "healthy" : "medium",
      },
    ];
    lifecycle.innerHTML = rows
      .map(
        (r) => `
      <div class="row-item">
        <div class="row-left">
          <div class="icon-chip">${esc(r.chip)}</div>
          <div>
            <div style="font-weight:600; font-size:13px;">${esc(r.title)}</div>
            <div class="card-meta" style="font-size:11px;">${esc(r.sub)}</div>
          </div>
        </div>
        ${sevBadge(r.pill)}
      </div>`
      )
      .join("");

    // Runtime Telemetry
    const bglEval = state.reports?.prediction_evaluation_report?.bgl_chronological_forecaster?.evaluation;
    const rtList = [
      {
        chip: "DB",
        title: "SQLite Storage",
        sub: `${state.health?.counts?.events ?? 0} events · ${state.health?.counts?.incidents ?? 0} incidents`,
        pill: "healthy",
      },
      {
        chip: "BUS",
        title: "InMemory Event Bus",
        sub: "Pydantic schema validated stream",
        pill: "healthy",
      },
      {
        chip: "30M",
        title: "BGL Onset Forecaster",
        sub: bglEval?.test_metrics
          ? `Caught ${bglEval.test_metrics.caught_future_onsets} onsets · ${bglEval.test_metrics.median_lead_time_minutes}m lead`
          : "Chronological 5m precursor model",
        pill: bglEval?.available ? "healthy" : "medium",
      },
    ];
    document.getElementById("runtimeTelemetryList").innerHTML = rtList
      .map(
        (r) => `
      <div class="row-item">
        <div class="row-left">
          <div class="icon-chip">${esc(r.chip)}</div>
          <div>
            <div style="font-weight:600; font-size:13px;">${esc(r.title)}</div>
            <div class="card-meta" style="font-size:11px;">${esc(r.sub)}</div>
          </div>
        </div>
        ${sevBadge(r.pill)}
      </div>`
      )
      .join("");
  }

  function syncIncidentSelectors() {
    const incList = state.incidents;
    if (!state.selectedIncidentId && incList.length) {
      // Prioritize cross-system synthetic cascade first if present, else highest-risk incident
      const cross = incList.find((i) => i.is_synthetic) || incList[0];
      state.selectedIncidentId = cross.incident_id;
    }

    const opts = incList
      .map((i) => {
        const tag = i.is_synthetic ? "[SYNTHETIC CASCADE]" : "[REAL]";
        return `<option value="${esc(i.incident_id)}">${esc(i.incident_id)} ${tag} · ${(i.datasets || []).join("+")} · Risk ${(i.risk_score * 100).toFixed(0)}%</option>`;
      })
      .join("");

    const sel1 = document.getElementById("incidentSelector");
    const sel2 = document.getElementById("advisorIncidentSelect");
    sel1.innerHTML = opts || `<option value="">No incidents stored</option>`;
    sel2.innerHTML = opts || `<option value="">No incidents stored</option>`;
    if (state.selectedIncidentId) {
      sel1.value = state.selectedIncidentId;
      sel2.value = state.selectedIncidentId;
    }
  }

  function renderIncidentGraph(inc, pred) {
    const wrap = document.getElementById("incidentGraphWrap");
    if (!inc) {
      wrap.innerHTML = `<p class="card-meta">Select an incident to inspect its root-cause evidence graph.</p>`;
      return;
    }
    const sources = inc.datasets?.length ? inc.datasets : ["Agent"];
    const entities = (inc.entity_ids || []).slice(0, 3);
    if (!entities.length) entities.push("Window Scope");
    const rcTitle = inc.root_cause_candidates?.[0]?.title || "Correlated Outlier Pattern";
    const predLabel = pred
      ? `${pred.predicted_severity.toUpperCase()} (${(pred.predicted_risk_probability * 100).toFixed(0)}% / ${pred.horizon_minutes}m)`
      : "No forecast";

    const W = 860, H = 225;
    const nodeBox = (x, y, w, h, title, sub, fill, stroke, txtColor = "#161b12") => `
      <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="12" fill="${fill}" stroke="${stroke}" stroke-width="1.5"/>
      <text x="${x + w / 2}" y="${y + 21}" text-anchor="middle" font-size="11.5" font-weight="700" fill="${txtColor}">${esc(title.slice(0, 26))}</text>
      <text x="${x + w / 2}" y="${y + 37}" text-anchor="middle" font-size="10" fill="${txtColor === "#f7f8f3" ? "#b9f358" : "#6c7166"}">${esc(sub.slice(0, 28))}</text>
    `;

    const srcYStep = H / (sources.length + 1);
    const entYStep = H / (entities.length + 1);
    let edges = "";
    let nodes = "";

    const incX = 435, incY = H / 2 - 26;
    const rcX = 640, rcY = 44;
    const prX = 640, prY = 132;

    sources.forEach((src, i) => {
      const sy = srcYStep * (i + 1) - 24;
      nodes += nodeBox(22, sy, 145, 48, src, "Detector Layer", "#ffffff", "#d5d8ce");
      const targetEntY = entYStep * ((i % entities.length) + 1);
      edges += `<path d="M167,${sy + 24} C195,${sy + 24} 195,${targetEntY} 225,${targetEntY}" fill="none" stroke="#9aa38f" stroke-width="1.8"/>`;
    });

    entities.forEach((ent, j) => {
      const ey = entYStep * (j + 1) - 24;
      nodes += nodeBox(225, ey, 165, 48, ent, "Affected Entity", "#eef9d4", "#b9df6b");
      edges += `<path d="M390,${ey + 24} C410,${ey + 24} 410,${incY + 26} ${incX},${incY + 26}" fill="none" stroke="#4e6e0b" stroke-width="2"/>`;
    });

    nodes += nodeBox(
      incX,
      incY,
      160,
      54,
      inc.incident_id,
      `Risk ${(inc.risk_score * 100).toFixed(1)}% · ${inc.severity.toUpperCase()}`,
      "#161b12",
      "#b9f358",
      "#f7f8f3"
    );

    edges += `<path d="M595,${incY + 20} C618,${incY + 20} 618,${rcY + 24} ${rcX},${rcY + 24}" fill="none" stroke="#161b12" stroke-width="2"/>`;
    edges += `<path d="M595,${incY + 34} C618,${incY + 34} 618,${prY + 24} ${prX},${prY + 24}" fill="none" stroke="#f59e0b" stroke-width="2" stroke-dasharray="4 3"/>`;

    nodes += nodeBox(rcX, rcY, 198, 48, rcTitle, "Top Root-Cause Candidate", "#ffffff", "#d5d8ce");
    nodes += nodeBox(prX, prY, 198, 48, "Escalation Forecast", predLabel, "#fef1e0", "#f8d49a");

    wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">${edges}${nodes}</svg>`;
  }

  async function renderIncidentInspector() {
    const inc = state.incidents.find((i) => i.incident_id === state.selectedIncidentId);
    const pred = state.predictions.find((p) => p.incident_id === state.selectedIncidentId);
    renderIncidentGraph(inc, pred);

    if (!inc) return;
    document.getElementById("incDetailRiskBadge").textContent = `Risk ${(inc.risk_score * 100).toFixed(1)}% (${inc.severity})`;

    // Root cause candidates & breakdown
    const rcHtml = (inc.root_cause_candidates || [])
      .map(
        (rc) => `
      <div class="rec-card">
        <div style="display:flex; justify-content:space-between; gap:8px; align-items:center;">
          <strong>${esc(rc.title)}</strong>
          <span class="badge badge-neutral">${esc(rc.basis)} · ${(rc.confidence * 100).toFixed(0)}%</span>
        </div>
        ${(rc.observed_facts || []).map((f) => `<div class="card-meta" style="margin-top:5px;">• ${esc(f)}</div>`).join("")}
        ${(rc.hypotheses || []).map((h) => `<div class="card-meta" style="margin-top:5px; font-style:italic;">Hypothesis: ${esc(h)}</div>`).join("")}
      </div>`
      )
      .join("");
    document.getElementById("rootCauseContainer").innerHTML = rcHtml || `<p class="card-meta">No root cause candidates.</p>`;

    const rb = inc.risk_breakdown;
    if (rb) {
      const dims = [
        ["Anomaly Score", rb.anomaly_score_component],
        ["Severity Weight", rb.severity_component],
        ["Source Diversity", rb.source_diversity_component],
        ["Evidence Strength", rb.evidence_strength_component],
        ["Event Frequency", rb.frequency_component],
        ["Temporal Density", rb.temporal_density_component],
      ];
      document.getElementById("riskBreakdownContainer").innerHTML =
        `<div style="font-weight:700; font-size:13px; margin-bottom:8px;">Weighted Risk Breakdown</div>` +
        dims
          .map(
            ([lbl, val]) => `
          <div style="margin-bottom:8px;">
            <div style="display:flex; justify-content:space-between; font-size:12px;">
              <span>${lbl}</span><strong>${(val * 100).toFixed(0)}%</strong>
            </div>
            <div class="progress-track"><div class="progress-fill lime" style="width:${(val * 100).toFixed(0)}%"></div></div>
          </div>`
          )
          .join("");
    } else {
      document.getElementById("riskBreakdownContainer").innerHTML = "";
    }

    // Load full incident detail (which hydrates constituent events from SQLite)
    const tlBox = document.getElementById("incidentTimelineContainer");
    tlBox.innerHTML = `<p class="card-meta">Loading event timeline...</p>`;
    try {
      const fullInc = await apiJson(`/incidents/${encodeURIComponent(inc.incident_id)}`);
      const evs = [...(fullInc.events || [])].sort((a, b) => new Date(a.timestamp) - new Date(b.timestamp));
      document.getElementById("incDetailTimelineCount").textContent = `${Math.max(evs.length, fullInc.event_ids?.length || 0)} events`;
      const evHtml = evs
        .slice(0, 12)
        .map((ev) => {
          const lines = ev.evidence?.log_lines || [];
          return `
            <div class="rec-card">
              <div style="display:flex; justify-content:space-between; gap:8px; align-items:center;">
                <strong>${esc(ev.source)} · ${esc(ev.model_name || "detector")}</strong>
                ${sevBadge(ev.severity)}
              </div>
              <div class="card-meta mono" style="margin:4px 0;">${esc(ev.timestamp)} · entity=${esc(ev.entity_id || "n/a")} · score=${ev.anomaly_score.toFixed(3)}</div>
              <div style="font-size:12.5px; margin-bottom:6px;">${esc(ev.description)}</div>
              ${lines.length ? `<div class="evidence-box">${lines.map(esc).join("\n")}</div>` : ""}
            </div>
          `;
        })
        .join("");

      const fallbackEv =
        !evHtml && fullInc.evidence?.length
          ? `<div class="evidence-box">${fullInc.evidence.map(esc).join("\n")}</div>`
          : "";
      tlBox.innerHTML = evHtml || fallbackEv || `<p class="card-meta">No raw log lines stored.</p>`;
    } catch (err) {
      tlBox.innerHTML = `<p class="card-meta">Failed to load details: ${esc(err.message)}</p>`;
    }
  }

  function renderAdvisorCard(adv, targetId) {
    const box = document.getElementById(targetId);
    if (!adv) {
      box.innerHTML = `<p class="card-meta">No Advisor analysis stored yet for this incident. Click <strong>Generate / Refresh Advisor</strong> to analyze it.</p>`;
      return;
    }

    const incObj = state.incidents.find((i) => i.incident_id === adv.incident_id);
    const checklistId = `${targetId}_checklist`;

    box.innerHTML = `
      <div style="display:flex; justify-content:space-between; gap:10px; flex-wrap:wrap; margin-bottom:10px;">
        <div>
          <span class="badge badge-neutral">${esc(adv.provider)} · ${esc(adv.model_used)}</span>
          ${adv.used_fallback ? `<span class="badge badge-medium">Deterministic Fallback</span>` : `<span class="badge badge-low">Live LLM Grounded</span>`}
          <span class="badge badge-low">Auto-Exec: False</span>
        </div>
        <span class="card-meta mono">${esc(adv.generated_at)}</span>
      </div>
      <div style="font-size:14px; font-weight:600; margin-bottom:8px;">${esc(adv.summary)}</div>
      <p style="margin:0 0 10px; color:var(--text-secondary);"><strong>What happened:</strong> ${esc(adv.what_happened)}</p>
      <p style="margin:0 0 10px; color:var(--text-secondary);"><strong>Why &amp; Future Risk:</strong> ${esc(adv.why_it_happened)} — ${esc(adv.future_risk)}</p>
      ${adv.evidence?.length ? `<div class="evidence-box" style="margin-bottom:12px;">${adv.evidence.slice(0, 6).map(esc).join("\n")}</div>` : ""}
      <div id="${esc(checklistId)}"></div>
    `;

    renderActionChecklist(
      document.getElementById(checklistId),
      adv.recommendations || [],
      `inc:${adv.incident_id}`,
      {
        label: `Incident ${adv.incident_id} · ${(adv.affected_systems || []).join(" + ")}`,
        entities: incObj?.entity_ids || [],
        evidence: adv.evidence || [],
      }
    );
  }

  async function loadSelectedIncidentAdvisor() {
    const incId = document.getElementById("advisorIncidentSelect").value || state.selectedIncidentId;
    if (!incId) return;
    const box = document.getElementById("advisorDetailBox");
    box.innerHTML = `<p class="card-meta">Checking stored recommendations for ${esc(incId)}...</p>`;
    try {
      const adv = await apiJson(`/advisor/recommendations/${encodeURIComponent(incId)}`);
      renderAdvisorCard(adv, "advisorDetailBox");
    } catch (_) {
      box.innerHTML = `
        <p class="card-meta" style="margin-bottom:10px;">No Advisor response cached yet for <strong>${esc(incId)}</strong>.</p>
        <button class="btn btn-lime" id="btnInlineGenAdvisor">Run Advisor for ${esc(incId)} Now</button>
      `;
      document.getElementById("btnInlineGenAdvisor")?.addEventListener("click", () => triggerIncidentAdvisor(incId));
    }
  }

  async function triggerIncidentAdvisor(incId) {
    if (!incId) return;
    showToast(`Analyzing ${incId} with Advisor Agent...`);
    try {
      const adv = await apiJson(`/advisor/analyze/${encodeURIComponent(incId)}`, {
        method: "POST",
        body: JSON.stringify({ force_refresh: true }),
      });
      renderAdvisorCard(adv, "advisorDetailBox");
      showToast(`Advisor analysis saved for ${incId}`);
      switchTab("advisor");
    } catch (err) {
      showToast(`Advisor error: ${err.message}`);
    }
  }

  function renderPredictionsAndBenchmarks() {
    const predRep = state.reports?.prediction_evaluation_report;
    const evalData = predRep?.bgl_chronological_forecaster?.evaluation;
    const tm = evalData?.test_metrics;
    const bglBox = document.getElementById("bglForecasterBox");
    if (tm) {
      bglBox.innerHTML = `
        <div class="list-rows">
          <div class="row-item"><span>Test Windows (Quiet Precursors)</span><strong>${evalData.split_counts.test_windows} (${evalData.split_counts.test_future_positives} future bursts)</strong></div>
          <div class="row-item"><span>Caught Onsets / Lead Time</span><strong>${tm.caught_future_onsets} caught · ${tm.median_lead_time_minutes}m median lead</strong></div>
          <div class="row-item"><span>PR-AUC / ROC-AUC</span><strong>PR-AUC ${tm.pr_auc.toFixed(4)} · ROC-AUC ${tm.roc_auc.toFixed(4)}</strong></div>
          <div class="row-item"><span>Precision / Recall / F1</span><strong>P=${tm.precision.toFixed(3)} · R=${tm.recall.toFixed(3)} · F1=${tm.f1.toFixed(3)}</strong></div>
        </div>
      `;
    } else {
      bglBox.textContent = "Run simulation to populate BGL chronological forecaster evaluation metrics.";
    }

    const indiv = state.reports?.individual_agents_report?.agents;
    const benchBox = document.getElementById("agentBenchmarksBox");
    if (indiv) {
      const rows = [];
      for (const [ag, info] of Object.entries(indiv)) {
        (info.model_comparison || []).forEach((m) => {
          rows.push(`<tr>
            <td><strong>${esc(ag.toUpperCase())}</strong></td>
            <td class="mono">${esc(m.model)}</td>
            <td>${m.precision.toFixed(3)}</td>
            <td>${m.recall.toFixed(3)}</td>
            <td><strong>${m.f1.toFixed(3)}</strong></td>
            <td>${m.roc_auc.toFixed(3)}</td>
          </tr>`);
        });
      }
      benchBox.innerHTML = `<div class="table-wrap"><table><thead><tr><th>Agent</th><th>Model</th><th>Prec</th><th>Rec</th><th>F1</th><th>ROC-AUC</th></tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
    }

    const ptbody = document.getElementById("predictionsTableBody");
    ptbody.innerHTML = state.predictions
      .slice(0, 40)
      .map(
        (p) => `
      <tr>
        <td class="mono">${esc(p.prediction_id)}</td>
        <td class="mono">${esc(p.incident_id || "--")}</td>
        <td><span class="badge ${p.is_heuristic ? "badge-medium" : "badge-low"}">${esc(p.methodology)}</span></td>
        <td><strong>${(p.predicted_risk_probability * 100).toFixed(1)}%</strong></td>
        <td>${sevBadge(p.predicted_severity)}</td>
        <td>${p.estimated_lead_time_minutes != null ? `${p.estimated_lead_time_minutes}m` : "--"}</td>
        <td>${p.predicted_alert ? `<span class="badge badge-high">Alert</span>` : `<span class="badge badge-neutral">Watch</span>`}</td>
      </tr>`
      )
      .join("");
  }

  function renderPresets() {
    const row = document.getElementById("logPresetChips");
    const entries = Object.entries(state.presets || {});
    row.innerHTML = entries
      .map(([k, p]) => `<button class="preset-chip" data-preset="${esc(k)}">${esc(p.label)}</button>`)
      .join("");
    row.querySelectorAll("button[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = state.presets[btn.dataset.preset];
        if (preset) {
          document.getElementById("rawLogsTextarea").value = preset.logs;
          showToast(`Loaded preset: ${preset.label}`);
        }
      });
    });
    const ta = document.getElementById("rawLogsTextarea");
    if (!ta.value && entries.length) {
      ta.value = entries[0][1].logs;
    }
  }

  async function loadAllData() {
    try {
      const [health, agentsRes, incRes, evRes, predRes, presetsRes, reportsRes] = await Promise.all([
        apiJson("/health"),
        apiJson("/agents"),
        apiJson("/incidents?limit=200"),
        apiJson("/events?limit=200"),
        apiJson("/predictions?limit=200"),
        apiJson("/logs/presets"),
        apiJson("/reports/summary"),
      ]);
      state.health = health;
      state.agents = agentsRes.agents || [];
      state.incidents = incRes.incidents || [];
      state.events = evRes.events || [];
      state.predictions = predRes.predictions || [];
      state.presets = presetsRes.presets || {};
      state.reports = reportsRes || {};

      document.getElementById("sidebarAdvisorMeta").textContent =
        `${health.advisor_provider || "groq"} · ${health.advisor_configured ? "LLM ready" : "fallback mode"}`;

      renderHeroAndDonut();
      renderOverviewTablesAndRail();
      syncIncidentSelectors();
      renderIncidentInspector();
      renderPredictionsAndBenchmarks();
      renderPresets();
      loadSelectedIncidentAdvisor();
    } catch (err) {
      showToast(`Refresh error: ${err.message}`);
    }
  }

  function bindEvents() {
    document.querySelectorAll(".nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    document.getElementById("globalSearch").addEventListener("input", (e) => {
      state.searchQuery = e.target.value || "";
      renderHeroAndDonut();
      renderOverviewTablesAndRail();
    });

    document.getElementById("btnRefreshAll").addEventListener("click", loadAllData);
    document.getElementById("heroBtnTestLogs").addEventListener("click", () => switchTab("tester"));
    document.getElementById("heroBtnInspect").addEventListener("click", () => switchTab("incidents"));
    document.getElementById("btnJumpAllIncidents").addEventListener("click", () => switchTab("incidents"));

    document.getElementById("autoRefreshSelect").addEventListener("change", (e) => {
      clearInterval(state.timerId);
      const sec = Number(e.target.value);
      if (sec > 0) state.timerId = setInterval(loadAllData, sec * 1000);
    });

    document.getElementById("incidentSelector").addEventListener("change", (e) => {
      state.selectedIncidentId = e.target.value;
      document.getElementById("advisorIncidentSelect").value = e.target.value;
      renderIncidentInspector();
      loadSelectedIncidentAdvisor();
    });

    document.getElementById("advisorIncidentSelect").addEventListener("change", (e) => {
      state.selectedIncidentId = e.target.value;
      document.getElementById("incidentSelector").value = e.target.value;
      loadSelectedIncidentAdvisor();
    });

    document.getElementById("btnRunIncidentAdvisor").addEventListener("click", () => {
      triggerIncidentAdvisor(document.getElementById("incidentSelector").value);
    });

    document.getElementById("btnAnalyzeRawLogs").addEventListener("click", async (e) => {
      const btn = e.currentTarget;
      const rawLogs = document.getElementById("rawLogsTextarea").value;
      const hint = document.getElementById("sourceHintSelect").value || null;
      const runAdvisor = document.getElementById("chkTesterAdvisor").checked;
      const outBox = document.getElementById("testerResultContainer");
      const meta = document.getElementById("testerStatusMeta");

      btn.disabled = true;
      meta.textContent = "Analyzing...";
      try {
        const res = await apiJson("/logs/analyze", {
          method: "POST",
          body: JSON.stringify({ raw_logs: rawLogs, source_hint: hint, is_synthetic: false, run_advisor: runAdvisor }),
        });
        meta.textContent = `${res.events_parsed} line(s) -> ${res.domains_triggered.join(", ").toUpperCase()}`;
        const evRows = (res.events || [])
          .map(
            (ev) => `
          <div class="rec-card">
            <div style="display:flex; justify-content:space-between; align-items:center;">
              <strong>${esc(ev.source)} · ${esc(ev.entity_id || "n/a")}</strong>
              ${sevBadge(ev.severity)}
            </div>
            <div class="card-meta" style="margin:4px 0;">${esc(ev.description)} (score=${ev.anomaly_score.toFixed(2)})</div>
            <div class="evidence-box">${(ev.evidence?.log_lines || []).map(esc).join("\n")}</div>
          </div>`
          )
          .join("");

        const adv = res.advisories?.[0];
        outBox.innerHTML = `
          <div style="margin-bottom:10px;">
            <span class="badge badge-low">Domains Triggered: ${esc(res.domains_triggered.join(", ").toUpperCase())}</span>
            ${res.incidents?.[0] ? `<span class="badge badge-high">Incident ${esc(res.incidents[0].incident_id)} · Risk ${(res.incidents[0].risk_score * 100).toFixed(0)}%</span>` : ""}
          </div>
          ${evRows}
          <div id="testerAdvisorSub"></div>
        `;
        if (adv) renderAdvisorCard(adv, "testerAdvisorSub");
        if (res.incidents?.[0]) state.selectedIncidentId = res.incidents[0].incident_id;
        await loadAllData();
        showToast("Raw logs analyzed and persisted to SQLite!");
      } catch (err) {
        meta.textContent = "Error";
        outBox.innerHTML = `<p class="card-meta" style="color:#c62828;">${esc(err.message)}</p>`;
      } finally {
        btn.disabled = false;
      }
    });

    async function runAsk(qText) {
      const box = document.getElementById("nlQueryAnswerBox");
      box.innerHTML = `<p class="card-meta">Querying LOGPULSE Advisor...</p>`;
      try {
        const res = await apiJson("/advisor/ask", {
          method: "POST",
          body: JSON.stringify({ question: qText, max_incidents: 6 }),
        });
        box.innerHTML = `
          <div class="rec-card" style="background:#ffffff;">
            <div style="display:flex; justify-content:space-between; margin-bottom:8px; flex-wrap:wrap; gap:6px;">
              <div>
                <span class="badge badge-neutral">${esc(res.provider)} · ${esc(res.model_used)}</span>
                ${res.used_fallback ? `<span class="badge badge-medium">Deterministic Fallback</span>` : `<span class="badge badge-low">Live LLM Answer</span>`}
                <span class="badge badge-low">Auto-Exec: False</span>
              </div>
              <span class="card-meta mono">Refs: ${esc((res.referenced_incidents || []).join(", ") || "none")}</span>
            </div>
            <p style="margin:0 0 10px; font-size:14px; font-weight:500;">${esc(res.answer)}</p>
            ${res.supporting_evidence?.length ? `<div class="evidence-box" style="margin-bottom:10px;">${res.supporting_evidence.map(esc).join("\n")}</div>` : ""}
            <div id="nlQueryChecklist"></div>
          </div>
        `;
        renderActionChecklist(
          document.getElementById("nlQueryChecklist"),
          res.recommended_actions || [],
          `qa:${(res.referenced_incidents || ["global"]).join(",")}`,
          {
            label: `NL Advisor Answer · Refs: ${(res.referenced_incidents || []).join(", ") || "All Logs"}`,
            entities: [],
            evidence: res.supporting_evidence || [],
          }
        );
      } catch (err) {
        box.innerHTML = `<p class="card-meta" style="color:#c62828;">Error: ${esc(err.message)}</p>`;
      }
    }

    document.getElementById("btnAskAdvisor").addEventListener("click", () => {
      const q = document.getElementById("nlQueryInput").value.trim();
      if (q.length >= 2) runAsk(q);
    });
    document.getElementById("nlQueryInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        const q = e.target.value.trim();
        if (q.length >= 2) runAsk(q);
      }
    });
    document.querySelectorAll(".qa-sample").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.getElementById("nlQueryInput").value = btn.textContent;
        runAsk(btn.textContent);
      });
    });

    document.getElementById("modalCloseBtn").addEventListener("click", closeActionModal);
    document.getElementById("modalDismissBtn").addEventListener("click", closeActionModal);
    document.getElementById("actionModalOverlay").addEventListener("click", (e) => {
      if (e.target.id === "actionModalOverlay") closeActionModal();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeActionModal();
    });
    document.getElementById("modalToggleDoneBtn").addEventListener("click", () => {
      if (!state.modalContext) return;
      const { rec, scopeKey, contextInfo } = state.modalContext;
      const nextDone = !isActionDone(scopeKey, rec.action);
      setActionDone(scopeKey, rec.action, nextDone);
      if (typeof contextInfo.redrawFn === "function") contextInfo.redrawFn();
      openActionModal(rec, scopeKey, contextInfo);
    });
  }

  bindEvents();
  loadAllData();
})();
