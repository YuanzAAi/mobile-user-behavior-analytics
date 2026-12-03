(function () {
  "use strict";

  const METRICS = window.MOBILE_METRICS || {};
  const SERIES = window.MOBILE_SERIES || {};
  const FONT = "'PingFang SC','Hiragino Sans GB','Microsoft YaHei','Noto Sans SC',sans-serif";
  const COL = {
    ink: "#0B0D11",
    body: "#475060",
    muted: "#5F6979",
    stone: "#CBD5E1",
    track: "#EFF3F8",
    line: "#E5EAF1",
    accent: "#1D7DFA",
    terra: "#C2412D",
    green: "#0F7655",
    lilac: "#6B3FA0",
  };

  /* ========================================================================
     1. Hydrate [data-metric] Slots from window.MOBILE_METRICS
     ======================================================================== */
  document.querySelectorAll("[data-metric]").forEach((el) => {
    const key = el.getAttribute("data-metric");
    if (key && Object.prototype.hasOwnProperty.call(METRICS, key)) {
      el.textContent = String(METRICS[key]);
    }
  });

  /* ========================================================================
     2. Render 4 Overview Data-Driven Micro-Charts from window.MOBILE_SERIES
     ======================================================================== */
  function svgTag(w, h, label, inner) {
    return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="${label}">${inner}</svg>`;
  }

  function renderSparkDaily() {
    const el = document.getElementById("spark-daily");
    const hrs = Array.isArray(SERIES.daily_hours) ? SERIES.daily_hours : [];
    const anomalies = new Set(Array.isArray(SERIES.anomaly_days) ? SERIES.anomaly_days : []);
    if (!el || hrs.length < 2) return;

    const W = 250, H = 82;
    const padL = 4, padR = 4, padT = 10, padB = 18;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const minV = Math.min(...hrs) * 0.92;
    const maxV = Math.max(...hrs) * 1.04;
    const sx = (i) => padL + (i / (hrs.length - 1)) * plotW;
    const sy = (v) => padT + (1 - (v - minV) / (maxV - minV)) * plotH;

    const pts = hrs.map((v, i) => `${sx(i).toFixed(1)},${sy(v).toFixed(1)}`);
    const baseY = (padT + plotH).toFixed(1);
    const areaPts = [`${sx(0).toFixed(1)},${baseY}`].concat(pts, [`${sx(hrs.length - 1).toFixed(1)},${baseY}`]);
    const splitX = ((sx(14) + sx(15)) / 2).toFixed(1);

    const parts = [];
    parts.push(`<defs>
      <linearGradient id="dailyAreaGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="${COL.terra}" stop-opacity="0.18"/>
        <stop offset="100%" stop-color="${COL.terra}" stop-opacity="0.01"/>
      </linearGradient>
    </defs>`);
    parts.push(`<line x1="${padL}" y1="${baseY}" x2="${W - padR}" y2="${baseY}" stroke="${COL.line}"/>`);
    parts.push(`<line x1="${splitX}" y1="${padT - 2}" x2="${splitX}" y2="${baseY}" stroke="${COL.stone}" stroke-dasharray="3 3"/>`);
    parts.push(`<polygon points="${areaPts.join(" ")}" fill="url(#dailyAreaGrad)"/>`);
    parts.push(`<polyline class="spark-line-anim" points="${pts.join(" ")}" fill="none" stroke="${COL.terra}" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/>`);

    hrs.forEach((v, i) => {
      if (anomalies.has(i + 1)) {
        parts.push(`<circle cx="${sx(i).toFixed(1)}" cy="${sy(v).toFixed(1)}" r="3.1" fill="${COL.terra}" stroke="#FFFFFF" stroke-width="1.2"/>`);
      }
    });

    parts.push(`<text x="${padL}" y="${H - 3}" font-family="${FONT}" font-size="9.5" fill="${COL.muted}">第 1 天</text>`);
    parts.push(`<text x="${splitX}" y="${H - 3}" text-anchor="middle" font-family="${FONT}" font-size="9.5" fill="${COL.muted}">15 / 16</text>`);
    parts.push(`<text x="${W - padR}" y="${H - 3}" text-anchor="end" font-family="${FONT}" font-size="9.5" fill="${COL.muted}">第 30 天</text>`);
    parts.push(`<circle cx="${W - 44}" cy="6" r="2.6" fill="${COL.terra}"/><text x="${W - 38}" y="9" font-family="${FONT}" font-size="9" fill="${COL.terra}">异动日</text>`);

    el.innerHTML = svgTag(W, H, "30 天每日总有效使用时长走势，虚线为第 15/16 天分界，红点为 5 个异动日", parts.join(""));
  }

  function renderSparkLift() {
    const el = document.getElementById("spark-lift");
    const lNew = Array.isArray(SERIES.lift_new) ? SERIES.lift_new : [];
    const lCh = Array.isArray(SERIES.lift_churn) ? SERIES.lift_churn : [];
    if (!el || lNew.length !== 3 || lCh.length !== 3) return;

    const W = 250, H = 82;
    const baseY = 64, topY = 16, maxV = Math.max(...lNew, ...lCh, 4.5) * 1.1;
    const sy = (v) => baseY - (v / maxV) * (baseY - topY);
    const labels = ["Top 5%", "Top 10%", "Top 20%"];
    const centers = [46, 126, 206];
    const bw = 18;
    const parts = [];

    const y1 = sy(1.0);
    parts.push(`<line x1="8" y1="${y1.toFixed(1)}" x2="${W - 8}" y2="${y1.toFixed(1)}" stroke="${COL.stone}" stroke-dasharray="2.5 2.5"/>`);
    parts.push(`<line x1="8" y1="${baseY}" x2="${W - 8}" y2="${baseY}" stroke="${COL.line}"/>`);

    parts.push(`<rect x="10" y="2" width="7" height="7" rx="1.5" fill="${COL.accent}"/><text x="20" y="9" font-family="${FONT}" font-size="9" fill="${COL.muted}">新增</text>`);
    parts.push(`<rect x="52" y="2" width="7" height="7" rx="1.5" fill="${COL.terra}" opacity="0.82"/><text x="62" y="9" font-family="${FONT}" font-size="9" fill="${COL.muted}">流失</text>`);
    parts.push(`<text x="${W - 8}" y="9" text-anchor="end" font-family="${FONT}" font-size="8.8" fill="${COL.muted}">基线 1.0×</text>`);

    centers.forEach((cx, i) => {
      const vN = lNew[i], vC = lCh[i];
      const yN = sy(vN), yC = sy(vC);
      const isTop10 = i === 1;
      const delayA = (0.2 + i * 0.08).toFixed(2);
      const delayB = (0.26 + i * 0.08).toFixed(2);
      parts.push(`<rect class="spark-bar-anim" style="animation-delay:${delayA}s" x="${(cx - bw - 2).toFixed(1)}" y="${yN.toFixed(1)}" width="${bw}" height="${(baseY - yN).toFixed(1)}" rx="3.5" fill="${COL.accent}" opacity="${isTop10 ? 1 : 0.72}"/>`);
      parts.push(`<rect class="spark-bar-anim" style="animation-delay:${delayB}s" x="${(cx + 2).toFixed(1)}" y="${yC.toFixed(1)}" width="${bw}" height="${(baseY - yC).toFixed(1)}" rx="3.5" fill="${COL.terra}" opacity="${isTop10 ? 0.92 : 0.68}"/>`);
      parts.push(`<text x="${(cx - bw / 2 - 2).toFixed(1)}" y="${(yN - 3).toFixed(1)}" text-anchor="middle" font-family="${FONT}" font-size="8.8" font-weight="${isTop10 ? "700" : "500"}" fill="${COL.accent}">${vN.toFixed(2)}</text>`);
      parts.push(`<text x="${(cx + bw / 2 + 2).toFixed(1)}" y="${(yC - 3).toFixed(1)}" text-anchor="middle" font-family="${FONT}" font-size="8.8" font-weight="${isTop10 ? "700" : "500"}" fill="${COL.terra}">${vC.toFixed(2)}</text>`);
      parts.push(`<text x="${cx}" y="${H - 3}" text-anchor="middle" font-family="${FONT}" font-size="9.5" font-weight="${isTop10 ? "700" : "500"}" fill="${isTop10 ? COL.ink : COL.muted}">${labels[i]}</text>`);
    });

    el.innerHTML = svgTag(W, H, "新增与流失人群 Top 5%、Top 10%、Top 20% 圈选提升度对比", parts.join(""));
  }

  function renderSparkNdcg() {
    const el = document.getElementById("spark-ndcg");
    const vals = Array.isArray(SERIES.ndcg_new_app) ? SERIES.ndcg_new_app : [];
    if (!el || vals.length !== 3) return;

    const W = 250, H = 82;
    const items = [
      { label: "热门推荐", val: vals[0], hero: false },
      { label: "EASE", val: vals[1], hero: false },
      { label: "排序模型", val: vals[2], hero: true },
    ];
    const x0 = 56, maxW = 148, maxV = Math.max(...vals, 0.25) * 1.06;
    const parts = [];

    items.forEach((it, i) => {
      const y = 11 + i * 24;
      const bw = Math.max(8, (it.val / maxV) * maxW);
      const delay = (0.22 + i * 0.09).toFixed(2);
      parts.push(`<text x="${x0 - 8}" y="${y + 10}" text-anchor="end" font-family="${FONT}" font-size="10" font-weight="${it.hero ? "700" : "500"}" fill="${it.hero ? COL.ink : COL.muted}">${it.label}</text>`);
      parts.push(`<rect x="${x0}" y="${y}" width="${maxW}" height="13" rx="4" fill="${COL.track}"/>`);
      parts.push(`<rect class="spark-hbar-anim" style="animation-delay:${delay}s" x="${x0}" y="${y}" width="${bw.toFixed(1)}" height="13" rx="4" fill="${it.hero ? COL.green : COL.stone}"/>`);
      parts.push(`<text x="${(x0 + maxW + 8).toFixed(1)}" y="${y + 10}" font-family="${FONT}" font-size="10.2" font-weight="${it.hero ? "700" : "500"}" fill="${it.hero ? COL.green : COL.body}">${it.val.toFixed(3)}</text>`);
    });

    el.innerHTML = svgTag(W, H, "新 APP 推荐 NDCG@10 对比：热门推荐、EASE 与多路召回排序模型", parts.join(""));
  }

  function renderSparkCuped() {
    const el = document.getElementById("spark-cuped");
    const vals = Array.isArray(SERIES.ab_sample_size) ? SERIES.ab_sample_size : [];
    if (!el || vals.length !== 2) return;

    const W = 250, H = 82;
    const maxV = Math.max(...vals, 1);
    const items = [
      { label: "原始指标", val: vals[0], hero: false },
      { label: "CUPED", val: vals[1], hero: true },
    ];
    const x0 = 54, maxW = 136;
    const parts = [];

    items.forEach((it, i) => {
      const y = 14 + i * 32;
      const bw = Math.max(10, (it.val / maxV) * maxW);
      const delay = (0.26 + i * 0.1).toFixed(2);
      parts.push(`<text x="${x0 - 8}" y="${y + 12}" text-anchor="end" font-family="${FONT}" font-size="10.2" font-weight="${it.hero ? "700" : "500"}" fill="${it.hero ? COL.ink : COL.muted}">${it.label}</text>`);
      parts.push(`<rect x="${x0}" y="${y}" width="${maxW}" height="16" rx="4.5" fill="${COL.track}"/>`);
      parts.push(`<rect class="spark-hbar-anim" style="animation-delay:${delay}s" x="${x0}" y="${y}" width="${bw.toFixed(1)}" height="16" rx="4.5" fill="${it.hero ? COL.lilac : COL.stone}"/>`);
      parts.push(`<text x="${(x0 + maxW + 7).toFixed(1)}" y="${y + 12}" font-family="${FONT}" font-size="10.2" font-weight="${it.hero ? "700" : "500"}" fill="${it.hero ? COL.lilac : COL.body}">${it.val.toLocaleString("en-US")}</text>`);
    });
    parts.push(`<text x="${x0}" y="${H - 3}" font-family="${FONT}" font-size="9.2" fill="${COL.muted}">检测 2% 相对提升每组所需用户数</text>`);

    el.innerHTML = svgTag(W, H, "检测 2% 相对提升时原始指标与 CUPED 每组所需样本量对比", parts.join(""));
  }

  /* ========================================================================
     3. Fluid Sliding Pill Helper (Motion-Primitives Animated Background)
     ======================================================================== */
  function positionSlider(sliderEl, activeBtn) {
    if (!sliderEl || !activeBtn) return;
    const w = activeBtn.offsetWidth;
    const x = activeBtn.offsetLeft;
    if (w <= 0) return;
    sliderEl.style.width = `${w}px`;
    sliderEl.style.transform = `translateX(${x}px)`;
  }

  /* ========================================================================
     4. Navigation & Dual-Mode Presentation Deck Controller
     ======================================================================== */
  const chapters = Array.from(document.querySelectorAll(".chapter"));
  const navPills = Array.from(document.querySelectorAll(".nav-pill"));
  const navSlider = document.getElementById("navSlider");
  const mobileTabs = Array.from(document.querySelectorAll(".mobile-tab"));
  const dockDots = Array.from(document.querySelectorAll(".dock-dot"));
  const deckToggle = document.getElementById("deckToggle");
  const heroStartDeck = document.getElementById("heroStartDeck");
  const deckBar = document.getElementById("deckBar");
  const deckPrev = document.getElementById("deckPrev");
  const deckNext = document.getElementById("deckNext");
  const deckCounter = document.getElementById("deckCounter");
  const deckSlideTitle = document.getElementById("deckSlideTitle");
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  let isDeckMode = false;
  let currentSlide = 0;
  let deckReturnFocusEl = null;

  function focusChapterHeading(idx) {
    const heading = chapters[idx] && chapters[idx].querySelector("h1, h2");
    if (heading && typeof heading.focus === "function") {
      heading.focus({ preventScroll: true });
    }
  }

  function updateNavHighlight(idx) {
    navPills.forEach((pill, i) => {
      const act = i === idx;
      pill.classList.toggle("is-active", act);
      if (act) {
        pill.setAttribute("aria-current", "step");
        positionSlider(navSlider, pill);
      } else {
        pill.removeAttribute("aria-current");
      }
    });
    mobileTabs.forEach((tab, i) => {
      const act = i === idx;
      tab.classList.toggle("is-active", act);
      if (act) tab.setAttribute("aria-current", "step");
      else tab.removeAttribute("aria-current");
    });
    dockDots.forEach((dot, i) => dot.classList.toggle("is-active", i === idx));

    if (deckCounter) {
      deckCounter.textContent = `${String(idx + 1).padStart(2, "0")} / ${String(chapters.length).padStart(2, "0")}`;
    }
    if (deckSlideTitle) deckSlideTitle.textContent = chapters[idx]?.dataset.label || "";
    if (deckPrev) deckPrev.disabled = idx === 0;
    if (deckNext) deckNext.disabled = idx === chapters.length - 1;
  }

  function syncFigSegSlider() {
    const segSlider = document.getElementById("figSegSlider");
    const activeSeg = document.querySelector("#figSegControl .seg-btn.is-active");
    positionSlider(segSlider, activeSeg);
  }

  function goToSlide(idx, opts) {
    const clamped = Math.max(0, Math.min(chapters.length - 1, idx));
    const activeEl = document.activeElement;
    const focusInsideHiddenChapter =
      isDeckMode &&
      activeEl instanceof HTMLElement &&
      Boolean(activeEl.closest(".chapter")) &&
      !chapters[clamped].contains(activeEl);

    currentSlide = clamped;
    chapters.forEach((ch, i) => {
      ch.classList.toggle("is-active", i === clamped);
      if (i === clamped) ch.classList.add("is-revealed");
    });
    updateNavHighlight(clamped);

    if (!isDeckMode) {
      chapters[clamped].scrollIntoView({ behavior: reduceMotion.matches ? "auto" : "smooth", block: "start" });
      if (opts && opts.moveFocus) focusChapterHeading(clamped);
    } else {
      chapters[clamped].scrollTop = 0;
      if (clamped === 2) requestAnimationFrame(syncFigSegSlider);
      if (focusInsideHiddenChapter || (opts && opts.moveFocus)) {
        focusChapterHeading(clamped);
      }
    }
  }

  function setDeckMode(enable, triggerEl) {
    if (enable && window.innerWidth <= 960) return;
    const nextMode = Boolean(enable);
    if (nextMode && !isDeckMode) {
      deckReturnFocusEl =
        triggerEl ||
        (document.activeElement instanceof HTMLElement && document.activeElement !== document.body
          ? document.activeElement
          : deckToggle);
    }
    const activeEl = document.activeElement;
    const focusWasInBar = activeEl instanceof HTMLElement && deckBar && deckBar.contains(activeEl);

    isDeckMode = nextMode;
    document.body.classList.toggle("deck-mode", isDeckMode);
    if (deckBar) deckBar.hidden = !isDeckMode;
    if (deckToggle) {
      deckToggle.setAttribute("aria-pressed", String(isDeckMode));
      deckToggle.setAttribute("title", isDeckMode ? "退出演示模式 (Esc / P)" : "切换逐屏演示模式 (快捷键 P)");
      const lbl = deckToggle.querySelector(".deck-toggle-label");
      if (lbl) lbl.textContent = isDeckMode ? "退出演示" : "逐屏演示";
      const kbd = deckToggle.querySelector(".deck-kbd");
      if (kbd) kbd.textContent = isDeckMode ? "Esc" : "P";
    }
    chapters.forEach((ch, i) => ch.classList.toggle("is-active", i === currentSlide));
    updateNavHighlight(currentSlide);
    requestAnimationFrame(syncFigSegSlider);

    if (isDeckMode) {
      chapters[currentSlide].scrollTop = 0;
      if (
        activeEl instanceof HTMLElement &&
        activeEl.closest(".chapter") &&
        (!chapters[currentSlide].contains(activeEl) || activeEl.getClientRects().length === 0)
      ) {
        focusChapterHeading(currentSlide);
      }
    } else {
      chapters[currentSlide].scrollIntoView({ behavior: "auto", block: "start" });
      if (focusWasInBar || document.activeElement === document.body) {
        const isShown = (el) => el instanceof HTMLElement && el.isConnected && el.getClientRects().length > 0;
        const target = [deckReturnFocusEl, deckToggle].find(isShown);
        if (target) target.focus({ preventScroll: true });
        else focusChapterHeading(currentSlide);
      }
    }
  }

  document.querySelectorAll("[data-jump]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.preventDefault();
      goToSlide(Number(btn.getAttribute("data-jump")), { moveFocus: true });
    });
  });

  if (deckToggle) deckToggle.addEventListener("click", () => setDeckMode(!isDeckMode, deckToggle));
  if (heroStartDeck) {
    heroStartDeck.addEventListener("click", () => {
      if (window.innerWidth <= 960) goToSlide(1, { moveFocus: true });
      else setDeckMode(true, heroStartDeck);
    });
  }
  if (deckPrev) deckPrev.addEventListener("click", () => goToSlide(currentSlide - 1));
  if (deckNext) deckNext.addEventListener("click", () => goToSlide(currentSlide + 1));

  /* ========================================================================
     5. Screen 03 Sliding Segmented Switcher (Main / Secondary Figure)
     ======================================================================== */
  const figCaptions = {
    lift: "在测试用户前 15 天未使用和已使用的“用户×类别”组合中，分别按最终分类模型（LightGBM）预测的使用概率和停用概率排序：新增与流失人群的累积增益曲线及 Top 5%/10%/20% 提升度（提升度 = 圈选命中率 / 组内基础比例）。",
    flow: "前 15 天（行）到后 15 天（列）的用户分层流转矩阵，按行归一化；两期沿用同一套变换与聚类中心（半月用量 ×2 折算到 30 天口径）；图中 A、I、P、L 依次对应浅度、轻度、中度、重度四层。",
  };

  document.querySelectorAll("[data-fig-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-fig-tab");
      document.querySelectorAll("[data-fig-tab]").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-pressed", String(active));
      });
      syncFigSegSlider();
      document.querySelectorAll("[data-fig-panel]").forEach((p) => {
        p.classList.toggle("is-active", p.getAttribute("data-fig-panel") === key);
      });
      const cap = document.getElementById("sec3-fig-caption");
      if (cap && figCaptions[key]) cap.textContent = figCaptions[key];
      const zoomBtn = document.getElementById("sec3-zoom-btn");
      if (zoomBtn) {
        const activeImg = document.querySelector(`[data-fig-panel="${key}"] img`);
        if (activeImg) {
          zoomBtn.setAttribute("data-zoom-src", activeImg.getAttribute("src") || "");
          zoomBtn.setAttribute("data-zoom-title", key === "lift" ? "圈选增益与提升度（targeting_lift）" : "用户分层流转矩阵（tier_flow_matrix）");
          zoomBtn.setAttribute("data-zoom-caption", figCaptions[key] || "");
        }
      }
    });
  });

  /* ========================================================================
     6. Subtle Mouse-Follow Spotlight Sheen on Pastel KPI Cards
     ======================================================================== */
  document.querySelectorAll("[data-spotlight]").forEach((card) => {
    card.addEventListener("pointermove", (e) => {
      const r = card.getBoundingClientRect();
      card.style.setProperty("--mx", `${(e.clientX - r.left).toFixed(1)}px`);
      card.style.setProperty("--my", `${(e.clientY - r.top).toFixed(1)}px`);
    });
  });

  /* ========================================================================
     7. Native <dialog> Lightbox for High-Res Zoom
     ======================================================================== */
  const lightbox = document.getElementById("figLightbox");
  const lightboxImg = document.getElementById("lightboxImg");
  const lightboxTitle = document.getElementById("lightboxTitle");
  const lightboxCaption = document.getElementById("lightboxCaption");
  const lightboxClose = document.getElementById("lightboxClose");
  let lightboxTriggerEl = null;

  function openLightbox(src, alt, title, caption, trigger) {
    if (!lightbox || !lightboxImg || !src) return;
    lightboxTriggerEl = trigger || document.activeElement;
    lightboxImg.src = src;
    lightboxImg.alt = alt || title || "";
    if (lightboxTitle) lightboxTitle.textContent = title || "";
    if (lightboxCaption) lightboxCaption.textContent = caption || "";
    if (typeof lightbox.showModal === "function") lightbox.showModal();
    else lightbox.setAttribute("open", "");
  }

  function closeLightbox() {
    if (!lightbox) return;
    if (typeof lightbox.close === "function" && lightbox.open) lightbox.close();
    else lightbox.removeAttribute("open");
    if (lightboxTriggerEl && lightboxTriggerEl.isConnected && typeof lightboxTriggerEl.focus === "function") {
      lightboxTriggerEl.focus({ preventScroll: true });
    }
  }

  document.querySelectorAll("[data-zoom-src]").forEach((btn) => {
    btn.addEventListener("click", () => {
      openLightbox(
        btn.getAttribute("data-zoom-src"),
        btn.getAttribute("data-zoom-alt") || btn.getAttribute("data-zoom-title"),
        btn.getAttribute("data-zoom-title"),
        btn.getAttribute("data-zoom-caption"),
        btn
      );
    });
  });

  if (lightboxClose) lightboxClose.addEventListener("click", closeLightbox);
  if (lightbox) {
    lightbox.addEventListener("click", (e) => {
      if (e.target === lightbox) closeLightbox();
    });
    lightbox.addEventListener("cancel", (e) => {
      e.preventDefault();
      closeLightbox();
    });
  }

  /* ========================================================================
     8. Keyboard Navigation, Scroll Observer & Resize Sync
     ======================================================================== */
  document.addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (lightbox && lightbox.open) return;

    const target = e.target;
    if (target && (["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName) || target.isContentEditable)) return;

    if (e.key === "p" || e.key === "P") {
      e.preventDefault();
      setDeckMode(!isDeckMode);
      return;
    }
    if (!isDeckMode) return;

    const isInteractiveTarget =
      target instanceof Element &&
      Boolean(target.closest('button, a[href], summary, [role="button"], [role="tab"], [tabindex="0"]'));

    if (e.key === "Escape") {
      e.preventDefault();
      setDeckMode(false);
    } else if (e.key === " ") {
      if (isInteractiveTarget) return;
      e.preventDefault();
      stepSlide(1, false);
    } else if (e.key === "ArrowRight" || e.key === "ArrowDown" || e.key === "PageDown") {
      e.preventDefault();
      stepSlide(1, e.key !== "ArrowRight", e.key === "PageDown");
    } else if (e.key === "ArrowLeft" || e.key === "ArrowUp" || e.key === "PageUp") {
      e.preventDefault();
      stepSlide(-1, e.key !== "ArrowLeft", e.key === "PageUp");
    } else if (e.key >= "1" && e.key <= String(chapters.length)) {
      e.preventDefault();
      goToSlide(Number(e.key) - 1, { moveFocus: true });
    }
  });

  function stepSlide(dir, scrollFirst, byPage) {
    const ch = chapters[currentSlide];
    const room = dir > 0 ? ch.scrollHeight - ch.clientHeight - ch.scrollTop : ch.scrollTop;
    if (scrollFirst && room > 1) {
      ch.scrollBy({ top: dir * (byPage ? ch.clientHeight * 0.85 : 80), behavior: reduceMotion.matches ? "auto" : "smooth" });
      return;
    }
    const next = currentSlide + dir;
    if (next >= 0 && next < chapters.length) goToSlide(next, { moveFocus: true });
  }

  if ("IntersectionObserver" in window) {
    const chapterRatios = new Map();
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((en) => {
          if (en.isIntersecting) en.target.classList.add("is-revealed");
          const idx = Number(en.target.getAttribute("data-slide"));
          if (!Number.isNaN(idx)) {
            chapterRatios.set(idx, en.isIntersecting ? en.intersectionRatio : 0);
          }
        });
        if (isDeckMode) return;
        let bestIdx = -1;
        let bestRatio = 0;
        chapterRatios.forEach((ratio, idx) => {
          if (ratio > bestRatio) {
            bestRatio = ratio;
            bestIdx = idx;
          }
        });
        if (bestIdx >= 0 && bestIdx !== currentSlide) {
          currentSlide = bestIdx;
          updateNavHighlight(bestIdx);
        }
      },
      { rootMargin: "-14% 0px -48% 0px", threshold: [0, 0.1, 0.35, 0.6] }
    );
    chapters.forEach((ch) => io.observe(ch));
  } else {
    chapters.forEach((ch) => ch.classList.add("is-revealed"));
  }

  window.addEventListener("resize", () => {
    if (isDeckMode && window.innerWidth <= 960) setDeckMode(false);
    positionSlider(navSlider, navPills[currentSlide]);
    syncFigSegSlider();
  });

  renderSparkDaily();
  renderSparkLift();
  renderSparkNdcg();
  renderSparkCuped();
  updateNavHighlight(0);
  syncFigSegSlider();
  requestAnimationFrame(() => {
    positionSlider(navSlider, navPills[currentSlide]);
    syncFigSegSlider();
  });
})();
