// Static review interface — reads predictions.json exported from the model.
// No backend: all filtering, sorting, enhancement and ellipse drawing happen
// in the browser.

const state = {
  all: [],
  view: [],
  ellipses: {},   // image id -> { cx, cy, theta, q, radius_major, radius_minor, ring_radius }
  threshold: 0.5,
  selected: null,
};

const els = {
  meta: document.getElementById("meta"),
  mode: document.getElementById("mode"),
  band: document.getElementById("band"),
  bandVal: document.getElementById("band-val"),
  search: document.getElementById("search"),
  count: document.getElementById("count"),
  gallery: document.getElementById("gallery"),
  detail: document.getElementById("detail"),
  error: document.getElementById("error"),
};

// Enhancement pipeline state for the detail view.
const enh = {
  base: null,        // left canvas: enhanced image
  overlay: null,     // right canvas: enhanced image + ellipse
  img: null,
  geo: null,         // ellipse geometry for the selected galaxy
  mode: "original",
  amount: 1.5,
  grayscale: false,  // show in B/W like the per-band notebook views
};

function fmt(x, n = 2) {
  return Number(x).toFixed(n);
}

function ambiguity(p) {
  return Math.abs(Number(p.prob_ring) - Number(p.threshold ?? state.threshold));
}

function colorFor(p) {
  return Number(p.prob_ring) >= Number(p.threshold ?? state.threshold)
    ? "var(--ring)"
    : "var(--noring)";
}

// --- Image enhancement (ported from the galaxy notebooks) ---

function clamp(v) {
  return v < 0 ? 0 : v > 255 ? 255 : v;
}

function boxBlurPass(src, dst, w, h, r) {
  const tmp = new Float32Array(src.length);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let rv = 0, gv = 0, bv = 0;
      const span = 2 * r + 1;
      for (let dx = -r; dx <= r; dx++) {
        const xi = Math.max(0, Math.min(w - 1, x + dx));
        const i = (y * w + xi) * 4;
        rv += src[i]; gv += src[i + 1]; bv += src[i + 2];
      }
      const o = (y * w + x) * 4;
      tmp[o] = rv / span; tmp[o + 1] = gv / span; tmp[o + 2] = bv / span;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let rv = 0, gv = 0, bv = 0;
      const span = 2 * r + 1;
      for (let dy = -r; dy <= r; dy++) {
        const yi = Math.max(0, Math.min(h - 1, y + dy));
        const i = (yi * w + x) * 4;
        rv += tmp[i]; gv += tmp[i + 1]; bv += tmp[i + 2];
      }
      const o = (y * w + x) * 4;
      dst[o] = rv / span; dst[o + 1] = gv / span; dst[o + 2] = bv / span; dst[o + 3] = 255;
    }
  }
}

function gaussianBlur(data, w, h, radius) {
  const buf = new Float32Array(data.length);
  buf.set(data);
  const out = new Float32Array(data.length);
  for (let pass = 0; pass < 3; pass++) {
    boxBlurPass(buf, out, w, h, radius);
    buf.set(out);
  }
  return out;
}

function percentileStretch(data, pLo, pHi) {
  for (let c = 0; c < 3; c++) {
    const vals = [];
    for (let i = c; i < data.length; i += 4) vals.push(data[i]);
    vals.sort((a, b) => a - b);
    const lo = vals[Math.floor(vals.length * pLo)];
    const hi = vals[Math.floor(vals.length * pHi)];
    const range = hi - lo || 1;
    for (let i = c; i < data.length; i += 4) {
      data[i] = clamp(((data[i] - lo) / range) * 255);
    }
  }
}

function unsharpMask(data, w, h, radius, amount) {
  const blurred = gaussianBlur(data, w, h, radius);
  for (let i = 0; i < data.length; i += 4) {
    for (let c = 0; c < 3; c++) {
      data[i + c] = clamp(data[i + c] + amount * (data[i + c] - blurred[i + c]));
    }
  }
}

// arcsinh(a·x) / arcsinh(a), per channel — from transform_asinh_rgb(a).
function asinhStretch(data, a) {
  const norm = Math.asinh(a);
  for (let i = 0; i < data.length; i += 4) {
    for (let c = 0; c < 3; c++) {
      data[i + c] = clamp((Math.asinh(a * (data[i + c] / 255)) / norm) * 255);
    }
  }
}

// CLAHE — Contrast Limited Adaptive Histogram Equalization, per channel.
// Equalizes contrast in local tiles (so faint structure pops) while clipping
// the histogram to limit noise amplification, then interpolates bilinearly
// between tiles to avoid blocky seams. Mirrors skimage equalize_adapthist.
function clahe(data, w, h, nTiles, clipLimit, nBins = 256) {
  const tileW = Math.floor(w / nTiles);
  const tileH = Math.floor(h / nTiles);

  for (let c = 0; c < 3; c++) {
    // Per-tile equalization mapping (value -> equalized value).
    const maps = [];
    for (let ty = 0; ty < nTiles; ty++) {
      maps[ty] = [];
      for (let tx = 0; tx < nTiles; tx++) {
        const hist = new Float32Array(nBins);
        const x0 = tx * tileW;
        const y0 = ty * tileH;
        const x1 = tx === nTiles - 1 ? w : x0 + tileW;
        const y1 = ty === nTiles - 1 ? h : y0 + tileH;
        let count = 0;
        for (let y = y0; y < y1; y++) {
          for (let x = x0; x < x1; x++) {
            hist[data[(y * w + x) * 4 + c]]++;
            count++;
          }
        }
        // Clip tall bins and redistribute the excess uniformly.
        const limit = Math.max(1, clipLimit * count);
        let excess = 0;
        for (let b = 0; b < nBins; b++) {
          if (hist[b] > limit) { excess += hist[b] - limit; hist[b] = limit; }
        }
        const redist = excess / nBins;
        // CDF -> 0..255 mapping.
        const map = new Uint8Array(nBins);
        let acc = 0;
        const total = count || 1;
        for (let b = 0; b < nBins; b++) {
          acc += hist[b] + redist;
          map[b] = Math.round((acc / total) * 255);
        }
        maps[ty][tx] = map;
      }
    }

    // Apply with bilinear interpolation between the 4 surrounding tile maps.
    const out = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      let fy = y / tileH - 0.5;
      let ty0 = Math.floor(fy);
      const wy = fy - ty0;
      let ty1 = ty0 + 1;
      ty0 = Math.max(0, Math.min(nTiles - 1, ty0));
      ty1 = Math.max(0, Math.min(nTiles - 1, ty1));
      for (let x = 0; x < w; x++) {
        let fx = x / tileW - 0.5;
        let tx0 = Math.floor(fx);
        const wx = fx - tx0;
        let tx1 = tx0 + 1;
        tx0 = Math.max(0, Math.min(nTiles - 1, tx0));
        tx1 = Math.max(0, Math.min(nTiles - 1, tx1));
        const v = data[(y * w + x) * 4 + c];
        const top = maps[ty0][tx0][v] * (1 - wx) + maps[ty0][tx1][v] * wx;
        const bot = maps[ty1][tx0][v] * (1 - wx) + maps[ty1][tx1][v] * wx;
        out[y * w + x] = top * (1 - wy) + bot * wy;
      }
    }
    for (let i = 0; i < w * h; i++) data[i * 4 + c] = clamp(out[i]);
  }
}

// Produce the enhanced ImageData for the current mode (does not touch canvases).
function enhancedImageData(ctx, w, h) {
  const imageData = ctx.getImageData(0, 0, w, h);
  const data = imageData.data;
  const { mode, amount } = enh;

  if (mode === "contrast") {
    percentileStretch(data, 0.010, 0.995);
  } else if (mode === "unsharp") {
    unsharpMask(data, w, h, 6, amount);
  } else if (mode === "asinh") {
    asinhStretch(data, amount);
  } else if (mode === "clahe") {
    // 8x8 tiles; slider maps to clip limit (0.5->0.005 .. 4->0.04).
    clahe(data, w, h, 8, amount * 0.01);
  } else if (mode === "ring") {
    percentileStretch(data, 0.010, 0.995);
    unsharpMask(data, w, h, 6, amount);
    asinhStretch(data, amount * 0.5);
  }
  return imageData;
}

// Collapse RGB to Rec.709 luminance (B/W), like the notebook's per-band views.
function toGrayscale(data) {
  for (let i = 0; i < data.length; i += 4) {
    const l = clamp(0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2]);
    data[i] = data[i + 1] = data[i + 2] = l;
  }
}

// Draw the fitted ellipse (and inner-ring candidate) on a canvas context.
function drawEllipse(ctx, geo) {
  if (!geo) return;
  const { cx, cy, theta, q, radius_major, radius_minor, ring_radius } = geo;

  // Galaxy ellipse — solid.
  ctx.lineWidth = 2;
  ctx.strokeStyle = "#3fb950";
  ctx.setLineDash([]);
  ctx.beginPath();
  ctx.ellipse(cx, cy, radius_major, radius_minor, theta, 0, 2 * Math.PI);
  ctx.stroke();

  // Inner-ring candidate — dashed, same orientation and axis ratio.
  if (ring_radius != null) {
    ctx.strokeStyle = "#f0883e";
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.ellipse(cx, cy, ring_radius, ring_radius * q, theta, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Center cross.
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(cx - 6, cy); ctx.lineTo(cx + 6, cy);
  ctx.moveTo(cx, cy - 6); ctx.lineTo(cx, cy + 6);
  ctx.stroke();
}

function applyEnhancement() {
  const { base, overlay, img, geo, mode, grayscale } = enh;
  if (!base || !overlay || !img || !img.complete) return;

  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  for (const c of [base, overlay]) {
    c.width = w;
    c.height = h;
    c.getContext("2d").drawImage(img, 0, 0);
  }

  if (mode !== "original" || grayscale) {
    const ctx = base.getContext("2d");
    const imageData = mode !== "original"
      ? enhancedImageData(ctx, w, h)
      : ctx.getImageData(0, 0, w, h);
    if (grayscale) toGrayscale(imageData.data);
    base.getContext("2d").putImageData(imageData, 0, 0);
    overlay.getContext("2d").putImageData(imageData, 0, 0);
  }

  drawEllipse(overlay.getContext("2d"), geo);
}

// --- Gallery / filtering ---

function applyControls() {
  const mode = els.mode.value;
  const band = Number(els.band.value);
  const q = els.search.value.trim();

  let recs = state.all.slice();
  if (q) recs = recs.filter((p) => String(p.image).includes(q));

  if (mode === "only-ambiguous") {
    recs = recs.filter((p) => ambiguity(p) <= band);
    recs.sort((a, b) => ambiguity(a) - ambiguity(b));
  } else if (mode === "only-confident") {
    recs = recs.filter((p) => ambiguity(p) > band);
    recs.sort((a, b) => ambiguity(b) - ambiguity(a));
  } else {
    recs.sort((a, b) => ambiguity(a) - ambiguity(b));
  }

  state.view = recs;
  renderGallery();
}

function renderGallery() {
  els.count.textContent = `${state.view.length} galaxias`;
  els.gallery.replaceChildren(
    ...state.view.map((p) => {
      const card = document.createElement("div");
      card.className = "card" + (p === state.selected ? " selected" : "");
      card.addEventListener("click", () => selectGalaxy(p, card));

      const img = document.createElement("img");
      img.className = "thumb";
      img.loading = "lazy";
      img.alt = p.image;
      if (p.img) img.src = p.img;
      card.appendChild(img);

      const cap = document.createElement("div");
      cap.className = "cap";
      const prob = document.createElement("span");
      prob.className = "prob";
      prob.textContent = `p=${fmt(p.prob_ring)}`;
      const amb = document.createElement("span");
      amb.textContent = `Δ${fmt(ambiguity(p))}`;
      amb.style.color = "var(--muted)";
      cap.append(prob, amb);
      card.appendChild(cap);

      const bar = document.createElement("div");
      bar.className = "bar";
      bar.style.background = colorFor(p);
      card.appendChild(bar);

      return card;
    })
  );
}

// --- Detail view ---

function selectGalaxy(p, card) {
  state.selected = p;
  document.querySelectorAll(".card.selected").forEach((c) => c.classList.remove("selected"));
  if (card) card.classList.add("selected");

  const isRing = Number(p.prob_ring) >= Number(p.threshold ?? state.threshold);
  const predTag = `<span class="tag ${isRing ? "ring" : "noring"}">${p.pred_name ?? (isRing ? "con anillo" : "sin anillo")}</span>`;

  let truth = "";
  if (p.true_name != null) {
    const mark = p.correct
      ? '<span class="ok">✓ acierto</span>'
      : '<span class="bad">✗ error</span>';
    truth = `<dt>Etiqueta real</dt><dd>${p.true_name} ${mark}</dd>`;
  }

  const geo = state.ellipses[String(p.image)] || null;
  const hasImg = Boolean(p.img);

  let ringNote = "";
  if (geo) {
    const ringTxt = geo.ring_radius != null
      ? `${fmt(geo.ring_radius, 1)} px (candidato)`
      : "no detectado";
    const sizeTxt = geo.diam_kpc != null
      ? `<dt>Diámetro</dt><dd>${fmt(geo.diam_kpc, 1)} kpc · ${fmt(geo.diam_arcsec, 1)}″</dd>`
      : "";
    const lowConf = geo.quality === "low"
      ? `<dt>Medición</dt><dd><span class="bad">⚠ baja confianza</span></dd>`
      : "";
    ringNote = `
      <dt>Eje mayor</dt><dd>${fmt(geo.radius_major, 1)} px</dd>
      ${sizeTxt}
      <dt>Razón axial q</dt><dd>${fmt(geo.q, 2)}</dd>
      <dt>Anillo interno</dt><dd>${ringTxt}</dd>
      ${lowConf}`;
  }

  els.detail.hidden = false;
  els.detail.innerHTML = `
    ${hasImg ? `
    <div class="enh-compare">
      <figure><figcaption>Realzada</figcaption><canvas id="enh-base"></canvas></figure>
      <figure><figcaption>Realzada + elipse</figcaption><canvas id="enh-overlay"></canvas></figure>
    </div>
    <div class="enh-controls">
      <div class="enh-modes">
        <button class="enh-btn active" data-mode="original">Original</button>
        <button class="enh-btn" data-mode="contrast">Percentil</button>
        <button class="enh-btn" data-mode="unsharp">Unsharp</button>
        <button class="enh-btn" data-mode="asinh">Asinh</button>
        <button class="enh-btn" data-mode="clahe">CLAHE</button>
        <button class="enh-btn" data-mode="ring">Estructuras</button>
      </div>
      <label class="enh-slider" id="enh-slider-wrap" hidden>
        Intensidad: <span id="enh-amount-val">${fmt(enh.amount, 1)}</span>
        <input id="enh-amount" type="range" min="0.5" max="4" step="0.1" value="${enh.amount}" />
      </label>
      <label class="enh-gray">
        <input id="enh-grayscale" type="checkbox" ${enh.grayscale ? "checked" : ""} />
        Escala de grises
      </label>
      <p class="enh-legend">
        <span class="dot galaxy"></span> elipse de la galaxia ·
        <span class="dot ring"></span> anillo candidato
      </p>
    </div>
    ` : ""}
    <h2>${p.image}</h2>
    <dl>
      <dt>Probabilidad</dt><dd>${fmt(p.prob_ring, 3)}</dd>
      <dt>Umbral</dt><dd>${fmt(p.threshold ?? state.threshold, 3)}</dd>
      <dt>Ambigüedad</dt><dd>${fmt(ambiguity(p), 3)}</dd>
      <dt>Predicción</dt><dd>${predTag}</dd>
      ${truth}
      ${ringNote}
      <dt>Modelo</dt><dd>${p.model_version ?? "?"}</dd>
    </dl>
  `;

  if (!hasImg) return;

  enh.base = document.getElementById("enh-base");
  enh.overlay = document.getElementById("enh-overlay");
  enh.geo = geo;
  enh.mode = "original";

  document.querySelectorAll(".enh-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".enh-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      enh.mode = btn.dataset.mode;
      document.getElementById("enh-slider-wrap").hidden =
        enh.mode === "original" || enh.mode === "contrast";
      applyEnhancement();
    });
  });

  const amountInput = document.getElementById("enh-amount");
  const amountVal = document.getElementById("enh-amount-val");
  amountInput.addEventListener("input", () => {
    enh.amount = Number(amountInput.value);
    amountVal.textContent = fmt(enh.amount, 1);
    applyEnhancement();
  });

  const grayInput = document.getElementById("enh-grayscale");
  grayInput.addEventListener("change", () => {
    enh.grayscale = grayInput.checked;
    applyEnhancement();
  });

  const img = new Image();
  img.crossOrigin = "anonymous";
  img.src = p.img;
  enh.img = img;
  if (img.complete) applyEnhancement();
  else img.onload = applyEnhancement;
}

// --- Init ---

async function init() {
  try {
    const res = await fetch("predictions.json");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    state.all = data.predictions ?? [];
    state.threshold = Number(data.threshold ?? 0.5);
    els.meta.textContent =
      `Modelo: ${data.model_version ?? "?"} · Corrida: ${data.timestamp ?? "?"} · ` +
      `Predicciones: ${data.count ?? state.all.length} · Umbral: ${fmt(state.threshold, 2)}`;

    // Ellipse geometry is optional — the gallery works without it.
    try {
      const er = await fetch("ellipses.json");
      if (er.ok) state.ellipses = await er.json();
    } catch (_) { /* ignore: ellipses are an enhancement, not a requirement */ }

    applyControls();
  } catch (err) {
    els.error.hidden = false;
    els.error.textContent =
      `No se pudo cargar predictions.json (${err.message}). ` +
      `Generá los datos con: python export_static_site.py`;
  }
}

els.mode.addEventListener("change", applyControls);
els.search.addEventListener("input", applyControls);
els.band.addEventListener("input", () => {
  els.bandVal.textContent = els.band.value;
  applyControls();
});

init();
