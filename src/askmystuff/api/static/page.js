"use strict";
const KEY = "askmystuff.device";
const PASSAGES = 5; // the passages the rag mode reads
// Selah Sue, Raggamuffin: Spotify's embed streams a preview of up to 30 s; it loads only on a click.
const TRACK = "https://open.spotify.com/embed/track/7gQn565GPnnoKUcKQ2FSxB";
// French name and icon of each device by slug; any other device shows its label and a generic icon.
const LOOKS = {
  "samsung-galaxy-s25": ["Téléphone", "phone"],
  "thinkpad-p1-gen7": ["Portable", "laptop"],
  "philips-tv-8501": ["TV", "tv"],
  "philips-soundbar-tab5201": ["Barre de son", "soundbar"],
  "bose-soundlink-micro": ["Enceinte", "speaker"],
  "bose-qc-ultra-headphones": ["Casque", "headphones"],
  "epson-ecotank-et-2830": ["Imprimante", "printer"],
  "dacia-duster": ["Voiture", "car"],
};
const form = document.getElementById("form");
const input = document.getElementById("question");
const chips = document.getElementById("devices");
const detected = document.getElementById("detected");
const tag = document.getElementById("tag");
const out = document.getElementById("answer");
let devices = [];
let selected = null;
let sent = 0; // the question being waited for: an older reply is ignored

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// An icon of the symbols in page.html; the HTML parser gives the <svg> its namespace.
function icon(name) {
  const holder = document.createElement("template");
  holder.innerHTML = '<svg class="i"><use href="#' + name + '"/></svg>';
  return holder.content.firstChild;
}

function look(device) {
  const known = LOOKS[device.slug];
  return known ? { name: known[0], icon: known[1] } : { name: device.label, icon: "generic" };
}

function current() { return devices.find((d) => d.slug === selected); }

function select(slug) {
  selected = slug;
  try { localStorage.setItem(KEY, slug); } catch (e) { /* private mode */ }
  for (const chip of chips.children) {
    chip.setAttribute("aria-pressed", String(chip.dataset.slug === slug));
  }
  const device = current();
  if (device) {
    tag.replaceChildren(icon(look(device).icon),
      look(device).name + " · " + device.brand + " " + device.model);
  }
}

function show(card) { out.replaceChildren(card); }

// French numbers: 38 ms, 1,9 s, 0,004 $
function seconds(s) { return s < 1 ? Math.round(s * 1000) + " ms" : s.toFixed(1).replace(".", ",") + " s"; }
function dollars(c) { return c.toFixed(3).replace(".", ",") + " $"; }

// One box of the trace: the stage, its figures and a bar, the stage's share of the total time.
function box(name, figures, share, className) {
  const node = el("div", className, name);
  node.append(el("b", "", figures));
  if (share !== null) {
    const bar = el("i");
    bar.style.width = share.toFixed(1) + "%";
    node.append(bar);
  }
  return node;
}

function trace(a) {
  const t = a.timings;
  const share = (s) => (t.total_s > 0 ? Math.min(100, (100 * s) / t.total_s) : 0);
  const tokens = a.input_tokens + a.output_tokens;
  const node = el("div", "trace");
  node.append(
    box("embed", seconds(t.embed_s), share(t.embed_s)),
    box("recherche hybride", seconds(t.search_s) + " · " + PASSAGES + " passages", share(t.search_s)),
    box(a.model, seconds(t.model_s) + " · " + tokens + " tokens", share(t.model_s)),
    box("coût", dollars(a.cost_usd), null, "cost"));
  return node;
}

function waiting() {
  const node = el("div", "trace");
  node.append(box("embed", "…", null, "now"), box("recherche hybride", "…", null, "wait"),
    box("modèle", "en attente", null, "wait"), box("coût", "…", null, "cost"));
  return node;
}

function link(device, n, className) {
  const a = el("a", className, "p. " + n);
  a.href = device.url + "#page=" + n;
  a.target = "_blank";
  a.rel = "noopener noreferrer";
  return a;
}

// The text with each [slug p.N] marker replaced by a link to the page, for the pages that were cited.
function body(text, device, pages) {
  const p = el("p");
  let last = 0;
  for (const m of text.matchAll(/\s*\[([^[\]]*)\]/g)) {
    p.append(text.slice(last, m.index));
    for (const n of m[1].matchAll(/p\.\s?(\d+)/g)) {
      if (pages.includes(Number(n[1]))) p.append(" ", link(device, Number(n[1]), "cite"));
    }
    last = m.index + m[0].length;
  }
  p.append(text.slice(last));
  return p;
}

function answerCard(a, device) {
  const pages = [...new Set(a.citations.map((c) => c.page))];
  const card = el("article", "card");
  const head = el("div", "head");
  head.append(el("h2", "label", "Réponse"), el("span", "label", "RAG · " + PASSAGES + " passages lus"));
  card.append(head, body(a.text, device, pages));
  if (pages.length) {
    const sources = el("div", "sources");
    sources.append(el("span", "label", "Dans le manuel"));
    for (const n of pages) {
      const src = link(device, n, "src");
      src.append(icon("ext"));
      sources.append(src);
    }
    card.append(sources);
  }
  card.append(trace(a));
  return card;
}

function refusedCard(a, device) {
  const card = el("article", "card refused");
  const ico = el("div", "ico");
  ico.append(icon("nobook"));
  card.append(ico, el("h3", "", "Pas dans le manuel."),
    el("p", "", "Les " + PASSAGES + " passages les plus proches du manuel du " + device.brand + " "
      + device.model + " ne répondent pas à cette question. askmystuff ne devine pas."),
    trace(a));
  return card;
}

function loadingCard() {
  const card = el("article", "card");
  card.setAttribute("aria-busy", "true");
  const head = el("div", "head");
  head.append(el("h2", "label", "Lecture du manuel…"), el("span", "label", "RAG"));
  card.append(head);
  for (const width of ["92%", "78%", "60%"]) {
    const line = el("div", "skel");
    line.style.width = width;
    card.append(line);
  }
  card.append(waiting());
  return card;
}

function failure(message) {
  const card = el("article", "card error");
  card.append(el("p", "", message));
  return card;
}

async function loadDevices() {
  try {
    const reply = await fetch("/devices");
    if (!reply.ok) throw new Error(reply.status);
    devices = await reply.json();
  } catch (e) {
    show(failure("Les appareils n’ont pas pu être chargés. Rechargez la page."));
    return;
  }
  for (const d of devices) {
    const chip = el("button", "chip");
    chip.type = "button";
    chip.dataset.slug = d.slug;
    chip.append(icon(look(d).icon), look(d).name);
    chip.addEventListener("click", () => select(d.slug));
    chips.append(chip);
  }
  let last = null;
  try { last = localStorage.getItem(KEY); } catch (e) { /* private mode */ }
  const first = devices.find((d) => d.slug === last) || devices[0];
  if (first) select(first.slug);
}

for (const button of document.querySelectorAll(".try button")) {
  button.addEventListener("click", () => {
    input.value = button.querySelector("span").textContent;
    if (devices.some((d) => d.slug === button.dataset.slug)) select(button.dataset.slug);
    input.focus();
  });
}

document.getElementById("change").addEventListener("click", () => {
  document.body.classList.add("picking");
  const chip = chips.querySelector("[aria-pressed=true]") || chips.firstElementChild;
  if (chip) chip.focus();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = input.value.trim();
  const device = current();
  if (!question || !device) return;
  const mine = ++sent;
  document.body.classList.add("asked");
  document.body.classList.remove("picking");
  detected.hidden = false;
  show(loadingCard());
  const reply = (card) => { if (mine === sent) show(card); };
  try {
    const response = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ device: device.slug, question }),
    });
    if (response.status === 429) {
      reply(failure("10 questions par heure : réessayez plus tard."));
    } else if (!response.ok) {
      reply(failure("Pas de réponse cette fois (" + response.status + "). Réessayez."));
    } else {
      const a = await response.json();
      reply(a.refused ? refusedCard(a, device) : answerCard(a, device));
    }
  } catch (e) {
    reply(failure("Pas de réponse cette fois. Réessayez."));
  }
});

// The ragga button: a click inserts Spotify's compact embed; closing removes it, so the music stops.
const ragga = document.getElementById("ragga");
const tune = document.getElementById("tune");

function listen(open) {
  ragga.setAttribute("aria-expanded", String(open));
  ragga.querySelector("use").setAttribute("href", open ? "#pause" : "#play");
  tune.hidden = !open;
  const embed = document.getElementById("embed");
  if (!open) { embed.replaceChildren(); return; }
  const frame = el("iframe");
  frame.src = TRACK;
  frame.height = "80";
  frame.allow = "encrypted-media";
  frame.title = "Selah Sue, Raggamuffin";
  embed.replaceChildren(frame);
}

ragga.addEventListener("click", () => listen(ragga.getAttribute("aria-expanded") !== "true"));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && ragga.getAttribute("aria-expanded") === "true") {
    listen(false);
    ragga.focus();
  }
});

loadDevices();
