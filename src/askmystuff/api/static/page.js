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
const how = document.getElementById("how");
const out = document.getElementById("answer");
let devices = [];
let selected = null; // the slug of the chip picked; null is "Auto": the server finds the device
let asked = ""; // the last question sent, asked again when another device is picked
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

// Pick a chip; Auto (null) forgets the device remembered.
function select(slug) {
  selected = slug;
  try {
    if (slug) localStorage.setItem(KEY, slug); else localStorage.removeItem(KEY);
  } catch (e) { /* private mode */ }
  for (const chip of chips.children) {
    chip.setAttribute("aria-pressed", String(chip.dataset.slug === (slug || "")));
  }
}

// A chip clicked after "Changer" asks the last question again with that device.
function pick(slug) {
  select(slug);
  if (document.body.classList.contains("picking") && asked) ask(asked, slug);
}

// "Appareil détecté" when the server found the device, "Appareil" when it was picked.
function showDevice(device, found) {
  how.textContent = found ? "Appareil détecté" : "Appareil";
  tag.replaceChildren(icon(look(device).icon),
    look(device).name + " · " + device.brand + " " + device.model);
  detected.hidden = false;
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
  const detection = t.detect_s > 0; // the device was not given
  const node = el("div", detection ? "trace detecting" : "trace");
  if (detection) node.append(box("détection", seconds(t.detect_s), share(t.detect_s)));
  node.append(
    box("embed", seconds(t.embed_s), share(t.embed_s)),
    box("recherche hybride", seconds(t.search_s) + " · " + PASSAGES + " passages", share(t.search_s)),
    box(a.model, seconds(t.model_s) + " · " + tokens + " tokens", share(t.model_s)),
    box("coût", dollars(a.cost_usd), null, "cost"));
  return node;
}

function waiting(auto) {
  const node = el("div", auto ? "trace detecting" : "trace");
  if (auto) node.append(box("détection", "…", null, "now"));
  node.append(box("embed", "…", null, auto ? "wait" : "now"),
    box("recherche hybride", "…", null, "wait"),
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

// The Markdown the model writes, **bold** and *italic*, as elements; any HTML stays text.
function styled(text) {
  const nodes = [];
  let last = 0;
  for (const m of text.matchAll(/\*\*([^*\n]+)\*\*|\*([^*\s][^*\n]*)\*/g)) {
    nodes.push(text.slice(last, m.index), m[1] ? el("strong", "", m[1]) : el("em", "", m[2]));
    last = m.index + m[0].length;
  }
  return [...nodes, text.slice(last)];
}

// The text with each [slug p.N] marker replaced by a link to the page, for the pages that were cited.
function body(answer, device, pages) {
  const text = answer.replace(/^( *)[*-] /gm, "$1• ");
  const p = el("p");
  let last = 0;
  for (const m of text.matchAll(/\s*\[([^[\]]*)\]/g)) {
    p.append(...styled(text.slice(last, m.index)));
    for (const n of m[1].matchAll(/p\.\s?(\d+)/g)) {
      if (pages.includes(Number(n[1]))) p.append(" ", link(device, Number(n[1]), "cite"));
    }
    last = m.index + m[0].length;
  }
  p.append(...styled(text.slice(last)));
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

// The question fits several manuels, or none was recognised: one card per device to pick from.
function pickCard(slugs, question) {
  const options = slugs.map((s) => devices.find((d) => d.slug === s)).filter(Boolean);
  const intro = options.length === 2 ? "Cette question peut concerner deux manuels."
    : options.length < devices.length ? "Cette question peut concerner plusieurs manuels."
    : "L’appareil n’a pas été reconnu.";
  const card = el("article", "card pick");
  const opts = el("div", "opts");
  for (const d of options) {
    const button = el("button", "opt");
    button.type = "button";
    const ic = el("span", "ic");
    ic.append(icon(look(d).icon));
    const name = el("span");
    name.append(el("b", "", look(d).name), el("small", "", d.brand + " " + d.model));
    button.append(ic, name);
    button.addEventListener("click", () => ask(question, d.slug));
    opts.append(button);
  }
  card.append(el("h3", "", "De quel appareil parlez-vous ?"),
    el("p", "", intro + " Choisissez-en un, la réponse suit."), opts);
  return card;
}

function loadingCard(auto) {
  const card = el("article", "card");
  card.setAttribute("aria-busy", "true");
  const head = el("div", "head");
  head.append(el("h2", "label", auto ? "Recherche de l’appareil…" : "Lecture du manuel…"),
    el("span", "label", "RAG"));
  card.append(head);
  for (const width of ["92%", "78%", "60%"]) {
    const line = el("div", "skel");
    line.style.width = width;
    card.append(line);
  }
  card.append(waiting(auto));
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
    chip.addEventListener("click", () => pick(d.slug));
    chips.append(chip);
  }
  let last = null;
  try { last = localStorage.getItem(KEY); } catch (e) { /* private mode */ }
  const remembered = devices.find((d) => d.slug === last);
  select(remembered ? remembered.slug : null);
}

chips.firstElementChild.addEventListener("click", () => pick(null)); // the Auto chip

// Ask `question`; `slug` null lets the server find the device. A reply that is no longer the
// latest question's is ignored.
async function ask(question, slug) {
  asked = question;
  const mine = ++sent;
  document.body.classList.add("asked");
  document.body.classList.remove("picking");
  const chosen = devices.find((d) => d.slug === slug);
  if (chosen) showDevice(chosen, false); else detected.hidden = true;
  show(loadingCard(!slug));
  const reply = (card, found) => {
    if (mine !== sent) return;
    if (found) showDevice(found, !slug);
    show(card);
  };
  try {
    const response = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(slug ? { device: slug, question } : { question }),
    });
    if (response.status === 429) {
      reply(failure("10 questions par heure : réessayez plus tard."));
    } else if (!response.ok) {
      reply(failure("Pas de réponse cette fois (" + response.status + "). Réessayez."));
    } else {
      const a = await response.json();
      if (a.choose) {
        reply(pickCard(a.choose, question));
      } else {
        const device = devices.find((d) => d.slug === a.device)
          || { slug: a.device, label: a.device, brand: "", model: "", url: "#" };
        reply(a.refused ? refusedCard(a, device) : answerCard(a, device), device);
      }
    }
  } catch (e) {
    reply(failure("Pas de réponse cette fois. Réessayez."));
  }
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

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = input.value.trim();
  if (question) ask(question, selected);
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
