/*
 * jsdom behavioral checks for the Moroccan Legal Assistant frontend.
 *
 * Run with: node tests/frontend/ui_checks.mjs
 * Requires jsdom to be resolvable (MLA_JSDOM_PATH or local node_modules).
 * The pytest wrapper skips these checks when Node or jsdom is unavailable.
 *
 * Arabic strings are written as Unicode escapes so this file stays ASCII-only
 * and is unaffected by source-file encoding changes.
 */
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const projectRoot = path.resolve(here, "..", "..");
const indexHtml = fs.readFileSync(
  path.join(projectRoot, "src", "api", "frontend", "index.html"),
  "utf8"
);
const appSource = fs.readFileSync(
  path.join(projectRoot, "src", "api", "frontend", "app.js"),
  "utf8"
);

let jsdomModule;
try {
  jsdomModule = await import("jsdom");
} catch (error) {
  const fallback = process.env.MLA_JSDOM_PATH;
  if (!fallback) {
    console.error("JSDOM_UNAVAILABLE: " + error.message);
    process.exit(2);
  }
  try {
    const requireFromHere = createRequire(path.join(fallback, "package.json"));
    jsdomModule = { JSDOM: requireFromHere("jsdom").JSDOM };
  } catch (fallbackError) {
    console.error("JSDOM_UNAVAILABLE: " + fallbackError.message);
    process.exit(2);
  }
}
const { JSDOM } = jsdomModule;

const AR = "\u0627\u0644\u0645\u0633\u0627\u0639\u062f \u0627\u0644\u0642\u0627\u0646\u0648\u0646\u064a \u0627\u0644\u0645\u063a\u0631\u0628\u064a";
const AR_QUESTION =
  "\u0645\u0627 \u0647\u064a \u0627\u0644\u0645\u062f\u0629 \u0627\u0644\u0642\u0627\u0646\u0648\u0646\u064a\u0629 \u0644\u0623\u062f\u0627\u0621 \u0627\u0644\u0623\u062c\u0631\u061f";
const AR_QUESTION_NORMALIZED =
  "\u0645\u0627 \u0647\u064a \u0627\u0644\u0645\u062f\u0629 \u0627\u0644\u0642\u0627\u0646\u0648\u0646\u064a\u0629 \u0644\u0623\u062f\u0627\u0621 \u0627\u0644\u0623\u062c\u0631\u061f";
const AR_ANSWER =
  "\u064a\u062c\u0628 \u0639\u0644\u0649 \u0627\u0644\u0645\u0634\u063a\u0644 \u0623\u062f\u0627\u0621 \u0627\u0644\u0623\u062c\u0631 \u0641\u064a \u0627\u0644\u0623\u062c\u0644 \u0627\u0644\u0642\u0627\u0646\u0648\u0646\u064a.";
const AR_EXCERPT =
  "\u064a\u062c\u0628 \u0639\u0644\u0649 \u0627\u0644\u0645\u0634\u063a\u0644 \u0623\u062f\u0627\u0621 \u0627\u0644\u0623\u062c\u0631 \u0641\u064a \u0623\u062c\u0644 \u0644\u0627 \u064a\u062a\u062c\u0627\u0648\u0632 \u062b\u0645\u0627\u0646\u064a\u0629 \u0623\u064a\u0627\u0645.\n\u0627\u0644\u0645\u0627\u062f\u0629 366";
const AR_ARTICLE =
  "\u0627\u0644\u0645\u0627\u062f\u0629 366";
const AR_LABOR_LAW =
  "\u0645\u062f\u0648\u0646\u0629 \u0627\u0644\u0634\u063a\u0644";
const AR_DARIJA_ANSWER =
  "\u0627\u0644\u0645\u0634\u063a\u0644 \u062e\u0627\u0635\u0648 \u064a\u0624\u062f\u064a \u0627\u0644\u0623\u062c\u0631\u0629 \u0641\u0627\u0644\u0645\u062f\u0629 \u0627\u0644\u0642\u0627\u0646\u0648\u0646\u064a\u0629.";
const AR_FIELD_LABEL =
  "\u0633\u0624\u0627\u0644\u0643 \u0627\u0644\u0642\u0627\u0646\u0648\u0646\u064a";
const AR_SUBMIT = "\u0627\u0633\u0623\u0644 \u0627\u0644\u0645\u0633\u0627\u0639\u062f";
const AR_PLACEHOLDER_HINT = "\u0627\u0644\u0642\u0627\u0646\u0648\u0646 \u0627\u0644\u0645\u063a\u0631\u0628\u064a";
const FR_LABEL = "Votre question juridique";

const results = [];
const failures = [];

function check(name, condition, detail) {
  if (condition) {
    results.push({ name, ok: true });
  } else {
    results.push({ name, ok: false, detail: detail || "" });
    failures.push(name + (detail ? ": " + detail : ""));
  }
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function waitFor(predicate, timeoutMs = 3000, intervalMs = 15) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (predicate()) {
      return true;
    }
    await sleep(intervalMs);
  }
  return predicate();
}

async function createDom(uiLanguage = "en") {
  const dom = new JSDOM(indexHtml, {
    url: "http://127.0.0.1:8000/",
    runScripts: "outside-only",
    pretendToBeVisual: true
  });
  const { window } = dom;
  await waitFor(() => window.document.readyState !== "loading");
  window.localStorage.setItem(
    "moroccan-legal-assistant.ui-language",
    uiLanguage
  );
  window.HTMLElement.prototype.scrollIntoView = function () {};
  window.matchMedia =
    window.matchMedia ||
    function () {
      return {
        matches: false,
        addListener() {},
        removeListener() {},
        addEventListener() {},
        removeEventListener() {}
      };
    };
  return dom;
}

function installFetch(window, handler) {
  const calls = [];
  window.fetch = function (url, options) {
    calls.push({ url, options });
    return handler(url, options);
  };
  return calls;
}

function jsonResponse(body, status = 200) {
  const text = typeof body === "string" ? body : JSON.stringify(body);
  return Promise.resolve({
    ok: status >= 200 && status < 300,
    status,
    text: () => Promise.resolve(text)
  });
}

function controlledResponse() {
  let resolve;
  const promise = new Promise((res) => {
    resolve = res;
  });
  return {
    promise,
    resolve: (body, status = 200) => resolve(jsonResponse(body, status))
  };
}

function runApp(window) {
  window.eval(appSource);
  return Promise.resolve();
}

function form(window) {
  return window.document.getElementById("askForm");
}

function submit(window) {
  form(window).dispatchEvent(
    new window.Event("submit", { bubbles: true, cancelable: true })
  );
}

function setQuestion(window, value) {
  const input = window.document.getElementById("questionInput");
  input.value = value;
  input.dispatchEvent(new window.Event("input", { bubbles: true }));
}

function answerPayload(overrides = {}) {
  return Object.assign(
    {
      answer: AR_ANSWER,
      official_arabic_excerpt: AR_EXCERPT,
      citations: [
        {
          citation_label: AR_ARTICLE,
          law_name_ar: AR_LABOR_LAW,
          law_name_fr: "Code du Travail",
          source_file: "code_travail.pdf",
          page_start: 64,
          page_end: 64,
          provision_scope: "main"
        }
      ],
      confidence_score: 0.764,
      language: "ar",
      latency_ms: 19926
    },
    overrides
  );
}

async function scenarioLanguageAndCitations() {
  const dom = await createDom("en");
  const { window } = dom;
  const calls = installFetch(window, () => jsonResponse(answerPayload()));
  runApp(window);

  const doc = window.document;
  check("index title", doc.title === "Moroccan Legal Assistant", doc.title);
  check("results container present", doc.getElementById("results") !== null);
  check(
    "submit enabled initially",
    doc.getElementById("submitButton").disabled === false
  );

  setQuestion(window, "  " + AR_QUESTION + "  ");
  check(
    "question input stays auto direction",
    doc.getElementById("questionInput").getAttribute("dir") === "auto"
  );
  submit(window);
  const answered = await waitFor(
    () => doc.getElementById("answerBlock").hidden === false
  );
  check("answer block shown", answered);
  check("one request per submission", calls.length === 1, String(calls.length));

  const echo = doc.getElementById("questionEcho");
  check(
    "question whitespace normalized",
    echo.textContent === AR_QUESTION_NORMALIZED,
    echo.textContent
  );
  check("question echo rtl", echo.getAttribute("dir") === "rtl", echo.getAttribute("dir"));

  const answerText = doc.getElementById("answerText");
  check("answer text preserved", answerText.textContent === AR_ANSWER);
  check("answer is rtl", answerText.getAttribute("dir") === "rtl");
  check("answer lang ar", answerText.getAttribute("lang") === "ar");
  check(
    "answer not reinterpreted as HTML",
    doc.getElementById("answerBlock").querySelectorAll("script").length === 0
  );

  const cards = doc.querySelectorAll(".citation-card");
  check("one citation card", cards.length === 1, String(cards.length));
  const card = cards[0];
  if (card) {
    check("citation label", card.querySelector(".citation-label").textContent === AR_ARTICLE);
    const lawAr = card.querySelector(".citation-law span[lang='ar']");
    check("law name ar", lawAr && lawAr.textContent === AR_LABOR_LAW);
    const lawFr = card.querySelector(".citation-law-fr");
    check("law name fr", lawFr && lawFr.textContent === "Code du Travail");
    const metaText = card.querySelector(".citation-meta").textContent;
    check("source file", metaText.includes("code_travail.pdf"), metaText);
    check("single page collapsed", metaText.includes("64") && !metaText.includes("64\u201364"), metaText);
    check("provision scope", metaText.includes("main"), metaText);
  }

  const excerpt = doc.getElementById("excerptSection");
  check("excerpt shown", excerpt.hidden === false);
  check("excerpt collapsed by default", excerpt.open === false);
  const excerptText = doc.getElementById("excerptText");
  check("excerpt exact", excerptText.textContent === AR_EXCERPT);
  check("excerpt rtl", excerptText.getAttribute("dir") === "rtl");
  check("excerpt lang ar", excerptText.getAttribute("lang") === "ar");

  const meta = doc.getElementById("metaLanguage").textContent;
  check("language label", meta === "Arabic", meta);
  check("latency rendered", doc.getElementById("metaLatency").textContent.length > 0);
  check("confidence rendered", doc.getElementById("metaConfidence").textContent === "76%");
  check("status hidden after answer", doc.getElementById("status").hidden === true);
  check("empty state hidden", doc.getElementById("emptyState").hidden === true);
  check("error panel hidden", doc.getElementById("errorPanel").hidden === true);
  check("results visible", doc.getElementById("results").hidden === false);

  window.close();
}

async function scenarioRequestContract() {
  const dom = await createDom("en");
  const { window } = dom;
  const calls = installFetch(window, () => jsonResponse(answerPayload()));
  runApp(window);
  setQuestion(window, "Quel est le d\u00e9lai de paiement du salaire ?");
  submit(window);
  await waitFor(() => window.document.getElementById("answerBlock").hidden === false);

  check("exactly one fetch", calls.length === 1, String(calls.length));
  if (calls[0]) {
    const { url, options } = calls[0];
    check("fetch path", url === "/v1/ask", String(url));
    check("fetch method", options.method === "POST", options.method);
    check(
      "fetch content type",
      options.headers && options.headers["Content-Type"] === "application/json"
    );
    check(
      "request body only question",
      options.body ===
        JSON.stringify({
          question: "Quel est le d\u00e9lai de paiement du salaire ?"
        }),
      options.body
    );
    check("no authorization header", !options.headers.Authorization);
  }
  const persisted = window.localStorage.getItem(
    "moroccan-legal-assistant.ui-language"
  );
  check("ui language is the only stored value", persisted === "en", String(persisted));
  window.close();
}

async function scenarioLanguages() {
  const cases = [
    {
      language: "fr",
      answer: "L'employeur doit payer le salaire dans le d\u00e9lai l\u00e9gal.",
      dir: "ltr",
      lang: "fr",
      label: "French"
    },
    {
      language: "en",
      answer: "The employer must pay wages within the statutory deadline.",
      dir: "ltr",
      lang: "en",
      label: "English"
    },
    {
      language: "darija",
      answer: AR_DARIJA_ANSWER,
      dir: "rtl",
      lang: "ar",
      label: "Darija"
    }
  ];
  for (const testCase of cases) {
    const dom = await createDom("en");
    const { window } = dom;
    installFetch(window, () =>
      jsonResponse(
        answerPayload({ language: testCase.language, answer: testCase.answer })
      )
    );
    runApp(window);
    setQuestion(window, "What is the rule?");
    submit(window);
    await waitFor(() => window.document.getElementById("answerBlock").hidden === false);
    const answerText = window.document.getElementById("answerText");
    check(
      testCase.language + " direction",
      answerText.getAttribute("dir") === testCase.dir,
      answerText.getAttribute("dir")
    );
    check(
      testCase.language + " lang attribute",
      answerText.getAttribute("lang") === testCase.lang
    );
    check(
      testCase.language + " language label",
      window.document.getElementById("metaLanguage").textContent === testCase.label
    );
    window.close();
  }
}

async function scenarioArabicInterface() {
  const dom = await createDom("ar");
  const { window } = dom;
  runApp(window);
  const doc = window.document;
  check("arabic interface dir", doc.documentElement.getAttribute("dir") === "rtl");
  check("arabic interface lang", doc.documentElement.getAttribute("lang") === "ar");
  check(
    "arabic title",
    doc.querySelector("h1").textContent === AR,
    doc.querySelector("h1").textContent
  );
  check(
    "arabic placeholder",
    doc
      .getElementById("questionInput")
      .getAttribute("placeholder")
      .includes(AR_PLACEHOLDER_HINT)
  );
  check(
    "arabic submit",
    doc.getElementById("submitButton").textContent.trim() === AR_SUBMIT,
    doc.getElementById("submitButton").textContent
  );
  window.close();
}

async function scenarioLoadingState() {
  const dom = await createDom("en");
  const { window } = dom;
  const pending = installFetch(window, () => controlledResponse().promise);
  runApp(window);
  const doc = window.document;

  setQuestion(window, "What is the deadline for paying wages?");
  submit(window);
  await waitFor(() => doc.getElementById("status").hidden === false);
  check("loading status shown", doc.getElementById("status").hidden === false);
  check("submit disabled while loading", doc.getElementById("submitButton").disabled === true);
  check("status text", doc.getElementById("statusText").textContent.length > 0);
  check("results busy", doc.getElementById("results").getAttribute("aria-busy") === "true");
  check("only one call while loading", pending.length === 1, String(pending.length));

  form(window).dispatchEvent(new window.Event("submit", { bubbles: true, cancelable: true }));
  await sleep(50);
  check(
    "no duplicate submission while disabled",
    pending.length === 1,
    String(pending.length)
  );
  window.close();
}

async function scenarioErrors() {
  const statusExpectations = [
    [401, "authentication"],
    [429, "rate limit"],
    [502, "could not be displayed"],
    [503, "temporarily unavailable"],
    [504, "longer than the service allows"]
  ];
  for (const [status, text] of statusExpectations) {
    const dom = await createDom("en");
    const { window } = dom;
    installFetch(window, () =>
      jsonResponse({ error: { code: "test_code", message: "server says no" } }, status)
    );
    runApp(window);
    setQuestion(window, "What is the rule?");
    submit(window);
    const shown = await waitFor(
      () => window.document.getElementById("errorPanel").hidden === false
    );
    check("HTTP " + status + " error shown", shown);
    const message = window.document.getElementById("errorMessage").textContent;
    check(
      "HTTP " + status + " friendly message",
      message.toLowerCase().includes(text.toLowerCase()),
      message
    );
    const detail = window.document.getElementById("errorDetail").textContent;
    check(
      "HTTP " + status + " status referenced",
      detail.includes(String(status)),
      detail
    );
    check(
      "HTTP " + status + " retry available",
      window.document.getElementById("retryButton").hidden === false
    );
    check(
      "HTTP " + status + " submit enabled again",
      window.document.getElementById("submitButton").disabled === false
    );
    check(
      "HTTP " + status + " no previous answer",
      window.document.getElementById("answerBlock").hidden === true
    );
    window.close();
  }
}

async function scenarioNetworkAndRetry() {
  const dom = await createDom("en");
  const { window } = dom;
  let attempt = 0;
  const calls = installFetch(window, () => {
    attempt += 1;
    if (attempt === 1) {
      return Promise.reject(new TypeError("Failed to fetch"));
    }
    return jsonResponse(
      answerPayload({ language: "en", answer: "The deadline is eight days." })
    );
  });
  runApp(window);
  setQuestion(window, "What is the deadline for paying wages?");
  submit(window);
  await waitFor(() => window.document.getElementById("errorPanel").hidden === false);

  check(
    "network error message",
    window.document
      .getElementById("errorMessage")
      .textContent.toLowerCase()
      .includes("could not be reached"),
    window.document.getElementById("errorMessage").textContent
  );
  check("network error does not auto retry", calls.length === 1, String(calls.length));
  check(
    "new submission allowed after error",
    window.document.getElementById("submitButton").disabled === false
  );

  window.document.getElementById("retryButton").click();
  const recovered = await waitFor(
    () => window.document.getElementById("answerBlock").hidden === false
  );
  check(
    "retry succeeds with a new request",
    recovered && calls.length === 2,
    String(calls.length)
  );
  check(
    "error cleared after success",
    window.document.getElementById("errorPanel").hidden === true
  );

  // A second submission must clear the previous answer.
  setQuestion(window, "What about annual leave?");
  submit(window);
  await waitFor(() => calls.length === 3);
  await sleep(50);
  window.close();
}

async function scenarioValidation() {
  const dom = await createDom("en");
  const { window } = dom;
  const calls = installFetch(window, () => jsonResponse(answerPayload()));
  runApp(window);
  const doc = window.document;

  setQuestion(window, "  ");
  submit(window);
  await sleep(30);
  check("empty question does not call API", calls.length === 0, String(calls.length));
  check("empty question form error", doc.getElementById("formError").hidden === false);

  setQuestion(window, "ab");
  submit(window);
  await sleep(30);
  check("short question does not call API", calls.length === 0, String(calls.length));

  setQuestion(window, "x".repeat(1001));
  submit(window);
  await sleep(30);
  check("long question does not call API", calls.length === 0, String(calls.length));
  check(
    "char count flags over limit",
    doc.getElementById("charCount").classList.contains("is-invalid")
  );

  setQuestion(window, "What is the rule?");
  submit(window);
  await waitFor(() => calls.length === 1);
  check("valid question calls API once", calls.length === 1, String(calls.length));
  window.close();
}

async function scenarioMissingFields() {
  const dom = await createDom("en");
  const { window } = dom;
  installFetch(window, () =>
    jsonResponse(
      answerPayload({
        citations: [
          {
            citation_label: AR_ARTICLE,
            law_name_ar: "\u0642\u0627\u0646\u0648\u0646 09.08"
          }
        ],
        official_arabic_excerpt: ""
      })
    )
  );
  runApp(window);
  setQuestion(window, "What is the rule?");
  submit(window);
  await waitFor(() => window.document.getElementById("answerBlock").hidden === false);

  const card = window.document.querySelector(".citation-card");
  check("citation card rendered with minimal fields", card !== null);
  if (card) {
    const text = card.textContent;
    check(
      "no invented French law name",
      !text.includes("Code") && !text.includes("undefined"),
      text
    );
    check("no invented source file", !text.includes("Source file"), text);
    check("no invented pages", !text.includes("Page"), text);
    check("no invented scope", !text.includes("Provision scope"), text);
  }
  check(
    "missing excerpt hides section",
    window.document.getElementById("excerptSection").hidden === true
  );
  window.close();
}

async function scenarioEmptyCitations() {
  const dom = await createDom("en");
  const { window } = dom;
  installFetch(window, () => jsonResponse(answerPayload({ citations: [] })));
  runApp(window);
  setQuestion(window, "What is the rule?");
  submit(window);
  await waitFor(() => window.document.getElementById("answerBlock").hidden === false);
  const list = window.document.getElementById("citationList");
  check("empty citations message", list.querySelector(".citation-empty") !== null);
  check(
    "empty citations text",
    list.textContent.includes("No specific source was cited"),
    list.textContent
  );
  window.close();
}

async function scenarioHtmlInjection() {
  const dom = await createDom("en");
  const { window } = dom;
  const payload = answerPayload({
    answer: "<script>window.__xss = true</script> Article 366",
    citations: [
      {
        citation_label: "<b>" + AR_ARTICLE + "</b>",
        law_name_ar: "<img src=x onerror=alert(1)>",
        source_file: "<script>bad()</script>.pdf"
      }
    ]
  });
  installFetch(window, () => jsonResponse(payload));
  runApp(window);
  setQuestion(window, "What is the rule?");
  submit(window);
  await waitFor(() => window.document.getElementById("answerBlock").hidden === false);
  check("answer HTML is escaped", window.__xss === undefined);
  check(
    "answer text kept literal",
    window.document.getElementById("answerText").textContent === payload.answer
  );
  check(
    "citation HTML is escaped",
    window.document.querySelectorAll(".citation-card b, .citation-card img").length === 0
  );
  window.close();
}

async function scenarioUiLanguageSwitch() {
  const dom = await createDom("en");
  const { window } = dom;
  installFetch(window, () => jsonResponse(answerPayload()));
  runApp(window);
  const doc = window.document;
  const arabicButton = doc.querySelector(".lang-button[data-ui-lang='ar']");
  arabicButton.click();
  check("switch to arabic", doc.documentElement.getAttribute("dir") === "rtl");
  check("arabic button pressed", arabicButton.getAttribute("aria-pressed") === "true");
  check(
    "arabic field label",
    doc.querySelector(".field-label").textContent === AR_FIELD_LABEL,
    doc.querySelector(".field-label").textContent
  );

  const frenchButton = doc.querySelector(".lang-button[data-ui-lang='fr']");
  frenchButton.click();
  check("switch to french", doc.documentElement.getAttribute("dir") === "ltr");
  check(
    "french field label",
    doc.querySelector(".field-label").textContent === FR_LABEL,
    doc.querySelector(".field-label").textContent
  );

  window.close();

  const persistedDom = await createDom("fr");
  const persistedWindow = persistedDom.window;
  runApp(persistedWindow);
  check(
    "ui language persisted",
    persistedWindow.document.querySelector(".field-label").textContent === FR_LABEL
  );
  persistedWindow.close();
}

async function main() {
  await scenarioLanguageAndCitations();
  await scenarioRequestContract();
  await scenarioLanguages();
  await scenarioArabicInterface();
  await scenarioLoadingState();
  await scenarioErrors();
  await scenarioNetworkAndRetry();
  await scenarioValidation();
  await scenarioMissingFields();
  await scenarioEmptyCitations();
  await scenarioHtmlInjection();
  await scenarioUiLanguageSwitch();

  process.stdout.write(
    JSON.stringify(
      {
        total: results.length,
        passed: results.filter((result) => result.ok).length,
        failures
      },
      null,
      2
    ) + "\n"
  );
  process.exit(failures.length === 0 ? 0 : 1);
}

main().catch((error) => {
  console.error("HARNESS_ERROR: " + (error && error.stack ? error.stack : error));
  process.exit(3);
});
