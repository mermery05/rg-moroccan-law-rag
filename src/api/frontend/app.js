/*
 * Moroccan Legal Assistant — frontend integration.
 *
 * This file only talks to the existing POST /v1/ask endpoint. It performs no
 * retrieval, prompting, citation validation, or answer generation, and it never
 * sends or stores credentials. Legal text is always inserted as plain text, so
 * statutory wording is preserved byte-for-byte and is never interpreted as HTML.
 */
(function () {
  "use strict";

  var STORAGE_KEY = "moroccan-legal-assistant.ui-language";
  var UI_LANGUAGES = ["en", "fr", "ar"];
  var MAX_QUESTION_LENGTH = 1000;
  var MIN_QUESTION_LENGTH = 3;

  var MESSAGES = {
    en: {
      documentTitle: "Moroccan Legal Assistant",
      skipToContent: "Skip to content",
      eyebrow: "Official Moroccan legal texts",
      appTitle: "Moroccan Legal Assistant",
      appDescription:
        "Ask about Moroccan legislation — labour, commerce, banking, personal data protection, and administrative procedures — and receive answers grounded in the official Arabic texts, with citations.",
      uiLanguageLabel: "Interface",
      privacyNote: "Your question is sent only to this legal assistant service.",
      questionHeading: "Ask a legal question",
      questionLabel: "Your legal question",
      questionPlaceholder:
        "Ask about Moroccan law — for example: What is the legal deadline for paying wages?",
      perspectiveLabel: "Asking as (optional)",
      perspectiveNone: "No perspective",
      perspectiveEmployee: "Employee",
      perspectiveEmployer: "Employer",
      perspectiveConsumer: "Consumer",
      perspectiveBusinessOwner: "Business owner",
      perspectiveTenant: "Tenant",
      perspectiveLandlord: "Landlord",
      perspectiveBorrower: "Borrower",
      perspectiveBankCustomer: "Bank customer",
      perspectiveDataSubject: "Data subject",
      perspectiveCitizen: "Citizen",
      perspectiveAdministrativeUser: "Administrative user",
      perspectiveOther: "Other",
      languageNote:
        "Ask in Arabic, Darija, French, or English. The answer language is detected automatically.",
      charCount: "{count} / {max} characters",
      submit: "Ask the assistant",
      submitting: "Waiting for the answer…",
      keyboardNote: "Ctrl + Enter also submits.",
      resultsHeading: "Answer",
      emptyTitle: "Answers appear here, with their sources.",
      emptyText:
        "The assistant cites the article and law it relied on and shows the official Arabic wording without translation or paraphrasing.",
      errorTitle: "The question could not be answered",
      retry: "Try this question again",
      answerHeading: "Assistant answer",
      yourQuestion: "Your question",
      metaLanguage: "Answer language",
      metaLatency: "Response time",
      metaConfidence: "Confidence",
      citationsHeading: "Sources",
      citationSourceFile: "Source file",
      citationPages: "Page",
      citationScope: "Provision scope",
      noCitations:
        "No specific source was cited for this answer. Verify the answer against the official text before relying on it.",
      excerptSummary: "Official Arabic excerpt",
      excerptNote:
        "Original official text, reproduced exactly as indexed. It is not translated or rewritten.",
      footerDisclaimer:
        "This assistant provides information grounded in official Moroccan legal texts. It does not replace advice from a qualified lawyer.",
      loading: "Searching the official texts and composing the answer…",
      elapsed: "{seconds} s elapsed",
      validationRequired: "Please enter a legal question.",
      validationShort: "The question must contain at least 3 characters.",
      validationLong: "The question must not exceed 1000 characters.",
      offline: "You appear to be offline. Check your connection and try again when you are back online.",
      networkError:
        "The service could not be reached. Check your connection, then submit the question again.",
      serverUnavailable:
        "The assistant is temporarily unavailable. Please wait a moment and submit your question again.",
      requestTimeout:
        "The request took longer than the service allows. You can submit the question again.",
      authRequired:
        "This API requires authentication. The browser interface does not carry API keys, so access must be provided by a server-side authentication proxy.",
      rateLimited:
        "The language model is busy right now (rate limit reached). Please wait a little and submit the question again.",
      malformedAnswer:
        "The assistant returned a response that could not be displayed. Please submit the question again.",
      invalidAnswer:
        "The request was rejected as invalid. Check the question and try again.",
      unexpectedError:
        "An unexpected error occurred. Please submit the question again.",
      errorCode: "Reference",
      serverDetail: "Server message",
      retryAfter: "Try again after {seconds} seconds.",
      statusCodes: {
        401: "authRequired",
        429: "rateLimited",
        502: "malformedAnswer",
        503: "serverUnavailable",
        504: "requestTimeout"
      },
      languageNames: {
        ar: "Arabic",
        fr: "French",
        en: "English",
        darija: "Darija"
      }
    },
    fr: {
      documentTitle: "Assistant juridique marocain",
      skipToContent: "Aller au contenu",
      eyebrow: "Textes juridiques marocains officiels",
      appTitle: "Assistant juridique marocain",
      appDescription:
        "Interrogez la législation marocaine — travail, commerce, banque, protection des données personnelles et procédures administratives — et obtenez des réponses fondées sur les textes arabes officiels, avec leurs références.",
      uiLanguageLabel: "Interface",
      privacyNote: "Votre question est envoyée uniquement à ce service d’assistance juridique.",
      questionHeading: "Poser une question juridique",
      questionLabel: "Votre question juridique",
      questionPlaceholder:
        "Interrogez le droit marocain — par exemple : Quel est le délai légal de paiement du salaire ?",
      perspectiveLabel: "Je pose la question en tant que (facultatif)",
      perspectiveNone: "Aucune qualité",
      perspectiveEmployee: "Salarié(e)",
      perspectiveEmployer: "Employeur",
      perspectiveConsumer: "Consommateur",
      perspectiveBusinessOwner: "Chef d’entreprise",
      perspectiveTenant: "Locataire",
      perspectiveLandlord: "Bailleur",
      perspectiveBorrower: "Emprunteur",
      perspectiveBankCustomer: "Client bancaire",
      perspectiveDataSubject: "Personne concernée",
      perspectiveCitizen: "Citoyen",
      perspectiveAdministrativeUser: "Usager de l’administration",
      perspectiveOther: "Autre",
      languageNote:
        "Posez la question en arabe, darija, français ou anglais. La langue de la réponse est détectée automatiquement.",
      charCount: "{count} / {max} caractères",
      submit: "Interroger l’assistant",
      submitting: "En attente de la réponse…",
      keyboardNote: "Ctrl + Entrée permet aussi d’envoyer.",
      resultsHeading: "Réponse",
      emptyTitle: "Les réponses s’affichent ici, avec leurs sources.",
      emptyText:
        "L’assistant cite l’article et la loi sur lesquels il s’appuie et présente le texte arabe officiel sans le traduire ni le reformuler.",
      errorTitle: "La question n’a pas pu recevoir de réponse",
      retry: "Renvoyer cette question",
      answerHeading: "Réponse de l’assistant",
      yourQuestion: "Votre question",
      metaLanguage: "Langue de la réponse",
      metaLatency: "Temps de réponse",
      metaConfidence: "Confiance",
      citationsHeading: "Sources",
      citationSourceFile: "Fichier source",
      citationPages: "Page",
      citationScope: "Portée de la disposition",
      noCitations:
        "Aucune source précise n’a été citée pour cette réponse. Vérifiez la réponse dans le texte officiel avant de vous y fier.",
      excerptSummary: "Extrait officiel en arabe",
      excerptNote:
        "Texte officiel original, reproduit exactement tel qu’indexé. Il n’est ni traduit ni remanié.",
      footerDisclaimer:
        "Cet assistant fournit des informations fondées sur les textes juridiques marocains officiels. Il ne remplace pas les conseils d’un avocat qualifié.",
      loading: "Recherche dans les textes officiels et rédaction de la réponse…",
      elapsed: "{seconds} s écoulées",
      validationRequired: "Veuillez saisir une question juridique.",
      validationShort: "La question doit contenir au moins 3 caractères.",
      validationLong: "La question ne doit pas dépasser 1000 caractères.",
      offline:
        "Vous semblez être hors ligne. Vérifiez votre connexion, puis renvoyez la question.",
      networkError:
        "Le service est inaccessible. Vérifiez votre connexion, puis renvoyez la question.",
      serverUnavailable:
        "L’assistant est momentanément indisponible. Patientez un instant, puis renvoyez votre question.",
      requestTimeout:
        "La requête a dépassé le délai autorisé par le service. Vous pouvez renvoyer la question.",
      authRequired:
        "Cette API exige une authentification. L’interface navigateur ne contient aucune clé d’API : l’accès doit passer par un proxy d’authentification côté serveur.",
      rateLimited:
        "Le modèle de langage est momentanément saturé (limite de débit atteinte). Patientez un peu, puis renvoyez la question.",
      malformedAnswer:
        "L’assistant a renvoyé une réponse qui ne peut pas être affichée. Veuillez renvoyer la question.",
      invalidAnswer:
        "La requête a été rejetée comme invalide. Vérifiez la question, puis réessayez.",
      unexpectedError:
        "Une erreur inattendue s’est produite. Veuillez renvoyer la question.",
      errorCode: "Référence",
      serverDetail: "Message du serveur",
      retryAfter: "Réessayez après {seconds} secondes.",
      statusCodes: {
        401: "authRequired",
        429: "rateLimited",
        502: "malformedAnswer",
        503: "serverUnavailable",
        504: "requestTimeout"
      },
      languageNames: {
        ar: "Arabe",
        fr: "Français",
        en: "Anglais",
        darija: "Darija"
      }
    },
    ar: {
      documentTitle: "المساعد القانوني المغربي",
      skipToContent: "تجاوز إلى المحتوى",
      eyebrow: "نصوص قانونية مغربية رسمية",
      appTitle: "المساعد القانوني المغربي",
      appDescription:
        "اطرح سؤالاً حول التشريع المغربي — الشغل والتجارة والبنوك وحماية المعطيات الشخصية والمساطر الإدارية — واحصل على أجوبة مستندة إلى النصوص العربية الرسمية مع الإحالات.",
      uiLanguageLabel: "واجهة",
      privacyNote: "يُرسَل سؤالك إلى خدمة المساعدة القانونية هذه فقط.",
      questionHeading: "اطرح سؤالاً قانونياً",
      questionLabel: "سؤالك القانوني",
      questionPlaceholder:
        "اسأل عن القانون المغربي — مثال: ما هي المدة القانونية لأداء الأجر؟",
      perspectiveLabel: "أسأل بصفة (اختياري)",
      perspectiveNone: "دون تحديد",
      perspectiveEmployee: "أجير(ة)",
      perspectiveEmployer: "مشغل",
      perspectiveConsumer: "مستهلك(ة)",
      perspectiveBusinessOwner: "صاحب(ة) مقاولة",
      perspectiveTenant: "مكتري(ة)",
      perspectiveLandlord: "مكري",
      perspectiveBorrower: "مقترض(ة)",
      perspectiveBankCustomer: "زبون(ة) بنكي",
      perspectiveDataSubject: "شخص معني",
      perspectiveCitizen: "مواطن(ة)",
      perspectiveAdministrativeUser: "مرتفق",
      perspectiveOther: "أخرى",
      languageNote:
        "يمكنك السؤال بالعربية أو الدارجة أو الفرنسية أو الإنجليزية. تُحدَّد لغة الجواب تلقائياً.",
      charCount: "{count} / {max} حرفاً",
      submit: "اسأل المساعد",
      submitting: "جارٍ انتظار الجواب…",
      keyboardNote: "يمكن الإرسال أيضاً بـ Ctrl + Enter.",
      resultsHeading: "الجواب",
      emptyTitle: "تظهر الأجوبة هنا مصحوبة بمصادرها.",
      emptyText:
        "يذكر المساعد المادة والقانون المعتمد عليهما، ويعرض النص العربي الرسمي دون ترجمة أو إعادة صياغة.",
      errorTitle: "تعذّر الإجابة عن السؤال",
      retry: "إعادة إرسال هذا السؤال",
      answerHeading: "جواب المساعد",
      yourQuestion: "سؤالك",
      metaLanguage: "لغة الجواب",
      metaLatency: "مدة الاستجابة",
      metaConfidence: "درجة الثقة",
      citationsHeading: "المصادر",
      citationSourceFile: "ملف المصدر",
      citationPages: "الصفحة",
      citationScope: "نطاق المقتضى",
      noCitations:
        "لم يُحَل الجواب إلى مصدر محدد. تحقّق من الجواب في النص الرسمي قبل الاعتماد عليه.",
      excerptSummary: "المقتضى العربي الرسمي",
      excerptNote:
        "نص رسمي أصلي، منقول تماماً كما هو مفهرس. لا يُترجم ولا يُعاد صياغته.",
      footerDisclaimer:
        "يقدّم هذا المساعد معلومات مستندة إلى نصوص قانونية مغربية رسمية، ولا يُغني عن استشارة محام مؤهّل.",
      loading: "جارٍ البحث في النصوص الرسمية وإعداد الجواب…",
      elapsed: "مرّ {seconds} ثانية",
      validationRequired: "الرجاء إدخال سؤال قانوني.",
      validationShort: "يجب أن يتضمن السؤال 3 أحرف على الأقل.",
      validationLong: "يجب ألا يتجاوز السؤال 1000 حرف.",
      offline: "يبدو أنك غير متصل بالإنترنت. تحقّق من اتصالك ثم أعد إرسال السؤال.",
      networkError:
        "تعذّر الوصول إلى الخدمة. تحقّق من اتصالك ثم أعد إرسال السؤال.",
      serverUnavailable:
        "المساعد غير متاح مؤقتاً. انتظر قليلاً ثم أعد إرسال سؤالك.",
      requestTimeout:
        "استغرق الطلب وقتاً أطول من المدة التي تسمح بها الخدمة. يمكنك إعادة إرسال السؤال.",
      authRequired:
        "تتطلب هذه الواجهة البرمجية مصادقة. واجهة المتصفح لا تحمل مفاتيح الواجهة البرمجية، لذا يجب توفير الوصول عبر وكيل مصادقة من جهة الخادم.",
      rateLimited:
        "نموذج اللغة مشغول حالياً (تم بلوغ حد الاستخدام). انتظر قليلاً ثم أعد إرسال السؤال.",
      malformedAnswer:
        "أعاد المساعد استجابة تعذّر عرضها. الرجاء إعادة إرسال السؤال.",
      invalidAnswer:
        "رُفض الطلب لكونه غير صالح. تحقّق من السؤال ثم أعد المحاولة.",
      unexpectedError: "حدث خطأ غير متوقع. الرجاء إعادة إرسال السؤال.",
      errorCode: "المرجع",
      serverDetail: "رسالة الخادم",
      retryAfter: "أعد المحاولة بعد {seconds} ثانية.",
      statusCodes: {
        401: "authRequired",
        429: "rateLimited",
        502: "malformedAnswer",
        503: "serverUnavailable",
        504: "requestTimeout"
      },
      languageNames: {
        ar: "العربية",
        fr: "الفرنسية",
        en: "الإنجليزية",
        darija: "الدارجة"
      }
    }
  };

  var state = {
    uiLanguage: "en",
    loading: false,
    answer: null,
    error: null,
    retryQuestion: "",
    elapsedTimer: null,
    elapsedSeconds: 0,
    requestController: null
  };

  var el = {};

  function $(id) {
    return document.getElementById(id);
  }

  function t(key, values) {
    var table = MESSAGES[state.uiLanguage] || MESSAGES.en;
    var text = table[key];
    if (text === undefined) {
      text = MESSAGES.en[key];
    }
    if (text === undefined) {
      return key;
    }
    if (values) {
      Object.keys(values).forEach(function (name) {
        text = text.split("{" + name + "}").join(String(values[name]));
      });
    }
    return text;
  }

  function normalizeQuestion(value) {
    return String(value || "").replace(/\s+/g, " ").trim();
  }

  function detectTextDirection(text) {
    var arabic = /[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]/;
    return arabic.test(String(text || "")) ? "rtl" : "ltr";
  }

  function responseDirection(language) {
    return language === "ar" || language === "darija" ? "rtl" : "ltr";
  }

  function formatLatency(milliseconds) {
    var value = Number(milliseconds);
    if (!isFinite(value) || value < 0) {
      return "—";
    }
    if (value < 1000) {
      return Math.round(value) + " ms";
    }
    return (value / 1000).toFixed(value < 10000 ? 1 : 0) + " s";
  }

  function formatConfidence(score) {
    var value = Number(score);
    if (!isFinite(value) || value < 0 || value > 1) {
      return "—";
    }
    return Math.round(value * 100) + "%";
  }

  function formatPageRange(start, end) {
    var first = Number.isInteger(start) ? start : null;
    var last = Number.isInteger(end) ? end : null;
    if (first !== null && last !== null) {
      return first === last ? String(first) : first + "–" + last;
    }
    if (first !== null) {
      return String(first);
    }
    if (last !== null) {
      return String(last);
    }
    return "";
  }

  function hasText(value) {
    return typeof value === "string" && value.trim() !== "";
  }

  /* ---------- Interface language ---------- */

  function setUiLanguage(language, options) {
    var next = UI_LANGUAGES.indexOf(language) === -1 ? "en" : language;
    state.uiLanguage = next;
    document.documentElement.lang = next;
    document.documentElement.dir = next === "ar" ? "rtl" : "ltr";
    document.title = t("appTitle");

    document.querySelectorAll("[data-i18n]").forEach(function (node) {
      var key = node.getAttribute("data-i18n");
      if (key === "appTitle") {
        return; // the heading text is set below so the title can stay concise
      }
      node.textContent = t(key);
    });

    var titleNode = document.querySelector("[data-i18n='appTitle']");
    if (titleNode) {
      titleNode.textContent = t("appTitle");
    }

    document.querySelectorAll("[data-i18n-placeholder]").forEach(function (node) {
      node.setAttribute("placeholder", t(node.getAttribute("data-i18n-placeholder")));
    });

    document.querySelectorAll(".lang-button").forEach(function (button) {
      var pressed = button.getAttribute("data-ui-lang") === next;
      button.setAttribute("aria-pressed", pressed ? "true" : "false");
    });

    el.questionInput.setAttribute("dir", "auto");
    el.questionInput.style.direction = "";
    updateCharCount();
    updateBusyLabel();

    if (state.answer) {
      renderAnswer(state.answer);
    }
    if (state.error) {
      renderError(state.error);
    }

    if (!options || !options.persist) {
      try {
        window.localStorage.setItem(STORAGE_KEY, next);
      } catch (error) {
        /* Storage can be unavailable in privacy modes; the interface still works. */
      }
    }
  }

  function storedUiLanguage() {
    try {
      var value = window.localStorage.getItem(STORAGE_KEY);
      return UI_LANGUAGES.indexOf(value) === -1 ? "en" : value;
    } catch (error) {
      return "en";
    }
  }

  /* ---------- Form state ---------- */

  function updateCharCount() {
    var length = Array.from(el.questionInput.value).length;
    el.charCount.textContent = t("charCount", { count: length, max: MAX_QUESTION_LENGTH });
    var invalid = length > 0 && (length < MIN_QUESTION_LENGTH || length > MAX_QUESTION_LENGTH);
    el.charCount.classList.toggle("is-invalid", invalid);
  }

  function setBusy(busy) {
    state.loading = busy;
    el.submitButton.disabled = busy;
    el.questionInput.readOnly = busy;
    if (el.perspectiveSelect) {
      el.perspectiveSelect.disabled = busy;
    }
    el.results.setAttribute("aria-busy", busy ? "true" : "false");
    updateBusyLabel();
  }

  function updateBusyLabel() {
    var label = el.submitButton.querySelector("[data-i18n]");
    if (label) {
      label.setAttribute("data-i18n", state.loading ? "submitting" : "submit");
      label.textContent = t(state.loading ? "submitting" : "submit");
    }
    el.submitButton.setAttribute("aria-disabled", state.loading ? "true" : "false");
  }

  function showFormError(message) {
    el.formError.textContent = message;
    el.formError.hidden = false;
  }

  function clearFormError() {
    el.formError.textContent = "";
    el.formError.hidden = true;
  }

  function clearResults() {
    state.answer = null;
    state.error = null;
    el.emptyState.hidden = true;
    el.status.hidden = true;
    el.errorPanel.hidden = true;
    el.answerBlock.hidden = true;
    el.citationsSection.hidden = true;
    el.excerptSection.hidden = true;
    el.excerptSection.open = false;
    el.citationList.textContent = "";
    el.answerText.textContent = "";
    el.questionEcho.textContent = "";
  }

  function showLoading() {
    clearResults();
    state.elapsedSeconds = 0;
    el.statusText.textContent = t("loading");
    el.elapsed.textContent = t("elapsed", { seconds: 0 });
    el.elapsed.hidden = false;
    el.status.hidden = false;
    window.clearInterval(state.elapsedTimer);
    state.elapsedTimer = window.setInterval(function () {
      state.elapsedSeconds += 1;
      if (el.elapsed && !el.status.hidden) {
        el.elapsed.textContent = t("elapsed", { seconds: state.elapsedSeconds });
      }
    }, 1000);
  }

  function stopLoading() {
    window.clearInterval(state.elapsedTimer);
    state.elapsedTimer = null;
    el.status.hidden = true;
  }

  /* ---------- Rendering ---------- */

  function citationCard(citation) {
    var item = document.createElement("li");
    item.className = "citation-card";

    var head = document.createElement("div");
    head.className = "citation-card-head";

    var label = document.createElement("span");
    label.className = "citation-label";
    label.setAttribute("dir", "auto");
    label.textContent = hasText(citation.citation_label) ? citation.citation_label : "—";
    head.appendChild(label);

    if (hasText(citation.law_name_ar)) {
      var lawWrap = document.createElement("span");
      lawWrap.className = "citation-law";
      var lawAr = document.createElement("span");
      lawAr.setAttribute("dir", "rtl");
      lawAr.setAttribute("lang", "ar");
      lawAr.textContent = citation.law_name_ar;
      lawWrap.appendChild(lawAr);
      if (hasText(citation.law_name_fr)) {
        var lawFr = document.createElement("span");
        lawFr.className = "citation-law-fr";
        lawFr.setAttribute("dir", "ltr");
        lawFr.setAttribute("lang", "fr");
        lawFr.textContent = citation.law_name_fr;
        lawWrap.appendChild(lawFr);
      }
      head.appendChild(lawWrap);
    } else if (hasText(citation.law_name_fr)) {
      var lawOnlyFr = document.createElement("span");
      lawOnlyFr.className = "citation-law-fr";
      lawOnlyFr.setAttribute("dir", "ltr");
      lawOnlyFr.textContent = citation.law_name_fr;
      head.appendChild(lawOnlyFr);
    }

    item.appendChild(head);

    var meta = document.createElement("dl");
    meta.className = "citation-meta";
    var hasMeta = false;

    function addField(labelText, valueNode, className) {
      hasMeta = true;
      var group = document.createElement("div");
      var term = document.createElement("dt");
      term.textContent = labelText;
      var description = document.createElement("dd");
      if (className) {
        description.className = className;
      }
      description.appendChild(valueNode);
      group.appendChild(term);
      group.appendChild(description);
      meta.appendChild(group);
    }

    function textSpan(text, dir, lang) {
      var span = document.createElement("span");
      span.textContent = text;
      if (dir) {
        span.setAttribute("dir", dir);
      }
      if (lang) {
        span.setAttribute("lang", lang);
      }
      return span;
    }

    if (hasText(citation.source_file)) {
      addField(t("citationSourceFile"), textSpan(citation.source_file, "auto"), "mono");
    }

    var pages = formatPageRange(citation.page_start, citation.page_end);
    if (pages) {
      addField(t("citationPages"), textSpan(pages, "ltr"));
    }

    if (hasText(citation.provision_scope)) {
      addField(t("citationScope"), textSpan(citation.provision_scope, "auto"));
    }

    if (hasMeta) {
      item.appendChild(meta);
    }

    return item;
  }

  function renderAnswer(answer) {
    state.answer = answer;
    state.error = null;
    stopLoading();
    el.emptyState.hidden = true;
    el.errorPanel.hidden = true;

    var question = hasText(answer.question) ? answer.question : "";
    el.questionEcho.textContent = question;
    el.questionEcho.setAttribute("dir", detectTextDirection(question));

    var direction = responseDirection(answer.language);
    el.answerText.textContent = hasText(answer.answer) ? answer.answer : "—";
    el.answerText.setAttribute("dir", direction);
    if (answer.language) {
      el.answerText.setAttribute("lang", answer.language === "darija" ? "ar" : answer.language);
    }

    var languageName = t("languageNames")[answer.language] || answer.language || "—";
    el.metaLanguage.textContent = languageName;
    el.metaLatency.textContent = formatLatency(answer.latency_ms);
    el.metaConfidence.textContent = formatConfidence(answer.confidence_score);

    el.citationList.textContent = "";
    var citations = Array.isArray(answer.citations) ? answer.citations : [];
    if (citations.length === 0) {
      var emptyItem = document.createElement("li");
      emptyItem.className = "citation-empty";
      emptyItem.textContent = t("noCitations");
      el.citationList.appendChild(emptyItem);
    } else {
      citations.forEach(function (citation) {
        if (citation && typeof citation === "object") {
          el.citationList.appendChild(citationCard(citation));
        }
      });
    }
    el.citationsSection.hidden = false;

    if (hasText(answer.official_arabic_excerpt)) {
      el.excerptText.textContent = answer.official_arabic_excerpt;
      el.excerptSection.hidden = false;
    } else {
      el.excerptText.textContent = "";
      el.excerptSection.hidden = true;
    }

    el.answerBlock.hidden = false;
    el.status.hidden = true;
    el.results.hidden = false;
  }

  function errorKeyForStatus(status) {
    var table = MESSAGES[state.uiLanguage] || MESSAGES.en;
    return table.statusCodes[String(status)] || null;
  }

  function renderError(error) {
    state.error = error;
    state.answer = null;
    stopLoading();
    el.emptyState.hidden = true;
    el.answerBlock.hidden = true;
    el.citationsSection.hidden = true;
    el.excerptSection.hidden = true;
    el.citationList.textContent = "";
    el.answerText.textContent = "";
    el.excerptText.textContent = "";

    var key = error.key || (error.status ? errorKeyForStatus(error.status) : null);
    var message;
    if (error.kind === "network") {
      message = navigator.onLine === false ? t("offline") : t("networkError");
    } else if (key) {
      message = t(key);
    } else if (error.message) {
      message = error.message;
    } else {
      message = t("unexpectedError");
    }

    el.errorMessage.textContent = message;

    var details = [];
    if (error.status) {
      details.push(t("errorCode") + ": HTTP " + error.status);
    }
    if (error.serverMessage) {
      details.push(t("serverDetail") + ": " + error.serverMessage);
    }
    el.errorDetail.textContent = details.join(" · ");
    el.errorDetail.hidden = details.length === 0;
    el.retryButton.hidden = !(error.question && String(error.question).trim());
    el.errorPanel.hidden = false;

    state.retryQuestion = error.question || "";
  }

  /* ---------- API ---------- */

  function extractServerError(body) {
    if (body && typeof body === "object" && body.error && typeof body.error === "object") {
      var message = typeof body.error.message === "string" ? body.error.message : "";
      return message.trim();
    }
    return "";
  }

  function failure(status, serverMessage, question) {
    var apiError = new Error("request failed");
    apiError.isApiError = true;
    apiError.status = status;
    apiError.serverMessage = serverMessage || "";
    apiError.question = question;
    return apiError;
  }

  function submitQuestion(question) {
    var normalized = normalizeQuestion(question);
    if (normalized.length < MIN_QUESTION_LENGTH) {
      showFormError(t("validationShort"));
      el.questionInput.focus();
      return;
    }
    if (normalized.length > MAX_QUESTION_LENGTH) {
      showFormError(t("validationLong"));
      el.questionInput.focus();
      return;
    }

    clearFormError();
    window.clearInterval(state.elapsedTimer);
    if (state.requestController) {
      state.requestController.abort();
    }
    var controller = typeof AbortController === "function" ? new AbortController() : null;
    state.requestController = controller;

    setBusy(true);
    showLoading();
    scrollResultsIntoView();

    var payload = { question: normalized };
    var perspective = el.perspectiveSelect ? el.perspectiveSelect.value : "";
    if (perspective) {
      payload.user_perspective = perspective;
    }

    var options = {
      method: "POST",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json"
      },
      body: JSON.stringify(payload)
    };
    if (controller) {
      options.signal = controller.signal;
    }

    window
      .fetch("/v1/ask", options)
      .then(function (response) {
        return response.text().then(function (text) {
          var body = null;
          if (text) {
            try {
              body = JSON.parse(text);
            } catch (error) {
              body = null;
            }
          }
          if (response.ok) {
            if (!body || typeof body !== "object") {
              throw failure(response.status, "", normalized);
            }
            return body;
          }
          throw failure(response.status, extractServerError(body), normalized);
        });
      })
      .then(function (body) {
        state.requestController = null;
        setBusy(false);
        renderAnswer({
          question: normalized,
          answer: typeof body.answer === "string" ? body.answer : "",
          official_arabic_excerpt:
            typeof body.official_arabic_excerpt === "string" ? body.official_arabic_excerpt : "",
          citations: Array.isArray(body.citations) ? body.citations : [],
          confidence_score: body.confidence_score,
          language: body.language,
          latency_ms: body.latency_ms
        });
        focusResults();
        announce();
      })
      .catch(function (error) {
        state.requestController = null;
        setBusy(false);
        if (error && error.name === "AbortError") {
          return;
        }
        var failureInfo;
        if (error && error.isApiError) {
          failureInfo = {
            kind: "api",
            status: error.status,
            serverMessage: error.serverMessage,
            question: normalized
          };
        } else {
          failureInfo = { kind: "network", question: normalized };
        }
        renderError(failureInfo);
        focusResults();
        announce();
      });
  }

  function scrollResultsIntoView() {
    if (typeof el.results.scrollIntoView !== "function") {
      return;
    }
    try {
      el.results.scrollIntoView({ behavior: "auto", block: "start" });
    } catch (error) {
      el.results.scrollIntoView();
    }
  }

  function focusResults() {
    if (typeof el.results.focus !== "function") {
      return;
    }
    try {
      el.results.focus({ preventScroll: true });
    } catch (error) {
      el.results.focus();
    }
  }

  function announce() {
    /* The results region is a live region; re-asserting its role ensures
       screen readers announce the newly inserted answer or error. */
    el.results.setAttribute("aria-live", "polite");
  }

  /* ---------- Events ---------- */

  function handleSubmit(event) {
    event.preventDefault();
    if (state.loading) {
      return;
    }
    submitQuestion(el.questionInput.value);
  }

  function handleRetry() {
    if (state.loading || !state.retryQuestion) {
      return;
    }
    submitQuestion(state.retryQuestion);
  }

  function handleQuestionKeydown(event) {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      if (!state.loading) {
        if (typeof el.askForm.requestSubmit === "function") {
          el.askForm.requestSubmit();
        } else {
          submitQuestion(el.questionInput.value);
        }
      }
    }
  }

  function init() {
    el.askForm = $("askForm");
    el.questionInput = $("questionInput");
    el.perspectiveSelect = $("perspectiveSelect");
    el.charCount = $("charCount");
    el.submitButton = $("submitButton");
    el.formError = $("formError");
    el.results = $("results");
    el.emptyState = $("emptyState");
    el.status = $("status");
    el.statusText = $("statusText");
    el.elapsed = $("elapsed");
    el.errorPanel = $("errorPanel");
    el.errorMessage = $("errorMessage");
    el.errorDetail = $("errorDetail");
    el.retryButton = $("retryButton");
    el.answerBlock = $("answerBlock");
    el.questionEcho = $("questionEcho");
    el.answerText = $("answerText");
    el.metaLanguage = $("metaLanguage");
    el.metaLatency = $("metaLatency");
    el.metaConfidence = $("metaConfidence");
    el.citationsSection = $("citationsSection");
    el.citationList = $("citationList");
    el.excerptSection = $("excerptSection");
    el.excerptText = $("excerptText");

    if (!el.askForm || !el.questionInput || !el.submitButton) {
      return;
    }

    setUiLanguage(storedUiLanguage(), { persist: true });
    el.results.hidden = false;
    el.askForm.addEventListener("submit", handleSubmit);
    el.questionInput.addEventListener("input", updateCharCount);
    el.questionInput.addEventListener("keydown", handleQuestionKeydown);

    document.querySelectorAll(".lang-button").forEach(function (button) {
      button.addEventListener("click", function () {
        setUiLanguage(button.getAttribute("data-ui-lang"));
      });
    });

    el.errorPanel.addEventListener("click", function (event) {
      var target = event.target;
      if (target && target.closest && target.closest("[data-action='retry']")) {
        handleRetry();
      }
    });

    window.addEventListener("online", function () {
      if (state.error && state.error.kind === "network") {
        renderError(state.error);
      }
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
