(() => {
  const $ = id => document.getElementById(id);
  const views = [...document.querySelectorAll("nav [data-view]")];
  function showWorkspaceView() {
    if ($("private-history") && location.hash === "#private") {
      history.replaceState(history.state, "", "#combats-recents");
      if ($("private-history")) $("private-history").open = true;
    }
    if ($("view-pvp") && location.hash === "#publications") {
      history.replaceState(history.state, "", "#pvp");
    }
    const showRules = window.location.hash === "#regles-du-jeu";
    const hash = showRules ? "#documentation" : window.location.hash;
    const active = views.find(link => link.hash === hash) || views[0];
    for (const link of views) {
      $(link.getAttribute("aria-controls")).hidden = link !== active;
      if (link === active) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
    $("quick-rules").hidden = active.dataset.view === "documentation";
    if (showRules) {
      const rules = $("regles-du-jeu");
      rules.open = true;
      rules.scrollIntoView();
    }
  }
  window.addEventListener("hashchange", showWorkspaceView);
  showWorkspaceView();
  const tutorial = window.createWorkspaceTutorial?.(hash => {
    if (location.hash !== hash) history.pushState(history.state, "", hash);
    showWorkspaceView();
  });
  const terrain = ["........S", ".....M...", "..M....BB", "C.B.BM...", "MM..C..MM", "...MB.B.C", "BB....M..", "...M.....", "S........"];
  const carcasses = {"3,0":"carcass_left_a", "4,4":"carcass_center", "5,8":"carcass_left_b"};
  const actions = {MOVE_NORTH:"se déplace vers le nord", MOVE_SOUTH:"se déplace vers le sud", MOVE_EAST:"se déplace vers l’est", MOVE_WEST:"se déplace vers l’ouest", BITE:"mord", SHOVE:"bouscule", FEED:"se nourrit", REST:"se repose", END_TURN:"termine son tour"};
  const events = {match_started:"Début du combat", turn_started:"Début du tour", match_ended:"Fin du combat"};
  const describeWarning = warning => warning.startsWith("unreachable function: ") ? `Fonction non utilisée : ${warning.slice("unreachable function: ".length)}.` : warning;
  function describeTrainingError(data){if(!data.code?.startsWith("REWARD_"))return data.error||"Demande impossible.";const labels={REWARD_PARSE_LIMIT:"Le programme dépasse les limites autorisées",REWARD_PARSE_LEX:"Un caractère ou un nombre est invalide",REWARD_PARSE_SYNTAX:"La syntaxe du programme est invalide",REWARD_TYPE_ENTRYPOINT:"La fonction reward attendue est absente ou mal déclarée",REWARD_TYPE_CYCLE:"Les fonctions ne peuvent pas s’appeler récursivement",REWARD_TYPE_NAME:"Un nom est inconnu",REWARD_TYPE_CALL:"Une fonction ou ses arguments sont invalides",REWARD_TYPE_RETURN:"Une valeur de retour est absente ou invalide"};return `${labels[data.code]||"Une instruction ou un type est invalide"} à la ligne ${data.line}, colonne ${data.column}.`;}
  function describe(event) {
    const actor = event.actor ? `Raptor ${event.actor} ` : "";
    if (event.type !== "action_resolved") return events[event.type] || event.type;
    const action = actions[event.action] || event.action || "agit";
    const effects = (event.effects || []).filter(e => e.type === "damage_dealt").map(e => `${e.amount} dégât(s) à ${e.target}`);
    return `${actor}${action}${effects.length ? ` — ${effects.join(", ")}` : ""}`;
  }
  let replay = null, participants = {}, index = 0, timer = null, labels = [], csrf = null;
  const viewer = $("viewer");
  let replayOpener = null;
  $("close-replay").onclick = () => viewer.close();
  viewer.addEventListener("close", () => {
    pause();
    replayOpener?.focus();
    replayOpener = null;
  });
  const sessionReady = fetch("api/session").then(response => response.ok ? response.json() : {}).then(data => { csrf = data.csrf; });
  if ($("logout")) $("logout").onclick = async () => { await sessionReady; const response = await fetch("logout", {method:"POST", headers:{"X-CSRF-Token":csrf}}); if (response.ok) window.location.href="login"; };
  let botCatalog = {official: [], references: [], bots: [], pools: []};
  const recentMatchForm = $("match-form");
  const referenceControllers = JSON.parse(recentMatchForm.dataset.referenceControllers);
  const referenceName = id => referenceControllers.find(bot => bot.id === id)?.name || id;
  let recentMatchPending = false;
  const botInfo = id => botCatalog.references.find(bot => bot.id === id)
    || botCatalog.bots.find(bot => bot.id === id) || {id};
  let parentPool = null;
  let usingCheckpoint = false;
  let parentSelfPlay = false;
  function refreshPoolSelect(defaultValue) {
    const select = $("training-pool");
    if (!select) return;
    const value = defaultValue ?? select.value;
    const referenceNames = botCatalog.references.map(bot => bot.name).join(", ");
    const options = [new Option(referenceNames ? `Pool officiel · ${referenceNames}` : "Pool officiel", "official")];
    options.push(new Option("Self-play · contre ses propres checkpoints", "self-play"));
    if (usingCheckpoint) {
      options.push(new Option(
        parentSelfPlay ? "Self-play · run parent"
          : parentPool ? `${parentPool.name} · composition figée du run parent` : "Pool historique · run parent",
        "parent",
      ));
    }
    for (const pool of botCatalog.pools) {
      const current = pool.id === parentPool?.id ? " · composition actuelle" : "";
      options.push(new Option(`${pool.name}${current} · ${pool.members.length} bots`, pool.id));
    }
    select.replaceChildren(...options);
    select.value = options.some(option => option.value === value) ? value : "official";
    updateSelfPlayHelp();
  }

  function updateSelfPlayHelp() {
    const help = $("training-opponents-help");
    const mode = $("training-pool")?.value;
    if (help) help.hidden = mode !== "self-play" && !(mode === "parent" && parentSelfPlay);
  }
  $("training-pool")?.addEventListener("change", updateSelfPlayHelp);

  function showParentPool(pool, checkpoint, selfPlay = false) {
    parentPool = pool;
    usingCheckpoint = checkpoint;
    parentSelfPlay = selfPlay;
    refreshPoolSelect(checkpoint ? "parent" : "official");
  }

  async function botRequest(endpoint, payload) {
    await sessionReady;
    const response = await fetch(endpoint, payload === undefined ? {} : {
      method:"POST",
      headers:{"Content-Type":"application/json", ...(csrf ? {"X-CSRF-Token":csrf} : {})},
      body:JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      throw Object.assign(new Error(data.error || "Demande impossible."), {
        line:data.line, column:data.column,
      });
    }
    return data;
  }

  const botFeedback = $("training-bot-feedback");
  const botCode = $("training-bot-code");
  const botCodeEditor = createDslEditor(botCode);
  const botEditorStatus = $("training-bot-editor-status");
  let botDraftRevision = 0;
  botCode.addEventListener("input", () => {
    botDraftRevision++;
    botEditorStatus.textContent = "";
  });
  const defaultBot = `fn choose(s: Decision) -> ActionKind {
    if is_legal(s, FEED) { return FEED; }
    if is_legal(s, BITE) { return BITE; }
    if is_legal(s, MOVE_NORTH) { return MOVE_NORTH; }
    return END_TURN;
}`;

  function botButton(label, callback) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.onclick = callback;
    return button;
  }

  function withBotEditor(dialogId, statusId, item, onSave) {
    const dialog = $(dialogId);
    const form = dialog.querySelector("form");
    const status = $(statusId);
    const submit = form.querySelector('button[type="submit"]');
    status.textContent = "";
    form.elements.name.value = item?.name || "";
    form.querySelector("[data-close-editor]").onclick = () => dialog.close();
    form.onsubmit = async event => {
      event.preventDefault();
      submit.disabled = true;
      status.textContent = "";
      try {
        await onSave(form);
        dialog.close();
        await refreshBotWorkspace();
      } catch (error) {
        (dialog.open ? status : botFeedback).textContent = error.message;
      } finally {
        submit.disabled = false;
      }
    };
    dialog.showModal();
    return form;
  }

  function editBot(bot) {
    const base = "api/training-bots";
    const dialog = $("training-bot-editor");
    const verify = $("verify-training-bot-code");
    botDraftRevision++;
    let checking = false;
    const form = withBotEditor("training-bot-editor", "training-bot-editor-status", bot, async form => {
      const source = botCode.value;
      const revision = ++botDraftRevision;
      botCodeEditor.refresh();
      try {
        return await (bot ? botRequest(`${base}/${bot.id}/edit`, {source})
          : botRequest(base, {name:form.elements.name.value, source}));
      } catch (error) {
        if (revision === botDraftRevision && dialog.open) botCodeEditor.mark(error);
        throw error;
      }
    });
    form.elements.name.readOnly = Boolean(bot);
    botCode.value = bot?.source || defaultBot;
    botCodeEditor.refresh();
    verify.onclick = async () => {
      if (checking) return;
      const source = botCode.value;
      const revision = botDraftRevision;
      checking = true;
      botCodeEditor.refresh();
      botEditorStatus.textContent = "Vérification en cours…";
      try {
        const data = await botRequest(`${base}/validate`, {source});
        if (revision !== botDraftRevision || !dialog.open) return;
        botEditorStatus.textContent = ["Syntaxe et types validés.", ...data.warnings.map(describeWarning)]
          .join(" ");
      } catch (error) {
        if (revision !== botDraftRevision || !dialog.open) return;
        botCodeEditor.mark(error);
        botEditorStatus.textContent = error.message;
      } finally {
        checking = false;
      }
    };
  }

  function editPool(pool) {
    const base = "api/training-pools";
    const form = withBotEditor("training-pool-editor", "training-pool-editor-status", pool, form => {
      const members = new FormData(form).getAll("member");
      return pool?.id ? botRequest(`${base}/${pool.id}/edit`, {members})
        : botRequest(base, {name:form.elements.name.value, members});
    });
    form.elements.name.readOnly = Boolean(pool?.id);
    const fieldset = $("training-pool-members");
    const legend = fieldset.querySelector("legend");
    fieldset.replaceChildren(legend);
    const choices = [...botCatalog.references, ...botCatalog.bots];
    // Keep the existing draw order when the composition is edited.
    choices.sort((a, b) => {
      const position = id => (pool?.members.indexOf(id) ?? -1) + 1 || choices.length;
      return position(a.id) - position(b.id);
    });
    for (const bot of choices) {
      const label = document.createElement("label");
      const input = document.createElement("input");
      input.type = "checkbox";
      input.name = "member";
      input.value = bot.id;
      input.checked = Boolean(pool?.members.includes(bot.id));
      label.append(input, bot.name);
      fieldset.append(label);
    }
  }

  function botItemActions(item, base) {
    const rename = botButton("✎", () => withBotEditor(
      "training-item-rename", "training-item-rename-status", item,
      form => botRequest(`${base}/${item.id}/rename`, {name:form.elements.name.value}),
    ));
    rename.className = "icon-button";
    rename.setAttribute("aria-label", `Renommer ${item.name}`);
    const archive = botButton("Archiver", async () => {
      archive.disabled = true;
      try {
        await botRequest(`${base}/${item.id}/archive`, {});
        await refreshBotWorkspace();
        botFeedback.textContent = `${item.name} archivé.`;
      } catch (error) {
        botFeedback.textContent = error.message;
      } finally {
        archive.disabled = false;
      }
    });
    return [rename, archive];
  }

  function trialOpponentOptions() {
    const official = document.createElement("optgroup");
    official.label = "Bots de référence";
    official.append(...botCatalog.references.map(bot => new Option(bot.name, bot.id)));
    const programmed = document.createElement("optgroup");
    programmed.label = "Mes bots";
    programmed.append(...botCatalog.bots.map(bot => new Option(bot.name, bot.id)));
    return botCatalog.bots.length ? [official, programmed] : [official];
  }

  function refreshRecentOpponents() {
    for (const [index, side] of ["a", "b"].entries()) {
      const select = recentMatchForm.elements[side];
      const selected = select.value;
      select.replaceChildren(...trialOpponentOptions());
      if (Array.from(select.options).some(option => option.value === selected)) select.value = selected;
      else select.selectedIndex = index;
    }
    recentMatchForm.querySelector("button").disabled = recentMatchPending;
  }

  function botTrialForm(bot) {
    const form = document.createElement("form");
    form.setAttribute("aria-label", `Match d’essai de ${bot.name}`);
    const opponentLabel = document.createElement("label");
    const opponent = document.createElement("select");
    const seedLabel = document.createElement("label");
    const seed = document.createElement("input");
    const submit = document.createElement("button");
    opponent.append(...trialOpponentOptions());
    opponentLabel.append("Adversaire", opponent);
    seed.type = "number";
    seed.min = "0";
    seed.max = "4294967295";
    seed.value = "20";
    seed.required = true;
    seedLabel.append("Graine", seed);
    submit.textContent = "Jouer le match d’essai";
    form.append(opponentLabel, seedLabel, submit);
    form.onsubmit = async event => {
      event.preventDefault();
      submit.disabled = true;
      botFeedback.textContent = "Match d’essai en cours…";
      try {
        const trial = await botRequest(`api/training-bots/${bot.id}/trial`, {
          opponent:opponent.value, seed:Number(seed.value),
        });
        const match = await botRequest(`api/matches/${trial.id}`);
        showMatch(match, submit);
        botFeedback.textContent = botTrialSummary(trial);
        await refreshBotTrials();
        await refreshHistory();
      } catch (error) {
        botFeedback.textContent = error.message;
      } finally {
        submit.disabled = false;
      }
    };
    return form;
  }

  function botTrialSummary(trial, showVersions = false) {
    const versionLabel = version => showVersions && version ? ` (${version})` : "";
    const first = `${trial.bot_name}${versionLabel(trial.version_id)}`;
    const second = `${trial.opponent_name || trial.opponent}${versionLabel(trial.opponent_version_id)}`;
    const fallbacks = trial.opponent_version_id
      ? `${trial.fallbacks} replis A / ${trial.opponent_fallbacks} replis B`
      : `${trial.fallbacks} replis END_TURN`;
    return `${first} contre ${second} · ${fallbacks}`;
  }

  function frozenProgramButton(bot, feedback = botFeedback) {
    const button = botButton(`Version ${bot.version_id.slice(-8)}`, async () => {
      try {
        const version = await botRequest(`api/training-bots/${bot.bot_id || bot.id}/versions/${bot.version_id}`);
        const dialog = $("training-bot-version");
        dialog.querySelector("pre").textContent = version.source;
        dialog.querySelector("[data-version-summary]").textContent =
          `${bot.bot_name || bot.name || version.name} · ${version.version_id} · ${version.sha256}`;
        dialog.showModal();
      } catch (error) {
        feedback.textContent = error.message;
      }
    });
    return button;
  }

  function combatHistoryRow(id, result, participants, feedback) {
    const row = document.createElement("li");
    if (result.bot_id) {
      const trial = result;
      row.append(`${botTrialSummary(trial)} `, frozenProgramButton(trial, feedback));
      if (trial.opponent_version_id && trial.opponent_version_id !== trial.version_id) {
        row.append(frozenProgramButton({
          id:trial.opponent, name:trial.opponent_name, version_id:trial.opponent_version_id,
        }, feedback));
      }
    } else {
      const a = participants?.A?.name || "Raptor A";
      const b = participants?.B?.name || "Raptor B";
      row.append(`${a} contre ${b} · ${result.winner ?? "nul"} · ${result.reason} `);
    }
    row.append(replayButton(id));
    return row;
  }

  async function refreshBotTrials() {
    const trials = await botRequest("api/training-bot-trials");
    $("training-bot-trials").replaceChildren(...trials.map(trial => combatHistoryRow(trial.id, trial)));
    if (!trials.length) $("training-bot-trials").textContent = "Aucun match d’essai.";
  }

  async function refreshBotWorkspace() {
    botCatalog = await botRequest("api/training-bots");
    refreshPoolSelect();
    refreshRecentOpponents();
    $("training-bot-list").replaceChildren(...botCatalog.bots.map(bot => {
      const row = document.createElement("li");
      const heading = document.createElement("strong");
      heading.textContent = bot.name;
      row.append(heading, ...botItemActions(bot, "api/training-bots"),
        botButton("Modifier le code", () => editBot(bot)), frozenProgramButton(bot), botTrialForm(bot));
      return row;
    }));
    if (!botCatalog.bots.length) $("training-bot-list").textContent = "Aucun bot programmé.";
    const official = {name:"Pool officiel", members:botCatalog.references.map(bot => bot.id)};
    $("training-pool-list").replaceChildren(...[official, ...botCatalog.pools].map(pool => {
      const row = document.createElement("li");
      const heading = document.createElement("strong");
      heading.textContent = pool.name;
      const composition = document.createElement("p");
      const names = pool.members.map(id => botInfo(id).name || id);
      composition.textContent = `${names.join(", ")} · 1/${names.length} par bot`;
      row.append(heading, ...(pool.id ? botItemActions(pool, "api/training-pools") : []),
        botButton(pool.id ? "Modifier la composition" : "Utiliser comme modèle", () => {
          editPool(pool.id ? pool : {...pool, name:""});
        }), composition);
      return row;
    }));
    await refreshBotTrials();
  }

  $("add-training-bot").onclick = () => editBot();
  $("add-training-pool").onclick = () => editPool();
  $("close-training-bot-version").onclick = () => $("training-bot-version").close();
  refreshBotWorkspace().catch(error => { botFeedback.textContent = error.message; });

  const trainingLabels = {
    pending_dispatch:"En attente", queued:"En attente", compiling:"Préparation",
    running:"En cours", evaluating:"Évaluation en cours", completed:"Terminé",
    failed:"Échoué", cancelled:"Annulé",
  };
  const inProgress = run => ["pending_dispatch","queued","compiling","running","evaluating"].includes(run.status);
  const agentRows = new Map();
  let trainingRuns = [];
  let agentListRequest = 0;

  function updateAgentStatuses() {
    for (const [id, row] of agentRows) {
      const ownedRuns = trainingRuns.filter(run => run.agent_id === id);
      const run = ownedRuns.find(inProgress) || ownedRuns[0];
      row.training.textContent = run
        ? `Entraînement · ${trainingLabels[run.status]} · ${run.validated_units}/${run.units} unités`
        : "Entraînement · Jamais entraîné";
    }
  }

  function agentRow(agent) {
    const item = document.createElement("li");
    const header = document.createElement("div");
    const name = document.createElement("strong");
    const pencil = document.createElement("button");
    const training = document.createElement("span");
    const publication = document.createElement("span");
    const form = document.createElement("form");
    const label = document.createElement("label");
    const input = document.createElement("input");
    const save = document.createElement("button");
    const cancel = document.createElement("button");
    const feedback = document.createElement("span");
    header.className = "agent-row";
    pencil.type = cancel.type = "button";
    pencil.className = "icon-button";
    pencil.textContent = "✎";
    pencil.setAttribute("aria-expanded", "false");
    form.id = `rename-${agent.id}`;
    pencil.setAttribute("aria-controls", form.id);
    input.maxLength = 60;
    input.required = true;
    label.append("Nouveau nom", input);
    save.textContent = "Enregistrer";
    cancel.textContent = "Annuler";
    feedback.setAttribute("role", "status");
    form.hidden = true;
    header.append(name, pencil, training, publication);
    if (pvpUI) {
      const publish = document.createElement("button");
      publish.type = "button";
      publish.textContent = "Publier";
      publish.dataset.publishAgent = agent.id;
      publish.setAttribute("aria-haspopup", "dialog");
      publish.onclick = () => pvpUI.showPublication(agent.id);
      header.append(publish);
    }
    form.append(label, save, cancel, feedback);
    item.append(header, form);

    function showRename(open) {
      form.hidden = !open;
      pencil.setAttribute("aria-expanded", String(open));
      if (open) {
        input.value = name.textContent;
        feedback.textContent = "";
        input.focus();
      } else pencil.focus();
    }

    pencil.onclick = () => showRename(form.hidden);
    cancel.onclick = () => showRename(false);
    form.onsubmit = async event => {
      event.preventDefault();
      save.disabled = true;
      try {
        await sessionReady;
        const response = await fetch(`api/agents/${encodeURIComponent(agent.id)}/name`, {
          method:"POST", headers:{"Content-Type":"application/json", ...(csrf ? {"X-CSRF-Token":csrf} : {})},
          body:JSON.stringify({name:input.value}),
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || "Modification impossible.");
        showRename(false);
        await refreshAgents();
      } catch (error) {
        feedback.textContent = error.message || "Erreur de communication.";
      } finally {
        save.disabled = false;
      }
    };
    return {item, name, pencil, training, publication};
  }

  async function refreshAgents({loadTrainingSelection = true} = {}) {
    const version = ++agentListRequest;
    const response = await fetch("api/agents");
    if (!response.ok) throw new Error("Impossible de charger les agents.");
    const agents = await response.json();
    if (version !== agentListRequest) return;
    tutorial?.agentsLoaded(agents);
    for (const agent of [...agents].reverse()) {
      if (!agentRows.has(agent.id)) {
        const row = agentRow(agent);
        agentRows.set(agent.id, row);
        $("agents").prepend(row.item);
      }
      const row = agentRows.get(agent.id);
      row.name.textContent = agent.name;
      row.pencil.title = `Renommer ${agent.name}`;
      row.pencil.setAttribute("aria-label", row.pencil.title);
      row.publication.textContent = agent.published_unit == null
        ? "Non publié" : `Publié · unité ${agent.published_unit}`;
      if (agent.publication_status === "pending") row.publication.textContent += " · Publication en cours";
      if (agent.publication_status === "failed") row.publication.textContent += " · Échec de publication";
    }
    updateAgentStatuses();
    const select = $("training-agent");
    if (select) {
      const selected = select.value;
      if (select.options.length !== agents.length ||
          agents.some((agent, index) => select.options[index]?.value !== agent.id)) {
        select.replaceChildren(...agents.map(agent => new Option(agent.name, agent.id)));
        if (agents.some(agent => agent.id === selected)) select.value = selected;
      } else {
        for (const [index, agent] of agents.entries()) select.options[index].text = agent.name;
      }
      if (loadTrainingSelection && select.value !== selected) select.dispatchEvent(new Event("change"));
    }
  }

  const createAgentForm = $("agent-form");
  function showCreateAgent(open) {
    createAgentForm.hidden = !open;
    $("new-agent").setAttribute("aria-expanded", String(open));
    if (open) createAgentForm.elements.name.focus();
    else $("new-agent").focus();
  }
  $("new-agent").onclick = () => {
    showCreateAgent(createAgentForm.hidden);
    if (!createAgentForm.hidden) tutorial?.changed("new");
  };
  $("cancel-agent").onclick = () => showCreateAgent(false);
  createAgentForm.onsubmit = async event => {
    event.preventDefault();
    const submit = event.submitter;
    if (submit?.disabled) return;
    if (submit) submit.disabled = true;
    const tutorialCreation = tutorial?.capture("create");
    const createError = $("agent-create-error");
    createError.hidden = true;
    try {
      await sessionReady;
      const response = await fetch("api/agents", {
        method:"POST", headers:{"Content-Type":"application/json", ...(csrf ? {"X-CSRF-Token":csrf} : {})},
        body:JSON.stringify({name:createAgentForm.elements.name.value}),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Création impossible.");
      createAgentForm.reset();
      showCreateAgent(false);
      const prepared = await tutorial?.created(tutorialCreation, data.id, async stillCurrent => {
        await refreshAgents({loadTrainingSelection:false});
        if (stillCurrent()) await prepareTutorialStarter(data.id);
      });
      if (!prepared) await refreshAgents();
      $("message").textContent = "Agent créé.";
    } catch (error) {
      $("message").textContent = error.message || "Erreur de communication.";
      if (tutorial?.isCurrent(tutorialCreation)) {
        createError.textContent = $("message").textContent;
        createError.hidden = false;
      }
    } finally {
      if (submit) submit.disabled = false;
    }
  };
  let prepareTutorialStarter;
  async function workspaceRequest(endpoint, payload, key) {
      await sessionReady;
      const response = await fetch(endpoint, payload === undefined ? undefined : {
        method:"POST",
        headers:{"Content-Type":"application/json","X-CSRF-Token":csrf, ...(key ? {"Idempotency-Key":key} : {})},
        body:JSON.stringify(payload),
      });
      const data = await response.json();
      if (!response.ok) throw Object.assign(new Error(data.error || "Demande PvP indisponible."), {status:response.status});
      return data;
  }
  const pvpUI = window.createPvpUI?.({
    refreshAgents, refreshHistory, replayButton, request:workspaceRequest,
  });
  window.createArenaUI?.({request:workspaceRequest, matchRow:pvpUI.matchRow});
  refreshAgents().catch(error => {
    tutorial?.agentsUnavailable();
    $("message").textContent = error.message;
  });
  if ($("training-form")) {
    let requestKey = null;
    const privateMatchByCheckpoint = new Map();
    const privateStatuses = {
      pending: "En attente ou en cours",
      completed: "Terminé",
      failed: "Échoué",
    };
    const composer = $("guided-reward-dialog");
    const editor = $("reward-editor-dialog");
    const rewardCode = $("reward-code");
    const rewardCodeEditor = createDslEditor(rewardCode);
    const editorStatus = $("reward-editor-status");
    const verifyReward = $("verify-reward-code");
    const applyReward = $("apply-reward-code");
    const activeReward = $("training-form").elements.reward_source;
    const generationStatus = $("guided-reward-status");
    const generate = $("generate-reward");
    let generation = null;
    let rewardValidation = null;

    function openRewardEditor(source, message = "") {
      rewardCode.value = source;
      rewardCodeEditor.refresh();
      editorStatus.textContent = message;
      editor.showModal();
    }

    $("open-guided-reward").onclick = () => {
      generationStatus.textContent = "";
      if (tutorial?.active()) $("guided-reward-form").reset();
      composer.showModal();
      tutorial?.changed("open-composer");
    };
    $("open-reward-editor").onclick = () => openRewardEditor(activeReward.value);
    $("cancel-guided-reward").onclick = () => composer.close();
    $("cancel-reward-editor").onclick = () => editor.close();
    composer.addEventListener("close", () => generation?.abort());

    $("guided-reward-form").onsubmit = async event => {
      event.preventDefault();
      if (generate.disabled) return;
      const coefficients = Object.fromEntries(new FormData(event.currentTarget));
      const request = new AbortController();
      generation = request;
      generate.disabled = true;
      generationStatus.textContent = "Génération en cours…";
      try {
        await sessionReady;
        const response = await fetch("api/reward/guided", {
          method:"POST",
          headers:{"Content-Type":"application/json", ...(csrf ? {"X-CSRF-Token":csrf} : {})},
          body:JSON.stringify(coefficients),
          signal:request.signal,
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Récompense invalide.");
        if (!composer.open || request.signal.aborted) return;
        composer.close();
        openRewardEditor(data.source, data.warnings.length
          ? data.warnings.map(describeWarning).join(" ")
          : "Programme généré. Vous pouvez le modifier avant de l’appliquer.");
        tutorial?.changed("compose");
      } catch (error) {
        if (!request.signal.aborted) {
          generationStatus.textContent = error.message || "Erreur de communication.";
        }
      } finally {
        generation = null;
        generate.disabled = false;
      }
    };
    function resetRewardValidation() {
      rewardValidation?.abort();
      rewardValidation = null;
      verifyReward.disabled = applyReward.disabled = false;
    }

    editor.addEventListener("close", resetRewardValidation);
    rewardCode.addEventListener("input", () => {
      resetRewardValidation();
      editorStatus.textContent = "";
    });

    async function validateRewardDraft(apply) {
      if (rewardValidation) return;
      const source = rewardCode.value;
      if (!source.trim()) {
        editorStatus.textContent = "Le programme ne peut pas être vide.";
        return;
      }
      const validation = new AbortController();
      rewardValidation = validation;
      rewardCodeEditor.refresh();
      verifyReward.disabled = applyReward.disabled = true;
      editorStatus.textContent = "Vérification en cours…";
      try {
        await sessionReady;
        const response = await fetch("api/reward/validate", {
          method:"POST",
          headers:{"Content-Type":"application/json", ...(csrf ? {"X-CSRF-Token":csrf} : {})},
          body:JSON.stringify({source}),
          signal:validation.signal,
        });
        const data = await response.json();
        if (!editor.open || validation.signal.aborted) return;
        if (!response.ok) {
          rewardCodeEditor.mark(data);
          throw new Error(data.error || "Vérification impossible.");
        }
        const warnings = data.warnings.map(describeWarning).join(" ");
        if (apply) {
          activeReward.value = source;
          $("reward-status").textContent = ["Programme de récompense appliqué.", warnings]
            .filter(Boolean).join(" ");
          editor.close();
          tutorial?.changed("apply");
        } else {
          editorStatus.textContent = ["Syntaxe et types validés.", warnings].filter(Boolean).join(" ");
        }
      } catch (error) {
        if (!validation.signal.aborted) editorStatus.textContent = error.message || "Vérification impossible.";
      } finally {
        if (rewardValidation === validation) resetRewardValidation();
      }
    }

    verifyReward.onclick = () => validateRewardDraft(false);
    $("reward-editor-form").onsubmit = event => {
      event.preventDefault();
      validateRewardDraft(true);
    };
    async function refreshPrivate() {
      const response=await fetch("api/private-matches"); if(!response.ok) throw new Error("Matchs privés indisponibles.");
      const matches=await response.json(); $("private-list").replaceChildren(...matches.map(match=>{
        const key = `${match.run_id}:${match.unit}`;
        if (!match.snapshot_id && !privateMatchByCheckpoint.has(key)) privateMatchByCheckpoint.set(key, match);
        const row=document.createElement("li");row.append(document.createTextNode(`${match.agent_name || "Agent"} · unité ${match.unit} · VS · ${referenceName(match.opponent)} · ${privateStatuses[match.status] || "État inconnu"} `));
        if(match.status==="completed") row.append(replayButton(match.id));
        return row;
      }));
      if (!matches.length) $("private-list").textContent="Aucun match privé. Testez un checkpoint après un entraînement.";
    }
    $("refresh-private").onclick=()=>refreshPrivate().catch(error=>{$("message").textContent=error.message;});
    refreshPrivate().catch(error=>{$("message").textContent=error.message;});
    window.addEventListener("hashchange", () => {
      if (location.hash === "#private" || (location.hash === "#combats-recents" && $("private-history")?.open)) {
        $("refresh-private").click();
      }
      if (window.location.hash === "#publications") $("refresh-snapshots").click();
    });

    function checkpointMatchForm(runId, checkpoint) {
      const form = document.createElement("form");
      const opponentLabel = document.createElement("label");
      const opponent = document.createElement("select");
      const seedLabel = document.createElement("label");
      const seed = document.createElement("input");
      const submit = document.createElement("button");
      const status = document.createElement("p");
      const key = `${runId}:${checkpoint.unit}`;
      let matchKey, lastBody;
      opponentLabel.append("Adversaire", opponent);
      opponent.add(new Option("random-legal-v1", "random-legal-v1"));
      for (const bot of referenceControllers) {
        opponent.append(new Option(bot.name, bot.id));
      }
      seed.type = "number";
      seed.min = "0";
      seed.max = "2147483647";
      seed.value = "20";
      seed.required = true;
      seedLabel.append("Graine du match", seed);
      submit.textContent = "Tester ce checkpoint";
      submit.type = "submit";
      status.className = "checkpoint-test-status";
      status.setAttribute("role", "status");
      form.append(opponentLabel, seedLabel, submit, status);

      function showStatus(match) {
        submit.disabled = match.status === "pending";
        const messages = {
          pending: `Match contre ${referenceName(match.opponent)} en attente ou en cours…`,
          completed: `Match contre ${referenceName(match.opponent)} terminé.`,
          failed: `Le match contre ${referenceName(match.opponent)} a échoué. Tu peux réessayer.`,
        };
        status.replaceChildren(messages[match.status] || "État du match indisponible.");
        if (match.status === "completed") status.append(" ", replayButton(match.id));
      }

      async function follow(match) {
        if (!form.isConnected || privateMatchByCheckpoint.get(key)?.id !== match.id) return;
        try {
          const response = await fetch(`api/private-matches/${encodeURIComponent(match.id)}`);
          if (!response.ok) {
            if (response.status < 500) {
              privateMatchByCheckpoint.delete(key);
              submit.disabled = false;
              status.textContent = "Ce test n’est plus accessible. Tu peux lancer un nouveau match.";
              return;
            }
            throw new Error();
          }
          match = {...match, status:(await response.json()).status};
          if (!form.isConnected || privateMatchByCheckpoint.get(key)?.id !== match.id) return;
          privateMatchByCheckpoint.set(key, match);
          showStatus(match);
          if (match.status === "pending") setTimeout(() => follow(match), 1500);
          else refreshPrivate().catch(() => {});
        } catch {
          status.textContent = "Suivi momentanément indisponible. Nouvelle vérification en cours…";
          setTimeout(() => follow(match), 3000);
        }
      }

      const previous = privateMatchByCheckpoint.get(key);
      if (previous) {
        showStatus(previous);
        if (previous.status === "pending") setTimeout(() => follow(previous), 0);
      }
      form.onsubmit = async event => {
        event.preventDefault();
        if (submit.disabled) return;
        submit.disabled = true;
        status.textContent = "Envoi du test…";
        const opponentName = opponent.value;
        const body = JSON.stringify({
          run_id:runId, unit:checkpoint.unit, sha256:checkpoint.sha256,
          opponent:opponentName, seed:Number(seed.value),
        });
        if (!matchKey || lastBody !== body) matchKey = crypto.randomUUID();
        lastBody = body;
        try {
          await sessionReady;
          const response = await fetch("api/private-matches", {
            method:"POST",
            headers:{"Content-Type":"application/json","Idempotency-Key":matchKey,...(csrf ? {"X-CSRF-Token":csrf} : {})},
            body,
          });
          const result = await response.json();
          if (!response.ok) {
            if (response.status < 500) matchKey = null;
            throw new Error(result.error || "Match impossible.");
          }
          matchKey = null;
          const match = {...result, opponent:opponentName};
          privateMatchByCheckpoint.set(key, match);
          showStatus(match);
          refreshPrivate().catch(() => {});
          if (match.status === "pending") setTimeout(() => follow(match), 1500);
        } catch (error) {
          status.textContent = error.message || "Erreur de communication.";
          submit.disabled = false;
        }
      };
      return form;
    }
    function publicationPanel(runId, unit) {
      const panel = document.createElement("details");
      const summary = document.createElement("summary");
      const detail = document.createElement("p");
      const action = document.createElement("button");
      const endpoint = `api/training/${encodeURIComponent(runId)}/checkpoints/${unit}`;
      summary.textContent = "Évaluation de publication";
      detail.setAttribute("role", "status");
      action.type = "button";
      action.hidden = true;
      panel.append(summary, detail, action);
      let poll;
      async function refresh() {
        clearTimeout(poll);
        const response = await fetch(`${endpoint}/publication-evaluation`);
        if (!response.ok) throw new Error("État de publication indisponible.");
        const data = await response.json();
        action.hidden = true;
        if (data.status === "not_evaluated") {
          detail.textContent = data.reason || "Ce checkpoint peut passer l’évaluation de publication.";
          if (data.can_request) {
            action.hidden = false;
            action.textContent = "Demander l’évaluation";
          }
        } else if (data.status === "pending") {
          detail.textContent = "Évaluation en attente ou en cours.";
          if (panel.open && panel.isConnected) poll = setTimeout(refreshStatus, 3000);
        } else if (data.status === "failed") {
          detail.textContent = "Évaluation échouée après trois tentatives. Le checkpoint reste utilisable en privé.";
        } else if (data.report?.gate?.status === "eligible") {
          const status = data.snapshot?.status;
          detail.textContent = {
            pending:"Évaluation réussie. Export en attente ou en cours.",
            completed:"Évaluation réussie. La version exportée est disponible dans Publications.",
            failed:"Évaluation réussie. L’export a échoué. Le checkpoint reste utilisable en privé.",
          }[status] || "Cette ancienne évaluation a réussi. Aucune version n’a été exportée.";
          if (status === "pending" && panel.open && panel.isConnected) poll = setTimeout(refreshStatus, 3000);
          if (status === "completed" || status === "failed") refreshSnapshots().catch(() => {});
        } else {
          detail.textContent = "Le checkpoint ne satisfait pas les critères de publication. Il reste utilisable en privé.";
        }
      }
      function refreshStatus() {
        if (panel.open && panel.isConnected) refresh().catch(error => { detail.textContent = error.message; });
      }
      panel.ontoggle = () => {
        clearTimeout(poll);
        if (panel.open) {
          action.hidden = true;
          detail.textContent = "Vérification en cours…";
          refreshStatus();
        }
      };
      action.onclick = async () => {
        if (action.disabled) return;
        action.disabled = true;
        try {
          await sessionReady;
          const result = await fetch(`${endpoint}/publication-evaluation`, {
            method:"POST", headers:csrf ? {"X-CSRF-Token":csrf} : {},
          });
          const body = await result.json();
          if (!result.ok) throw new Error(body.error || "Évaluation impossible.");
          await refresh();
        } catch (error) {
          detail.textContent = error.message || "Erreur de communication.";
        } finally {
          action.disabled = false;
        }
      };
      return panel;
    }
    async function refreshOfficial(){const response=await fetch("api/official-confrontations");if(!response.ok)throw new Error("Confrontations indisponibles.");const matches=await response.json();$("official-list").replaceChildren(...matches.map(match=>{const row=document.createElement("li"),status={pending:"en attente",completed:"terminée",failed:"échec"};row.append(document.createTextNode(`${referenceName(match.opponent)} · seed ${match.seed} · ${status[match.status]||"état inconnu"}${match.status==="completed"?` · score ${match.score}–${match.opponent_score} · ${match.wins} victoires / ${match.draws} nuls / ${match.losses} défaites`:""} `));match.rounds.forEach((id,index)=>row.append(replayButton(id,`Replay manche ${index+1}`)));return row;}));if(!matches.length)$("official-list").textContent="Aucune confrontation officielle.";}
    $("refresh-official").onclick=()=>refreshOfficial().catch(error=>{$("message").textContent=error.message;});
    refreshOfficial().catch(error=>{$("message").textContent=error.message;});
    async function refreshSnapshots() {
      const response=await fetch("api/snapshots");if(!response.ok)throw new Error("Publications indisponibles.");
      const snapshots=await response.json();$("snapshot-list").replaceChildren(...snapshots.map(snapshot=>{
        const row=document.createElement("li"),labels={pending:"publication en attente",completed:"snapshot publié",failed:"publication échouée"};row.append(document.createTextNode(`Unité ${snapshot.unit} · ${labels[snapshot.status]||"statut inconnu"} · ${snapshot.snapshot_id}`));
        if(snapshot.status==="completed"){
          const form=document.createElement("form"),label=document.createElement("label"),opponent=document.createElement("select"),seed=document.createElement("input"),button=document.createElement("button");let key=null;
          label.textContent="Adversaire ";opponent.append(new Option("random-legal-v1", "random-legal-v1"));for(const bot of referenceControllers)opponent.append(new Option(bot.name,bot.id));label.append(opponent);seed.type="number";seed.min="0";seed.max="2147483647";seed.value="20";seed.setAttribute("aria-label","Seed du match privé publié");button.textContent="Tester le snapshot publié";form.append(label,seed,button);
          form.onsubmit=async event=>{event.preventDefault();await sessionReady;button.disabled=true;if(!key)key=crypto.randomUUID();try{const response=await fetch("api/published-private-matches",{method:"POST",headers:{"Content-Type":"application/json","Idempotency-Key":key,...(csrf?{"X-CSRF-Token":csrf}:{})},body:JSON.stringify({snapshot_id:snapshot.snapshot_id,opponent:opponent.value,seed:Number(seed.value)})});const result=await response.json();if(!response.ok){if(response.status<500)key=null;throw new Error(result.error||"Match impossible.");}key=null;$("message").textContent="Match privé diagnostique en attente du worker.";await refreshPrivate();}catch(error){$("message").textContent=error.message||"Erreur de communication.";}finally{button.disabled=false;}};row.append(form);
          const officialForm=document.createElement("form"),officialLabel=document.createElement("label"),officialOpponent=document.createElement("select"),officialSeed=document.createElement("input"),officialButton=document.createElement("button");let officialKey=null;officialLabel.textContent="Bot officiel ";for(const bot of referenceControllers)officialOpponent.append(new Option(bot.name,bot.id));officialLabel.append(officialOpponent);officialSeed.type="number";officialSeed.min="0";officialSeed.max="2147483647";officialSeed.value="20";officialSeed.setAttribute("aria-label","Seed de la confrontation officielle");officialButton.textContent="Lancer un aller-retour";officialForm.append(officialLabel,officialSeed,officialButton);officialForm.onsubmit=async event=>{event.preventDefault();await sessionReady;officialButton.disabled=true;if(!officialKey)officialKey=crypto.randomUUID();try{const response=await fetch("api/official-confrontations",{method:"POST",headers:{"Content-Type":"application/json","Idempotency-Key":officialKey,...(csrf?{"X-CSRF-Token":csrf}:{})},body:JSON.stringify({snapshot_id:snapshot.snapshot_id,opponent:officialOpponent.value,seed:Number(officialSeed.value)})});const result=await response.json();if(!response.ok){if(response.status<500)officialKey=null;throw new Error(result.error||"Confrontation impossible.");}officialKey=null;$("message").textContent="Confrontation en attente du worker.";await refreshOfficial();}catch(error){$("message").textContent=error.message||"Erreur de communication.";}finally{officialButton.disabled=false;}};row.append(officialForm);
        }return row;
      }));
      if(!snapshots.length)$("snapshot-list").textContent="Aucune publication.";
    }
    $("refresh-snapshots").onclick=()=>refreshSnapshots().catch(error=>{$("message").textContent=error.message;});
    refreshSnapshots().catch(error=>{$("message").textContent=error.message;});
    async function refreshBudget(){try{const response=await fetch("api/training-budget");if(!response.ok)throw new Error();const budget=await response.json();$("training-budget").textContent=`Budget du ${budget.day} (${budget.timezone}) : ${budget.remaining_units} unités disponibles sur ${budget.limit_units} ; ${budget.reserved_units} réservées, ${budget.consumed_units} facturées après clôture.`;}catch(error){$("training-budget").textContent="Budget temporairement indisponible.";}}
    function checkpointDetails(title, ...content) {
      const section = document.createElement("details");
      const summary = document.createElement("summary");
      summary.textContent = title;
      section.append(summary, ...content);
      return section;
    }

    function checkpointResults(evaluation, status) {
      const section = document.createElement("div");
      const notice = document.createElement("p");
      if (!evaluation?.scores) {
        notice.textContent = status;
        section.append(notice);
        return section;
      }
      notice.textContent = evaluation.suite === "player-reference-v1"
        ? "200 matchs · 50 par adversaire · actions de l’agent échantillonnées. Une victoire vaut 1 point, un nul ½ et une défaite 0."
        : "Diagnostic historique. Une victoire vaut 1 point, un nul ½ point et une défaite 0.";
      const list = document.createElement("ul");
      for (const [bot, score] of Object.entries(evaluation.scores)) {
        const item = document.createElement("li");
        const result = evaluation.opponents?.[bot];
        const counts = result ? ` · ${result.wins} victoires / ${result.draws} nuls / ${result.losses} défaites` : "";
        item.textContent = `${referenceName(bot)} · score ${Number(score).toFixed(3)}${counts}`;
        list.append(item);
      }
      section.append(notice, list);
      return section;
    }

    const trainingForm = $("training-form");
    const agentSelect = $("training-agent");
    const checkpointSelect = $("training-checkpoint");
    const historySelect = $("training-history-select");
    const fields = ["learning_rate","gamma","entropy_coef","gae_lambda","clip_range","batch_size"];
    const starterSettings = Object.fromEntries([...fields, "reward_source", "seed"]
      .map(name => [name, trainingForm.elements[name].value]));
    const checkpointsByKey = new Map();
    const checkpointKey = (runId, unit) => `${runId}:${unit}`;
    const runLabel = run => `${run.agent_name || "Agent"} · ${run.date} · unité ${run.last_unit} · ${run.run_id.slice(-6)}`;
    let catalogRequest = 0, selectionRequest = 0, checkpointReady = true;
    let activeSignature, selectedHistory, refreshPending, lastRequestBody;

    async function selectCheckpoint() {
      const version = ++selectionRequest;
      const checkpoint = checkpointsByKey.get(checkpointSelect.value);
      const seed = trainingForm.elements.seed;
      seed.readOnly = Boolean(checkpoint);
      checkpointReady = !checkpoint;
      if (!checkpoint) {
        showParentPool(null, false);
        for (const [field, value] of Object.entries(starterSettings)) trainingForm.elements[field].value = value;
        $("reward-status").textContent = "";
        return;
      }
      $("training-feedback").textContent = "Chargement des paramètres du checkpoint…";
      try {
        const response = await fetch(`api/training/${encodeURIComponent(checkpoint.runId)}`);
        if (!response.ok) throw new Error("Paramètres du checkpoint indisponibles.");
        const detail = await response.json();
        if (version !== selectionRequest) return;
        if (!detail.effective_config) throw new Error("Paramètres d’origine indisponibles pour ce checkpoint.");
        showParentPool(detail.effective_config.opponent_pool, true, detail.effective_config.self_play);
        for (const field of fields) trainingForm.elements[field].value = detail.effective_config.ppo[field];
        trainingForm.elements.reward_source.value = detail.effective_config.reward_source;
        seed.value = detail.seed;
        $("reward-status").textContent = "";
        checkpointReady = true;
        $("training-feedback").textContent = `Reprise depuis l’unité ${checkpoint.unit}. La graine vient de l’entraînement d’origine.`;
      } catch (error) {
        if (version === selectionRequest) $("training-feedback").textContent = error.message;
      }
    }

    async function loadCatalog(agentId, desired = "", preserve = false) {
      const version = ++catalogRequest;
      if (!preserve) ++selectionRequest;
      checkpointSelect.disabled = true;
      try {
        const response = agentId && await fetch(`api/agents/${encodeURIComponent(agentId)}/checkpoints`);
        if (response && !response.ok) throw new Error("Impossible de charger les checkpoints.");
        const groups = response ? await response.json() : [];
        if (version !== catalogRequest) return;
        const keep = checkpointSelect.value;
        const options = [new Option("Starter · unité 0", "")];
        checkpointsByKey.clear();
        for (const group of groups) {
          const label = document.createElement("optgroup");
          label.label = `Entraînement du ${group.date} · ${group.run_id.slice(-6)}`;
          for (const checkpoint of [...group.checkpoints].reverse()) {
            const key = checkpointKey(group.run_id, checkpoint.unit);
            checkpointsByKey.set(key, {...checkpoint, runId:group.run_id});
            label.append(new Option(`Unité ${checkpoint.unit}`, key));
          }
          options.push(label);
        }
        checkpointSelect.replaceChildren(...options);
        const selected = desired && checkpointsByKey.has(desired) ? desired : "";
        checkpointSelect.value = selected;
        if (!preserve || keep !== selected || !checkpointReady) await selectCheckpoint();
        if (desired && !selected) $("training-feedback").textContent = "Ce checkpoint n’est plus disponible.";
        return true;
      } catch (error) {
        if (version === catalogRequest) {
          checkpointReady = false;
          $("training-feedback").textContent = error.message;
        }
      } finally {
        if (version === catalogRequest) checkpointSelect.disabled = false;
      }
    }
    agentSelect.onchange = () => {
      $("training-feedback").textContent = "";
      loadCatalog(agentSelect.value);
    };
    checkpointSelect.onchange = selectCheckpoint;
    prepareTutorialStarter = async agentId => {
      if (![...agentSelect.options].some(option => option.value === agentId)) {
        throw new Error("Impossible de retrouver l’agent créé. Réessaie.");
      }
      agentSelect.value = agentId;
      trainingForm.elements.units.value = trainingForm.elements.units.defaultValue;
      if (!await loadCatalog(agentId)) throw new Error("Les paramètres de départ sont indisponibles. Réessaie.");
    };

    async function useCheckpoint(run, unit) {
      agentSelect.value = run.agent_id;
      await loadCatalog(run.agent_id, checkpointKey(run.run_id, unit));
      $("training-section").scrollIntoView({block:"start"});
      checkpointSelect.focus();
    }

    function addSummary(container, name, value) {
      const term = document.createElement("dt");
      const description = document.createElement("dd");
      term.textContent = name;
      description.textContent = value;
      container.append(term, description);
    }

    function savedSettings(detail) {
      const content = document.createElement("div");
      const parameters = document.createElement("dl");
      addSummary(parameters, "Graine", detail.seed);
      const config = detail.effective_config;
      if (config) {
        const labels = ["Taux d’apprentissage","Gamma","Entropie","GAE lambda","Clip range","Batch"];
        fields.forEach((field, index) => addSummary(parameters, labels[index], config.ppo[field]));
        const pool = config.opponent_pool;
        if (config.self_play) addSummary(parameters, "Adversaires d’entraînement", "Self-play · dernier checkpoint validé");
        else addSummary(parameters, "Pool figé", pool
          ? `${pool.name} · 1/${pool.members.length} par bot` : "Pool historique (bots scriptés)");
        if (pool) {
          for (const member of pool.members) {
            addSummary(parameters, member.name || member.id,
              member.version_id ? member.language : "Bot officiel");
            if (member.version_id) parameters.lastChild.append(" ", frozenProgramButton(member));
          }
          const current = pool.id === botCatalog.reference_pool_id
            ? {members:botCatalog.references.map(bot => bot.id)}
            : botCatalog.pools.find(item => item.id === pool.id);
          if (current) {
            const currentMembers = current.members.map(botInfo);
            const same = currentMembers.length === pool.members.length && currentMembers.every(
              (bot, i) => bot.id === pool.members[i].id && bot.version_id === pool.members[i].version_id,
            );
            if (!same) addSummary(parameters, "Composition actuelle",
              currentMembers.map(bot => `${bot.name || bot.id}${bot.version_id ? ` · ${bot.version_id.slice(-8)}` : ""}`).join(", "));
          } else {
            addSummary(parameters, "Pool actuel", "Archivé ou indisponible");
          }
        }
        const code = document.createElement("pre");
        code.textContent = config.reward_source;
        content.append(parameters, checkpointDetails("Programme de récompense", code));
      } else {
        content.append(parameters, "Paramètres d’origine indisponibles.");
      }
      return content;
    }

    function allUnitsPanel(run, detail) {
      const list = document.createElement("ul");
      const panel = checkpointDetails("Toutes les unités", list);
      list.className = "checkpoint-list";
      let loaded = false;
      panel.ontoggle = async () => {
        if (!panel.open || loaded) return;
        loaded = true;
        list.textContent = "Chargement des unités…";
        try {
          const endpoint = `api/training/${encodeURIComponent(run.run_id)}`;
          const [response, reports] = await Promise.all([
            fetch(`${endpoint}/checkpoints?all=1`),
            fetch(`${endpoint}/checkpoint-evaluations`),
          ]);
          if (!response.ok) throw new Error("Checkpoints indisponibles.");
          const values = await response.json();
          const byUnit = new Map((reports.ok ? await reports.json() : [])
            .map(report => [report.unit, report.evaluation]));
          if (detail.last_evaluation?.evaluation) {
            byUnit.set(detail.last_unit, detail.last_evaluation.evaluation);
          }
          const labels = {
            not_evaluated:"Non évalué", evaluation_pending:"Évaluation en attente",
            evaluated:"Évalué", evaluation_failed:"Évaluation échouée",
          };
          list.replaceChildren(...[...values].reverse().map(value => {
            const row = document.createElement("li");
            const heading = document.createElement("h5");
            const digest = document.createElement("code");
            const status = labels[value.evaluation_status] || "Résultats indisponibles.";
            row.className = "checkpoint";
            heading.textContent = `Unité ${value.unit} · ${status}${value.unit === detail.best_unit ? " · Meilleure" : ""}`;
            digest.textContent = value.sha256;
            const technical = checkpointDetails("Détails techniques", digest);
            if (value.training_metrics) {
              const metrics = document.createElement("p");
              const m = value.training_metrics;
              metrics.textContent = `${m.learner_transitions} transitions · ${m.engine_actions} actions · ${m.epochs} époques · ${m.optimizer_steps} mises à jour`;
              technical.append(metrics);
            }
            for (const [id, counts] of Object.entries(value.opponent_diagnostics || {})) {
              const metrics = document.createElement("p");
              const bot = detail.effective_config?.opponent_pool?.members.find(member => member.id === id);
              const selfPlayUnit = /^self-play-unit-(\d+)$/.exec(id)?.[1];
              metrics.textContent = selfPlayUnit === undefined
                ? `${bot?.name || id} · ${counts.episodes} épisodes démarrés · ${counts.fallbacks} replis END_TURN`
                : `Self-play · unité adverse ${selfPlayUnit} · ${counts.episodes} épisodes démarrés`;
              technical.append(metrics);
            }
            row.append(heading, checkpointDetails("Résultats contre les bots", checkpointResults(
              byUnit.get(value.unit), status,
            )), technical, checkpointDetails("Match privé", checkpointMatchForm(run.run_id, value)));
            if (value.unit > 0) {
              const reuse = document.createElement("button");
              reuse.type = "button";
              reuse.textContent = "Reprendre ce checkpoint";
              reuse.onclick = () => useCheckpoint(run, value.unit);
              if (value.evaluation_status !== "not_evaluated") {
                if (!pvpUI) row.append(publicationPanel(run.run_id, value.unit));
              }
              row.append(reuse);
            }
            return row;
          }));
          if (!values.length) list.textContent = "Aucun checkpoint disponible.";
        } catch (error) {
          loaded = false;
          list.textContent = error.message;
        }
      };
      return panel;
    }

    async function renderHistory() {
      const id = historySelect.value;
      const target = $("training-history-card");
      const run = trainingRuns.find(item => item.run_id === id);
      if (id === selectedHistory) {
        const title = target.querySelector("h4");
        if (title && run) title.textContent = runLabel(run);
        return;
      }
      selectedHistory = id;
      target.replaceChildren();
      if (!run) return;
      target.textContent = "Chargement de l’entraînement…";
      try {
        const response = await fetch(`api/training/${encodeURIComponent(id)}`);
        if (!response.ok) throw new Error("Détails indisponibles.");
        const detail = await response.json();
        if (selectedHistory !== id) return;
        const card = document.createElement("article");
        card.className = "training-run";
        const title = document.createElement("h4");
        title.textContent = runLabel(trainingRuns.find(item => item.run_id === id) || run);
        const summary = document.createElement("dl");
        summary.className = "run-summary";
        addSummary(summary, "Statut", trainingLabels[detail.status]);
        addSummary(summary, "Départ", `Unité ${detail.start_unit}`);
        addSummary(summary, "Dernière unité", detail.validated_units ? detail.last_unit : "Aucune unité validée");
        addSummary(summary, "Meilleure unité", detail.best_unit ?? "Aucune unité évaluée");
        addSummary(summary, "Progression", `${detail.validated_units}/${detail.units} unités`);
        const result = detail.last_evaluation;
        const status = result?.status === "pending" ? "Évaluation en attente."
          : result?.status === "failed" || detail.failure_code === "EVALUATION_FAILED"
            ? "Évaluation échouée." : "Aucun résultat pour la dernière unité.";
        card.append(title, summary, checkpointDetails("Paramètres utilisés", savedSettings(detail)),
          checkpointDetails("Résultats du dernier checkpoint", checkpointResults(result?.evaluation, status)),
          allUnitsPanel(run, detail));
        if (detail.failure_code) addRunNotice(card, detail);
        target.replaceChildren(card);
      } catch (error) {
        if (selectedHistory === id) {
          target.textContent = error.message;
          selectedHistory = undefined;
        }
      }
    }
    historySelect.onchange = renderHistory;

    function addRunNotice(container, run) {
      const notice = document.createElement("p");
      if (run.failure_code.startsWith("DECISION_RUNTIME_BOT:")) {
        const [, version, cause] = run.failure_code.split(":");
        notice.textContent = `Le bot version ${version} a interrompu l’entraînement (${cause}). L’unité interrompue n’a pas été facturée.`;
        container.append(notice);
        return;
      }
      notice.textContent = {
        EVALUATION_FAILED:"Le diagnostic final a échoué. Les unités entraînées restent disponibles.",
        TECHNICAL_FAILURE:"L’entraînement s’est arrêté après plusieurs erreurs techniques.",
        PROVENANCE_INVALID:"Les versions du moteur ou de l’environnement ont changé. Les unités non terminées ne sont pas facturées.",
      }[run.failure_code] || `L’entraînement s’est arrêté (${run.failure_code}).`;
      container.append(notice);
    }

    async function updateTraining() {
      await refreshBudget();
      const response = await fetch("api/training");
      if (!response.ok) throw new Error("Suivi indisponible.");
      const previousRuns = trainingRuns;
      trainingRuns = await response.json();
      updateAgentStatuses();
      const running = trainingRuns.filter(inProgress);
      const signature = JSON.stringify(running);
      if (signature !== activeSignature) {
        activeSignature = signature;
        $("training-list").replaceChildren(...running.map(run => {
          const row = document.createElement("li");
          const text = document.createElement("p");
          const cancel = document.createElement("button");
          row.className = "training-run";
          text.textContent = `${run.agent_name || "Agent"} · ${trainingLabels[run.status]} · ${run.validated_units}/${run.units} unités`;
          row.append(text);
          if (run.heartbeat_at) {
            const activity = document.createElement("p");
            activity.textContent = `Dernière activité du worker · ${new Date(run.heartbeat_at).toLocaleString()}`;
            row.append(activity);
          }
          if (run.reconciliation_pending) row.append("Une unité enregistrée attend sa régularisation. Le budget reste réservé.");
          cancel.type = "button";
          cancel.textContent = "Annuler";
          cancel.onclick = async () => {
            cancel.disabled = true;
            try {
              await sessionReady;
              const result = await fetch(`api/training/${encodeURIComponent(run.run_id)}/cancel`, {
                method:"POST", headers:csrf ? {"X-CSRF-Token":csrf} : {},
              });
              if (!result.ok) throw new Error("Annulation impossible pour cet état.");
              await refreshTraining();
            } catch (error) {
              $("training-feedback").textContent = error.message;
            } finally {
              cancel.disabled = false;
            }
          };
          if (run.can_cancel) row.append(cancel);
          return row;
        }));
        if (!running.length) $("training-list").textContent = "Aucun entraînement en cours.";
      }
      const history = trainingRuns.filter(run => !inProgress(run));
      $("training-history-label").hidden = !history.length;
      $("training-history-empty").hidden = !!history.length;
      const previous = historySelect.value;
      const labels = history.map(run => `${runLabel(run)} · ${trainingLabels[run.status]}`);
      if (historySelect.options.length !== history.length
          || history.some((run, i) => historySelect.options[i].value !== run.run_id
            || historySelect.options[i].text !== labels[i])) {
        historySelect.replaceChildren(...history.map((run, i) => new Option(labels[i], run.run_id)));
        if (history.some(run => run.run_id === previous)) historySelect.value = previous;
      }
      await renderHistory();
      const arrived = history.some(run => run.agent_id === agentSelect.value && run.resume_ready &&
        previousRuns.some(previousRun => previousRun.run_id === run.run_id && !previousRun.resume_ready));
      if (arrived) await loadCatalog(agentSelect.value, checkpointSelect.value, true);
    }

    function refreshTraining() {
      refreshPending ??= updateTraining().finally(() => { refreshPending = null; });
      return refreshPending;
    }
    $("refresh-training").onclick = () => {
      refreshTraining().catch(error => { $("training-feedback").textContent = error.message; });
      refreshAgents().catch(error => { $("message").textContent = error.message; });
    };
    trainingForm.addEventListener("submit", async event => {
      event.preventDefault();
      const submit = $("submit-training");
      const feedback = $("training-feedback");
      if (submit.disabled || checkpointSelect.disabled || !checkpointReady) return;
      const form = new FormData(trainingForm);
      const checkpoint = checkpointsByKey.get(form.get("checkpoint"));
      const payload = {
        seed:Number(form.get("seed")), units:Number(form.get("units")),
        pool_selection:form.get("pool_selection"),
        player_config:{
          reward_source:form.get("reward_source"),
          ppo:Object.fromEntries(fields.map(name => [name, Number(form.get(name))])),
        },
      };
      if (checkpoint) Object.assign(payload, {
        parent_run_id:checkpoint.runId, parent_unit:checkpoint.unit, parent_sha256:checkpoint.sha256,
      });
      const body = JSON.stringify(payload);
      if (!requestKey || lastRequestBody !== body) requestKey = crypto.randomUUID();
      lastRequestBody = body;
      submit.disabled = true;
      try {
        await sessionReady;
        const response = await fetch(`api/agents/${encodeURIComponent(form.get("agent"))}/training`, {
          method:"POST",
          headers:{"Content-Type":"application/json","Idempotency-Key":requestKey,...(csrf ? {"X-CSRF-Token":csrf} : {})},
          body,
        });
        const data = await response.json();
        if (!response.ok) {
          if (response.status < 500) requestKey = null;
          throw new Error(describeTrainingError(data));
        }
        requestKey = null;
        const state = data.status === "cancelled" ? "La demande a été annulée." : "Entraînement en attente.";
        feedback.textContent = data.warnings?.length
          ? `${state} Avertissements : ${data.warnings.map(describeWarning).join(" ")}` : state;
        await refreshTraining();
      } catch (error) {
        feedback.textContent = error.message || "Erreur de communication.";
      } finally {
        submit.disabled = false;
      }
    });
    refreshTraining().catch(error => { $("training-feedback").textContent = error.message; });
    window.setInterval(() => {
      if (document.hidden || $("view-agents").hidden) return;
      refreshTraining().catch(() => {});
      refreshAgents().catch(() => {});
    }, 5000);
  }
  function eventLabels(recordedEvents) {
    const counts = new Map();
    return recordedEvents.map(event => {
      if (event.type !== "action_resolved") return `Manche ${event.round}`;
      const number = (counts.get(event.round) || 0) + 1;
      counts.set(event.round, number);
      return `Manche ${event.round} · Action ${number}`;
    });
  }
  function pause() { if (timer !== null) clearInterval(timer); timer = null; $("play").textContent = "Lecture"; }
  function render() {
    const event = replay.events[index], state = event.state;
    $("board").replaceChildren();
    terrain.forEach((row, y) => [...row].forEach((tile, x) => {
      const cell = document.createElement("div"); cell.className = "cell";
      const carcass = carcasses[`${y},${x}`];
      if (tile === "M") { cell.classList.add("wall"); cell.textContent = "■"; }
      if (tile === "B") { cell.classList.add("mud"); cell.textContent = "≈"; }
      if (carcass && state.carcasses[carcass].status !== "unavailable") { cell.classList.add("carcass"); cell.textContent = "◈"; }
      for (const actor of ["A", "B"]) if (state.raptors[actor].position[0] === y && state.raptors[actor].position[1] === x) { cell.classList.add(`raptor-${actor.toLowerCase()}`); cell.textContent = actor; }
      $("board").append(cell);
    }));
    $("stats").replaceChildren(...["A", "B"].map(a => {
      const r=state.raptors[a], card=document.createElement("section");
      card.className=`stat-card stat-${a.toLowerCase()}`;
      const title=document.createElement("h3"); title.textContent=`Raptor ${a}`; card.append(title);
      const identity = participants[a];
      const name = document.createElement("p");
      name.className = "stat-participant";
      name.textContent = identity ? [
        identity.name, identity.unit == null ? null : `unité ${identity.unit}`,
      ].filter(Boolean).join(" · ") : "Participant inconnu";
      name.title = name.textContent;
      const player = document.createElement("p");
      player.className = "stat-participant stat-player";
      player.textContent = identity?.player || "";
      player.title = player.textContent;
      card.append(name, player);
      for (const [icon, label, value] of [["❤️","Vie",r.hp],["⚡","Endurance",r.endurance],["👣","Mouvement",r.movement_points],["🏆","Points de victoire",r.carcass_score]]) {
        const line=document.createElement("div"), name=document.createElement("span"), number=document.createElement("strong");
        line.className="stat-line"; name.textContent=`${icon} ${label}`; number.textContent=value; line.append(name,number); card.append(line);
      }
      return card;
    }));
    $("event").textContent = `${labels[index]} · ${describe(event)}`;
    $("position").textContent = labels[index];
    $("previous").disabled = $("start").disabled = index === 0;
    $("next").disabled = $("end").disabled = index === replay.events.length - 1;
    const items = $("log").children; for (let i=0; i<items.length; i++) items[i].setAttribute("aria-current", i===index ? "true" : "false");
    const current = items[index], log = $("log");
    const itemRect = current.getBoundingClientRect(), logRect = log.getBoundingClientRect();
    if (itemRect.top < logRect.top) log.scrollTop -= logRect.top - itemRect.top;
    else if (itemRect.bottom > logRect.bottom) log.scrollTop += itemRect.bottom - logRect.bottom;
  }
  function move(i) { pause(); index=Math.max(0,Math.min(i,replay.events.length-1)); render(); }
  function showMatch(data, opener) {
    if (data.replay !== null && (!Array.isArray(data.replay?.events) ||
        !data.replay.events.length || !data.replay.events.every(e => e.state?.raptors && e.state?.carcasses))) {
      throw new Error("Replay invalide ou indisponible.");
    }
    pause();
    replayOpener = opener;
    replay = data.replay;
    participants = data.participants || {};
    const trial = data.result.bot_id ? ` · ${botTrialSummary(data.result, true)}` : "";
    const result = `Résultat : ${data.result.winner ?? "nul"} · ${data.result.reason}${trial}`;
    $("result").textContent = replay ? `${result} · Graine ${replay.seed}` : result;
    if (!viewer.open) viewer.showModal();
    if (!replay) {
      $("board").replaceChildren();
      $("stats").replaceChildren();
      $("event").textContent = "Replay purgé : seul le résumé est disponible.";
      $("position").textContent = "";
      $("log").replaceChildren();
      for (const id of ["start", "previous", "play", "next", "end"]) $(id).disabled = true;
      return;
    }
    $("play").disabled = false;
    index = 0;
    labels = eventLabels(replay.events);
    $("log").replaceChildren(...replay.events.map((event, i) => {
      const item = document.createElement("li");
      item.textContent = `${labels[i]} · ${describe(event)}`;
      return item;
    }));
    render();
  }
  function replayButton(matchId, label = "Voir le replay") {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.onclick = async () => {
      try {
        const response = await fetch(`api/matches/${encodeURIComponent(matchId)}`);
        if (!response.ok) throw new Error("Replay indisponible.");
        showMatch(await response.json(), button);
      } catch (error) {
        $("message").textContent = error.message || "Impossible de charger le replay.";
      }
    };
    return button;
  }
  let historySignature;
  async function refreshHistory() {
    try {
      const matches = await botRequest("api/matches");
      const history = $("history");
      const signature = JSON.stringify(matches);
      if (signature === historySignature) return;
      historySignature = signature;
      const open = new Set([...history.querySelectorAll("details[open]")].map(detail => detail.parentElement.dataset.id));
      history.replaceChildren(...matches.map(match => {
        if (match.kind !== "pvp" && match.kind !== "arena") return combatHistoryRow(match.id, match.result, match.participants, $("message"));
        const row = pvpUI.matchRow(match);
        row.dataset.id = match.id;
        if (open.has(match.id) && row.querySelector("details")) row.querySelector("details").open = true;
        return row;
      }));
      if (!matches.length) history.textContent = "Aucun combat récent.";
    } catch { $("message").textContent="Impossible de charger l’historique."; }
  }
  refreshHistory();
  recentMatchForm.addEventListener("submit", async event => {
    event.preventDefault();
    if (recentMatchPending) return;
    pause();
    $("message").textContent = "Simulation en cours…";
    const form = new FormData(recentMatchForm);
    const button = recentMatchForm.querySelector("button");
    recentMatchPending = true;
    button.disabled = true;
    try {
      const payload = {a:form.get("a"), b:form.get("b")};
      if (form.get("seed") !== "") payload.seed = Number(form.get("seed"));
      const trial = await botRequest("api/training-bot-trials", payload);
      showMatch(await botRequest(`api/matches/${trial.id}`), button);
      await Promise.all([refreshHistory(), refreshBotTrials()]);
      $("message").textContent = "Combat terminé.";
    } catch (error) {
      $("message").textContent = error.message || "Erreur de communication.";
    } finally {
      recentMatchPending = false;
      button.disabled = false;
    }
  });
  $("start").onclick=()=>move(0); $("previous").onclick=()=>move(index-1); $("next").onclick=()=>move(index+1); $("end").onclick=()=>move(replay.events.length-1);
  $("play").onclick=()=>{if(timer!==null){pause();return;} if(index===replay.events.length-1) index=0; $("play").textContent="Pause"; timer=setInterval(()=>{if(index>=replay.events.length-1){pause();return;} index++;render();},Number($("speed").value));};
  $("speed").onchange=pause; window.addEventListener("pagehide",pause);
})();
