(() => {
  const $ = id => document.getElementById(id);
  const labels = {pending:"En attente", failed:"Échec", published:"Publié"};
  const versionLabel = version => `${version.name} · unité ${version.unit} · ${version.id.slice(-6)}`;
  const participant = side => `${side.player} · ${side.name} · unité ${side.unit}`;
  const checkpointKey = checkpoint => `${checkpoint.run_id}:${checkpoint.unit}`;

  window.createPvpUI = ({request, replayButton, refreshAgents, refreshHistory}) => {
    const dialog = $("publish-dialog");
    const select = $("publish-checkpoint");
    const confirm = $("publish-submit");
    const publishFeedback = $("publish-feedback");
    const own = $("pvp-own");
    let activeAgent, checkpoints, requestNumber = 0, publishing = false;
    let challengePending = false, challengeRetry, catalogSignature, feedSignature;

    function matchRow(duel) {
      const row = document.createElement("li");
      row.className = "pvp-match";
      const arena = "transferred" in duel;
      const matchup = `${arena ? "Arène · " : ""}${participant(duel.participants.A)} contre ${participant(duel.participants.B)}`;
      if (duel.status !== "completed") {
        row.textContent = `${matchup} · ${labels[duel.status]}`;
        return row;
      }
      const details = document.createElement("details");
      const title = document.createElement("summary");
      const outcome = arena ? duel.transferred ? " · Nouveau maître" : " · Titre conservé" : "";
      title.textContent = `${matchup} · score ${duel.score_a}–${duel.score_b}${outcome}`;
      details.append(title);
      let group = details;
      for (const round of duel.rounds) {
        if (arena && round.leg === 1) {
          group = document.createElement("div");
          group.textContent = `Seed ${round.seed} `;
          details.append(group);
        }
        const label = round.leg === 1 ? "l’aller" : "le retour";
        group.append(round.available
          ? replayButton(round.id, `Voir ${label}`)
          : document.createTextNode(` Replay indisponible pour ${label}. `));
      }
      row.append(details);
      return row;
    }

    async function showPublication(agentId) {
      activeAgent = agentId;
      const version = ++requestNumber;
      select.replaceChildren();
      confirm.disabled = true;
      publishFeedback.textContent = "Chargement des checkpoints…";
      dialog.showModal();
      try {
        const data = await request(`api/agents/${encodeURIComponent(agentId)}/publications`);
        if (version !== requestNumber || !dialog.open) return;
        checkpoints = new Map(data.checkpoints.map(item => [checkpointKey(item), item]));
        const states = new Map(data.versions.map(item => [checkpointKey(item), item.status]));
        select.replaceChildren(...data.checkpoints.map(item => {
          const state = states.get(checkpointKey(item));
          const suffix = state ? ` · ${labels[state]}` : "";
          return new Option(`Unité ${item.unit} · ${item.date} · ${item.run_id.slice(-6)}${suffix}`, checkpointKey(item));
        }));
        if (data.default) select.value = checkpointKey(data.default);
        publishFeedback.textContent = data.default
          ? data.default.ranked ? "Meilleur checkpoint proposé." : "Dernier checkpoint disponible proposé."
          : "Entraîne d’abord cet agent pour obtenir un checkpoint publiable.";
        confirm.disabled = !select.value;
      } catch (error) {
        if (version === requestNumber) publishFeedback.textContent = error.message;
      }
    }

    $("publish-close").onclick = () => dialog.close();
    $("publish-form").onsubmit = async event => {
      event.preventDefault();
      if (publishing || !select.value) return;
      const agent = activeAgent;
      const version = requestNumber;
      const {run_id, unit, sha256} = checkpoints.get(select.value);
      publishing = confirm.disabled = true;
      try {
        const result = await request(`api/agents/${encodeURIComponent(agent)}/publications`, {run_id, unit, sha256});
        if (version === requestNumber && dialog.open) {
          dialog.close();
          $("message").textContent = result.status === "published" ? "Checkpoint déjà publié." : "Publication en cours.";
        }
        await refreshAgents();
      } catch (error) {
        if (version === requestNumber) publishFeedback.textContent = error.message;
      } finally {
        publishing = false;
        confirm.disabled = !select.value;
      }
    };

    function fillPublications(dropdown, versions) {
      const previous = dropdown.value;
      dropdown.replaceChildren(...versions.map(version => new Option(versionLabel(version), version.id)));
      if (versions.some(version => version.id === previous)) dropdown.value = previous;
    }

    function updateButtons() {
      for (const form of $("pvp-players").querySelectorAll("form")) {
        form.querySelector("button").disabled = challengePending || !own.value || !form.elements.opponent.value;
      }
    }

    async function challenge(opponent) {
      if (challengePending || !own.value || !opponent.value) return;
      const body = {a:own.value, b:opponent.value};
      const signature = JSON.stringify(body);
      if (challengeRetry?.signature !== signature) challengeRetry = {signature, key:crypto.randomUUID()};
      challengePending = true;
      updateButtons();
      try {
        await request("api/pvp/confrontations", body, challengeRetry.key);
        challengeRetry = null;
        $("pvp-feedback").textContent = "Confrontation mise en file.";
        await refresh();
      } catch (error) {
        if (error.status < 500) challengeRetry = null;
        $("pvp-feedback").textContent = error.message;
      } finally {
        challengePending = false;
        updateButtons();
      }
    }

    function renderPlayers(data) {
      const list = $("pvp-players");
      const previous = new Map([...list.querySelectorAll("select")].map(item => [item.dataset.player, item.value]));
      fillPublications(own, data.own);
      $("pvp-no-own").hidden = Boolean(own.value);
      list.replaceChildren(...data.players.map(player => {
        const item = document.createElement("li");
        const name = document.createElement("strong");
        name.textContent = player.username;
        item.append(name);
        if (!player.publications.length) {
          item.append(" · Aucun agent publié");
          return item;
        }
        const form = document.createElement("form");
        const label = document.createElement("label");
        const opponent = document.createElement("select");
        opponent.name = "opponent";
        opponent.dataset.player = player.username;
        label.append(`Publication de ${player.username}`, opponent);
        fillPublications(opponent, player.publications);
        if (player.publications.some(version => version.id === previous.get(player.username))) {
          opponent.value = previous.get(player.username);
        }
        const button = document.createElement("button");
        button.textContent = "Provoquer une confrontation";
        form.append(label, button);
        form.onsubmit = event => {
          event.preventDefault();
          challenge(opponent);
        };
        item.append(form);
        return item;
      }));
      if (!data.players.length) list.textContent = "Aucun autre joueur.";
      updateButtons();
    }

    let refreshPending;
    async function load() {
      const [catalog, feed] = await Promise.all([request("api/pvp/players"), request("api/pvp/confrontations")]);
      const catalogKey = JSON.stringify(catalog);
      const feedKey = JSON.stringify(feed);
      if (catalogKey !== catalogSignature) {
        renderPlayers(catalog);
        catalogSignature = catalogKey;
      }
      if (feedKey !== feedSignature) {
        const results = $("pvp-results");
        const open = new Set([...results.querySelectorAll("details[open]")].map(item => item.parentElement.dataset.id));
        results.replaceChildren(...feed.completed.map(duel => {
          const item = matchRow(duel);
          item.dataset.id = duel.id;
          if (open.has(duel.id)) item.querySelector("details").open = true;
          return item;
        }));
        if (!feed.completed.length) results.textContent = "Aucune confrontation terminée.";
        $("pvp-active").replaceChildren(...feed.active.map(matchRow));
        feedSignature = feedKey;
      }
    }
    function refresh() {
      refreshPending ??= load().catch(error => { $("pvp-feedback").textContent = error.message; })
        .finally(() => { refreshPending = null; });
      return refreshPending;
    }
    function refreshVisible() {
      if (document.hidden) return;
      if (!$("view-pvp").hidden) refresh();
      if (!$("view-history").hidden) refreshHistory();
    }
    own.onchange = updateButtons;
    window.addEventListener("hashchange", refreshVisible);
    window.setInterval(refreshVisible, 5000);
    refreshVisible();
    return {matchRow, showPublication};
  };
})();
