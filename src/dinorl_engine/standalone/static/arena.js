(() => {
  const $ = id => document.getElementById(id);
  const version = (name, unit, id) => `${name} · unité ${unit} · ${id.slice(-6)}`;

  window.createArenaUI = ({request, matchRow}) => {
    const publication = $("arena-publication");
    const submit = $("arena-submit");
    const feedback = $("arena-feedback");
    let data, sending = false, inFlight, lastCatalog, lastFeed, retry;

    function render() {
      const {master, own, busy} = data;
      const reignOwner = master?.participant.player;
      const holder = reignOwner && reignOwner === $("view-arena").dataset.player;
      const catalog = JSON.stringify(own);
      if (catalog !== lastCatalog) {
        const selected = publication.value;
        publication.replaceChildren(...own.map(item => new Option(version(item.name, item.unit, item.id), item.id)));
        if (own.some(item => item.id === selected)) publication.value = selected;
        lastCatalog = catalog;
      }

      const masterInfo = $("arena-master");
      const duration = $("arena-duration");
      const defenses = $("arena-defenses");
      duration.hidden = defenses.hidden = !master;
      if (master) {
        const info = master.participant;
        masterInfo.textContent = `${info.player} · ${version(info.name, info.unit, info.version_id)}`;
        const elapsed = Math.max(0, Math.floor((Date.now() - Date.parse(master.started_at)) / 60000));
        const days = Math.floor(elapsed / 1440);
        const hours = Math.floor(elapsed / 60) % 24;
        const minutes = elapsed % 60;
        duration.textContent = elapsed < 1 ? "Maître depuis moins d’une minute"
          : `Maître depuis ${days ? `${days} j ` : ""}${hours ? `${hours} h ` : ""}${minutes} min`;
        defenses.textContent = `Défenses jouées ${master.defenses} · Victoires ${master.wins} · Égalités ${master.draws}`;
      } else {
        masterInfo.textContent = "Le titre est vacant.";
      }
      submit.textContent = master ? "Défier le maître" : "Prendre le titre";
      submit.disabled = sending || busy || holder || !publication.value;
      const eligibility = $("arena-eligibility");
      eligibility.replaceChildren();
      if (holder) eligibility.textContent = "Tu détiens déjà le titre.";
      else if (!own.length) {
        const link = document.createElement("a");
        link.href = "#mes-agents";
        link.textContent = "Mes agents";
        eligibility.append("Publie d’abord un checkpoint dans ", link, ".");
      } else if (busy) eligibility.textContent = "Un défi d’arène est en cours.";

      const feed = JSON.stringify([data.completed, data.active]);
      if (feed === lastFeed) return;
      const results = $("arena-results");
      const expanded = new Set([...results.querySelectorAll("details[open]")].map(detail => detail.parentElement.dataset.id));
      results.replaceChildren(...data.completed.map(duel => {
        const row = matchRow(duel);
        row.dataset.id = duel.id;
        if (expanded.has(duel.id)) row.querySelector("details").open = true;
        return row;
      }));
      if (!data.completed.length) results.textContent = "Aucun défi terminé.";
      $("arena-active").replaceChildren(...data.active.map(matchRow));
      lastFeed = feed;
    }

    function refresh() {
      inFlight ??= request("api/arena").then(state => { data = state; render(); })
        .catch(error => { feedback.textContent = error.message; })
        .finally(() => { inFlight = null; });
      return inFlight;
    }

    $("arena-form").onsubmit = async event => {
      event.preventDefault();
      if (!data || submit.disabled) return;
      const payload = {publication:publication.value};
      const challenging = Boolean(data.master);
      if (challenging) payload.reign = data.master.id;
      const signature = JSON.stringify(payload);
      if (challenging && retry?.signature !== signature) retry = {signature, key:crypto.randomUUID()};
      sending = true;
      render();
      try {
        await request(challenging ? "api/arena/challenges" : "api/arena/claim", payload, challenging ? retry.key : null);
        feedback.textContent = challenging ? "Défi mis en file." : "Tu as pris le titre.";
        retry = null;
      } catch (error) {
        if (error.status < 500) retry = null;
        feedback.textContent = error.message;
      } finally {
        if (inFlight) await inFlight;
        await refresh();
        sending = false;
        render();
      }
    };

    function refreshVisible() {
      if (!document.hidden && !$("view-arena").hidden) refresh();
    }
    window.addEventListener("hashchange", refreshVisible);
    window.setInterval(refreshVisible, 5000);
    refreshVisible();
  };
})();
