(() => {
  const field = name => `#training-form [name="${name}"]`;
  const tab = view => `nav [data-view="${view}"]`;
  const allSteps = [
    {key:"new", number:1, title:"Créer un agent", target:"#new-agent",
      action:"#new-agent", text:"Clique sur + pour ajouter un agent à entraîner."},
    {key:"create", number:1, title:"Donner un nom à ton agent", target:"#agent-form",
      action:'#agent-form [name="name"], #agent-form [type="submit"]', form:"#agent-form",
      keep:"#agent-create-error",
      text:"Entre un nom qui te permettra de retrouver ton agent, puis clique sur « Créer l’agent »."},
    {key:"created", number:1, title:"Préparer ton agent", target:"#training-section h3",
      text:"Chargement de l’agent et de ses paramètres de départ…"},
    ...[
      ["Budget", "#training-budget", "Le budget indique combien d’unités tu peux demander. Les unités sont réservées au départ et seules les unités validées sont facturées."],
      ["Agent", field("agent"), "Cet agent apprendra pendant l’entraînement. Celui que tu viens de créer est déjà sélectionné."],
      ["Checkpoint", field("checkpoint"), "Le starter est le point de départ commun. Plus tard, tu pourras repartir d’une sauvegarde de ton agent."],
      ["Adversaires d’entraînement", field("pool_selection"), "Choisis un pool de bots ou le self-play, qui oppose ton agent à une copie de lui-même. Pour cette visite, on garde le pool officiel."],
      ["Seed", field("seed"), "La graine fixe les tirages de l’entraînement. La conserver aide à reproduire un essai réalisé avec les mêmes réglages."],
      ["Unités", field("units"), "C’est la quantité d’apprentissage demandée. Une unité correspond à 2 048 transitions d’apprentissage."],
      ["Taux d’apprentissage", field("learning_rate"), "Il règle l’ampleur des mises à jour de la stratégie à chaque pas de l’optimiseur."],
      ["Gamma", field("gamma"), "Plus Gamma est proche de 1, plus les récompenses futures comptent dans les décisions apprises."],
      ["Coefficient d’entropie", field("entropy_coef"), "Ce coefficient encourage l’agent à explorer plusieurs actions pendant l’entraînement."],
    ].map(([title, target, text]) => ({number:2, title, target, text, next:true})),
    {key:"open-composer", number:3, title:"Composer une récompense", target:"#open-guided-reward",
      action:"#open-guided-reward", text:"Clique sur « Composer une récompense simple » pour préciser ce que ton agent doit chercher à obtenir."},
    {key:"compose", number:3, title:"Générer le programme", dialog:"#guided-reward-dialog",
      target:"#generate-reward", action:"#generate-reward", form:"#guided-reward-form", keep:"#guided-reward-status",
      text:"Garde les valeurs proposées pour les issues, les points et les dégâts, puis clique sur « Générer le programme »."},
    {key:"apply", number:4, title:"Découvrir le programme de récompense", dialog:"#reward-editor-dialog",
      target:"#apply-reward-code", action:"#apply-reward-code", form:"#reward-editor-form", keep:"#reward-editor-status",
      secondary:tab("documentation"),
      text:"Ce langage déterministe peut calculer une récompense à partir de l’état avant et après une action, sans mémoire d’un tour à l’autre. La documentation se trouve dans l’onglet encadré à gauche. Clique sur « Appliquer le programme » pour utiliser ce code."},
    {number:5, title:"Lancer un entraînement", target:"#submit-training", next:true,
      text:"Après le tutoriel, ce bouton permettra de lancer l’apprentissage de ton agent. Pour cette visite, on garde les paramètres avancés repliés et on ne lance rien."},
    {number:5, title:"Suivre les résultats", target:"#training-history-title", next:true,
      text:"Le suivi juste en dessous affichera tes demandes en attente, leur progression et les résultats des entraînements terminés."},
    {key:"publish", number:5, title:"Publier un checkpoint", next:true,
      text:"Une fois ton agent entraîné, tu peux publier l’un de ses checkpoints. Cette version devient visible dans l’onglet PvP et peut affronter les agents publiés par les autres joueurs."},
    {key:"bots-tab", number:6, title:"Ouvrir les bots d’entraînement", target:tab("training-bots"),
      action:tab("training-bots"), text:"Clique sur « Bots d’entraînement » pour découvrir comment créer des adversaires."},
    {key:"bots-view", number:6, title:"Programmer des adversaires", target:"#view-training-bots h2", next:true,
      text:"Un bot utilise le même langage pour choisir une action déterministe. Tu peux l’essayer en match privé ou l’ajouter à un pool d’entraînement."},
    ...[
      ["Publications", "publications", "Retrouve les versions publiées de tes agents et leurs confrontations officielles."],
      ["PvP", "pvp", "Choisis des agents publiés pour défier un autre joueur et retrouve les résultats des confrontations."],
      ["Arène", "arena", "L’arène a un maître. Défie sa publication avec l’une des tiennes sur trois aller-retours et trois seeds différentes. Tu prends le titre si tu marques plus de points. À égalité, le maître garde son titre. Tu ne peux pas te défier toi-même."],
      ["Matchs privés", "private", "Retrouve les matchs de test de tes checkpoints et ouvre leurs replays."],
      ["Combats récents", "history", "Fais jouer deux adversaires et revois leurs combats. Tu y retrouves aussi tes matchs privés de checkpoint."],
      ["Documentation", "documentation", "Consulte les règles du jeu et les références des langages de récompense et de décision."],
      ["Tutoriel", "tutorial", "Relance cette visite autant de fois que tu le souhaites."],
    ].map(([title, view, text]) => ({number:7, title, target:tab(view), text, next:true})),
    {key:"finish", number:7, title:"À toi d’entraîner ton agent !", next:true,
      text:"Ton nouvel agent et sa récompense sont prêts. Termine la visite pour revenir au formulaire d’entraînement."},
  ];

  window.createWorkspaceTutorial = navigate => {
    const coach = document.querySelector("#tutorial-coach");
    const invitation = document.querySelector("#tutorial-invitation");
    const shade = document.querySelector("#tutorial-shade");
    const next = coach.querySelector("#tutorial-next");
    const quit = coach.querySelector("#tutorial-quit");
    const title = coach.querySelector("#tutorial-step-title");
    const description = coach.querySelector("#tutorial-step-text");
    const select = selector => selector ? document.querySelector(selector) : null;
    const pvp = Boolean(select(tab("pvp")));
    const steps = allSteps.filter(step => step.key === "publish" ? pvp : !step.target || !step.target.startsWith("nav ") || select(step.target));
    const url = new URL(location.href);
    let welcome = url.searchParams.get("welcome") === "tutorial";
    if (welcome) {
      url.searchParams.delete("welcome");
      history.replaceState(history.state, "", url);
    }

    const locks = [];
    let index = -1;
    let current, returnFocus, expectedHash, frame, observed, activeDialog, retry, createdAgent;
    let actions = [];
    const resize = new ResizeObserver(schedulePlacement);

    function unlock() {
      for (const element of locks.splice(0)) element.inert = false;
    }

    function lockOutside(root, allowed) {
      for (const element of root.children) {
        if (allowed.includes(element) || element.matches("script, template")) continue;
        if (allowed.some(control => element.contains(control))) lockOutside(element, allowed);
        else if (!element.inert) {
          element.inert = true;
          locks.push(element);
        }
      }
    }

    function position(element, x, y, width, height) {
      element.style.left = `${x}px`;
      element.style.top = `${y}px`;
      if (width !== undefined) element.style.width = `${width}px`;
      if (height !== undefined) element.style.height = `${height}px`;
    }

    function place() {
      if (!current) return;
      const {clientWidth:width, clientHeight:height} = document.documentElement;
      const bounds = observed?.getBoundingClientRect();
      const hole = (activeDialog ? select(current.secondary)?.getBoundingClientRect() : bounds);
      if (hole && hole.width && hole.height) {
        position(shade, hole.left - 4, hole.top - 4, hole.width + 8, hole.height + 8);
        shade.classList.remove("tutorial-full-shade");
      } else {
        shade.classList.add("tutorial-full-shade");
      }

      const dialogRect = activeDialog?.getBoundingClientRect();
      const {width:w, height:h} = coach.getBoundingClientRect();
      const gap = 17;
      const anchor = bounds?.width ? bounds : null;
      const clamp = (value, min, max) => Math.min(Math.max(min, max), Math.max(min, value));
      const bottom = Math.max(anchor?.bottom ?? 0, dialogRect?.bottom ?? 0);
      const top = Math.min(anchor?.top ?? height, dialogRect?.top ?? height);
      const right = Math.max(anchor?.right ?? 0, dialogRect?.right ?? 0);
      const left = Math.min(anchor?.left ?? width, dialogRect?.left ?? width);
      const aligned = (anchor?.left ?? width / 2) + (anchor?.width ?? 0) / 2;
      let x = clamp(aligned - w / 2, gap, width - w - gap);
      let y = (height - h) / 2;
      let side = "";
      let arrow = 0;
      if (anchor && bottom + gap + h <= height) {
        y = bottom + gap;
        side = "below";
      } else if (anchor && top - h - gap >= 0) {
        y = top - h - gap;
        side = "above";
      } else if (anchor && (right + w + gap <= width || left - w - gap >= 0)) {
        side = right + w + gap <= width ? "right" : "left";
        x = side === "right" ? right + gap : left - w - gap;
        const alignedY = anchor.top + anchor.height / 2;
        y = clamp(alignedY - h / 2, gap, height - h - gap);
        arrow = clamp(alignedY - y, 16, h - 16);
      } else if (anchor) {
        // Keep the action reachable on short screens, even if the bubble overlaps the dialog.
        const above = anchor.top > height - anchor.bottom;
        y = above ? anchor.top - h - gap : anchor.bottom + gap;
        side = above ? "above" : "below";
      }
      if (side === "above" || side === "below") arrow = clamp(aligned - x, 16, w - 16);
      coach.dataset.side = side;
      coach.style.setProperty("--tutorial-arrow", `${arrow}px`);
      position(coach, x, clamp(y, 8, height - h - 8));
    }

    function schedulePlacement() {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(place);
    }

    function go(hash) {
      expectedHash = hash;
      navigate(hash);
    }

    function focus(element) {
      element.focus({preventScroll:true});
    }

    function showStep() {
      unlock();
      resize.disconnect();
      observed?.classList.remove("tutorial-modal-target");
      activeDialog?.classList.remove("tutorial-modal");
      const step = steps[index];
      current = {...step};
      activeDialog = select(step.dialog);
      observed = step.key === "publish"
        ? select(`[data-publish-agent="${CSS.escape(createdAgent)}"]`)
        : select(step.target);
      if (activeDialog) {
        activeDialog.classList.add("tutorial-modal");
        observed?.classList.add("tutorial-modal-target");
      }
      (activeDialog || document.body).append(coach);
      retry = null;
      title.textContent = `Étape ${step.number} sur 7 · ${step.title}`;
      description.textContent = step.text;
      next.textContent = step.key === "finish" ? "Terminer" : "Suivant";
      next.hidden = !step.next;
      actions = step.action ? [...document.querySelectorAll(step.action)] : [];
      lockOutside(activeDialog || document.body, [...actions, coach, shade, select(step.keep)].filter(Boolean));
      coach.hidden = shade.hidden = false;
      if (observed && !activeDialog) observed.scrollIntoView({block:"nearest"});
      focus(actions.find(element => !element.disabled) || (next.hidden ? coach : next));
      resize.observe(coach);
      if (observed) resize.observe(observed);
      place();
    }

    function advance() {
      index++;
      showStep();
    }

    function stop(complete = false) {
      if (!current) return;
      current = null;
      expectedHash = null;
      index = -1;
      unlock();
      resize.disconnect();
      cancelAnimationFrame(frame);
      observed?.classList.remove("tutorial-modal-target");
      activeDialog?.classList.remove("tutorial-modal");
      activeDialog?.close();
      activeDialog = null;
      document.body.append(coach);
      coach.hidden = shade.hidden = true;
      if (complete) go("#mes-agents");
      const destination = returnFocus?.isConnected && returnFocus.getClientRects().length
        ? returnFocus : select(complete ? "#submit-training" : 'nav [aria-current="page"]');
      if (destination) {
        if (complete) destination.scrollIntoView({block:"nearest"});
        focus(destination);
      }
    }

    function start(event) {
      if (current) return;
      returnFocus = event.currentTarget;
      invitation.close();
      go("#mes-agents");
      const form = select("#agent-form");
      form.reset();
      select("#agent-create-error").hidden = true;
      if (!form.hidden) select("#new-agent").click();
      select("#training-advanced").open = false;
      advance();
    }

    invitation.querySelector("#tutorial-skip").onclick = () => invitation.close();
    invitation.querySelector("#tutorial-accept").onclick = start;
    select("#tutorial-start").onclick = start;
    quit.onclick = () => stop();
    next.onclick = () => {
      if (retry) retry();
      else if (current?.key === "finish") stop(true);
      else if (current?.next) advance();
    };

    window.addEventListener("hashchange", () => {
      if (current && location.hash !== expectedHash) stop();
    });
    window.addEventListener("resize", schedulePlacement);
    document.addEventListener("scroll", schedulePlacement, true);
    document.addEventListener("keydown", event => {
      if (!current) return;
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopImmediatePropagation();
        stop();
      }
      if (event.key === "Tab") {
        const focusable = [...actions.filter(element => !element.disabled), ...(!next.hidden ? [next] : []), quit];
        let nextIndex = focusable.indexOf(document.activeElement);
        nextIndex = nextIndex < 0 && event.shiftKey ? focusable.length - 1
          : (nextIndex + focusable.length + (event.shiftKey ? -1 : 1)) % focusable.length;
        event.preventDefault();
        focus(focusable[nextIndex]);
      }
    }, true);
    document.addEventListener("submit", event => {
      if (current && event.target !== select(current.form)) {
        event.preventDefault();
        event.stopImmediatePropagation();
      }
    }, true);
    select(tab("training-bots")).addEventListener("click", event => {
      if (current?.key !== "bots-tab") return;
      event.preventDefault();
      go("#bots-entrainement");
      advance();
    });

    return {
      agentsLoaded(agents) {
        if (!welcome) return;
        welcome = false;
        if (!agents.length && !current) invitation.showModal();
      },
      agentsUnavailable() { welcome = false; },
      changed(key) { if (current?.key === key) advance(); },
      capture(key) { return current?.key === key ? current : null; },
      isCurrent(step) { return Boolean(step) && current === step; },
      active() { return Boolean(current); },
      async created(creationStep, agentId, prepare) {
        if (!creationStep || current !== creationStep) return false;
        createdAgent = agentId;
        advance();
        const loadingStep = current;
        const attempt = async () => {
          retry = null;
          next.hidden = true;
          description.textContent = current.text;
          try {
            await prepare(() => current === loadingStep);
            if (current === loadingStep) advance();
          } catch (error) {
            if (current !== loadingStep) return;
            description.textContent = error.message || "Les paramètres sont indisponibles.";
            retry = attempt;
            next.textContent = "Réessayer";
            next.hidden = false;
            focus(next);
          }
        };
        await attempt();
        return true;
      },
    };
  };
})();
