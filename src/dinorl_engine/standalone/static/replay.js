(() => {
  const $ = id => document.getElementById(id);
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
  let replay = null, index = 0, timer = null, labels = [], csrf = null;
  const sessionReady = fetch("api/session").then(response => response.ok ? response.json() : {}).then(data => { csrf = data.csrf; });
  if ($("logout")) $("logout").onclick = async () => { await sessionReady; const response = await fetch("logout", {method:"POST", headers:{"X-CSRF-Token":csrf}}); if (response.ok) window.location.href="login"; };
  async function refreshAgents() {
    const response = await fetch("api/agents");
    if (!response.ok) throw new Error("Impossible de charger les agents.");
    const agents = await response.json();
    $("agents").replaceChildren(...agents.map(agent => {const item=document.createElement("li"),form=document.createElement("form"),label=document.createElement("label"),input=document.createElement("input"),submit=document.createElement("button");item.append(document.createTextNode(agent.name));label.textContent=" Nouveau nom ";input.value=agent.name;input.maxLength=60;input.required=true;label.append(input);submit.textContent="Renommer";form.append(label,submit);form.onsubmit=async event=>{event.preventDefault();await sessionReady;submit.disabled=true;try{const response=await fetch(`api/agents/${encodeURIComponent(agent.id)}/name`,{method:"POST",headers:{"Content-Type":"application/json",...(csrf?{"X-CSRF-Token":csrf}:{})},body:JSON.stringify({name:input.value})});const result=await response.json();if(!response.ok)throw new Error(result.error||"Modification impossible.");await refreshAgents();$("message").textContent="Agent renommé.";}catch(error){$("message").textContent=error.message||"Erreur de communication.";}finally{submit.disabled=false;}};item.append(form);return item;}));
    if ($("training-agent")) { const selected=$("training-agent").value; $("training-agent").replaceChildren(...agents.map(agent => {const option=document.createElement("option");option.value=agent.id;option.textContent=agent.name;return option;})); if (agents.some(agent=>agent.id===selected)) $("training-agent").value=selected; }
  }
  refreshAgents().catch(error => { $("message").textContent=error.message; });
  $("agent-form").addEventListener("submit", async event => {
    event.preventDefault(); await sessionReady;
    try {
      const response=await fetch("api/agents", {method:"POST",headers:{"Content-Type":"application/json", ...(csrf ? {"X-CSRF-Token":csrf} : {})},body:JSON.stringify({name:new FormData(event.target).get("name")})});
      const data=await response.json(); if (!response.ok) throw new Error(data.error || "Création impossible.");
      event.target.reset(); await refreshAgents(); $("message").textContent="Agent créé.";
    } catch(error) { $("message").textContent=error.message || "Erreur de communication."; }
  });
  if ($("training-form")) {
    let requestKey = null;
    $("generate-reward").onclick=async()=>{
      await sessionReady; const form=new FormData($("training-form"));
      const terms=["win","loss","draw","self_points","opponent_points","self_damage","opponent_damage"];
      const coefficients=Object.fromEntries(terms.map(name=>[name,form.get(`guided_${name}`)]));
      try {const response=await fetch("api/reward/guided",{method:"POST",headers:{"Content-Type":"application/json",...(csrf?{"X-CSRF-Token":csrf}:{})},body:JSON.stringify(coefficients)});const data=await response.json();if(!response.ok)throw new Error(data.error||"Récompense invalide.");$("training-form").elements.reward_source.value=data.source;$("message").textContent=data.warnings.length?`Programme généré. Avertissements : ${data.warnings.map(describeWarning).join(" ")}`:"Programme de récompense généré.";}catch(error){$("message").textContent=error.message||"Erreur de communication.";}
    };
    async function refreshPrivate() {
      const response=await fetch("api/private-matches"); if(!response.ok) throw new Error("Matchs privés indisponibles.");
      const matches=await response.json(); $("private-list").replaceChildren(...matches.map(match=>{
        const row=document.createElement("li");row.append(document.createTextNode(`${match.snapshot_id?"Snapshot publié":"Checkpoint unité "+match.unit} · ${match.opponent} · ${match.status} · diagnostic `));
        if(match.status==="completed") {const show=document.createElement("button");show.type="button";show.textContent="Voir le replay";show.onclick=async()=>{try{const result=await fetch(`api/matches/${encodeURIComponent(match.id)}`);if(!result.ok)throw new Error("Replay indisponible.");showMatch(await result.json());}catch(error){$("message").textContent=error.message;}};row.append(show);}return row;
      }));
      if (!matches.length) $("private-list").textContent="Aucun match privé. Testez un checkpoint après un entraînement.";
    }
    $("refresh-private").onclick=()=>refreshPrivate().catch(error=>{$("message").textContent=error.message;});
    refreshPrivate().catch(error=>{$("message").textContent=error.message;});
    async function refreshOfficial(){const response=await fetch("api/official-confrontations");if(!response.ok)throw new Error("Confrontations indisponibles.");const matches=await response.json();$("official-list").replaceChildren(...matches.map(match=>{const row=document.createElement("li"),status={pending:"en attente",completed:"terminée",failed:"échec"};row.append(document.createTextNode(`${match.opponent} · seed ${match.seed} · ${status[match.status]||"état inconnu"}${match.status==="completed"?` · score ${match.score}–${match.opponent_score} · ${match.wins} victoires / ${match.draws} nuls / ${match.losses} défaites`:""} `));match.rounds.forEach((id,index)=>{const show=document.createElement("button");show.type="button";show.textContent=`Replay manche ${index+1}`;show.onclick=async()=>{try{const result=await fetch(`api/matches/${encodeURIComponent(id)}`);if(!result.ok)throw new Error("Replay indisponible.");showMatch(await result.json());}catch(error){$("message").textContent=error.message;}};row.append(show);});return row;}));if(!matches.length)$("official-list").textContent="Aucune confrontation officielle.";}
    $("refresh-official").onclick=()=>refreshOfficial().catch(error=>{$("message").textContent=error.message;});
    refreshOfficial().catch(error=>{$("message").textContent=error.message;});
    async function refreshSnapshots() {
      const response=await fetch("api/snapshots");if(!response.ok)throw new Error("Publications indisponibles.");
      const snapshots=await response.json();$("snapshot-list").replaceChildren(...snapshots.map(snapshot=>{
        const row=document.createElement("li"),labels={pending:"publication en attente",completed:"snapshot publié",failed:"publication échouée"};row.append(document.createTextNode(`Unité ${snapshot.unit} · ${labels[snapshot.status]||"statut inconnu"} · ${snapshot.snapshot_id}`));
        if(snapshot.status==="completed"){
          const form=document.createElement("form"),label=document.createElement("label"),opponent=document.createElement("select"),seed=document.createElement("input"),button=document.createElement("button");let key=null;
          label.textContent="Adversaire ";for(const name of ["random-legal-v1",...Array.from(document.querySelectorAll('#match-form select[name="a"] option'),option=>option.value)]){const option=document.createElement("option");option.value=name;option.textContent=name;opponent.append(option);}label.append(opponent);seed.type="number";seed.min="0";seed.max="2147483647";seed.value="20";seed.setAttribute("aria-label","Seed du match privé publié");button.textContent="Tester le snapshot publié";form.append(label,seed,button);
          form.onsubmit=async event=>{event.preventDefault();await sessionReady;button.disabled=true;if(!key)key=crypto.randomUUID();try{const response=await fetch("api/published-private-matches",{method:"POST",headers:{"Content-Type":"application/json","Idempotency-Key":key,...(csrf?{"X-CSRF-Token":csrf}:{})},body:JSON.stringify({snapshot_id:snapshot.snapshot_id,opponent:opponent.value,seed:Number(seed.value)})});const result=await response.json();if(!response.ok){if(response.status<500)key=null;throw new Error(result.error||"Match impossible.");}key=null;$("message").textContent="Match privé diagnostique en attente du worker.";await refreshPrivate();}catch(error){$("message").textContent=error.message||"Erreur de communication.";}finally{button.disabled=false;}};row.append(form);
          const officialForm=document.createElement("form"),officialLabel=document.createElement("label"),officialOpponent=document.createElement("select"),officialSeed=document.createElement("input"),officialButton=document.createElement("button");let officialKey=null;officialLabel.textContent="Bot officiel ";for(const option of document.querySelectorAll('#match-form select[name="a"] option'))officialOpponent.append(option.cloneNode(true));officialLabel.append(officialOpponent);officialSeed.type="number";officialSeed.min="0";officialSeed.max="2147483647";officialSeed.value="20";officialSeed.setAttribute("aria-label","Seed de la confrontation officielle");officialButton.textContent="Lancer un aller-retour";officialForm.append(officialLabel,officialSeed,officialButton);officialForm.onsubmit=async event=>{event.preventDefault();await sessionReady;officialButton.disabled=true;if(!officialKey)officialKey=crypto.randomUUID();try{const response=await fetch("api/official-confrontations",{method:"POST",headers:{"Content-Type":"application/json","Idempotency-Key":officialKey,...(csrf?{"X-CSRF-Token":csrf}:{})},body:JSON.stringify({snapshot_id:snapshot.snapshot_id,opponent:officialOpponent.value,seed:Number(officialSeed.value)})});const result=await response.json();if(!response.ok){if(response.status<500)officialKey=null;throw new Error(result.error||"Confrontation impossible.");}officialKey=null;$("message").textContent="Confrontation en attente du worker.";await refreshOfficial();}catch(error){$("message").textContent=error.message||"Erreur de communication.";}finally{officialButton.disabled=false;}};row.append(officialForm);
        }return row;
      }));
      if(!snapshots.length)$("snapshot-list").textContent="Aucune publication.";
    }
    $("refresh-snapshots").onclick=()=>refreshSnapshots().catch(error=>{$("message").textContent=error.message;});
    refreshSnapshots().catch(error=>{$("message").textContent=error.message;});
    async function refreshBudget(){try{const response=await fetch("api/training-budget");if(!response.ok)throw new Error();const budget=await response.json();$("training-budget").textContent=`Budget du ${budget.day} (${budget.timezone}) : ${budget.remaining_units} unités disponibles sur ${budget.limit_units} ; ${budget.reserved_units} réservées, ${budget.consumed_units} facturées après clôture.`;}catch(error){$("training-budget").textContent="Budget temporairement indisponible.";}}
    async function refreshTraining() {
      await refreshBudget();
      const response=await fetch("api/training"); if (!response.ok) throw new Error("Suivi indisponible.");
      const runs=await response.json(); $("training-list").replaceChildren(...runs.map(run=>{
        const item=document.createElement("li"), button=document.createElement("button"), checkpoints=document.createElement("ul");
        const runLabels={pending_dispatch:"en attente de prise en charge",queued:"en attente du worker",running:"entraînement en cours",evaluating:"évaluation en cours",completed:"terminé",failed:"échec",cancelled:"annulé"};
        item.append(document.createTextNode(`${run.run_id} · ${runLabels[run.status]||"état indisponible"} · ${run.validated_units}/${run.units} unités `));
        if(run.status==="running"&&run.heartbeat_at){const activity=document.createElement("p");activity.textContent=`Dernière activité du worker : ${new Date(run.heartbeat_at).toLocaleString()}.`;item.append(activity);}
        if(run.reconciliation_pending){const notice=document.createElement("p");notice.textContent="Une unité enregistrée attend sa régularisation. Le budget reste réservé en attendant.";item.append(notice);}if(run.failure_code){const reason=document.createElement("p");reason.textContent=run.failure_code==="EVALUATION_FAILED"?"Le diagnostic final a échoué après trois tentatives. Les unités entraînées restent disponibles.":run.failure_code==="TECHNICAL_FAILURE"?"L’entraînement s’est arrêté après plusieurs erreurs techniques. Contactez l’administrateur si le problème persiste.":run.failure_code==="PROVENANCE_INVALID"?"L’entraînement s’est arrêté car les versions du moteur ou de l’environnement ont changé. Les unités non terminées ne sont pas facturées.":`L’entraînement s’est arrêté à cause d’une erreur de récompense (${run.failure_code}). Les unités non terminées ne sont pas facturées.`;item.append(reason);}
        button.type="button"; button.textContent="Voir les checkpoints";
        button.onclick=async()=>{try{const result=await fetch(`api/training/${encodeURIComponent(run.run_id)}/checkpoints`);if(!result.ok) throw new Error("Checkpoints indisponibles.");const values=await result.json();checkpoints.replaceChildren(...values.map(value=>{
          const row=document.createElement("li");const labels={not_evaluated:"non évalué",evaluation_pending:"évaluation en attente",evaluated:"évalué",evaluation_failed:"évaluation échouée"};row.append(document.createTextNode(`Unité ${value.unit} · ${labels[value.evaluation_status]||"statut inconnu"} · ${value.sha256} `));
          if(value.training_metrics){const metrics=document.createElement("p"),m=value.training_metrics;metrics.textContent=`Dernière unité : ${m.learner_transitions} transitions, ${m.engine_actions} actions, ${m.epochs} epochs, ${m.optimizer_steps} mises à jour.`;row.append(metrics);}
          const pin=document.createElement("button"),best=document.createElement("button");pin.type=best.type="button";pin.textContent=value.pinned?"Retirer l’épingle":"Épingler";best.textContent=value.best?"Retirer le meilleur":"Définir comme meilleur";
          async function updateMarks(pinned,isBest){await sessionReady;const response=await fetch(`api/training/${encodeURIComponent(run.run_id)}/checkpoints/${value.unit}/marks`,{method:"POST",headers:{"Content-Type":"application/json",...(csrf?{"X-CSRF-Token":csrf}:{})},body:JSON.stringify({pinned,best:isBest})});const data=await response.json();if(!response.ok)throw new Error(data.error||"Modification impossible.");await button.onclick();}
          pin.onclick=()=>updateMarks(!value.pinned,!!value.best).catch(error=>{$("message").textContent=error.message;});best.onclick=()=>updateMarks(!!value.pinned,!value.best).catch(error=>{$("message").textContent=error.message;});row.append(pin,best);
          const matchForm=document.createElement("form"), opponentLabel=document.createElement("label"), opponent=document.createElement("select"), matchSeed=document.createElement("input"), matchButton=document.createElement("button");
          opponentLabel.textContent="Adversaire "; for(const name of ["random-legal-v1",...Array.from(document.querySelectorAll('#match-form select[name="a"] option'),option=>option.value)]){const option=document.createElement("option");option.value=name;option.textContent=name;opponent.append(option);}opponentLabel.append(opponent);matchSeed.type="number";matchSeed.min="0";matchSeed.max="2147483647";matchSeed.value="20";matchSeed.setAttribute("aria-label","Seed du match privé");matchButton.textContent="Tester ce checkpoint";matchForm.append(opponentLabel,matchSeed,matchButton);let matchKey=null;
          matchForm.onsubmit=async event=>{event.preventDefault();await sessionReady;matchButton.disabled=true;if(!matchKey)matchKey=crypto.randomUUID();try{const response=await fetch("api/private-matches",{method:"POST",headers:{"Content-Type":"application/json","Idempotency-Key":matchKey,...(csrf?{"X-CSRF-Token":csrf}:{})},body:JSON.stringify({run_id:run.run_id,unit:value.unit,sha256:value.sha256,opponent:opponent.value,seed:Number(matchSeed.value)})});const data=await response.json();if(!response.ok){if(response.status<500)matchKey=null;throw new Error(data.error||"Match impossible.");}matchKey=null;$("message").textContent="Match privé en attente du worker.";await refreshPrivate();}catch(error){$("message").textContent=error.message||"Erreur de communication.";}finally{matchButton.disabled=false;}};row.append(matchForm);
          if(value.unit>0){
            const panel=document.createElement("div"),check=document.createElement("button"),detail=document.createElement("span"),action=document.createElement("button");
            check.type=action.type="button";check.textContent="Publication : voir l’état";action.hidden=true;let snapshotKey=null,doAction=null;
            const endpoint=`api/training/${encodeURIComponent(run.run_id)}/checkpoints/${value.unit}`;
            async function checkPublication(){const response=await fetch(`${endpoint}/publication-evaluation`);if(!response.ok)throw new Error("État de publication indisponible.");const data=await response.json();action.hidden=true;
              if(data.status==="not_evaluated"){detail.textContent=" Évaluation de publication non demandée.";action.textContent="Demander l’évaluation";action.hidden=false;doAction=async()=>{await sessionReady;const result=await fetch(`${endpoint}/publication-evaluation`,{method:"POST",headers:csrf?{"X-CSRF-Token":csrf}:{}});const body=await result.json();if(!result.ok)throw new Error(body.error||"Évaluation impossible.");await checkPublication();};}
              else if(data.status==="pending")detail.textContent=" Évaluation en attente ou en cours.";
              else if(data.status==="failed")detail.textContent=" Évaluation échouée après trois tentatives ; le checkpoint reste utilisable en privé.";
              else if(data.status==="completed"&&data.report?.gate?.status==="eligible"){detail.textContent=" Évaluation réussie : vous pouvez publier ce checkpoint.";action.textContent="Publier ce checkpoint";action.hidden=false;doAction=async()=>{await sessionReady;if(!snapshotKey)snapshotKey=crypto.randomUUID();const result=await fetch(`${endpoint}/snapshots`,{method:"POST",headers:{"Idempotency-Key":snapshotKey,...(csrf?{"X-CSRF-Token":csrf}:{})}});const body=await result.json();if(!result.ok){if(result.status<500)snapshotKey=null;throw new Error(body.error||"Publication impossible.");}snapshotKey=null;$("message").textContent="Publication demandée au worker.";await refreshSnapshots();};}
              else detail.textContent=" Le checkpoint ne satisfait pas les critères de publication ; il reste utilisable en privé.";
            }
            check.onclick=()=>checkPublication().catch(error=>{$("message").textContent=error.message;});action.onclick=async()=>{if(!doAction)return;action.disabled=true;try{await doAction();}catch(error){$("message").textContent=error.message||"Erreur de communication.";}finally{action.disabled=false;}};panel.append(check,detail,action);row.append(panel);
          }
          if(value.unit>0 && ["completed","cancelled","failed"].includes(run.status)) {
            const form=document.createElement("form"), label=document.createElement("label"), units=document.createElement("input"), submit=document.createElement("button");
            label.textContent="Unités supplémentaires "; units.type="number"; units.min="1"; units.max="100"; units.value="5"; units.required=true; label.append(units); submit.textContent="Continuer depuis ce checkpoint"; form.append(label,submit); let key=null;
            async function submitBranch(useCurrentSettings){await sessionReady;submit.disabled=true;branch.disabled=true;if(!key)key=crypto.randomUUID();try{const detail=await fetch(`api/training/${encodeURIComponent(run.run_id)}`);if(!detail.ok)throw new Error("Configuration de l’entraînement indisponible.");const previous=await detail.json();const payload={seed:run.seed,units:Number(units.value),parent_run_id:run.run_id,parent_unit:value.unit,parent_sha256:value.sha256};if(useCurrentSettings){const current=new FormData($("training-form"));const ppo=Object.fromEntries(["learning_rate","gamma","entropy_coef","gae_lambda","clip_range","batch_size"].map(name=>[name,Number(current.get(name))]));payload.player_config={reward_source:current.get("reward_source"),ppo};}else if(previous.player_config!==null)payload.player_config=previous.player_config;const response=await fetch(`api/agents/${encodeURIComponent(run.agent_id)}/training`,{method:"POST",headers:{"Content-Type":"application/json","Idempotency-Key":key,...(csrf?{"X-CSRF-Token":csrf}:{})},body:JSON.stringify(payload)});const data=await response.json();if(!response.ok){if(response.status<500)key=null;throw new Error(describeTrainingError(data));}key=null;$("message").textContent="Continuation en attente du worker.";await refreshTraining();}catch(error){$("message").textContent=error.message||"Erreur de communication.";}finally{submit.disabled=false;branch.disabled=false;}}
            const branch=document.createElement("button");branch.type="button";branch.textContent="Créer une branche avec les paramètres du formulaire";branch.onclick=()=>submitBranch(true);form.append(branch);form.onsubmit=event=>{event.preventDefault();submitBranch(false);};row.append(form);
          }return row;}));if(!values.length) checkpoints.textContent="Aucun checkpoint visible.";}catch(error){$("message").textContent=error.message;}};
        item.append(button);
        const evaluations=document.createElement("button");evaluations.type="button";evaluations.textContent="Voir les évaluations";evaluations.onclick=async()=>{try{const response=await fetch(`api/training/${encodeURIComponent(run.run_id)}/checkpoint-evaluations`);if(!response.ok)throw new Error("Évaluations indisponibles.");const values=await response.json();checkpoints.replaceChildren(...values.map(value=>{const row=document.createElement("li");row.append(document.createTextNode(`Unité ${value.unit} · ${value.status}`));const opponents=value.evaluation?.opponents;if(opponents){const list=document.createElement("ul");for(const [bot,result] of Object.entries(opponents)){const item=document.createElement("li");item.textContent=`${bot} : score ${Number(result.score).toFixed(3)} · ${result.wins} victoires / ${result.draws} nuls / ${result.losses} défaites`;list.append(item);}row.append(list);}return row;}));if(!values.length)checkpoints.textContent="Aucune évaluation disponible.";}catch(error){$("message").textContent=error.message;}};item.append(evaluations);
        if(run.status==="completed") {const diagnostic=document.createElement("button");diagnostic.type="button";diagnostic.textContent="Voir le diagnostic";diagnostic.onclick=async()=>{try{const result=await fetch(`api/training/${encodeURIComponent(run.run_id)}/evaluation`);if(result.status!==200) throw new Error("Diagnostic indisponible.");const report=await result.json();checkpoints.replaceChildren(...Object.entries(report.evaluation.scores).map(([bot,score])=>{const row=document.createElement("li");row.textContent=`${bot} : ${Number(score).toFixed(3)}`;return row;}));const note=document.createElement("li");note.textContent="Diagnostic déterministe ; publication non évaluée.";checkpoints.append(note);}catch(error){$("message").textContent=error.message;}};item.append(diagnostic);}
        if(["pending_dispatch","queued","running","evaluating"].includes(run.status)){const cancel=document.createElement("button");cancel.type="button";cancel.textContent="Annuler";cancel.onclick=async()=>{await sessionReady;const result=await fetch(`api/training/${encodeURIComponent(run.run_id)}/cancel`,{method:"POST",headers:csrf?{"X-CSRF-Token":csrf}:{}});if(!result.ok){$("message").textContent="Annulation impossible.";return;}$("message").textContent="Annulation demandée.";await refreshTraining();};item.append(cancel);}
        item.append(checkpoints);return item;
      }));
      if (!runs.length) $("training-list").textContent="Aucun entraînement pour le moment.";
    }
    $("refresh-training").onclick=()=>refreshTraining().catch(error=>{$("message").textContent=error.message;});
    $("training-form").addEventListener("submit", async event=>{
      event.preventDefault(); const button=$("submit-training"); if(button.disabled)return; button.disabled=true; const form=new FormData(event.target);
      if (!requestKey) requestKey=crypto.randomUUID();
      try { await sessionReady; const ppo=Object.fromEntries(["learning_rate","gamma","entropy_coef","gae_lambda","clip_range","batch_size"].map(name=>[name,Number(form.get(name))]));const response=await fetch(`api/agents/${encodeURIComponent(form.get("agent"))}/training`,{method:"POST",headers:{"Content-Type":"application/json","Idempotency-Key":requestKey,...(csrf?{"X-CSRF-Token":csrf}:{})},body:JSON.stringify({seed:Number(form.get("seed")),units:Number(form.get("units")),player_config:{reward_source:form.get("reward_source"),ppo}})}); const data=await response.json(); if(!response.ok){if(response.status<500)requestKey=null;throw new Error(describeTrainingError(data));} requestKey=null; const state=data.status==="cancelled"?"La demande a été annulée.":"Entraînement en attente du worker.";$("message").textContent=data.warnings?.length?`${state} Avertissements : ${data.warnings.map(describeWarning).join(" ")}`:state; await refreshTraining(); }
      catch(error){$("message").textContent=error.message||"Erreur de communication.";} finally{button.disabled=false;}
    });
    refreshTraining().catch(error=>{$("message").textContent=error.message;});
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
  function showMatch(data) {
    if (data.replay === null) { pause(); $("viewer").hidden=true; $("result").textContent=`Résultat : ${data.result.winner ?? "nul"} · ${data.result.reason}`; $("viewer").hidden=false; $("board").replaceChildren(); $("stats").replaceChildren(); $("event").textContent="Replay purgé : seul le résumé est disponible."; $("position").textContent=""; $("log").replaceChildren(); for (const id of ["start","previous","play","next","end"]) $(id).disabled=true; return; }
    $("play").disabled=false;
    if (!Array.isArray(data.replay?.events) || !data.replay.events.length || !data.replay.events.every(e => e.state?.raptors && e.state?.carcasses)) throw new Error("Replay invalide.");
    pause(); replay=data.replay; index=0; labels=eventLabels(replay.events); $("viewer").hidden=false; $("result").textContent=`Résultat : ${data.result.winner ?? "nul"} · ${data.result.reason} · Seed ${replay.seed}`;
    $("log").replaceChildren(...replay.events.map((e, i) => {const li=document.createElement("li");li.textContent=`${labels[i]} · ${describe(e)}`;return li;}));
    render();
  }
  async function refreshHistory() {
    try {
      const response=await fetch("api/matches"); if (!response.ok) throw new Error();
      const matches=await response.json();
      $("history").replaceChildren(...matches.map(match => {
        const button=document.createElement("button"); button.type="button";
        button.textContent=`${match.created_at} · ${match.result.winner ?? "nul"} · ${match.result.reason}`;
        button.onclick=async () => { try {const res=await fetch(`api/matches/${encodeURIComponent(match.id)}`); if (!res.ok) throw new Error(); const data=await res.json(); showMatch(data); $("message").textContent=data.replay === null ? "Replay purgé ; résumé conservé." : "Replay chargé.";} catch {$("message").textContent="Impossible de charger le replay.";} };
        return button;
      }));
    } catch { $("message").textContent="Impossible de charger l’historique."; }
  }
  refreshHistory();
  $("match-form").addEventListener("submit", async event => {
    event.preventDefault(); pause(); $("message").textContent="Simulation en cours…";
    const form=new FormData(event.target); const button=event.target.querySelector("button"); button.disabled=true;
    try {
      const payload={a:form.get("a"),b:form.get("b")}; if (form.get("seed") !== "") payload.seed=Number(form.get("seed"));
      await sessionReady;
      const response=await fetch("api/matches", {method:"POST",headers:{"Content-Type":"application/json", ...(csrf ? {"X-CSRF-Token":csrf} : {})},body:JSON.stringify(payload)});
      const data=await response.json(); if (!response.ok) throw new Error(data.error || "Simulation impossible.");
      showMatch(data); await refreshHistory(); $("message").textContent="Combat terminé.";
    } catch (error) { $("message").textContent=error.message || "Erreur de communication."; } finally { button.disabled=false; }
  });
  $("start").onclick=()=>move(0); $("previous").onclick=()=>move(index-1); $("next").onclick=()=>move(index+1); $("end").onclick=()=>move(replay.events.length-1);
  $("play").onclick=()=>{if(timer!==null){pause();return;} if(index===replay.events.length-1) index=0; $("play").textContent="Pause"; timer=setInterval(()=>{if(index>=replay.events.length-1){pause();return;} index++;render();},Number($("speed").value));};
  $("speed").onchange=pause; window.addEventListener("pagehide",pause);
})();
