# Installer la bêta DinoRL sur Ubuntu Server

Cette procédure part d'une installation neuve sur **Ubuntu Server 24.04 ou 26.04 LTS**,
avec un accès SSH, les droits `sudo` et une **adresse IPv4 publique** pour la bêta.
DinoRL tourne sur CPU avec Python 3.12. Le site et l'entraînement démarrent
automatiquement au redémarrage du serveur. L'accès se fait par comptes invités.

Remplace partout `203.0.113.10` par l'adresse IP publique de ton serveur et
`ubuntu` par ton utilisateur SSH.

## 1. Envoyer la bêta depuis ton PC

Dans PowerShell, **à la racine du dossier DinoRL actuel**, crée puis envoie
l'archive. Elle prend les fichiers présents sur ton PC, y compris les ajouts
locaux et les poids de départ. Les anciennes bases, les entraînements et le
dossier `.venv` restent sur ton PC.

`tar.exe` peut revenir à l'invite sans afficher de texte. Si tu vois
`>>` au lieu de l'invite habituelle `PS …>`, appuie sur `Ctrl+C` et
recopie le bloc de création de l'archive.

```powershell
$archive = Join-Path $env:TEMP 'dinorl-beta-ubuntu.tar.gz'; tar.exe -czf $archive --exclude=__pycache__ '--exclude=*.pyc' README.md pyproject.toml requirements.lock src/dinorl_engine configs/rl/s6.yaml deploy/standalone_wsgi.py fixtures schemas artifacts/rl/starter-zero-v1; if ($LASTEXITCODE -ne 0) { throw "Échec de la création du fichier tar.gz." }; Get-Item -LiteralPath $archive | Select-Object Name, Length
```

Quand le nom et la taille de l'archive s'affichent, envoie-la au serveur.

```powershell
scp $archive ubuntu@203.0.113.10:dinorl-beta-ubuntu.tar.gz
ssh ubuntu@203.0.113.10
```

Le reste du guide se fait **dans la console SSH Ubuntu**.

## 2. Installer le code et ses dépendances

```bash
sudo apt update
sudo apt install -y ca-certificates curl openssl tzdata
cat /etc/os-release
```

Choisis une des deux méthodes ci-dessous, puis poursuis dans la même
console SSH pour conserver la variable `PYTHON312`.

**Ubuntu 24.04**, si APT propose Python 3.12. [Paquets Ubuntu 24.04](https://packages.ubuntu.com/search?keywords=python3.12-venv&suite=noble)

```bash
sudo apt install -y python3.12 python3.12-venv
PYTHON312=/usr/bin/python3.12
"$PYTHON312" --version
```

**Ubuntu 26.04**, ou si APT ne trouve pas Python 3.12. Installe Python 3.12
avec `uv` dans un dossier partagé par les services DinoRL. [Python avec uv](https://docs.astral.sh/uv/concepts/python-versions/) · [Paquet Ubuntu pipx](https://packages.ubuntu.com/pipx)

```bash
sudo apt install -y pipx
PIPX_BIN_DIR="$HOME/.local/bin" pipx install uv
sudo install -d -o "$(id -un)" -g "$(id -gn)" -m 0755 /opt/dinorl-python
export UV_PYTHON_INSTALL_DIR=/opt/dinorl-python
"$HOME/.local/bin/uv" python install --no-bin 3.12
PYTHON312=$("$HOME/.local/bin/uv" python find --managed-python 3.12)
"$PYTHON312" --version
```

La dernière ligne doit afficher `Python 3.12.x`. Si APT ne trouve pas
`pipx` ou `python3.12-venv` sur Ubuntu 24.04, active le dépôt `universe`
avec `sudo add-apt-repository universe` puis `sudo apt update`.
Installe `software-properties-common` si la commande manque.
Conserve `/opt/dinorl-python` si tu as utilisé `uv`. L'environnement
virtuel s'appuie sur le Python installé à cet emplacement.

```bash
getent passwd dinorl >/dev/null || sudo useradd --system --user-group --home-dir /var/lib/dinorl --shell /usr/sbin/nologin dinorl
sudo install -d -o dinorl -g dinorl -m 0750 /var/lib/dinorl /var/lib/dinorl/runs
sudo mkdir -m 0755 /opt/dinorl && sudo tar --no-same-owner -xzf "$HOME/dinorl-beta-ubuntu.tar.gz" -C /opt/dinorl
```

Si tu as déjà extrait l'archive à l'étape précédente, reprends directement
à la vérification des poids. Si `/opt/dinorl` contient une autre installation,
garde-la et vérifie le chemin avant de poursuivre.

Vérifie les poids, puis installe PyTorch CPU à la version du dépôt, les
dépendances et Gunicorn. Lance les commandes dans cet ordre. [Distribution CPU de PyTorch](https://pytorch.org/get-started/previous-versions/#v2140) · [Démarrer Gunicorn](https://gunicorn.org/run/)

```bash
(cd /opt/dinorl/artifacts/rl/starter-zero-v1 && sha256sum -c sha256sums.txt)
sudo "$PYTHON312" -m venv /opt/dinorl/.venv
TORCH_VERSION=$(sed -n 's/^torch==//p' /opt/dinorl/requirements.lock)
sudo /opt/dinorl/.venv/bin/python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu "torch==$TORCH_VERSION"
sudo /opt/dinorl/.venv/bin/python -m pip install -r /opt/dinorl/requirements.lock gunicorn
sudo /opt/dinorl/.venv/bin/python -m pip install --no-deps -e /opt/dinorl
sudo /opt/dinorl/.venv/bin/python -m pip check
```

Les deux lignes de `sha256sum` doivent afficher `OK`. Corrige une éventuelle
erreur de copie ou d'installation avant de démarrer les services.

## 3. Configurer et démarrer les deux services

Le fichier suivant est créé une seule fois. Il contient le secret de session
et indique où écrire les données. Garde ce fichier sur le serveur.

```bash
sudo install -d -m 0755 /etc/dinorl
sudo sh -c 'umask 077; set -C; {
    printf "DINORL_SESSION_SECRET=%s\n" "$(openssl rand -hex 32)"
    printf "%s\n" \
      DINORL_DATABASE=/var/lib/dinorl/web.sqlite3 \
      DINORL_TRAINING_SCHEDULER=/var/lib/dinorl/scheduler.sqlite3 \
      DINORL_TRAINING_ROOT=/var/lib/dinorl/runs \
      DINORL_TRAINING_CONFIG=/opt/dinorl/configs/rl/s6.yaml \
      DINORL_TIMEZONE=Europe/Paris
} > /etc/dinorl/beta.env'
```

Installe le site et le worker avec `systemd`. Le site écoute sur
`127.0.0.1:8000`. La dernière étape lui donnera son adresse HTTPS.

```bash
sudo tee /etc/systemd/system/dinorl-web.service >/dev/null <<'EOF'
[Unit]
Description=DinoRL beta web
After=network.target

[Service]
User=dinorl
Group=dinorl
WorkingDirectory=/opt/dinorl
EnvironmentFile=/etc/dinorl/beta.env
UMask=0077
ExecStart=/opt/dinorl/.venv/bin/gunicorn --bind 127.0.0.1:8000 --workers 1 --threads 4 deploy.standalone_wsgi:application
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo tee /etc/systemd/system/dinorl-worker.service >/dev/null <<'EOF'
[Unit]
Description=DinoRL beta training worker
After=dinorl-web.service

[Service]
User=dinorl
Group=dinorl
WorkingDirectory=/opt/dinorl
EnvironmentFile=/etc/dinorl/beta.env
UMask=0077
ExecStart=/opt/dinorl/.venv/bin/python -m dinorl_engine.standalone.training_worker --database ${DINORL_DATABASE} --scheduler ${DINORL_TRAINING_SCHEDULER} --root ${DINORL_TRAINING_ROOT} --config ${DINORL_TRAINING_CONFIG} --timezone ${DINORL_TIMEZONE}
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now dinorl-web
curl -fsS -o /dev/null -w 'HTTP %{http_code}\n' http://127.0.0.1:8000/login
```

La commande `curl` doit afficher `HTTP 200`. Si le service vient juste de
démarrer, relance-la après quelques secondes. Démarre ensuite le worker.

```bash
sudo systemctl enable --now dinorl-worker
sudo systemctl status dinorl-web dinorl-worker --no-pager
```

## 4. Ouvrir la bêta en HTTPS sur l'adresse IP

L'adresse à partager sera `https://203.0.113.10/`, avec ton IP. Aucune entrée
DNS n'est nécessaire. Le cookie de connexion DinoRL exige HTTPS. Caddy demande
et renouvelle un certificat Let's Encrypt pour l'IP publique. Autorise les ports
TCP 80 et 443 dans le pare-feu de l'hébergeur et sur le serveur. Le port 8000
reste local. Si un autre proxy occupe déjà les ports 80 et 443, réutilise-le
avec un certificat pour l'IP et un relais vers `127.0.0.1:8000`. [Certificats IP Let's Encrypt](https://letsencrypt.org/2026/01/15/6day-and-ip-general-availability/)

Sur un serveur neuf, installe Caddy depuis son dépôt officiel stable. Utilise
Caddy 2.11.3 ou plus récent pour cette configuration. [Installation de Caddy sur Ubuntu](https://caddyserver.com/docs/install#debian-ubuntu-raspbian)

```bash
sudo apt install -y gnupg debian-keyring debian-archive-keyring
curl -fsSL https://dl.cloudsmith.io/public/caddy/stable/gpg.key |
  sudo gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
curl -fsSL https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt |
  sudo tee /etc/apt/sources.list.d/caddy-stable.list >/dev/null
sudo chmod 0644 /usr/share/keyrings/caddy-stable-archive-keyring.gpg /etc/apt/sources.list.d/caddy-stable.list
sudo apt update
sudo apt install -y caddy
caddy version
sudoedit /etc/caddy/Caddyfile
```

Si le fichier contient uniquement le site d'exemple livré avec Caddy,
remplace son contenu par ce bloc. Si tu as déjà des sites dans le fichier,
garde leurs blocs et ajoute `default_sni` dans le bloc global existant.

```caddyfile
{
    default_sni 203.0.113.10
}

https://203.0.113.10 {
    tls {
        issuer acme {
            dir https://acme-v02.api.letsencrypt.org/directory
            profile shortlived
        }
    }
    reverse_proxy 127.0.0.1:8000
}
```

```bash
sudo caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile
sudo systemctl enable --now caddy
sudo systemctl reload caddy
```

Depuis ton PC, vérifie que le certificat est reconnu et que la page de connexion
répond. Le premier certificat peut prendre un moment à arriver. [Options TLS de Caddy](https://caddyserver.com/docs/caddyfile/directives/tls#issuers)

```powershell
curl.exe -fsS -o NUL -w 'HTTP %{http_code}\n' https://203.0.113.10/login
```

Le résultat attendu est `HTTP 200`. En cas d'échec, vérifie les ports publics
et consulte `sudo journalctl -u caddy -n 40 --no-pager` sur Ubuntu.

Si tu disposes uniquement d'une **IP privée** (réseau local ou VPN), utilise
cette IP pour `default_sni` et pour l'adresse du site. Remplace le bloc `tls { ... }` par
`tls internal`. Chaque testeur devra pouvoir joindre ce réseau et importer
le certificat **racine public** de Caddy dans les autorités de confiance de
son appareil. Sur l'installation ci-dessus, le certificat à récupérer par SSH
se trouve sous `/var/lib/caddy/.local/share/caddy/pki/authorities/local/root.crt`.
[HTTPS local avec Caddy](https://caddyserver.com/docs/automatic-https#local-https)

## 5. Créer les comptes et vérifier une partie

Crée deux comptes de test. La commande te demande un mot de passe d'au moins
12 caractères sans l'afficher. Relance-la avec un autre nom pour chaque invité.

```bash
sudo -u dinorl /opt/dinorl/.venv/bin/python -m dinorl_engine.standalone.accounts --database /var/lib/dinorl/web.sqlite3 --username alice
sudo -u dinorl /opt/dinorl/.venv/bin/python -m dinorl_engine.standalone.accounts --database /var/lib/dinorl/web.sqlite3 --username bob
```

1. Depuis ton navigateur, ouvre `https://203.0.113.10/` avec ton IP et
   connecte-toi avec Alice. Crée un agent, entraîne-le sur **une unité**, puis attends que le
   checkpoint d'unité 1 apparaisse. Le worker calcule aussi les diagnostics
   du starter et de fin de run. Utilise « Actualiser les entraînements ».
2. Lance un match privé depuis ce checkpoint et ouvre le replay depuis la liste
   des matchs privés.
3. Connecte-toi avec Bob dans une fenêtre de navigation privée et vérifie que l'agent et le
   replay d'Alice sont absents de ses listes. Si tout fonctionne, transmets
   l'adresse et les accès à ton groupe.

Si une demande attend, consulte le journal du worker. Si plusieurs personnes
reçoivent « Trop de tentatives » à la connexion, espace les connexions. Avec
la configuration ci-dessus, le serveur web peut compter les connexions
derrière le proxy dans une même limite de dix tentatives sur quinze minutes.

```bash
sudo journalctl -u dinorl-web -u dinorl-worker -n 80 --no-pager
```

## Entretien de la bêta

Pour éviter qu'une interruption laisse un combat entre bots bloqué, programme
la récupération toutes les cinq minutes. Elle libère les demandes de combat
synchrone bloquées depuis plus de dix minutes. Le worker reprend ses propres
demandes.

```bash
sudo apt install -y cron
sudo tee /etc/cron.d/dinorl-recovery >/dev/null <<'EOF'
*/5 * * * * dinorl /opt/dinorl/.venv/bin/python -m dinorl_engine.standalone.jobs --database /var/lib/dinorl/web.sqlite3 --minutes 10 >/dev/null
EOF
sudo systemctl enable --now cron
```

Pour garder les essais, sauvegarde ensemble `/var/lib/dinorl`, le code installé
et les poids. Le [guide d'exploitation](STANDALONE-BETA.md) décrit la copie
cohérente, la restauration et la révocation des anciennes sessions.

## Mettre à jour la bêta après une modification locale

Une mise à jour remplace le code et son environnement Python dans `/opt/dinorl`.
Les comptes, budgets, entraînements, checkpoints et replays restent dans
`/var/lib/dinorl`. Les secrets et réglages du site restent dans `/etc/dinorl`,
`/etc/caddy` et les unités systemd. Préviens les testeurs d'une courte coupure.
Attends la fin des entraînements, évaluations, publications et matchs en cours
ou en attente. Un changement du moteur, de la configuration ou des dépendances
peut rendre une reprise incompatible avec la provenance d'un ancien checkpoint.

### 1. Envoyer et préparer la nouvelle version

Après tes vérifications locales, recrée l'archive de la section 1 depuis
PowerShell. Envoie-la sous un nom distinct. Remplace `ubuntu@203.0.113.10`
par ta commande SSH habituelle sous la forme `utilisateur@adresse`.

```powershell
scp $archive ubuntu@203.0.113.10:dinorl-beta-update.tar.gz
```

Si une modification ajoute un fichier utilisé en production **en dehors** des
chemins de l'archive de la section 1, ajoute-le à la liste passée à `tar.exe`.
Les fichiers sous `src/dinorl_engine`, dont les pages et ressources web, sont
déjà inclus. Garde l'archive comme trace de la version envoyée.

Sur Ubuntu, utilise la même session SSH jusqu'à la fin de la procédure. Prépare
la nouvelle arborescence à côté de la version en service et vérifie le starter
avant de lancer la coupure.

```bash
release_id=$(date -u +%Y%m%dT%H%M%SZ)
candidate="/opt/dinorl-next-$release_id"
previous="/opt/dinorl-previous-$release_id"
backup="/var/backups/dinorl/$release_id"
sudo mkdir -m 0755 "$candidate" &&
sudo tar --no-same-owner -xzf "$HOME/dinorl-beta-update.tar.gz" -C "$candidate" &&
test -f "$candidate/deploy/standalone_wsgi.py" &&
test -f "$candidate/configs/rl/s6.yaml" &&
test -f "$candidate/requirements.lock" &&
(cd "$candidate/artifacts/rl/starter-zero-v1" && sha256sum -c sha256sums.txt)
```

Relève le chemin du Python 3.12 déjà installé et la version de Gunicorn en
service. Cela fonctionne aussi quand Python 3.12 a été installé avec `uv`.

```bash
python312=$(/opt/dinorl/.venv/bin/python -c 'import sys; print(sys._base_executable)') &&
"$python312" --version &&
gunicorn_version=$(/opt/dinorl/.venv/bin/python -c 'from importlib.metadata import version; print(version("gunicorn"))') &&
printf 'Sauvegarde : %s\nAncienne version : %s\n' "$backup" "$previous"
```

Conserve les deux chemins affichés. Corrige tout échec avant de continuer.

### 2. Arrêter, sauvegarder et installer

Arrête les deux services et mets en pause la tâche de récupération si elle est
installée. La copie inclura l'intégralité des données, y compris les fichiers
annexes SQLite. Le dossier de sauvegarde est privé, car il contient le secret
de session.

```bash
sudo install -d -m 0700 /var/backups/dinorl "$backup" &&
sudo systemctl stop dinorl-web dinorl-worker &&
if sudo test -f /etc/cron.d/dinorl-recovery; then
    sudo mv /etc/cron.d/dinorl-recovery "$backup/dinorl-recovery"
fi
```

Si la tâche de récupération tournait déjà, attends qu'elle se termine.
`pgrep -af 'dinorl_engine[.]standalone[.]jobs'` permet de le vérifier.

Pour la première mise à jour qui ajoute les bots programmables, suis aussi
les étapes de [migration des checkpoints joueurs](BOTS-ENTRAINEMENT-DEPLOIEMENT.md).
Elles commencent avant l’arrêt de la version en service.

```bash
sudo tar -czf "$backup/state.tar.gz" -C / var/lib/dinorl etc/dinorl \
  etc/caddy/Caddyfile etc/systemd/system/dinorl-web.service \
  etc/systemd/system/dinorl-worker.service &&
sudo tar -tzf "$backup/state.tar.gz" >/dev/null
```

Si la sauvegarde réussit, bascule vers la nouvelle arborescence. Crée le `venv`
à son emplacement définitif pour que les commandes Gunicorn et Python des
services utilisent les bons chemins. Une installation neuve suit le nouveau
`requirements.lock`, y compris quand une dépendance en a été retirée.

```bash
cd /opt &&
sudo mv -T /opt/dinorl "$previous" &&
sudo mv -T "$candidate" /opt/dinorl &&
sudo "$python312" -m venv /opt/dinorl/.venv &&
torch_version=$(sed -n 's/^torch==//p' /opt/dinorl/requirements.lock) &&
sudo /opt/dinorl/.venv/bin/python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu "torch==$torch_version" &&
sudo /opt/dinorl/.venv/bin/python -m pip install -r /opt/dinorl/requirements.lock "gunicorn==$gunicorn_version" &&
sudo /opt/dinorl/.venv/bin/python -m pip install --no-deps -e /opt/dinorl &&
sudo /opt/dinorl/.venv/bin/python -m pip check
```

Si la version demande un changement explicite de configuration serveur ou une
migration, suis ses instructions avant le redémarrage. Après modification d'une
unité systemd, exécute `sudo systemctl daemon-reload`. Après modification du
Caddyfile, valide-le et recharge Caddy comme à la section 4.

### 3. Redémarrer et vérifier

```bash
sudo systemctl start dinorl-web &&
curl --retry 5 --retry-connrefused --retry-delay 2 --max-time 5 \
  -fsS -o /dev/null -w 'HTTP %{http_code}\n' http://127.0.0.1:8000/login &&
sudo systemctl start dinorl-worker &&
sudo systemctl status dinorl-web dinorl-worker --no-pager
```

Attends `HTTP 200` et vérifie que les deux services restent `active (running)`.
Si tu avais mis en pause la récupération, remets-la en place avec
`sudo mv "$backup/dinorl-recovery" /etc/cron.d/dinorl-recovery`. Ouvre ensuite
l'adresse HTTPS depuis ton PC avec un compte existant. Vérifie que le budget,
les agents, les checkpoints et un ancien replay sont accessibles. Si une
fonction de match ou d'entraînement a changé, vérifie aussi le parcours concerné
avec un compte de test. Garde la sauvegarde et l'ancienne version jusqu'à la fin
de ces vérifications.

### En cas d'échec

Consulte `sudo journalctl -u dinorl-web -u dinorl-worker -b -n 80 --no-pager`.
Si tu reviens à l'ancienne version, arrête les services, conserve l'installation
en échec pour diagnostic et remets l'ancienne à son chemin d'origine. Si la
bascule s'est interrompue entre les deux déplacements et que `/opt/dinorl` est
absent, le bloc remet directement l'ancien dossier en place.

```bash
cd /opt &&
sudo systemctl stop dinorl-web dinorl-worker &&
sudo test -d "$previous" &&
if sudo test -d /opt/dinorl; then
    sudo mv -T /opt/dinorl "/opt/dinorl-failed-$release_id"
fi &&
sudo mv -T "$previous" /opt/dinorl
```

Si tu as changé les réglages serveur, remets aussi les fichiers concernés à
leur version précédente. Si une migration rend les données incompatibles,
mets de nouveau en pause la tâche de récupération si elle a été réactivée.
Puis, avec les deux services toujours arrêtés, conserve les données actuelles
à part et restaure **ensemble** les bases et les runs du même point de sauvegarde.
Les opérations postérieures à la sauvegarde seront absentes de la copie restaurée.

```bash
sudo tar -tzf "$backup/state.tar.gz" >/dev/null &&
sudo mv -T /var/lib/dinorl "/var/lib/dinorl-failed-$release_id" &&
sudo tar -xzpf "$backup/state.tar.gz" -C / var/lib/dinorl &&
sudo -u dinorl /opt/dinorl/.venv/bin/python -m dinorl_engine.standalone.restore_sessions \
  --database /var/lib/dinorl/web.sqlite3
```

La révocation des sessions après restauration impose une nouvelle connexion
aux joueurs. Le [guide d'exploitation](STANDALONE-BETA.md) détaille les
contrôles d'intégrité et de reprise. Reprends ensuite les vérifications de
l'étape 3. Si l'échec est survenu avant le déplacement de `/opt/dinorl`,
utilise directement l'étape 3 pour redémarrer les services avec le code en place.

### Variante avec Git

Git permet de faire partir l'archive d'un commit précis. Sur ton PC, depuis
une copie séparée du dépôt avec le commit choisi, vérifie `git status --short`
et note `git rev-parse HEAD`. Assure-toi que les fichiers déployés sont présents
dans ce commit, en particulier le point d'entrée `deploy/standalone_wsgi.py` et
la configuration `configs/rl/s6.yaml`. Copie les poids vérifiés
`artifacts/rl/starter-zero-v1/weights.safetensors` depuis ton installation locale
dans cette copie. Ce fichier est ignoré par Git. Recrée ensuite l'archive de la
section 1 depuis cette copie et suis la procédure de mise à jour ci-dessus.

Si tu utilises un dépôt distant pour récupérer le commit sur Ubuntu, clone-le
dans un dossier de préparation séparé et fabrique l'archive depuis ce dossier
avec `tar -czf`, les mêmes chemins et le starter vérifié. Réserve `/opt/dinorl`
à la version installée que les deux services exécutent. Les secrets, les bases
et les runs doivent rester hors du dépôt.
