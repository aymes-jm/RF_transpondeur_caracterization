# RF Transpondeur Characterization

Simulation et caractérisation automatique d'un **transpondeur satellite
multi-porteuses**. Le projet génère un signal I/Q synthétique, détecte les
porteuses présentes dans le spectre, isole chacune d'elles, mesure ses
paramètres (rythme symbole, roll-off, modulation), la démodule, puis produit
une synthèse graphique.

L'ensemble est piloté par un orchestrateur qui rejoue le pipeline complet dans
un répertoire de run isolé et reproductible.

---

## Sommaire

- [Chaîne de traitement](#chaîne-de-traitement)
- [Prérequis](#prérequis)
- [Installation](#installation)
- [Démarrage rapide](#démarrage-rapide)
- [Utilisation détaillée](#utilisation-détaillée)
- [Fichiers et formats](#fichiers-et-formats)
- [Modulations et démodulation](#modulations-et-démodulation)
- [Reproductibilité](#reproductibilité)
- [Structure du dépôt](#structure-du-dépôt)

---

## Chaîne de traitement

| Étape | Script | Rôle | Sorties principales |
|:---:|---|---|---|
| 1 | `transponder.py` | Simule un transpondeur de 40 MHz contenant 3 à 20 porteuses indépendantes | `signal.bin`, `signal_params.json`, `spectrum.png` |
| 2 | `detect.py` | Détecte les supports fréquentiels par PSD de Welch + **CFAR** (OS-CFAR) | `carriers.json`, `detection.png` |
| 3 | `channelize.py` | Filtre passe-bande chaque porteuse, la ramène en bande de base et la décime | `channels/carrier_XX.bin`, `channels.png` |
| 4 | `analyze.py` | Mesure le rythme symbole, le roll-off et la modulation | `analysis.png`, `cyclospectrum.png` |
| 5 | `demodulate.py` | Corrige fréquence/phase, échantillonne les symboles et produit les bits | `symbols/carrier_XX.{iq,bits.txt,bitstream.txt}`, `constellations.png` |
| 6 | `summarize.py` | Figure de synthèse : spectre coloré par porteuse + vignettes | `summary.png` |
| 7 | `orchestrator.py` | Enchaîne les six étapes avec une graine et un manifeste rejouable | `orchestrator.log`, `orchestrator_run.json` |

```
transponder.py → detect.py → channelize.py → analyze.py → demodulate.py → summarize.py
                                    ↑
                            orchestrator.py
```

---

## Prérequis

- **Python 3.9+**
- **NumPy**, **SciPy**, **Matplotlib**

Le projet a été testé avec Python 3.10, NumPy 2.3, SciPy 1.16 et
Matplotlib 3.10.

Aucun matériel radio n'est nécessaire : tout le signal est simulé.

---

## Installation

```bash
git clone https://github.com/aymes-jm/RF_transpondeur_caracterization.git
cd RF_transpondeur_caracterization

python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy matplotlib
```

> En environnement sans écran, ajoutez `--no-show` (ou `--no-plot` selon le
> script) pour éviter l'ouverture de fenêtres. Les scripts basculent
> automatiquement sur le backend Matplotlib `Agg` si aucun affichage n'est
> disponible.

---

## Démarrage rapide

Lancer le pipeline complet avec une graine aléatoire :

```bash
python3 orchestrator.py
```

Chaque exécution crée un répertoire isolé :

```
runs/run_<date>_seed<graine>/
```

Pour rejouer exactement une simulation :

```bash
python3 orchestrator.py --seed 123456789
```

Pour écrire directement dans le répertoire courant (et nettoyer les anciennes
sorties) :

```bash
python3 orchestrator.py --workdir . --clean
```

Options utiles :

```bash
python3 orchestrator.py --duration 0.05 --carriers 8
python3 orchestrator.py --modulations QPSK,16QAM,32APSK
python3 orchestrator.py --quiet          # console réduite, journal complet
```

À la fin du run, ouvrir `summary.png` : le spectre du transpondeur y est
annoté avec les paramètres mesurés de chaque porteuse et une constellation
par porteuse.

---

## Utilisation détaillée

Les scripts s'exécutent **depuis le répertoire contenant les données**
(par défaut le répertoire courant). Chaque étape lit les sorties de la
précédente et enrichit `carriers.json`.

### 1. Simulation — `transponder.py`

```bash
python3 transponder.py --duration 0.1 --seed 1973
python3 transponder.py --carriers 12 --no-show
```

| Option | Défaut | Description |
|---|---|---|
| `--duration` | `0.1` | Durée du signal (s) |
| `--fs` | `50e6` | Fréquence d'échantillonnage (Hz) |
| `--bandwidth` | `40e6` | Bande du transpondeur (Hz) |
| `--carriers` | aléatoire | Nombre de porteuses (3 à 20) |
| `--modulations` | toutes | Liste séparée par des virgules |
| `--seed` | `1973` | Graine du générateur aléatoire |
| `--no-show` | — | Ne pas afficher le spectre |

Chaque porteuse a une bande de 100 kHz à 5 MHz, un SNR tiré dans une plage
dépendant de sa modulation, et le plancher de bruit présente 1 à 4
ondulations de 0,5 à 3 dB crête-à-crête.

### 2. Détection — `detect.py`

```bash
python3 detect.py
python3 detect.py --no-show --threshold-db 1.0
```

La PSD est estimée par la méthode de Welch, le plancher de bruit par un
OS-CFAR (filtre de percentile glissant) avec raffinement, puis les maxima
significatifs sont associés à un support fréquentiel. Pour chaque porteuse,
`carriers.json` reçoit notamment :

- `center_freq_hz`, `bandwidth_hz`, `occupied_band_hz` ;
- `snr_db`, `peak_psd_db`, `noise_psd_db`, `cfar_margin_db`.

### 3. Canalisation — `channelize.py`

```bash
python3 channelize.py
python3 channelize.py --oversampling 2.5 --no-plot
```

Chaque porteuse est filtrée dans le domaine fréquentiel puis décimée. Le
suréchantillonnage par défaut de **2,5×** la bande occupée (au lieu du strict
minimum) évite le repliement des statistiques `Re(y)²` / `Im(y)²` utilisées
pour distinguer QPSK et OQPSK. `carriers.json` est enrichi avec `iq_file`,
`iq_sample_rate_hz`, `decimation_factor`, etc.

### 4. Analyse — `analyze.py`

```bash
python3 analyze.py
python3 analyze.py --no-plot
```

Pour chaque porteuse :

1. **Rythme symbole** : largeur à -3 dB de la PSD (égale à `Rs` pour un
   SRRC), puis raffinement par cyclospectre de `|y|²`, `Re(y)²` et `Im(y)²`.
   La phase du pic cyclospectral est conservée pour le calage temporel.
2. **Roll-off** : ajustement de la PSD théorique SRRC, puis arrondi au jeu
   `{0,05 ; 0,10 ; 0,15 ; 0,20 ; 0,25}`.
3. **Modulation** : moments d'ordre 4/8, énergie de la raie `4f` et
   comparaison des cyclospectres I/Q (critère principal QPSK vs OQPSK).

Les champs `measured_symbol_rate_hz`, `measured_rolloff`,
`measured_modulation` et `measured_modulation_confidence` sont ajoutés à
`carriers.json`, avec un bloc `analysis` contenant les indicateurs de
qualité.

### 5. Démodulation — `demodulate.py`

```bash
python3 demodulate.py
python3 demodulate.py --sps 8 --no-plot
```

Le démodulateur corrige le CFO grossier puis fin (puissance M-ième :
M = 4 pour QPSK/OQPSK/16QAM/16APSK/32APSK, M = 8 pour 8PSK), applique le
filtre adapté SRRC et prélève les symboles aux instants fournis par la phase
du pic cyclospectral. Le cas OQPSK est traité spécifiquement (voie Q décalée
d'un demi-symbole, correction sur le signal continu avant prélèvement).

### 6. Synthèse — `summarize.py`

```bash
python3 summarize.py --no-show
```

Produit `summary.png` : spectre du transpondeur avec les bandes colorées par
porteuse, plancher de bruit en pointillés, et une vignette par porteuse
(Fc, Rs, roll-off, modulation, constellation).

---

## Fichiers et formats

### Signal global

| Fichier | Format |
|---|---|
| `signal.bin` | I/Q entrelacés, entiers signés **int16 little-endian** (`I0, Q0, I1, Q1, …`) |
| `signal_params.json` | Paramètres complets : `sample_rate_hz`, `duration_s`, porteuses simulées, échelle (`output.scale`), plancher de bruit… |

### Canaux par porteuse

| Fichier | Format |
|---|---|
| `channels/carrier_XX.bin` | I/Q entrelacés **int16 little-endian**, centrés en bande de base |
| `carriers.json` | Détection + canalisation + analyse + démodulation, par porteuse |

### Symboles démodulés

| Fichier | Format |
|---|---|
| `symbols/carrier_XX.iq` | Brut sans en-tête, **complex64** : `float32 I` puis `float32 Q` par symbole (8 octets/symbole), puissance moyenne unitaire |
| `symbols/carrier_XX.bits.txt` | Une chaîne de bits par symbole, avec en-tête de codage |
| `symbols/carrier_XX.bitstream.txt` | Flux de bits concaténé (les retours à la ligne ne font pas partie des données) |

### Arborescence d'un run

```
runs/run_YYYYMMDD_HHMMSS_seed<graine>/
├── signal.bin
├── signal_params.json
├── spectrum.png
├── carriers.json
├── detection.png
├── channels/
│   ├── carrier_00.bin
│   └── ...
├── channels.png
├── analysis.png
├── cyclospectrum.png
├── symbols/
│   ├── carrier_00.iq
│   ├── carrier_00.bits.txt
│   ├── carrier_00.bitstream.txt
│   └── ...
├── constellations.png
├── summary.png
├── orchestrator.log
└── orchestrator_run.json
```

`orchestrator_run.json` est le manifeste du run : graine, commandes exécutées,
durées, statuts et sorties attendues. Il permet de rejouer une exécution à
l'identique.

---

## Modulations et démodulation

| Modulation | Bits/symbole | Codage |
|---|:---:|---|
| QPSK | 2 | Gray sur les signes I/Q |
| OQPSK | 2 | Même table que QPSK, voie Q retardée d'un demi-symbole |
| 8PSK | 3 | Gray autour du cercle |
| 16QAM | 4 | Gray sur chaque voie I et Q |
| 16APSK | 4 | Index binaire naturel (non Gray), anneaux 4 + 12 |
| 32APSK | 5 | Index binaire naturel (non Gray), anneaux 4 + 12 + 16 |

L'ordre des bits est **MSB d'abord**. La phase absolue est résolue à une
symétrie près (π/2 pour QPSK/OQPSK/16QAM/16APSK/32APSK, π/4 pour 8PSK), car
le signal ne contient pas de préambule connu. Les tables de codage complètes
sont fournies dans `carriers.json` et dans l'en-tête des fichiers de bits.

---

## Reproductibilité

- `transponder.py` utilise une graine explicite (`--seed`, défaut `1973`).
- `orchestrator.py` tire une graine aléatoire au démarrage et l'écrit dans le
  nom du run, le journal et le manifeste. Utiliser `--seed` pour la réimposer.
- Chaque run est isolé dans `runs/`, ce qui évite d'écraser les résultats
  précédents.
- Les étapes peuvent être relancées indépendamment tant que `carriers.json`
  et les fichiers associés sont présents.

---

## Structure du dépôt

```
.
├── transponder.py               # Étape 1 — simulation du transpondeur
├── detect.py                    # Étape 2 — détection CFAR des porteuses
├── channelize.py                # Étape 3 — filtrage et décimation
├── analyze.py                   # Étape 4 — Rs, roll-off, modulation
├── demodulate.py                # Étape 5 — symboles et bits
├── summarize.py                 # Étape 6 — figure de synthèse
├── orchestrator.py              # Étape 7 — pipeline complet
├── detect_and_analyze_carriers.md  # Spécification détaillée du projet
└── README.md
```

Les sorties générées (`runs/`, `channels/`, `symbols/`, `*.bin`, `*.png`,
`*.log`, `*.json` de résultats) ne sont pas versionnées : voir `.gitignore`.
