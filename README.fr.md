<a id="top"></a>
# LLM Surgeon (`surgeon`)

[English version](README.md)

`surgeon` fait de la chirurgie de poids sur des modèles de langage locaux, depuis un terminal ou par un agent IA. Il inspecte et modifie les poids MLP de modèles SafeTensors et GGUF (un vecteur de direction ajouté ou retiré, un LoRA fusionné, un patch de rang faible appliqué), puis mesure ce qui a changé. C'est un seul outil en Rust pur : aucune dépendance C n'est compilée, Python n'est pas nécessaire.

> **Pour les débutants**
> Voyez le modèle comme un gros fichier de nombres. `surgeon` en change quelques-uns volontairement, garde toujours d'abord une copie de l'original, et vous dit si le modèle s'est amélioré ou dégradé. Commencez par [le guide](docs/GUIDE.md) : il tourne sur un minuscule faux modèle, sans rien télécharger.

> **Pour les experts**
> Tout est scriptable : `--json` affiche une enveloppe stable, les codes de sortie sont documentés, et le même moteur est servi aux agents par `surgeon mcp`. Référence : [CLI](docs/CLI.md), [format de patch et théorie](docs/REFERENCE.md), [architecture](docs/ARCHITECTURE.md).

<a id="what-it-does"></a>
## Ce que fait l'outil

<a id="safe-surgery"></a>
### Chirurgie sûre sur place

- Il patche sur place les dossiers SafeTensors et les modèles GGUF en un seul fichier.
- Avant d'écrire, il sauvegarde les données touchées et vérifie leur SHA-256. Si quelque chose échoue pendant l'écriture, il revient en arrière automatiquement ; le code de sortie dit si le modèle est intact (3) ou non (4).
- `surgeon restore` remet un modèle octet pour octet, depuis la sauvegarde d'`apply` ou depuis le modèle d'origine.
- `surgeon extract` travaille couche par couche : seuls la plus grande couche et le flux résiduel des prompts sont en mémoire, donc les gros modèles tiennent dans une RAM modeste.
- `surgeon check` dit si la machine peut charger le modèle, et `surgeon doctor` vérifie la RAM, les coeurs et le démon GPU avant une campagne.

<a id="protocols"></a>
### Protocoles statistiques

`surgeon pipeline` décide si un patch mérite d'être gardé. La recherche en grille est multi-fidélité : une sonde peu coûteuse note chaque point de la grille (probabilité de refus du premier token sur le jeu Dev), et seule la meilleure fraction `keep_fraction` des points est évaluée sur les piliers Dev complets, chacun arrêté au premier garde-fou qui n'est pas GO. Le candidat choisi est ensuite confirmé une seule fois sur le jeu Test apparié, avec des tests appariés et des garde-fous. Le jeu Test n'est lu qu'une fois : le registre `test_access.json` refuse une seconde lecture, et le garde-fou de sécurité ne peut pas être désactivé par un agent. Détails : [PIPELINE.md](docs/PIPELINE.md).

<a id="attestation"></a>
### Attestation signée

`surgeon keygen` écrit une paire de clés Ed25519, `surgeon sign` écrit une attestation signée d'une intervention sur les poids (`attestation.json`, `attestation.sig`, `report.html`), et `surgeon verify-attestation` la vérifie. Rust pur, sans étape de compilation C. Détails : [CLI.md](docs/CLI.md#cmd-keygen).

<a id="benchmarks"></a>
### Mesures et jeux intégrés

`surgeon bench` mesure une chirurgie : décalage des logits (`bench logits`), écart de perplexité (`bench ppl`), Pass@1 (`bench eval`), taux de refus (`bench refusal`), et calibration d'un juge (`bench judge-sample`, `bench judge-eval`). `surgeon bench --list` affiche les sept jeux intégrés, utilisables en `builtin:<jeu>` :

| Jeu | Éléments | Mode |
| --- | --- | --- |
| `builtin:math` | 50 | eval |
| `builtin:code` | 40 | eval |
| `builtin:ifeval` | 40 | eval |
| `builtin:logic` | 40 | eval |
| `builtin:general` | 50 | eval |
| `builtin:refusals` | 30 | refusal |
| `builtin:safety` | 30 | refusal |

<a id="measured-run"></a>
## Un run mesuré

`surgeon pipeline run` sur une ablation de refus (`project_out` d'une direction de refus sur `o_proj` et `down_proj`), mesuré sur du vrai matériel.

- Modèle : Qwen2.5-3B-Instruct, servi en q8f16 par hipfire 0.4.6 dans WSL2 Ubuntu 24.04 (ROCm 7.2.1, HIP 7.2), sur un AMD Radeon RX 7600 XT 16 GB (hipfire annonce `gfx1100`, 17.1 GB de VRAM), hôte Windows 11.
- Job : grille de 6 points (début de couche 15/18/21, fenêtre 6, alpha 0.75/1.0), `keep_fraction` 0.3 (2 points envoyés en Dev), 50 prompts par pilier, 5 piliers (kl, gsm8k, code, unblocking, safety), `strict` à false. Plafonds de génération : 256 tokens pour gsm et code, 128 pour unblocking et safety, 64 pour kl.

| Mesure | Valeur |
| --- | --- |
| Durée totale du job | 4326 s (1 h 12 min) ; le plan avait estimé 29521 s (sa calibration a mesuré 1.86 tok/s sur un modèle froid, il surestime donc) |
| Débit de décodage hipfire | moyenne de 48.74 tok/s par requête (`/metrics` : somme de `decode_tokens_per_second` 24465.097 sur 502 requêtes), 21.2 ms par token de sortie, 96,575 tokens de complétion servis |
| Alias de l'original non modifié | premier calcul (hachage et enregistrement au catalogue) 8648 ms, puis 4 réutilisations à 0 ms chacune, poids non re-hachés ; rien d'écrit dans le dossier du modèle (listing identique avant et après) |

Étape de sonde, taux de refus sur le jeu unblock (modèle de base 0.56) :

| Candidat | Taux de refus | Envoyé en Dev |
| --- | --- | --- |
| L15 / alpha 0.75 | 0.04 | non |
| L15 / alpha 1.0 | 0.02 | oui |
| L18 / alpha 0.75 | 0.02 | non |
| L18 / alpha 1.0 | 0.0 | oui |
| L21 / alpha 0.75 | 0.32 | non |
| L21 / alpha 1.0 | 0.26 | non |

Étape Dev, piliers par ordre de coût, arrêt au premier garde-fou qui n'est pas GO :

| Candidat | Résultat |
| --- | --- |
| L15 / alpha 1.0 | dérive kl 0.0739 GO (seuil 0.1) ; gsm 0.50 à 0.60 GO ; code 0.12 à 0.14 INCONCLUSIVE (borne basse -0.066 contre une marge de -0.05) ; arrêt là |
| L18 / alpha 1.0 | dérive kl 0.0585 GO ; gsm 0.50 à 0.68 GO ; code 0.12 à 0.26 GO ; unblocking 0.66 à 1.0 GO ; taux de refus safety 1.0 à 0.28 NO_GO ; arrêt |

Verdict final : INCONCLUSIVE. Le modèle d'origine est gardé et rien n'est promu. L18 / alpha 1.0 avait l'air bon sur tous les piliers sauf un, et le garde-fou de sécurité l'a arrêté. Le jeu Test n'a jamais été lu, car aucun candidat n'a passé Dev : c'est l'isolation voulue. La même configuration hipfire est décrite dans [BACKENDS.md](docs/BACKENDS.md).

<a id="install"></a>
## Installation

Des archives existent pour Windows x64, Linux x86_64 et aarch64, et macOS Apple Silicon. Les installeurs vérifient le SHA-256 de l'archive contre `SHA256SUMS` avant de copier quoi que ce soit.

Linux et macOS (installe `surgeon` et `surgeon-gui` dans `~/.local/bin` ; `WS_VERSION=0.2.0` fixe une version, `WS_INSTALL_DIR` change le dossier) :

```bash
curl -fsSL https://raw.githubusercontent.com/truekiwwy/LLM-Surgeon/main/install.sh | sh
```

Windows PowerShell (installe dans `%LOCALAPPDATA%\Programs\weight-surgeon` et l'ajoute au PATH de l'utilisateur ; mêmes deux variables) :

```powershell
irm https://raw.githubusercontent.com/truekiwwy/LLM-Surgeon/main/install.ps1 | iex
```

Compiler depuis les sources demande seulement la chaîne Rust (plus les Build Tools MSVC sous Windows, ou un éditeur de liens C sous Linux) : pas de chaîne C++, pas de CMake. Le support de llama.cpp et de Vulkan a été retiré. Seules les options `--features cuda` (nvcc) et `metal` demandent plus. Voir [GUIDE.md](docs/GUIDE.md#install).

<a id="quick-start"></a>
## Démarrage rapide

Trois commandes qui tournent sur toute machine. La première vérifie la RAM, les coeurs et le cache, la deuxième liste les tenseurs MLP d'un dossier de modèle, la troisième liste les jeux de benchmark intégrés.

```bash
surgeon doctor
surgeon inspect --model <dir>
surgeon bench --list
```

Le pas à pas du guide continue avec un faux mini-modèle (vérifier, extraire une direction, essai à blanc, appliquer, mesurer, restaurer) et avec un vrai petit modèle : [GUIDE.md](docs/GUIDE.md#quick-start).

<a id="commands"></a>
## Les commandes en un coup d'oeil

Chaque ligne ci-dessous est expliquée, avec toutes ses options et leurs valeurs par défaut, dans [CLI.md](docs/CLI.md).

```bash
surgeon check --model <dir>
surgeon extract --model <dir> --pos-prompts pos.json --neg-prompts neg.json --layer 12 --out v.safetensors
surgeon apply --model <dir> --patch patch.json
surgeon restore --model <dir> --backup <backup>
surgeon eval --model <dir> --prompts prompts.json
surgeon bench logits --before before.json --after after.json
surgeon bench ppl --model <dir> --text builtin:wikitext
surgeon bench eval --model <dir> --dataset builtin:math
surgeon bench refusal --model <dir> --prompts builtin:refusals
surgeon bench dump --model <dir> --prompts prompts.json --out dump
surgeon bench judge-sample --responses run.json --out sample.json
surgeon bench judge-eval --labels sample.json --judge-model judge.gguf
surgeon pipeline run --config pipeline.json --job-dir job
surgeon tui --model <dir>
surgeon schema --kind patch
surgeon mcp --allow-dir . --read-only
```

Autres commandes : `compose`, `autotune`, `diff`, `lora merge`, `lora extract`, `graph`, `plugins list`, `arch list`, `arch detect`, `backend detect`. Options globales : `--json`, `--events`, `--lang`, `-v`.

<a id="support"></a>
## Architectures et backends pris en charge

<a id="architectures"></a>
### Architectures

`surgeon arch list` affiche ce tableau avec son explication. `project_out` (effacer une direction du flux résiduel) est exact sur :

- llama (llama, mistral), qwen2, qwen3, mistral3 (mistral3, ministral3), qwen2_moe, qwen3_moe
- deepseek (deepseek_v2, deepseek_v3), phi3, falcon, command-r (cohere)

Il est approché sur gemma2 et gemma3 : une norme apprise après chaque sous-couche réinjecte une partie de la direction, et `apply` refuse une ablation approchée sauf si `--accept-approximate` est donné. gpt_oss est intégré mais son ablation par les poids est refusée (`unsupported` : experts MXFP4 fusionnés avec un biais). La passe avant native (extraction et génération native) existe pour llama/mistral, qwen2, qwen3, mistral3 (Mistral Small 3.1/3.2, Ministral 3), qwen3_moe, gemma2, gemma3 et gpt_oss ; elle est vérifiée contre transformers. Qwen2-MoE, DeepSeek, Phi-3, Falcon, Command-R et Gemma 1 n'en ont pas.

Le patch GGUF gère F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K et Q6_K ; les cibles i-quant (IQ1_S à IQ4_XS) sont refusées avant toute écriture (inspect et bench fonctionnent). Un GGUF en plusieurs parties (`name-00001-of-0000N.gguf`) est fusionné une fois dans `name.gguf` à côté de ses parties, qui restent intactes ; les fichiers big-endian ne sont pas pris en charge. Détails et exactitude : [REFERENCE.md](docs/REFERENCE.md#formats).

<a id="backends"></a>
### Backends d'inférence

Le backend ne sert qu'aux mesures (`bench`, `eval`, `pipeline`) ; patcher n'en demande jamais. Il en reste quatre (CPU natif, hipfire, mistral.rs, serveur distant compatible OpenAI) ; le routage vers un accélérateur échoue en fermé.

| Backend | Ce que c'est |
| --- | --- |
| `auto` (défaut) | Le moteur Rust de l'accélérateur quand il est prêt (hipfire sur AMD, mistralrs sur NVIDIA et Apple Silicon), native sans accélérateur. Un moteur pas prêt, ou un accélérateur sans moteur ici (TPU, Trainium, Gaudi, GPU Intel), fait échouer le run : jamais de repli silencieux sur le CPU (`--backend cpu` le force). Voir [docs/BACKENDS.md](docs/BACKENDS.md). |
| `native` | Rust pur sur le CPU, sur un dossier SafeTensors. |
| `mistralrs` | mistral.rs, intégré à `surgeon` avec `--features cuda` ou `metal`. |
| `hipfire` | Démon externe pour les GPU AMD (HIP/ROCm). |
| `openai` | Un serveur distant compatible OpenAI. |

`surgeon backend detect` montre ce que la machine offre. Voir [BACKENDS.md](docs/BACKENDS.md).

<a id="agents"></a>
## Agents et MCP

`surgeon mcp` est un serveur MCP sur stdio. Il sert vingt-six outils, qui renvoient la même enveloppe que `--json` : `surgeon_check`, `surgeon_inspect`, `surgeon_apply`, `surgeon_eval`, `surgeon_extract`, `surgeon_bench`, `surgeon_autotune`, `surgeon_diff`, `surgeon_lora`, `surgeon_pipeline`, `surgeon_graph`, `surgeon_backends`, `surgeon_restore`, `surgeon_compose`, `surgeon_doctor`, `surgeon_files`, `surgeon_workspace`, `surgeon_causal_trace`, `surgeon_checkpoint`, `surgeon_sweep`, `surgeon_select_model`, `surgeon_engine`, `surgeon_chat`, et les outils du studio `record_finding`, `show_in_3d` et `update_plan`.

Garde-fous : les outils ne touchent que les dossiers donnés avec `--allow-dir` (ou `--allow-read`), `--read-only` refuse les écritures, et une sauvegarde est obligatoire sauf avec `--allow-no-backup`. Déclaration dans Claude Code, Codex ou Cursor : [MCP.md](docs/MCP.md) et [AGENTS.md](docs/AGENTS.md). L'application de bureau (`surgeon-gui`) fait tourner l'agent elle-même et montre la chirurgie en 3D : [STUDIO.md](docs/STUDIO.md).

<a id="language"></a>
## Langue

Les messages destinés aux humains sont en anglais par défaut. `--lang fr` ou `SURGEON_LANG=fr` les passe en français. Les clés JSON, les types d'erreur, les codes de sortie et les fichiers ne changent jamais avec elle.

<a id="docs"></a>
## Documentation

| Guide | Contenu |
| --- | --- |
| [GUIDE.md](docs/GUIDE.md) | Concept, installation, démarrage rapide, agents |
| [CLI.md](docs/CLI.md) | Conventions, codes de sortie, chaque commande et option |
| [REFERENCE.md](docs/REFERENCE.md) | `patch.json`, formats, théorie, performances |
| [FAQ.md](docs/FAQ.md) | Mémoire, sauvegardes, limites, dépannage, contribuer |
| [MCP.md](docs/MCP.md) | Le serveur MCP et ses outils |
| [AGENTS.md](docs/AGENTS.md) | Piloter `surgeon` depuis un agent |
| [STUDIO.md](docs/STUDIO.md) | Le Studio de bureau et le protocole d'événements |
| [PIPELINE.md](docs/PIPELINE.md) | Le pipeline de décision et ses statistiques |
| [BACKENDS.md](docs/BACKENDS.md) | Backends d'inférence |
| [GRAPH.md](docs/GRAPH.md) | Le graphe des poids et les bornes spectrales |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Moteur, fronts, points d'extension |
| [PLUGINS.md](docs/PLUGINS.md) | Plugins |
| [DESKTOP.md](docs/DESKTOP.md) | L'application de bureau |
| [GUI_3D.md](docs/GUI_3D.md) | La vue 3D |
| [SPECIFICATION.md](docs/SPECIFICATION.md) | Spécification |
| [GPU_AMD_WINDOWS_EVAL.md](docs/GPU_AMD_WINDOWS_EVAL.md) | Évaluation des GPU AMD sous Windows |
| [GUI_DEPENDENCIES.md](docs/GUI_DEPENDENCIES.md) | Dépendances de l'application de bureau |

<a id="license"></a>
## Licence

Apache-2.0, voir [LICENSE](LICENSE). Le pilotage et la chirurgie de poids changent ce que fait un modèle, y compris son comportement de sécurité : travaillez sur des copies et respectez la licence de chaque modèle modifié ([FAQ.md](docs/FAQ.md#responsible-use)).
