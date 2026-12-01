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
- `surgeon check` dit si la machine peut charger le modèle, et `surgeon doctor` vérifie la RAM, les coeurs et le démon GPU avant une campagne.

<a id="protocols"></a>
### Protocoles statistiques

`surgeon pipeline` décide si un patch mérite d'être gardé. Les candidats (les valeurs `alpha` d'un modèle de patch) sont sélectionnés sur des jeux Dev appariés, puis confirmés une seule fois sur le jeu Test apparié, avec des tests appariés et des garde-fous. Le jeu Test ne peut pas être réutilisé par accident, et le garde-fou de sécurité ne peut pas être désactivé par un agent. Détails : [PIPELINE.md](docs/PIPELINE.md).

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

Pour compiler depuis les sources avec cargo (et les options CUDA ou Metal), voir [GUIDE.md](docs/GUIDE.md#install).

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

Le patch GGUF gère F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K et Q6_K. Les GGUF en plusieurs parties et en big-endian ne sont pas pris en charge. Détails et exactitude : [REFERENCE.md](docs/REFERENCE.md#formats).

<a id="backends"></a>
### Backends d'inférence

Le backend ne sert qu'aux mesures (`bench`, `eval`, `pipeline`) ; patcher n'en demande jamais.

| Backend | Ce que c'est |
| --- | --- |
| `auto` (défaut) | Le moteur Rust du GPU quand il est prêt (hipfire sur AMD, mistralrs sur NVIDIA et Apple Silicon), sinon llama-server (Vulkan, `surgeon backend install llama-cpp`, GPU Intel compris), native sans GPU. Jamais de repli silencieux sur le CPU quand un GPU est présent. |
| `native` | Rust pur sur le CPU, sur un dossier SafeTensors. |
| `llama` | llama.cpp `llama-completion` / `llama-cli` sur un fichier GGUF. |
| `llama-server` | Le serveur llama.cpp ; repli GPU universel (Vulkan). |
| `mistralrs` | mistral.rs, intégré à `surgeon` avec `--features cuda` ou `metal`. |
| `hipfire` | Démon externe pour les GPU AMD (HIP/ROCm). |

`surgeon backend detect` montre ce que la machine offre. Voir [BACKENDS.md](docs/BACKENDS.md).

<a id="agents"></a>
## Agents et MCP

`surgeon mcp` est un serveur MCP sur stdio. Il sert vingt-trois outils, qui renvoient la même enveloppe que `--json` : `surgeon_check`, `surgeon_inspect`, `surgeon_apply`, `surgeon_eval`, `surgeon_extract`, `surgeon_bench`, `surgeon_autotune`, `surgeon_diff`, `surgeon_lora`, `surgeon_pipeline`, `surgeon_graph`, `surgeon_backends`, `surgeon_restore`, `surgeon_compose`, `surgeon_doctor`, `surgeon_files`, `surgeon_workspace`, `surgeon_causal_trace`, `surgeon_checkpoint`, `surgeon_sweep`, et les outils du studio `record_finding`, `show_in_3d` et `update_plan`.

Garde-fous : les outils ne touchent que les dossiers donnés avec `--allow-dir` (ou `--allow-read`), `--read-only` refuse les écritures, et une sauvegarde est obligatoire sauf avec `--allow-no-backup`. Déclaration dans Claude Code, Codex ou Cursor : [MCP.md](docs/MCP.md) et [AGENTS.md](docs/AGENTS.md). L'application de bureau (`surgeon-gui`) fait tourner l'agent elle-même : [STUDIO.md](docs/STUDIO.md).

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
