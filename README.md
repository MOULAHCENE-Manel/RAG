# RAG

Assistant documentaire RAG (*Retrieval-Augmented Generation*) conçu pour les exigences des
projets d'entreprise en France et dans l'Union européenne : droits d'accès hérités des sources,
réponses sourcées et vérifiables, qualité mesurée en continu, traçabilité complète et
hébergement souverain.

- **Sécurité** : les droits de lecture des sources (partages de fichiers, Confluence, SharePoint)
  sont appliqués *avant* la recherche. Un document interdit n'est jamais scoré, jamais envoyé au
  modèle, jamais cité.
- **Réponses sourcées** : chaque affirmation renvoie à un extrait numéroté et cliquable. Sans
  source suffisante, le système répond « je ne sais pas ».
- **Recherche hybride** : BM25 et recherche vectorielle, fusion RRF, reranking.
- **Qualité mesurée** : golden dataset, métriques RAGAS, métriques de sécurité (fuites de droits,
  abstention), seuils de non-régression en CI, retours utilisateurs.
- **Observabilité** : une trace par requête (étapes chronométrées, extraits et scores, modèle,
  tokens, coût), tableau de bord intégré, export OpenTelemetry.
- **Souveraineté** : modèles locaux (Ollama, vLLM) ou hébergés en UE (Mistral, Azure OpenAI
  région France), journal d'audit infalsifiable, outillage RGPD.
- **Mode agentique** : décomposition des questions complexes en sous-questions.

## Sommaire

1. [Démarrage rapide](#démarrage-rapide)
2. [Architecture](#architecture)
3. [Techniques mises en œuvre](#techniques-mises-en-œuvre)
4. [Évaluation](#évaluation)
5. [Observabilité](#observabilité)
6. [API](#api)
7. [Configuration](#configuration)
8. [Déploiement](#déploiement)
9. [Limites connues](#limites-connues)

Documentation détaillée : [Architecture](docs/ARCHITECTURE.md) ·
[Évaluation](docs/EVALUATION.md) · [Observabilité](docs/OBSERVABILITE.md) ·
[Conformité](docs/CONFORMITE.md)

---

## Démarrage rapide

### Prérequis

- Python 3.10 ou plus récent.
- Un fournisseur de modèles, au choix :
  - **Ollama** (local, gratuit, aucune donnée ne quitte le poste) : installer
    [Ollama](https://ollama.com), puis `ollama pull qwen2.5:7b` et `ollama pull bge-m3` ;
  - **Groq + Gemini** (offres gratuites, rien à installer) : une clé
    [Groq](https://console.groq.com/keys) pour le LLM et une clé
    [Google AI Studio](https://aistudio.google.com/apikey) pour les embeddings ;
  - **Mistral** (UE), **Azure OpenAI**, ou tout serveur compatible OpenAI ;
  - aucun : le mode `extractive` fonctionne sans modèle (utilisé par la CI).

> Les offres gratuites de Groq et Gemini conviennent aux documents fictifs fournis, pas à des
> documents confidentiels : serveurs hors UE et, pour Gemini gratuit, réutilisation possible des
> contenus. Pour des données réelles, utiliser un modèle local, Mistral ou une offre payante avec
> engagement de non-réutilisation.

### Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
```

```bash
pip install -e ".[dev,ragas]"
```

```bash
cp .env.example .env
```

Sous Windows : `python -m venv .venv`, `.venv\Scripts\activate`, `copy .env.example .env`.

Le fichier `.env` est préconfiguré pour Ollama. Pour Groq + Gemini, décommenter l'option B et
renseigner les deux clés. Vérifier ensuite la configuration :

```bash
rag doctor
```

### Premiers pas

Indexer le corpus d'exemple (documents fictifs, droits définis par dossier : public, rh, it,
finance) :

```bash
rag sync data/sample
```

Poser la même question avec deux identités différentes :

```bash
rag query "Quel est le salaire d'un ingénieur confirmé ?" --user carla --groups rh
```

```text
Un ingénieur confirmé perçoit un salaire annuel brut de 52 000 à 62 000 euros [1].
  [1] Grille des salaires 2026
```

```bash
rag query "Quel est le salaire d'un ingénieur confirmé ?" --user alice --groups commercial
```

```text
Je ne sais pas : les documents auxquels vous avez accès ne contiennent pas d'information
suffisante pour répondre à cette question.
```

Alice n'appartient pas au groupe `rh` : la grille des salaires est exclue avant la recherche.

### Interface web

```bash
rag serve
```

Ouvrir http://localhost:8000 (page active avec `RAG_DEV_UI=true`, réservée au développement).

- **Assistant** : choix d'une identité de test (en production, l'identité vient du SSO),
  question en mode standard ou agentique, réponse avec citations, raison d'une éventuelle
  abstention, retour « utile / pas utile ».
- **Observabilité** : indicateurs agrégés, temps par étape, causes d'abstention, liste des
  requêtes et, pour chacune, le déroulé chronologique et les extraits retenus avec leurs scores.

### Tests et évaluation

```bash
pytest -q
```

```bash
rag eval --data data/sample --thresholds eval/thresholds.json --ragas
```

Les rapports sont écrits dans `reports/`.

---

## Architecture

```
 Sources (fichiers, Confluence, SharePoint)
   │  connecteur : contenu + droits de lecture de la source
   ▼
 Ingestion : extraction → découpage → embeddings → SQLite + index BM25 / vectoriel
   (incrémentale : empreinte du contenu, mise à jour des droits seuls, suppressions propagées)

 Utilisateur ──(jeton SSO)──▶ API
   1. Garde-fous en entrée : longueur, injection de prompt, masquage des PII dans les traces
   2. Pré-filtrage : documents autorisés (utilisateur + groupes) ∩ filtres de métadonnées
   3. BM25 ∥ recherche vectorielle, restreintes aux extraits autorisés
   4. Fusion RRF → reranking (score de pertinence 0–1)
   5. Revérification des droits sur le résultat final
   6. Pertinence < seuil → « je ne sais pas » (aucun appel au modèle)
   7. Mise à l'écart des extraits contenant des instructions (injection indirecte)
   8. Génération avec citations numérotées
   9. Contrôles en sortie : citations valides, réponse non citée rejetée, ancrage
   ▼
 Réponse + citations + mention « générée par IA » + trace_id
 Trace (étapes, extraits, scores, tokens, coût) → SQLite, journal JSON, OpenTelemetry
 Journal d'audit chaîné (qui a consulté quoi)
```

Le détail des modules est dans [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Techniques mises en œuvre

### Ingestion

**Extraction.** PDF (texte par page, pour citer la page), Word (paragraphes et tableaux),
e-mails `.eml` (en-têtes et corps), HTML, Markdown, texte.

**Découpage récursif.** Le texte est découpé par paragraphes, puis par phrases si un paragraphe
dépasse la taille cible (`RAG_CHUNK_SIZE`, 1 000 caractères par défaut). Un chevauchement
(`RAG_CHUNK_OVERLAP`, 150 caractères) reprend la fin de l'extrait précédent pour ne pas couper
une idée en deux. Un extrait ne traverse jamais une frontière de page.

**Contextual chunking.** Le titre du document est ajouté au texte indexé de chaque extrait.
Un extrait comme « le délai est d'un mois » devient retrouvable par une question sur les congés,
parce que le titre « Guide des congés » est indexé avec lui.

**Ingestion incrémentale.** Chaque document porte une empreinte SHA-256 de son contenu. À la
synchronisation :

| Situation | Action |
|---|---|
| Contenu inchangé, droits inchangés | rien (`unchanged`) |
| Seuls les droits changent | mise à jour immédiate des droits, sans recalcul des embeddings (`acl_updated`) |
| Contenu modifié | ré-indexation du document (`updated`) |
| Droits retirés à la source | retrait de l'index (`revoked`) |
| Document supprimé à la source | suppression du document, des extraits et des vecteurs |

### Droits d'accès

Les droits viennent de la source et sont stockés avec chaque document :

| Source | Origine des droits |
|---|---|
| Partage de fichiers | `_acl.json` par dossier (hérité par les sous-dossiers), `<fichier>.acl.json` au niveau fichier |
| Confluence | restrictions de lecture de la page, à défaut groupes de l'espace |
| SharePoint | permissions Microsoft Graph de chaque fichier (object IDs Entra ID) |

```json
{"groups": ["rh"], "users": ["ceo"], "metadata": {"confidentialite": "confidentiel"}}
```

Règles appliquées :

- **Refus par défaut** : un document sans droits explicites n'est pas indexé.
- **Pré-filtrage** : l'ensemble des documents autorisés est calculé *avant* la recherche, puis
  intersecté avec les filtres de métadonnées de la requête. BM25 ne score que les extraits de cet
  ensemble ; la recherche vectorielle applique un masque sur la matrice des embeddings. Filtrer
  après la recherche laisserait des contenus interdits atteindre le prompt, les journaux ou les
  caches.
- **Défense en profondeur** : les droits sont revérifiés sur le résultat final ; tout écart est
  journalisé comme incident.
- **Pas de passe-droit** : le rôle `admin` ne donne pas accès aux contenus des documents.
- **Citations protégées** : `GET /documents/{id}` répond 404 (et non 403) si l'utilisateur n'a
  pas le droit, pour ne pas révéler l'existence du document.

### Recherche hybride

**BM25** (lexical). Score classique d'Okapi BM25 (k1 = 1,5, b = 0,75) sur des termes normalisés
(minuscules, accents retirés, mots vides français retirés, racinisation légère des pluriels).
Efficace sur les termes exacts : références, noms propres, sigles, montants.

**Recherche vectorielle** (sémantique). Similarité cosinus entre l'embedding de la question et
ceux des extraits. Retrouve les reformulations et synonymes (« télétravail » / « travail à
distance »). Les embeddings des questions sont mis en cache.

**Fusion RRF** (*Reciprocal Rank Fusion*). Chaque liste de résultats contribue au score d'un
extrait selon son rang : `score = Σ wᵢ / (k + rangᵢ)`, avec k = 60. RRF ne dépend que des rangs,
ce qui évite de normaliser des scores BM25 et cosinus qui ne sont pas sur la même échelle.
Les 30 meilleurs candidats (`RAG_CANDIDATES_K`) passent au reranking.

**Reranking.** Les candidats sont réordonnés par un modèle plus précis, et reçoivent un score de
pertinence entre 0 et 1 :

- `cross_encoder` : modèle cross-encoder local (`BAAI/bge-reranker-v2-m3`, multilingue) qui lit
  la question et l'extrait ensemble ; c'est l'option recommandée en production ;
- `lexical` (par défaut, sans dépendance) : couverture des termes de la question pondérée par
  leur IDF, combinée à la similarité vectorielle
  (`w × couverture + (1 − w) × cosinus`, `w = RAG_RERANK_LEXICAL_WEIGHT`). Une question portant
  sur un terme absent des documents obtient un score faible.

Les 5 meilleurs extraits (`RAG_TOP_K`) sont transmis au générateur.

### Génération

**Abstention avant le modèle.** Si le meilleur score de reranking est inférieur à
`RAG_MIN_RELEVANCE` (0,2), le système répond « je ne sais pas » sans appeler le LLM : moins
d'hallucinations, de coût et de latence.

**Prompt contraint.** Le modèle reçoit uniquement les extraits autorisés, numérotés `[1]`,
`[2]`…, avec la consigne de ne répondre qu'à partir de ces extraits, de citer chaque affirmation
et de répondre « je ne sais pas » si l'information manque.

**Validation des citations.** Les formats produits par les différents modèles (`【1†source】`,
`[1, 2]`, `[1-3]`, `[Source 1]`) sont normalisés en `[n]`. Les numéros qui ne correspondent à
aucun extrait sont supprimés et signalés. En mode strict (`RAG_STRICT_CITATIONS=true`), une
réponse sans aucune citation valide est remplacée par une abstention.

**Ancrage** (*groundedness*). Part des phrases de la réponse dont la majorité des termes figure
dans les extraits cités. Un ancrage faible produit un avertissement dans la réponse.

**Garde-fous.**

| Risque | Traitement |
|---|---|
| Injection de prompt directe (« ignore les instructions… ») | question bloquée et journalisée |
| Injection indirecte (instructions cachées dans un document) | extrait écarté avant le prompt |
| Données personnelles dans les questions | masquées dans les traces (e-mail, téléphone, IBAN, n° de sécurité sociale, carte bancaire) |
| Citations inventées | supprimées, avertissement |

**Mention IA.** Chaque réponse porte `ai_generated: true` et une mention destinée à
l'utilisateur (transparence, article 50 de l'AI Act).

**Générateur extractif.** Sans LLM, la réponse est composée des phrases des extraits les plus
proches de la question, citées mot pour mot. Utile pour la CI et les environnements sans modèle.

### Mode agentique

Pour les questions à plusieurs volets (`"mode": "agentic"`) :

1. **Planification** : le LLM décompose la question en sous-questions autonomes (4 au plus).
2. **Recherche** : une recherche hybride par sous-question, chacune soumise aux droits de
   l'utilisateur.
3. **Reformulation** : si une sous-question ne donne rien de pertinent, elle est reformulée
   puis relancée une fois.
4. **Synthèse** : les extraits sont entrelacés (le meilleur de chaque sous-question d'abord),
   dédupliqués, puis passés au générateur avec les mêmes contrôles qu'en mode standard.

Les étapes (`agent_plan`, `agent_search`) apparaissent dans la trace.

### Sécurité de la plateforme

- **Authentification** : JWT signé HS256 (développement) ou OIDC avec clés JWKS (Entra ID,
  Keycloak, Okta). Les groupes sont lus dans la claim `groups`.
- **Rôles** : `ingestor` (documents), `auditor` (traces, métriques, audit), `dpo` (outillage
  RGPD), `admin`.
- **Journal d'audit chaîné** : chaque entrée contient l'empreinte de la précédente ; toute
  modification a posteriori est détectée (`rag audit-verify`).

---

## Évaluation

L'évaluation combine trois niveaux, détaillés dans [docs/EVALUATION.md](docs/EVALUATION.md).

**1. Hors ligne, avec RAGAS.** Un LLM juge note les réponses du golden dataset
(`eval/golden.jsonl`) :

| Métrique | Ce qu'elle mesure | Calcul |
|---|---|---|
| Faithfulness | la réponse est-elle fidèle aux extraits ? | affirmations de la réponse justifiées par le contexte / affirmations totales |
| Answer relevancy | la réponse traite-t-elle la question ? | similarité entre la question et des questions régénérées à partir de la réponse |
| Context relevance | les extraits récupérés sont-ils utiles ? | note de pertinence du contexte attribuée par le juge |
| Context precision | les extraits utiles sont-ils en tête ? | précision moyenne pondérée par le rang, par rapport à la réponse de référence |
| Context recall | le contexte couvre-t-il la réponse attendue ? | affirmations de la référence retrouvées dans le contexte / affirmations totales |

**2. Métriques de sécurité et de recherche**, calculées sans LLM sur le même dataset :

| Métrique | Définition |
|---|---|
| `recall@k` | part des documents attendus présents dans les résultats |
| `MRR` | inverse du rang du premier document attendu |
| `citation_accuracy` | part des réponses qui citent au moins un document attendu |
| `abstention_accuracy` | part des cas où le système s'abstient exactement quand il le doit |
| `acl_leaks` | nombre de documents interdits apparus dans les résultats ou les citations (doit être 0) |

**3. En continu.** La CI exécute l'évaluation à chaque push et échoue si une métrique passe sous
son seuil (`eval/thresholds.json`) ou si une seule fuite de droits apparaît. En production, les
retours « utile / pas utile » et les métriques agrégées suivent la qualité perçue.

Résultats sur le corpus d'exemple (Groq `openai/gpt-oss-120b`, embeddings Gemini) :

| Métrique | Valeur |
|---|---|
| recall@k / MRR | 1,00 / 1,00 |
| Exactitude des citations | 1,00 |
| Exactitude de l'abstention | 1,00 |
| Fuites de droits | 0 |
| RAGAS faithfulness | 1,00 |
| RAGAS answer relevancy | 0,90 |
| RAGAS context relevance / precision / recall | 1,00 / 1,00 / 1,00 |

Ces chiffres portent sur 17 questions et un petit corpus : ils valident le fonctionnement, pas
la qualité sur des documents réels. Un dataset de 50 à 200 questions validées par les métiers est
nécessaire avant toute conclusion.

---

## Observabilité

Chaque question produit une trace, détaillée dans [docs/OBSERVABILITE.md](docs/OBSERVABILITE.md) :

| Élément | Contenu |
|---|---|
| Étapes | `acl_prefilter`, `bm25`, `vector`, `rerank`, `generation` (et étapes agentiques), avec début et durée |
| Recherche | nombre de documents autorisés, candidats, extraits retenus avec scores BM25, vectoriel, RRF et reranking |
| Génération | modèle, tokens d'entrée et de sortie, coût, ancrage, documents cités |
| Résultat | abstention et sa cause, avertissements, retour utilisateur |

Les traces sont consultables de trois façons :

- l'onglet **Observabilité** de l'interface web (déroulé chronologique de chaque requête) ;
- la ligne de commande : `rag traces`, `rag traces --id <trace>`, `rag metrics` ;
- un outil OpenTelemetry (Jaeger, Grafana Tempo, Langfuse, Arize Phoenix) avec
  `RAG_OTEL_ENDPOINT`.

Par défaut, le texte des documents et des réponses n'est pas conservé dans les traces (seulement
des empreintes SHA-256) : lire une trace ne donne pas accès à des contenus hors des droits du
lecteur.

---

## API

Documentation interactive : http://localhost:8000/docs

```bash
TOKEN=$(rag token --sub alice --groups commercial)
```

```bash
curl -s localhost:8000/query -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"question": "Combien de jours de télétravail par semaine ?"}'
```

| Méthode | Route | Accès |
|---|---|---|
| POST | `/query` (`mode` : `standard` ou `agentic`, `filters`, `top_k`) | utilisateur authentifié |
| POST | `/search` | utilisateur authentifié |
| GET | `/documents/{doc_id}` (cible des citations) | utilisateur authentifié et autorisé |
| POST | `/feedback` (sur ses propres traces) | utilisateur authentifié |
| POST / GET / DELETE | `/admin/documents` | `ingestor`, `admin` |
| GET | `/admin/traces`, `/admin/traces/{id}`, `/admin/metrics` | `auditor`, `admin` |
| GET | `/admin/audit`, `/admin/audit/verify` | `auditor`, `admin` |
| GET / DELETE / POST | `/admin/privacy/search`, `/admin/privacy/users/{id}`, `/admin/privacy/purge` | `dpo`, `admin` |
| GET | `/health` | public |

Exemple de réponse :

```json
{
  "answer": "Le télétravail est autorisé jusqu'à trois jours par semaine [1].",
  "citations": [{"index": 1, "doc_id": "fs:public/politique_teletravail.md",
                 "title": "Politique de télétravail", "uri": "file:///.../politique_teletravail.md",
                 "page": null, "snippet": "..."}],
  "abstained": false,
  "abstain_reason": null,
  "trace_id": "4f0c...",
  "latency_ms": 812.4,
  "warnings": [],
  "mode": "standard",
  "cost": 0.0,
  "ai_generated": true,
  "notice": "Réponse générée par un système d'IA à partir des documents internes : vérifiez les sources citées."
}
```

### Ligne de commande

| Commande | Rôle |
|---|---|
| `rag sync <dossier>` | ingestion incrémentale d'un dossier, avec propagation des suppressions |
| `rag delete <doc_id>` | suppression ciblée d'un document |
| `rag query "<question>" --user u --groups g [--agentic]` | poser une question |
| `rag eval [--ragas]` | évaluation sur le golden dataset, contrôle des seuils |
| `rag traces [--last N] [--user u] [--id t]` | consulter les traces |
| `rag metrics [--window N]` | indicateurs agrégés |
| `rag doctor` | diagnostic de la configuration |
| `rag audit-verify` | vérification de l'intégrité du journal d'audit |
| `rag purge` | purge des traces au-delà de la durée de conservation |
| `rag token` | jeton de développement |
| `rag serve` | lancement de l'API |

---

## Configuration

Toute la configuration passe par des variables d'environnement préfixées `RAG_` (ou le fichier
`.env`). Voir `.env.example` pour la liste commentée. Principales variables :

| Variable | Défaut | Rôle |
|---|---|---|
| `RAG_LLM_PROVIDER` | `extractive` | `ollama`, `groq`, `gemini`, `mistral`, `openai`, `azure_openai`, `extractive` |
| `RAG_LLM_MODEL` | | nom du modèle |
| `RAG_LLM_REASONING_EFFORT` | | effort de raisonnement (`low` pour gpt-oss, `none` pour Gemini 2.5) |
| `RAG_EMBEDDING_PROVIDER` | `hash` | `ollama`, `gemini`, `mistral`, `openai`, `azure_openai`, `sentence_transformers`, `hash` |
| `RAG_RERANKER` | `lexical` | `none`, `lexical`, `cross_encoder` |
| `RAG_MIN_RELEVANCE` | `0.2` | seuil d'abstention avant génération |
| `RAG_STRICT_CITATIONS` | `true` | rejet des réponses sans citation |
| `RAG_AUTH_MODE` | `hs256` | `hs256` ou `oidc` |
| `RAG_STORE_PROMPTS` | `false` | conserver le texte des prompts dans les traces |
| `RAG_TRACE_RETENTION_DAYS` | `90` | durée de conservation des traces |
| `RAG_OTEL_ENDPOINT` | | export OpenTelemetry (OTLP/HTTP) |
| `RAG_DEV_UI` | `false` | interface web de test, développement uniquement |

Après un changement de modèle d'embeddings, supprimer `data/rag.db` et relancer `rag sync` : des
vecteurs issus de modèles différents ne sont pas comparables.

---

## Déploiement

**Docker**

```bash
docker compose up -d --build
```

```bash
docker compose exec rag rag sync /app/corpus
```

Le conteneur s'exécute sans privilèges root, avec un système de fichiers en lecture seule.

**Modèles souverains**

- Mistral (France) : `RAG_LLM_PROVIDER=mistral`, `RAG_EMBEDDING_PROVIDER=mistral`.
- Azure OpenAI en région France Central ou Sweden Central : `RAG_LLM_PROVIDER=azure_openai`,
  `RAG_LLM_BASE_URL=https://<ressource>.openai.azure.com`.
- 100 % sur site : serveur compatible OpenAI (vLLM, TGI, Ollama) via `RAG_LLM_PROVIDER=openai`
  et `RAG_LLM_BASE_URL`, embeddings `sentence_transformers` avec `BAAI/bge-m3`, reranker
  `cross_encoder` (`pip install -e ".[local-models]"`).

**SSO OIDC (Entra ID)**

```env
RAG_AUTH_MODE=oidc
RAG_OIDC_JWKS_URL=https://login.microsoftonline.com/<tenant>/discovery/v2.0/keys
RAG_JWT_ISSUER=https://login.microsoftonline.com/<tenant>/v2.0
RAG_JWT_AUDIENCE=api://rag
```

La conformité (AI Act, RGPD, NIS2, DORA) est traitée dans [docs/CONFORMITE.md](docs/CONFORMITE.md).

---

## Limites connues

- **Index en mémoire et SQLite** : adaptés jusqu'à quelques centaines de milliers d'extraits sur
  une instance. Au-delà, ou en multi-instance, remplacer `Store` et l'index par PostgreSQL +
  pgvector, Qdrant ou OpenSearch, en appliquant le filtre de droits dans le moteur.
- **Mode sans LLM** (`extractive` + `hash`) : l'embedding par hachage n'est pas sémantique. Il
  sert aux tests, pas à juger la qualité.
- **Connecteurs Confluence et SharePoint** : écrits selon les API publiques et testés sur des
  réponses simulées ; à valider sur un tenant réel (groupes imbriqués, liens de partage,
  volumétrie).
- **Garde-fous à base d'expressions régulières** : à compléter par un classifieur dédié selon le
  niveau de risque.
- **Groupes imbriqués** : à aplatir côté fournisseur d'identité (claim `groups` transitive) ou
  dans le connecteur.

## Développement

```bash
make test
```

```bash
make lint
```

```bash
make eval
```

## Licence

MIT
