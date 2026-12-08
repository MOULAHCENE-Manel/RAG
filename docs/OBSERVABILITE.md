# Observabilité

Chaque question produit une **trace** : ce qui s'est passé, dans quel ordre, combien de temps
chaque étape a pris, quels extraits ont été retenus et pourquoi, ce que la génération a coûté,
et comment l'utilisateur a jugé la réponse. Les traces servent à diagnostiquer une mauvaise
réponse, à suivre la latence et le coût, et à prouver *a posteriori* quelles sources ont été
utilisées.

## Contenu d'une trace

| Champ | Contenu |
|---|---|
| `id`, `ts`, `user_id`, `mode` | identifiant (renvoyé à l'utilisateur sous le nom `trace_id`), date, utilisateur, mode standard ou agentique |
| `query_redacted` | question, données personnelles masquées (`[EMAIL]`, `[TEL]`, `[IBAN]`…) |
| `spans` | étapes chronométrées : nom, début (`start_ms`, relatif au début de la requête) et durée (`ms`) |
| `allowed_documents`, `candidates` | nombre de documents autorisés pour l'utilisateur, nombre de candidats après fusion |
| `retrieved` | extraits transmis au générateur, avec leurs scores `bm25`, `vector`, `rrf` et `rerank` |
| `model`, `tokens`, `cost` | modèle appelé, tokens d'entrée et de sortie, coût calculé (`RAG_PRICE_*_PER_1K`) |
| `groundedness` | ancrage de la réponse dans les extraits cités (0 à 1) |
| `cited_doc_ids` | documents effectivement cités |
| `abstained`, `abstain_reason` | abstention et sa cause |
| `warnings`, `error` | avertissements (citation invalide, ancrage faible, injection écartée) et erreur fournisseur |
| `agent_steps` | en mode agentique : sous-questions, reformulations, résultats par sous-question |
| `prompt_sha256`, `answer_sha256` | empreintes du prompt et de la réponse |

Étapes chronométrées :

| Span | Étape |
|---|---|
| `acl_prefilter` | calcul des documents autorisés et application des filtres de métadonnées |
| `bm25` | recherche lexicale sur les extraits autorisés |
| `vector` | embedding de la question et recherche vectorielle masquée |
| `rerank` | fusion RRF et reranking |
| `generation` | appel au LLM (ou générateur extractif) et contrôles de sortie |
| `agent_plan`, `agent_search` | mode agentique : décomposition, puis recherche par sous-question |

Causes d'abstention :

| `abstain_reason` | Signification | Piste de correction |
|---|---|---|
| `no_context` | aucun extrait autorisé ne correspond | droits attendus, document indexé ? |
| `low_relevance` | extraits trouvés mais sous `RAG_MIN_RELEVANCE` | seuil, reranker, embeddings |
| `model_abstained` | le modèle a jugé l'information absente des extraits | contenu des extraits, `RAG_TOP_K` |
| `uncited_answer` | réponse sans citation valide (mode strict) | modèle plus capable, format de citation |
| `llm_error` | erreur du fournisseur (quota, clé, modèle inconnu) | `rag doctor` |
| `blocked_query` | question bloquée par les garde-fous | faux positif à vérifier dans le journal |

## Consulter les traces

### Interface web

Avec `RAG_DEV_UI=true`, l'onglet **Observabilité** de http://localhost:8000 affiche :

- les indicateurs agrégés : nombre de requêtes, latence p50 et p95, taux d'abstention,
  satisfaction, tokens, coût, erreurs ;
- le temps moyen par étape, qui montre où passe la latence (en général la génération) ;
- la répartition des abstentions par cause ;
- les dernières requêtes ; un clic ouvre la trace : déroulé chronologique des étapes, synthèse
  (documents autorisés, modèle, tokens, coût, ancrage) et tableau des extraits avec leurs scores ;
- les documents les plus cités et l'état du journal d'audit (intégrité de la chaîne).

La page obtient un jeton de rôle `auditor` : elle n'utilise que les routes `/admin/traces`,
`/admin/metrics` et `/admin/audit/verify`, accessibles de la même manière en production avec un
jeton émis par le fournisseur d'identité.

### Ligne de commande

```bash
rag traces --last 20
```

```text
date                 trace     utilisateur   mode           ms  statut            question
2026-12-08 15:16:32  7c7b5c61  carla         standard      812  1 source(s)       Quel est le salaire d'un ingénieur confirmé ?
2026-12-08 15:16:40  a91e02d4  alice         standard       96  abstention:low_r  Quel est le salaire d'un ingénieur confirmé ?
```

```bash
rag traces --id 7c7b5c61
```

```json
{
  "id": "7c7b5c6114994e7680356ffa72a208f9",
  "user_id": "carla",
  "latency_ms": 812.4,
  "spans": [
    {"name": "acl_prefilter", "start_ms": 0.05, "ms": 0.52},
    {"name": "bm25", "start_ms": 0.58, "ms": 0.05},
    {"name": "vector", "start_ms": 0.63, "ms": 182.1},
    {"name": "rerank", "start_ms": 183.0, "ms": 0.31},
    {"name": "generation", "start_ms": 183.6, "ms": 628.5}
  ],
  "allowed_documents": 4,
  "retrieved": [
    {"chunk_id": "fs:rh/grille_salaires_2026.md#0", "score": 0.7947,
     "scores": {"bm25": 7.7373, "vector": 0.3157, "rrf": 0.03279, "rerank": 0.7947}}
  ],
  "model": "openai/gpt-oss-120b",
  "tokens": {"input": 1450, "output": 96},
  "groundedness": 1.0,
  "cited_doc_ids": ["fs:rh/grille_salaires_2026.md"],
  "abstained": false
}
```

Options : `--user <id>` pour filtrer par utilisateur, `--id` accepte un préfixe.

```bash
rag metrics --window 1000
```

Renvoie les indicateurs agrégés sur les 1 000 dernières requêtes : latence (moyenne, p50, p95),
temps moyen par étape, taux et causes d'abstention, erreurs, tokens, coût total et par requête,
satisfaction, documents les plus cités.

### API

| Route | Contenu |
|---|---|
| `GET /admin/traces?limit=50&user_id=&abstained=` | liste des traces (résumé) |
| `GET /admin/traces/{id}` | trace complète et retours utilisateur associés |
| `GET /admin/metrics?window=1000` | indicateurs agrégés |
| `GET /admin/audit`, `GET /admin/audit/verify` | journal d'audit et vérification de son intégrité |

Accès réservé aux rôles `auditor` et `admin`.

### Journal applicatif

Chaque requête écrit aussi une ligne JSON sur le logger `rag.trace`, exploitable par une pile de
journalisation (Loki, ELK, Datadog) :

```json
{"event": "rag_query", "trace_id": "7c7b5c61...", "latency_ms": 812.4, "abstained": false, "cost": 0.0}
```

## Export OpenTelemetry

Les traces peuvent être envoyées à tout outil compatible OpenTelemetry (protocole OTLP/HTTP) :
Jaeger, Grafana Tempo, Langfuse, Arize Phoenix, Datadog, Elastic.

```bash
pip install -e ".[otel]"
```

```env
RAG_OTEL_ENDPOINT=http://localhost:4318/v1/traces
RAG_OTEL_SERVICE_NAME=rag
# RAG_OTEL_HEADERS=Authorization=Basic xxx
```

Chaque requête devient un span racine `rag.query`, avec un span enfant par étape (`rag.bm25`,
`rag.generation`…) daté exactement comme dans la trace locale. Attributs exportés :

| Attribut | Contenu |
|---|---|
| `rag.trace_id` | identifiant de la trace locale, pour faire le lien |
| `enduser.id` | empreinte de l'identifiant utilisateur (pseudonymisé) |
| `rag.mode`, `rag.abstained`, `rag.abstain_reason` | résultat |
| `rag.retrieved_count`, `rag.groundedness`, `rag.cost` | recherche, ancrage, coût |
| `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens` | conventions sémantiques OpenTelemetry pour l'IA générative |

Ni la question, ni les extraits, ni la réponse ne sont exportés. Un échec de l'export est
journalisé sans interrompre la requête.

Essai local avec Jaeger :

```bash
docker run --rm -p 16686:16686 -p 4318:4318 jaegertracing/all-in-one
```

Puis `RAG_OTEL_ENDPOINT=http://localhost:4318/v1/traces`, et ouvrir http://localhost:16686.

## Confidentialité des traces

Les traces sont elles-mêmes des données sensibles. Choix par défaut :

- **Pas de contenu documentaire** : seuls les identifiants d'extraits, les scores et des
  empreintes SHA-256 du prompt et de la réponse sont conservés. Un auditeur qui lit les traces ne
  voit donc pas le contenu de documents auxquels il n'a pas accès. `RAG_STORE_PROMPTS=true`
  conserve le texte, pour un débogage ponctuel.
- **Données personnelles masquées** dans la question enregistrée.
- **Conservation limitée** : `RAG_TRACE_RETENTION_DAYS` (90 jours par défaut), purge par
  `rag purge` ou `POST /admin/privacy/purge`, à planifier.
- **Effacement à la demande** : `DELETE /admin/privacy/users/{id}` supprime les traces et retours
  d'un utilisateur.
- **Export pseudonymisé** vers OpenTelemetry.
