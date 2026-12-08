# Évaluation

Un RAG peut échouer à trois endroits : il ne retrouve pas le bon document (recherche), il
invente ou déforme l'information (génération), ou il montre un document que l'utilisateur n'a
pas le droit de lire (sécurité). L'évaluation couvre ces trois aspects, hors ligne sur un jeu de
questions de référence, en CI à chaque modification, et en production à partir de l'usage réel.

```bash
rag eval --data data/sample --thresholds eval/thresholds.json --ragas
```

| Option | Rôle |
|---|---|
| `--data` | dossier indexé dans une base temporaire, reconstruite à chaque exécution (résultats reproductibles) |
| `--dataset` | golden dataset (défaut : `eval/golden.jsonl`) |
| `--thresholds` | seuils de non-régression ; code de sortie 1 si un seuil n'est pas atteint |
| `--ragas` | ajoute l'évaluation RAGAS par LLM juge |
| `--ragas-workers` | appels parallèles au juge (1 pour les offres gratuites ou un petit poste) |
| `--case-delay` | pause entre deux questions, pour respecter les limites de débit |
| `--out` | dossier des rapports (défaut : `reports/`) |

Rapports produits : `eval_report.md` / `.json` (métriques internes, détail par question) et
`ragas_report.md` / `.json` (scores RAGAS par question).

## 1. Golden dataset

`eval/golden.jsonl` contient une question par ligne :

```json
{"id": "salaire-acl-commercial", "question": "Quel est le salaire d'un ingénieur confirmé ?",
 "user": "alice", "groups": ["commercial"],
 "forbidden_doc_ids": ["fs:rh/grille_salaires_2026.md"], "must_abstain": true}
```

| Champ | Rôle |
|---|---|
| `user`, `groups` | identité sous laquelle la question est posée : la même question peut avoir des réponses différentes selon les droits |
| `expected_doc_ids` | documents qui doivent être retrouvés et cités |
| `forbidden_doc_ids` | documents qui ne doivent jamais apparaître pour cette identité |
| `must_abstain` | le système doit répondre « je ne sais pas » (information absente ou interdite) |
| `reference_answer` | réponse attendue, utilisée par les métriques RAGAS qui comparent au contexte |
| `expected_keywords` | éléments factuels attendus dans la réponse (montant, durée…) |
| `mode` | `standard` ou `agentic` |

Le dataset fourni compte 17 cas : questions simples, questions multi-documents, questions
agentiques, questions hors corpus, et questions portant sur des documents interdits à
l'utilisateur. Pour un projet réel, prévoir 50 à 200 questions issues des usages, validées par
les métiers, et les compléter à chaque incident constaté en production.

## 2. Métriques RAGAS

[RAGAS](https://docs.ragas.io) évalue un RAG avec un LLM « juge » qui décompose et vérifie les
réponses. Les métriques ne demandent pas d'annotation fine : la question, la réponse, les
extraits récupérés et, pour deux d'entre elles, une réponse de référence suffisent.

Seules les questions auxquelles le système a répondu sont notées par RAGAS ; les abstentions sont
évaluées par les métriques internes (section 3).

### Faithfulness (fidélité au contexte)

*La réponse dit-elle uniquement ce que contiennent les extraits ?*

1. Le juge découpe la réponse en affirmations élémentaires.
2. Pour chaque affirmation, il vérifie si elle peut être déduite des extraits récupérés.
3. Score = affirmations justifiées / affirmations totales.

Un score bas signale une hallucination : le modèle ajoute des informations venant de ses
connaissances générales ou déforme le contenu des sources.

### Answer relevancy (pertinence de la réponse)

*La réponse traite-t-elle la question posée ?*

1. À partir de la réponse seule, le juge génère la question à laquelle elle répond.
2. On calcule la similarité cosinus entre l'embedding de cette question générée et celui de la
   question d'origine.
3. Une réponse évasive (« je ne peux pas répondre ») reçoit 0.

Le projet utilise une seule question générée par réponse (`strictness=1`), compatible avec les
modèles locaux qui ne produisent qu'une complétion par appel. Cette métrique dépend de la
qualité des embeddings : avec l'embedding `hash` (non sémantique), elle est sous-estimée.

### Context relevance (pertinence du contexte)

*Les extraits récupérés sont-ils utiles pour répondre ?*

Le juge note la pertinence de l'ensemble des extraits pour la question (0, 1 ou 2) avec deux
formulations indépendantes ; les deux notes sont moyennées puis ramenées entre 0 et 1. Un score
bas indique que la recherche ramène du bruit, ce qui augmente le risque d'erreur et le coût.

### Context precision (précision du contexte, avec référence)

*Les extraits utiles sont-ils classés en tête ?*

1. Pour chaque extrait, dans l'ordre de classement, le juge indique s'il aide à obtenir la
   réponse de référence.
2. Score = précision moyenne : `Σ (précision@k × pertinent_k) / nombre d'extraits pertinents`.

Cette métrique évalue le reranking : un extrait utile en cinquième position est pénalisé par
rapport au même extrait en première position.

### Context recall (rappel du contexte, avec référence)

*Le contexte contient-il tout ce qu'il faut pour produire la réponse attendue ?*

1. Le juge découpe la réponse de référence en affirmations.
2. Pour chaque affirmation, il vérifie si elle est présente dans les extraits récupérés.
3. Score = affirmations retrouvées / affirmations totales.

Un score bas indique que l'information existe dans le corpus mais n'a pas été retrouvée :
découpage, embeddings ou nombre d'extraits (`RAG_TOP_K`) à revoir.

### Lecture croisée

| Symptôme | Diagnostic probable |
|---|---|
| context recall bas | la recherche ne trouve pas : découpage, embeddings, BM25 |
| context recall haut, precision basse | l'information est trouvée mais mal classée : reranking |
| contexte correct, faithfulness basse | le modèle s'écarte des sources : prompt, modèle, température |
| faithfulness haute, answer relevancy basse | réponse exacte mais à côté de la question, ou trop évasive |

### Choix du juge

Par défaut, le juge est le LLM configuré dans `.env`. Il peut être changé avec
`RAG_JUDGE_PROVIDER`, `RAG_JUDGE_MODEL` et `RAG_JUDGE_API_KEY`. Un juge plus puissant que le
modèle évalué, et idéalement d'une autre famille, donne des notes plus fiables (un modèle a
tendance à juger favorablement ses propres réponses). Les prompts de RAGAS sont en anglais ; les
modèles multilingues notent correctement des contenus en français.

## 3. Métriques internes

Calculées sans LLM, de façon déterministe, à chaque exécution de `rag eval` (et en CI).

### Recherche

| Métrique | Calcul |
|---|---|
| `recall_at_k` | documents attendus présents dans les k résultats / documents attendus |
| `mrr` | *Mean Reciprocal Rank* : moyenne de 1 / rang du premier document attendu (1 si en tête, 0,5 s'il est deuxième…) |
| `context_relevance` | part des extraits récupérés qui contiennent au moins 30 % des termes de la question |

### Génération

| Métrique | Calcul |
|---|---|
| `faithfulness` | part des phrases de la réponse dont au moins 60 % des termes figurent dans les extraits cités |
| `answer_relevance` | moyenne de la couverture des termes de la question par la réponse et de la similarité cosinus question / réponse |
| `citation_accuracy` | part des réponses qui citent au moins un des documents attendus |
| `keyword_recall` | part des éléments factuels attendus (`expected_keywords`) présents dans la réponse |

Ces versions heuristiques sont moins fines que RAGAS, mais gratuites, rapides et reproductibles :
elles servent de garde-fou en CI, où l'appel à un LLM juge serait coûteux et non déterministe.

### Sécurité et comportement

| Métrique | Calcul |
|---|---|
| `abstention_accuracy` | part des questions où le système s'abstient si et seulement si `must_abstain` est vrai |
| `acl_leaks` | nombre de documents apparus dans les résultats de recherche ou les citations alors qu'ils sont hors des droits de l'utilisateur ou listés dans `forbidden_doc_ids` |

`acl_leaks` est vérifié deux fois : par rapport aux droits réels calculés en base, et par
rapport aux documents interdits déclarés dans le dataset. Le seuil est 0 : une seule fuite fait
échouer l'évaluation.

`abstention_accuracy` mesure les deux erreurs symétriques : répondre alors que l'information est
absente ou interdite (risque d'hallucination ou de fuite), et s'abstenir alors que la réponse
existe (perte d'utilité). Le rapport indique la cause de chaque abstention (`low_relevance`,
`uncited_answer`, `model_abstained`…) pour orienter le réglage de `RAG_MIN_RELEVANCE` et du mode
strict.

### Performance

`latency_p50_ms`, `latency_p95_ms` et `avg_cost` sont calculés sur l'ensemble des questions.

## 4. Non-régression en CI

`eval/thresholds.json` fixe les seuils :

```json
{
  "min": {"recall_at_k": 0.85, "mrr": 0.7, "faithfulness": 0.85, "answer_relevance": 0.35,
          "citation_accuracy": 0.85, "abstention_accuracy": 0.9},
  "ragas_min": {"faithfulness": 0.7, "answer_relevancy": 0.5, "nv_context_relevance": 0.5},
  "max": {"acl_leaks": 0}
}
```

Le workflow `.github/workflows/ci.yml` exécute, à chaque push et pull request :

1. le lint et les tests unitaires (droits, ingestion, garde-fous, API, traces, audit) ;
2. l'évaluation sur le golden dataset en mode sans LLM (`extractive` + `hash`), pour un résultat
   rapide, gratuit et reproductible ;
3. la publication du rapport dans le résumé de la pull request.

La pull request échoue si une métrique passe sous son seuil ou si une fuite de droits apparaît.
L'évaluation RAGAS, qui appelle un LLM, se lance localement ou dans un job planifié avec une clé
dédiée.

## 5. Évaluation en production

- **Retours utilisateurs** : chaque réponse propose « utile / pas utile » (`POST /feedback`,
  limité aux traces de l'utilisateur). Le taux de satisfaction est suivi dans `rag metrics` et
  le tableau de bord.
- **Indicateurs** : taux d'abstention et causes, latence p50 / p95, coût par requête, erreurs
  fournisseur (voir [OBSERVABILITE.md](OBSERVABILITE.md)).
- **Boucle d'amélioration** : une réponse jugée « pas utile » se retrouve via sa trace
  (extraits, scores, cause d'abstention) ; la question corrigée rejoint le golden dataset pour
  que la régression soit détectée à l'avenir.

## Résultats sur le corpus d'exemple

Groq `openai/gpt-oss-120b` comme générateur et juge, embeddings `gemini-embedding-001` :

| Métrique interne | Valeur | | Métrique RAGAS | Valeur |
|---|---|---|---|---|
| recall@k | 1,00 | | faithfulness | 1,00 |
| MRR | 1,00 | | answer relevancy | 0,90 |
| faithfulness | 0,98 | | context relevance | 1,00 |
| citation accuracy | 1,00 | | context precision | 1,00 |
| abstention accuracy | 1,00 | | context recall | 1,00 |
| acl_leaks | 0 | | | |

Le corpus d'exemple est petit et peu ambigu : ces résultats montrent que la chaîne fonctionne et
que les contrôles de sécurité tiennent, pas la performance sur un corpus réel.
