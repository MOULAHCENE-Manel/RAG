# RAG

Assistant documentaire RAG (*Retrieval-Augmented Generation*) sécurisé : il répond aux questions
à partir des documents internes, en respectant les droits d'accès de chaque utilisateur, avec des
réponses sourcées, une qualité mesurée et une traçabilité complète.

- **Sécurité** : les droits des sources sont appliqués *avant* la recherche. Un document interdit
  n'est jamais scoré, jamais envoyé au modèle, jamais cité.
- **Réponses sourcées** : chaque affirmation renvoie à un extrait numéroté. Sans source
  suffisante, le système répond « je ne sais pas ».
- **Recherche hybride** : BM25 + recherche vectorielle, fusion RRF, reranking.
- **Évaluation** : golden dataset, métriques RAGAS, métriques de sécurité, non-régression en CI.
- **Observabilité** : trace par requête, tableau de bord, export OpenTelemetry.
- **Souveraineté** : modèles locaux ou hébergés en UE, audit infalsifiable, outillage RGPD.
- **Mode agentique** : décomposition des questions complexes.

Documentation : [Architecture](docs/ARCHITECTURE.md) · [Évaluation](docs/EVALUATION.md) ·
[Observabilité](docs/OBSERVABILITE.md) · [Conformité](docs/CONFORMITE.md)

## Démarrage rapide

Prérequis : Python 3.10+, une clé [Groq](https://console.groq.com/keys) (LLM) et une clé
[Google AI Studio](https://aistudio.google.com/apikey) (embeddings), gratuites.

```bash
python3 -m venv .venv && source .venv/bin/activate
```

```bash
pip install -e ".[dev,ragas]"
```

```bash
cp .env.example .env
```

Renseigner les deux clés dans `.env`, puis vérifier la configuration :

```bash
rag doctor
```

Indexer les documents d'exemple et lancer l'interface :

```bash
rag sync data/sample
```

```bash
rag serve
```

Ouvrir http://localhost:8000 :

- **Assistant** : choisir une identité de test, poser une question, voir la réponse et ses sources ;
- **Observabilité** : indicateurs, temps par étape, liste des requêtes et détail de chaque trace.

La même question donne une réponse différente selon les droits :

```bash
rag query "Quel est le salaire d'un ingénieur confirmé ?" --user carla --groups rh
```

```text
Un ingénieur confirmé perçoit un salaire annuel brut de 52 000 à 62 000 euros [1].
```

```bash
rag query "Quel est le salaire d'un ingénieur confirmé ?" --user alice --groups commercial
```

```text
Je ne sais pas : les documents auxquels vous avez accès ne contiennent pas d'information
suffisante pour répondre à cette question.
```

## Architecture

```
 Sources (fichiers, Confluence, SharePoint) → contenu + droits de lecture
   ▼
 Ingestion incrémentale : extraction → découpage → embeddings → SQLite + index

 Utilisateur ──(jeton SSO)──▶ API
   1. Garde-fous : injection de prompt, masquage des données personnelles
   2. Pré-filtrage : documents autorisés ∩ filtres de métadonnées
   3. BM25 ∥ recherche vectorielle sur les seuls extraits autorisés
   4. Fusion RRF → reranking
   5. Pertinence insuffisante → « je ne sais pas » sans appel au modèle
   6. Génération avec citations
   7. Contrôles : citations valides, ancrage dans les sources
   ▼
 Réponse sourcée + trace + journal d'audit
```

## Techniques

### Ingestion

- **Formats** : PDF (par page), Word, e-mails, HTML, Markdown, texte.
- **Découpage récursif** : par paragraphes puis par phrases, 1 000 caractères avec un
  chevauchement de 150, sans traverser les pages.
- **Contextual chunking** : le titre du document est indexé avec chaque extrait, ce qui rend
  retrouvables les passages peu explicites.
- **Incrémental** : empreinte SHA-256 du contenu ; un document inchangé n'est pas retraité, un
  changement de droits seul s'applique sans recalcul, une suppression à la source est propagée.

### Droits d'accès

| Source | Origine des droits |
|---|---|
| Partage de fichiers | `_acl.json` par dossier (hérité), `<fichier>.acl.json` par fichier |
| Confluence | restrictions de la page, sinon groupes de l'espace |
| SharePoint | permissions Microsoft Graph de chaque fichier |

- **Refus par défaut** : un document sans droits n'est pas indexé.
- **Filtrage avant la recherche** : les extraits interdits n'atteignent ni le classement, ni le
  prompt, ni les journaux.
- **Double contrôle** : les droits sont revérifiés sur le résultat final.
- **Aucun passe-droit** : le rôle `admin` ne donne pas accès au contenu des documents.

### Recherche hybride

- **BM25** : pertinence lexicale (k1 = 1,5, b = 0,75), efficace sur les termes exacts (sigles,
  références, montants).
- **Recherche vectorielle** : similarité cosinus entre embeddings, efficace sur les
  reformulations et synonymes.
- **Fusion RRF** : `score = Σ 1 / (60 + rang)` ; combine les deux listes à partir des rangs, sans
  normaliser des scores d'échelles différentes.
- **Reranking** : cross-encoder (`bge-reranker-v2-m3`) ou reranker lexical (couverture IDF +
  cosinus), qui produit un score de pertinence entre 0 et 1.

### Génération

- **Abstention** : si la pertinence est inférieure au seuil (`RAG_MIN_RELEVANCE`), réponse « je
  ne sais pas » sans appel au modèle.
- **Citations vérifiées** : les numéros invalides sont supprimés ; une réponse sans citation
  valide est remplacée par une abstention.
- **Ancrage** : contrôle que les phrases de la réponse s'appuient sur les extraits cités.
- **Garde-fous** : injection de prompt directe bloquée, extraits contenant des instructions
  écartés, données personnelles masquées dans les traces.
- **Transparence** : chaque réponse est signalée comme générée par IA (AI Act, art. 50).

### Mode agentique

Le modèle décompose la question en sous-questions, lance une recherche par sous-question,
reformule celles qui ne donnent rien, puis synthétise une réponse unique avec les mêmes contrôles.

## Évaluation

Détails dans [docs/EVALUATION.md](docs/EVALUATION.md).

```bash
rag eval --data data/sample --thresholds eval/thresholds.json --ragas
```

| Métrique RAGAS | Ce qu'elle mesure |
|---|---|
| Faithfulness | part des affirmations de la réponse justifiées par les extraits |
| Answer relevancy | adéquation de la réponse à la question |
| Context relevance | utilité des extraits récupérés |
| Context precision | classement des extraits utiles en tête |
| Context recall | couverture de la réponse attendue par les extraits |

| Métrique interne | Ce qu'elle mesure |
|---|---|
| recall@k, MRR | le bon document est-il retrouvé, et à quel rang ? |
| citation_accuracy | la réponse cite-t-elle le bon document ? |
| abstention_accuracy | le système s'abstient-il exactement quand il le doit ? |
| acl_leaks | documents interdits apparus (doit être 0) |

La CI exécute l'évaluation à chaque push : elle échoue si une métrique passe sous son seuil ou si
une fuite de droits apparaît.

Résultats (Groq `openai/gpt-oss-120b`, embeddings Gemini) :

| recall@k | MRR | citations | abstention | fuites | faithfulness | answer relevancy | context relevance / precision / recall |
|---|---|---|---|---|---|---|---|
| 1,00 | 1,00 | 1,00 | 1,00 | 0 | 1,00 | 0,90 | 1,00 / 1,00 / 1,00 |

## Observabilité

Détails dans [docs/OBSERVABILITE.md](docs/OBSERVABILITE.md).

Chaque requête est tracée : étapes chronométrées (filtrage, BM25, vecteurs, reranking,
génération), extraits retenus et leurs scores, modèle, tokens, coût, abstention et sa cause,
retour utilisateur. Les traces se consultent dans l'onglet **Observabilité**, avec
`rag traces` / `rag metrics`, ou dans Jaeger, Langfuse ou Phoenix via OpenTelemetry
(`RAG_OTEL_ENDPOINT`). Elles ne conservent pas le texte des documents.

## API

Documentation interactive : http://localhost:8000/docs

| Route | Accès |
|---|---|
| `POST /query` (mode standard ou agentique) | utilisateur |
| `POST /search`, `GET /documents/{id}`, `POST /feedback` | utilisateur |
| `/admin/documents` | `ingestor`, `admin` |
| `/admin/traces`, `/admin/metrics`, `/admin/audit` | `auditor`, `admin` |
| `/admin/privacy/*` | `dpo`, `admin` |

## Configuration

Variables d'environnement préfixées `RAG_` (fichier `.env`) :

| Variable | Rôle |
|---|---|
| `RAG_LLM_PROVIDER` | `groq`, `gemini`, `mistral`, `ollama`, `openai`, `azure_openai`, `extractive` |
| `RAG_EMBEDDING_PROVIDER` | `gemini`, `mistral`, `ollama`, `openai`, `azure_openai`, `sentence_transformers` |
| `RAG_RERANKER` | `lexical` ou `cross_encoder` |
| `RAG_MIN_RELEVANCE` | seuil d'abstention (0,2) |
| `RAG_AUTH_MODE` | `hs256` (développement) ou `oidc` (Entra ID, Keycloak, Okta) |
| `RAG_OTEL_ENDPOINT` | export OpenTelemetry |

Pour un fonctionnement 100 % local : `RAG_LLM_PROVIDER=ollama` et `RAG_EMBEDDING_PROVIDER=ollama`.

## Déploiement

```bash
docker compose up -d --build
```

Conteneur non-root en lecture seule. Modèles souverains : Mistral, Azure OpenAI (région France)
ou serveur local compatible OpenAI (vLLM, Ollama). Conformité AI Act, RGPD, NIS2, DORA :
[docs/CONFORMITE.md](docs/CONFORMITE.md).

## Licence

MIT

