# Architecture

```
                 ┌──────────────── Ingestion (incrémentale) ────────────────┐
 Sources ──────▶ │ Connecteur → Loader → Découpage → Embeddings → Store+Index│
 (fichiers,      │   droits de la source  ──────────────────────▶ ACL        │
 Confluence,     └───────────────────────────────────────────────────────────┘
 SharePoint)

 Utilisateur ─(JWT SSO)─▶ API ─▶ Garde-fous entrée (longueur, injection, PII → traces masquées)
                                   │
                                   ▼
                     1. Pré-filtre : ACL (utilisateur + groupes) ∩ filtres métadonnées
                                   │   → ensemble des chunks autorisés
                     2. BM25 ∥ Vecteurs   (uniquement sur les chunks autorisés)
                     3. Fusion RRF → 4. Reranking (score 0-1)
                     5. Re-vérification ACL (défense en profondeur)
                                   │
                     score < seuil ? ── oui ──▶ « Je ne sais pas » (aucun appel LLM)
                                   │ non
                     6. Filtrage des extraits contenant des instructions (injection indirecte)
                     7. Génération (Ollama, Groq, Gemini, Mistral, Azure OpenAI ou extractif)
                     8. Contrôles sortie : citations valides, réponse non citée rejetée, ancrage
                                   │
                                   ▼
                     Réponse + citations cliquables + trace_id + mention « généré par IA »
                     Trace (étapes, extraits, scores, tokens, coût) → SQLite, journal JSON, OpenTelemetry
                     Audit chaîné (qui a consulté quoi)
```

## Modules

| Module | Rôle |
|---|---|
| `config.py` | Configuration par variables d'environnement `RAG_*` |
| `storage.py` | SQLite : documents, ACL, chunks + embeddings, traces, retours, audit |
| `security/auth.py` | Vérification JWT (HS256 ou OIDC/JWKS), rôles et permissions |
| `security/audit.py` | Journal d'audit à chaîne de hash, vérifiable |
| `ingestion/loaders.py` | Extraction PDF (par page), DOCX (avec tableaux), EML, HTML, MD, TXT |
| `ingestion/chunking.py` | Découpage récursif paragraphes → phrases, chevauchement, sans traverser les pages |
| `ingestion/connectors.py` | Fichiers (ACL héritées), Confluence, SharePoint |
| `ingestion/pipeline.py` | Ingestion incrémentale, mise à jour d'ACL seule, suppression, synchronisation |
| `retrieval/index.py` | BM25 et index vectoriel en mémoire, incrémentaux, filtrables |
| `retrieval/hybrid.py` | Pré-filtrage, recherche hybride, RRF, reranking, post-contrôle |
| `retrieval/rerank.py` | Cross-encoder (bge-reranker) ou reranker lexical |
| `llm/` | Clients chat et embeddings compatibles OpenAI (Ollama, Groq, Gemini, Mistral, Azure, vLLM), reprise sur erreurs |
| `generation/` | Prompts, générateurs, garde-fous, orchestration |
| `agent.py` | Mode agentique : plan → recherches → reformulation → synthèse |
| `observability.py` | Traces par requête (spans chronométrés), journal JSON, export OpenTelemetry |
| `evaluation/` | Métriques internes (recall@k, MRR, abstention, fuites ACL, citations), seuils de non-régression |
| `evaluation/ragas_eval.py` | Évaluation RAGAS (faithfulness, answer relevancy, context relevance, precision, recall) |
| `web/index.html` | Interface de test : assistant et tableau de bord d'observabilité (`RAG_DEV_UI=true`, développement uniquement) |
| `api.py` / `cli.py` | Points d'entrée |

## Choix de conception

- **Filtrage avant recherche plutôt qu'après génération.** Filtrer après coup laisse passer des
  contenus interdits dans le prompt, les logs et les caches. Ici, un chunk interdit n'est jamais
  scoré.
- **Abstention avant le LLM.** Un score de reranking sous `RAG_MIN_RELEVANCE` produit directement
  « je ne sais pas ». C'est moins d'hallucinations, moins de coût et moins de latence.
- **Mode strict des citations.** Une réponse générée sans aucune citation valide est remplacée par
  une abstention.
- **Contexte du titre dans chaque chunk** (« contextual chunking »). Le titre du document est
  ajouté au texte indexé, ce qui améliore le rappel sur les chunks peu explicites.
- **Remplaçabilité.** Chaque brique (store, index vectoriel, embeddings, reranker, LLM) est
  derrière une interface minimale.
- **Traces sans contenu.** Les traces conservent identifiants, scores et empreintes, pas le
  texte des documents : leur lecture ne contourne pas les droits d'accès.

Voir aussi [EVALUATION.md](EVALUATION.md) et [OBSERVABILITE.md](OBSERVABILITE.md).
