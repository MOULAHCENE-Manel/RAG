# Conformité : AI Act, RGPD, NIS2, DORA

> Ce document est une aide à l'analyse, pas un avis juridique. Faites valider la qualification
> de votre cas d'usage par votre DPO et votre service juridique.

## AI Act (règlement (UE) 2024/1689)

| Sujet | Position | Mise en œuvre |
|---|---|---|
| Qualification | Un assistant documentaire interne relève en général du **risque limité** | — |
| Bascule en haut risque | Si les résultats alimentent une décision listée à l'annexe III (recrutement, évaluation de salariés, crédit, accès à des services essentiels...) | Ne pas brancher ce système sur ces décisions sans analyse dédiée (gestion des risques, documentation technique, contrôle humain, journalisation) |
| Transparence (art. 50) | Informer l'utilisateur qu'il interagit avec une IA | Champs `ai_generated` et `notice` dans chaque réponse |
| Traçabilité | Journaliser le fonctionnement | Traces par requête + journal d'audit chaîné |
| Exactitude et robustesse | Mesurer et surveiller la qualité | Golden dataset, seuils en CI, retours utilisateurs |

## RGPD

| Principe | Mise en œuvre |
|---|---|
| Minimisation | PII masquées dans les traces (`query_redacted`), contenus et réponses stockés seulement sous forme d'empreintes par défaut (`RAG_STORE_PROMPTS=false`) |
| Limitation de conservation | `RAG_TRACE_RETENTION_DAYS` + `rag purge` / `POST /admin/privacy/purge` (à planifier, ex. cron quotidien) |
| Droit à l'effacement (documents) | `DELETE /admin/documents/{id}` : suppression du document, de ses chunks et de ses vecteurs, et retrait immédiat de l'index. Synchronisation : un document supprimé à la source disparaît de l'index |
| Droit d'accès / d'effacement (personnes citées) | `GET /admin/privacy/search?term=...` pour retrouver les documents qui mentionnent une personne |
| Droit à l'effacement (utilisateurs) | `DELETE /admin/privacy/users/{id}` : traces et retours de l'utilisateur |
| Sécurité (art. 32) | SSO, RBAC, ACL héritées, audit infalsifiable, conteneur non-root en lecture seule |
| Transferts hors UE | Choisir Mistral (UE), Azure OpenAI en région UE avec la Data Zone UE, ou un modèle local. `RAG_DATA_REGION` est exposé dans `/health` |
| Sous-traitants | Fournisseur LLM et hébergeur : contrat art. 28 et registre des traitements à mettre à jour |

**Point d'attention.** Le journal d'audit conserve l'identifiant de l'utilisateur et les
identifiants des documents consultés. C'est un traitement fondé sur l'intérêt légitime (sécurité).
Définissez sa durée de conservation dans votre politique, et mentionnez-le dans l'information des
salariés.

## NIS2 / DORA / Cyber Resilience Act

| Exigence | Mise en œuvre |
|---|---|
| Contrôle d'accès et gestion des identités | SSO OIDC, RBAC, moindre privilège (l'admin ne voit pas les documents hors droits) |
| Journalisation et détection d'incidents | Audit des refus (`auth.denied`, `rbac.denied`, `document.access_denied`), des injections (`query.blocked`, `security.context_injection`) et des écarts ACL (`security.acl_postcheck_drop`) |
| Intégrité des journaux | Chaîne de hash, `rag audit-verify` / `GET /admin/audit/verify` |
| Gestion des tiers TIC (DORA) | Fournisseur LLM interchangeable par configuration (réversibilité, stratégie de sortie) |
| Résilience | Reprise sur erreurs 429/5xx, échec propre si le LLM est indisponible, healthcheck Docker |
| Sécurité de la chaîne logicielle | Dépendances minimales, image slim non-root. À ajouter selon votre politique : SBOM, scan de vulnérabilités en CI |

## Data Act

Les données restent dans votre base (SQLite / PostgreSQL) et vos sources. Aucun format
propriétaire : les exports se font en JSON.
