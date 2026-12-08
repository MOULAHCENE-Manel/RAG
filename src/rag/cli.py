"""Interface en ligne de commande : `rag <commande>`."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

from .config import Settings, get_settings


def _components(settings: Settings | None = None):
    from .container import build_components

    return build_components(settings or get_settings())


def cmd_sync(args: argparse.Namespace) -> int:
    from .ingestion.connectors import FilesystemConnector

    c = _components()
    connector = FilesystemConnector(args.path, source_name=args.source, uri_prefix=args.uri_prefix)
    report = c.ingestor.sync(connector, actor=args.actor, delete_missing=not args.no_delete)
    for r in report.results:
        if r.status != "unchanged" or args.verbose:
            print(f"{r.status:12} {r.doc_id}" + (f"  ({r.reason})" if r.reason else ""))
    for d in report.deleted:
        print(f"{'deleted':12} {d}")
    print(json.dumps(report.summary(), ensure_ascii=False))
    return 0


def cmd_delete(args: argparse.Namespace) -> int:
    c = _components()
    ok = c.ingestor.delete(args.doc_id, actor=args.actor, reason=args.reason)
    print("supprimé" if ok else "introuvable")
    return 0 if ok else 1


def cmd_query(args: argparse.Namespace) -> int:
    from .models import Principal

    c = _components()
    principal = Principal(args.user, frozenset(args.groups or []))
    engine = c.agent if args.agentic else c.pipeline
    filters = json.loads(args.filters) if args.filters else None
    ans = engine.ask(args.question, principal, filters)
    if args.json:
        print(json.dumps(ans.to_dict(), ensure_ascii=False, indent=2))
        return 0
    print(ans.answer)
    for ct in ans.citations:
        page = f", p. {ct.page}" if ct.page else ""
        print(f"  [{ct.index}] {ct.title}{page} — {ct.uri or ct.doc_id}")
    for w in ans.warnings:
        print(f"  Attention : {w}")
    print(f"  (trace {ans.trace_id}, {ans.latency_ms:.0f} ms, mode {ans.mode})")
    return 0


def cmd_token(args: argparse.Namespace) -> int:
    from .security.auth import create_dev_token

    print(create_dev_token(get_settings(), args.sub, args.groups or [], args.roles or [], args.ttl))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .api import create_app

    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="info")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from .evaluation.metrics import HeuristicJudge
    from .evaluation.runner import REASONS, check_thresholds, load_dataset, run_eval, write_reports
    from .ingestion.connectors import FilesystemConnector

    base = get_settings()
    tmp = None
    if args.data:
        # Base temporaire ingérée depuis zéro : résultats reproductibles.
        tmp = tempfile.TemporaryDirectory()
        base = base.model_copy(update={"db_path": str(Path(tmp.name) / "eval.db")})
    c = _components(base)
    if args.data:
        c.ingestor.sync(FilesystemConnector(args.data, source_name=args.source))
    cases = load_dataset(args.dataset)
    report = run_eval(c, cases, HeuristicJudge(c.embedder), args.case_delay)
    thresholds = json.loads(Path(args.thresholds).read_text()) if args.thresholds else {}
    failures = check_thresholds(report["summary"], thresholds)
    path = write_reports(report, args.out, failures)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    for r in report["cases"]:
        if not r["abstention_correct"]:
            attendu = "abstention attendue" if r["must_abstain"] else "réponse attendue"
            print(f"  [ÉCHEC] {r['id']} ({attendu}) : {REASONS.get(r.get('abstain_reason'), 'a répondu')}"
                  + (f" — {r['warnings'][0]}" if r.get("warnings") else ""))
    print(f"Rapport : {path}")
    if args.ragas:
        from .evaluation.ragas_eval import run_ragas

        print("\nÉvaluation RAGAS (le LLM juge note chaque réponse)...")
        ragas_report = run_ragas(report, cases, c.settings, c.embedder, args.out, args.ragas_workers)
        print(json.dumps(ragas_report["summary"], ensure_ascii=False, indent=2))
        print(f"Rapport RAGAS : {Path(args.out) / 'ragas_report.md'}")
        failures += check_thresholds(ragas_report["summary"], {"min": thresholds.get("ragas_min", {})})
    if failures:
        print("ÉCHEC des seuils de non-régression :", *failures, sep="\n  - ")
        return 1
    print("Seuils de non-régression : OK")
    return 0


def _mask(key: str | None) -> str:
    if not key:
        return "ABSENTE"
    return f"présente ({key[:4]}...{key[-4:]}, {len(key)} caractères)" if len(key) > 10 else "présente (trop courte ?)"


def cmd_doctor(args: argparse.Namespace) -> int:
    """Vérifie la configuration : fichier .env, clés, embeddings, LLM et base de documents."""
    import time

    from .llm.chat import build_chat_llm
    from .llm.embeddings import build_embedder
    from .storage import Store

    s = get_settings()
    ok = True
    env = Path(".env")
    print("=== Configuration ===")
    print(f"Dossier courant : {Path.cwd()}")
    print(f"Fichier .env    : {'trouvé' if env.exists() else 'INTROUVABLE ici (copiez .env.example en .env)'}")
    if not env.exists():
        ok = False
    emb_key = s.embedding_api_key or (s.llm_api_key if s.embedding_provider == s.llm_provider else None)
    print(f"LLM             : {s.llm_provider} / {s.llm_model}   clé {_mask(s.llm_api_key)}")
    print(f"                  max_tokens={s.llm_max_tokens}, reasoning_effort={s.llm_reasoning_effort or 'défaut'}")
    if s.embedding_provider == "hash":
        print("Embeddings      : hash (hors-ligne, aucune clé nécessaire)")
    else:
        print(f"Embeddings      : {s.embedding_provider} / {s.embedding_model}   clé {_mask(emb_key)}")
    needs_key = {"groq", "gemini", "mistral", "openai", "azure_openai"}
    if s.llm_provider in needs_key and not s.llm_api_key:
        print("  [ERREUR] Le LLM a besoin d'une clé : ajoutez RAG_LLM_API_KEY=... dans .env")
        ok = False
    if s.embedding_provider in needs_key and not emb_key:
        print("  [ERREUR] Les embeddings ont besoin d'une clé : ajoutez RAG_EMBEDDING_API_KEY=... dans .env")
        ok = False

    print("\n=== Test des embeddings ===")
    if s.embedding_provider in needs_key and not emb_key:
        print("  [--] test ignoré : clé manquante")
    else:
        try:
            t0 = time.perf_counter()
            vec = build_embedder(s).embed_query("test de connexion")
            print(f"  [OK] {len(vec)} dimensions, {(time.perf_counter() - t0) * 1000:.0f} ms")
        except Exception as exc:
            print(f"  [ERREUR] {exc}")
            ok = False

    print("\n=== Test du LLM ===")
    llm = build_chat_llm(s)
    if s.llm_provider in needs_key and not s.llm_api_key:
        print("  [--] test ignoré : clé manquante")
    elif llm is None:
        print("  [--] mode extractif : aucun LLM utilisé")
    else:
        try:
            t0 = time.perf_counter()
            # Même budget de tokens qu'en production : les modèles à raisonnement en consomment une partie.
            res = llm.chat([{"role": "user", "content": "Réponds uniquement par le mot : OK"}])
            print(f"  [OK] réponse {res.text[:60]!r}, {(time.perf_counter() - t0) * 1000:.0f} ms")
        except Exception as exc:
            print(f"  [ERREUR] {exc}")
            ok = False

    print("\n=== Base de documents ===")
    docs = Store(s.db_path).list_documents()
    print(f"  {len(docs)} document(s) indexé(s) dans {s.db_path}")
    if not docs:
        print("  [ERREUR] Aucun document : lancez `rag sync data/sample`")
        ok = False

    print("\n" + ("Configuration valide. Redémarrez `rag serve` après toute modification de .env."
                  if ok else "Corrigez les points marqués [ERREUR], puis relancez `rag doctor`."))
    return 0 if ok else 1


def cmd_traces(args: argparse.Namespace) -> int:
    from datetime import datetime

    from .storage import Store

    store = Store(get_settings().db_path)
    if args.id:
        trace = store.get_trace(args.id) or next(
            (store.get_trace(t["id"]) for t in store.list_traces(500) if t["id"].startswith(args.id)), None)
        if trace is None:
            print("Trace introuvable")
            return 1
        print(json.dumps({**trace, "feedback": store.trace_feedback(trace["id"])}, ensure_ascii=False, indent=2))
        return 0
    rows = store.list_traces(args.last, args.user)
    if not rows:
        print("Aucune trace : posez d'abord une question (rag query ou page web).")
        return 0
    print(f"{'date':19}  {'trace':8}  {'utilisateur':12}  {'mode':8}  {'ms':>7}  {'statut':16}  question")
    for t in rows:
        status = f"abstention:{t['abstain_reason']}" if t["abstained"] else f"{len(t['cited_doc_ids'])} source(s)"
        when = datetime.fromtimestamp(t["ts"]).strftime("%Y-%m-%d %H:%M:%S")
        print(f"{when}  {t['id'][:8]}  {(t['user_id'] or '')[:12]:12}  {t['mode'] or '':8}  "
              f"{t['latency_ms']:7.0f}  {status[:16]:16}  {(t['query'] or '')[:60]}")
    print("\nDétail d'une trace : rag traces --id <trace>")
    return 0


def cmd_metrics(args: argparse.Namespace) -> int:
    from .storage import Store

    print(json.dumps(Store(get_settings().db_path).metrics(args.window), ensure_ascii=False, indent=2))
    return 0


def cmd_audit_verify(args: argparse.Namespace) -> int:
    c = _components()
    res = c.audit.verify()
    print(json.dumps(res))
    return 0 if res["valid"] else 2


def cmd_purge(args: argparse.Namespace) -> int:
    import time

    c = _components()
    n = c.store.purge_traces(time.time() - c.settings.trace_retention_days * 86400)
    c.audit.log(args.actor, "privacy.retention_purge", None, traces=n)
    print(f"{n} trace(s) purgée(s)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rag", description="RAG sécurisé et souverain")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sync", help="Synchroniser un dossier (ingestion incrémentale + suppressions)")
    s.add_argument("path")
    s.add_argument("--source", default="fs")
    s.add_argument("--uri-prefix", default=None, help="ex. https://intranet/partage")
    s.add_argument("--no-delete", action="store_true", help="ne pas supprimer les documents disparus")
    s.add_argument("--actor", default="cli")
    s.set_defaults(func=cmd_sync)

    s = sub.add_parser("delete", help="Supprimer un document (droit à l'effacement)")
    s.add_argument("doc_id")
    s.add_argument("--reason", default="")
    s.add_argument("--actor", default="cli")
    s.set_defaults(func=cmd_delete)

    s = sub.add_parser("query", help="Poser une question en tant qu'utilisateur")
    s.add_argument("question")
    s.add_argument("--user", required=True)
    s.add_argument("--groups", nargs="*")
    s.add_argument("--filters", help='JSON, ex. {"folder": "public"}')
    s.add_argument("--agentic", action="store_true")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_query)

    s = sub.add_parser("token", help="Générer un jeton de développement (HS256)")
    s.add_argument("--sub", required=True)
    s.add_argument("--groups", nargs="*")
    s.add_argument("--roles", nargs="*")
    s.add_argument("--ttl", type=int, default=3600)
    s.set_defaults(func=cmd_token)

    s = sub.add_parser("serve", help="Lancer l'API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)

    s = sub.add_parser("eval", help="Évaluer sur un golden dataset (non-régression)")
    s.add_argument("--dataset", default="eval/golden.jsonl")
    s.add_argument("--data", help="dossier à ingérer dans une base temporaire")
    s.add_argument("--source", default="fs")
    s.add_argument("--thresholds", default=None)
    s.add_argument("--out", default="reports")
    s.add_argument("--ragas", action="store_true",
                   help="évaluer aussi avec RAGAS (faithfulness, answer relevancy, context relevance...)")
    s.add_argument("--case-delay", type=float, default=0.0,
                   help="pause en secondes entre deux questions (offres gratuites : 3 à 5)")
    s.add_argument("--ragas-workers", type=int, default=2, help="appels parallèles au juge (1 sur un petit PC)")
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser("doctor", help="Diagnostiquer la configuration (clés, LLM, embeddings, base)")
    s.set_defaults(func=cmd_doctor)

    s = sub.add_parser("traces", help="Lister les dernières requêtes tracées, ou afficher le détail d'une trace")
    s.add_argument("--last", type=int, default=20)
    s.add_argument("--user", default=None)
    s.add_argument("--id", default=None, help="identifiant (ou début d'identifiant) de la trace")
    s.set_defaults(func=cmd_traces)

    s = sub.add_parser("metrics", help="Indicateurs agrégés : latence, abstentions, tokens, coût, satisfaction")
    s.add_argument("--window", type=int, default=1000, help="nombre de requêtes récentes prises en compte")
    s.set_defaults(func=cmd_metrics)

    s = sub.add_parser("audit-verify", help="Vérifier l'intégrité du journal d'audit")
    s.set_defaults(func=cmd_audit_verify)

    s = sub.add_parser("purge", help="Purger les traces au-delà de la durée de conservation")
    s.add_argument("--actor", default="cli")
    s.set_defaults(func=cmd_purge)
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # accents sur les consoles Windows
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
