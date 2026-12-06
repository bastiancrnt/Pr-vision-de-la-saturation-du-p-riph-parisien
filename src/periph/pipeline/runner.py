"""Exécution ordonnée des étapes avec cache par empreinte et traçabilité de l'exécution.

Une étape est rejouée si son empreinte (configuration utile + fichiers d'entrée + code + empreintes des
étapes amont) diffère de celle de son dernier manifeste, ou si `--force`. Les dépendances absentes
provoquent une erreur explicite (ou sont ajoutées avec `with_dependencies=True`).
"""
from __future__ import annotations

import datetime as dt
import logging
import time

from periph.artifacts import code_fingerprint, combine, file_fingerprint
from periph.modeling.splits import LeakageError
from periph.pipeline.steps import GROUPS, STEPS, Step
from periph.run_context import RunContext

log = logging.getLogger(__name__)


class PipelineError(RuntimeError):
    """Enchaînement impossible (étape inconnue, dépendance manquante)."""


def resolve(requested: list[str], with_dependencies: bool) -> list[str]:
    """Noms d'étapes (groupes développés), complétés des dépendances si demandé, dans l'ordre du registre."""
    names: set[str] = set()
    for r in requested:
        if r in GROUPS:
            names.update(GROUPS[r])
        elif r in STEPS:
            names.add(r)
        else:
            raise PipelineError(f"Étape ou groupe inconnu : {r!r} (voir `python -m periph steps`)")
    if with_dependencies:
        stack = list(names)
        while stack:
            for d in STEPS[stack.pop()].depends_on:
                if d not in names:
                    names.add(d)
                    stack.append(d)
    return [n for n in STEPS if n in names]


def setting_path(settings, name: str):
    """Chemin désigné par `name` : attribut de `settings.paths`, ou « section.cle » de la configuration."""
    obj = settings.paths
    if "." in name:
        obj = settings
        *parents, name = name.split(".")
        for p in parents:
            obj = getattr(obj, p)
    return getattr(obj, name)


def manifest_name(step: str) -> str:
    return f"manifests/{step}.json"


def fingerprint(ctx: RunContext, step: Step) -> str:
    s = ctx.settings
    parts = [step.name, s.section_fingerprint(*step.sections) if step.sections else "",
             code_fingerprint(("periph.pipeline.steps",) + step.modules)]
    parts += [file_fingerprint(setting_path(s, i)) for i in step.inputs]
    for d in step.depends_on:
        if not ctx.processed.exists(manifest_name(d)):
            raise PipelineError(f"Étape {step.name} : l'étape amont {d!r} n'a jamais été exécutée "
                                f"(ajouter --with-deps ou lancer `{d}`)")
        parts.append(ctx.processed.read_json(manifest_name(d))["fingerprint"])
    return combine(*parts)


def run_pipeline(ctx: RunContext, requested: list[str], with_dependencies: bool = False,
                 allow_final_backtest: bool = False) -> list[dict]:
    """Exécute les étapes demandées ; renvoie le journal (étape, statut, durée, résumé)."""
    order = resolve(requested, with_dependencies)
    if "final_backtest" in order and not allow_final_backtest:
        raise LeakageError("Le backtest final exige --confirm-final-backtest et periods.backtest_enabled: true")
    journal = []
    for name in order:
        step = STEPS[name]
        fp = fingerprint(ctx, step)
        previous = ctx.processed.read_json(manifest_name(name)) if ctx.processed.exists(manifest_name(name)) else None
        if step.cacheable and not ctx.force and previous and previous["fingerprint"] == fp:
            log.info("[%s] à jour (cache) — %s", name, step.description)
            journal.append({"step": name, "status": "cached", "fingerprint": fp, "summary": previous.get("summary")})
            continue
        log.info("[%s] début — %s", name, step.description)
        t0 = time.perf_counter()
        summary = step.func(ctx)
        elapsed = round(time.perf_counter() - t0, 1)
        log.info("[%s] terminé en %.1f s", name, elapsed)
        entry = {"step": name, "status": "ran", "fingerprint": fp, "seconds": elapsed, "summary": summary,
                 "run_id": ctx.run_id, "finished_at": dt.datetime.now().isoformat(timespec="seconds")}
        if step.cacheable:
            ctx.processed.write_json(manifest_name(name), entry)
        journal.append(entry)
        ctx.outputs.write_json("steps.json", journal)
    ctx.outputs.write_json("steps.json", journal)
    return journal
