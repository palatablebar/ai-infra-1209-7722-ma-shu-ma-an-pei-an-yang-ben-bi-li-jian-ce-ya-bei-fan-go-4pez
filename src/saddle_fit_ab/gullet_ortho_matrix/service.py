"""Sweep-line window collision scan and order-invariant orthogonal rule solver."""

from __future__ import annotations

from saddle_fit_ab.saddle_exp_registry.contracts import ManifestVersion
from saddle_fit_ab.saddler_req_router.contracts import FittingOrder, OrthoAssignment

from .contracts import ConflictRuleSpec, OrthoMatrixVerdict, StaleOrthoMatrixSnapshot


def _predicate_satisfied(rule: ConflictRuleSpec, order: FittingOrder) -> bool:
    if rule.disciplines and order.discipline.value not in rule.disciplines:
        return False
    if rule.min_wither_cm is not None and order.wither_height_cm < rule.min_wither_cm:
        return False
    if rule.max_gullet_mm is not None and order.gullet_width_mm > rule.max_gullet_mm:
        return False
    if rule.valid_from_sec is not None and rule.valid_until_sec is not None:
        if not (rule.valid_from_sec <= order.epoch_sec < rule.valid_until_sec):
            return False
    return True


def sweep_rule_windows(rules: list[ConflictRuleSpec]) -> tuple[str, ...]:
    """Use sweep-line per layer to find overlapping half-open rule windows."""
    by_layer: dict[str, list[ConflictRuleSpec]] = {}
    for item in rules:
        if item.valid_from_sec is not None and item.valid_until_sec is not None:
            if item.valid_from_sec < item.valid_until_sec:
                by_layer.setdefault(item.layer_slug, []).append(item)

    collisions: list[str] = []
    for layer_slug in sorted(by_layer):
        events: list[tuple[int, int, str]] = []
        for r in by_layer[layer_slug]:
            events.append((int(r.valid_until_sec or 0), 0, r.rule_slug))
            events.append((int(r.valid_from_sec or 0), 1, r.rule_slug))
        events.sort(key=lambda e: (e[0], e[1], e[2]))
        open_slugs: set[str] = set()
        for _, kind, slug in events:
            if kind == 0:
                open_slugs.discard(slug)
            else:
                for active_slug in sorted(open_slugs):
                    pair = "<->".join(sorted((active_slug, slug)))
                    collisions.append(f"{layer_slug}:{pair}")
                open_slugs.add(slug)
    return tuple(sorted(set(collisions)))


def solve_ortho_conflicts(
    order: FittingOrder,
    assignments: dict[str, OrthoAssignment],
    rules: list[ConflictRuleSpec],
    cfg_sha256: str,
    baseline_arm: str = "baseline",
) -> OrthoMatrixVerdict:
    """Resolve matching rules across orthogonal layers deterministically independent of input order."""
    ordered_rules = sorted(rules, key=lambda r: (-r.precedence_rank, r.rule_slug))
    fired = [rule for rule in ordered_rules if _predicate_satisfied(rule, order)]
    window_collisions = sweep_rule_windows(ordered_rules)

    final_arms = {slug: item.selected_arm for slug, item in sorted(assignments.items())}
    trace: list[str] = []
    decided_layer_rule: dict[str, ConflictRuleSpec] = {}

    # Orthogonal layers keep independent treatments unless suppressed by a layer rule.
    for rule in fired:
        layer_slug = rule.layer_slug
        if layer_slug not in final_arms:
            continue
        winner = decided_layer_rule.get(layer_slug)
        if winner is not None:
            trace.append(
                f"{layer_slug}:{winner.rule_slug}(rank={winner.precedence_rank})"
                f" supersedes {rule.rule_slug}(rank={rule.precedence_rank})"
            )
            continue
        decided_layer_rule[layer_slug] = rule
        if final_arms[layer_slug] in rule.suppressed_arms:
            trace.append(
                f"{layer_slug}:{rule.rule_slug} suppressed {final_arms[layer_slug]} -> {baseline_arm}"
            )
            final_arms[layer_slug] = baseline_arm

    return OrthoMatrixVerdict(
        rider_horse_id=order.rider_horse_id,
        cfg_sha256=cfg_sha256,
        top_rule_slug=fired[0].rule_slug if fired else None,
        fired_rules=tuple(r.rule_slug for r in fired),
        arbitration_trace=tuple(trace),
        final_layer_arms=final_arms,
        window_collisions=window_collisions,
        diag_code="RULE_WINDOW_COLLISION" if window_collisions else "OK",
    )


class GulletOrthoMatrix:
    """Compiled orthogonal conflict matrix bound to live manifest cfg_sha256."""

    def __init__(self) -> None:
        self._active_sha: str | None = None
        self._compiled: tuple[ConflictRuleSpec, ...] = ()

    def sync_manifest(self, manifest: ManifestVersion, cfg_sha256: str) -> tuple[ConflictRuleSpec, ...]:
        if self._active_sha == cfg_sha256 and self._compiled:
            return self._compiled
        compiled = tuple(
            sorted(
                (ConflictRuleSpec.from_dict(r) for r in manifest.conflict_rules),
                key=lambda r: (-r.precedence_rank, r.rule_slug),
            )
        )
        self._active_sha = cfg_sha256
        self._compiled = compiled
        return compiled

    def verify_sha_current(self, expected_sha: str) -> None:
        if self._active_sha is not None and self._active_sha != expected_sha:
            raise StaleOrthoMatrixSnapshot(
                f"Stale matrix snapshot sha={self._active_sha} != {expected_sha}"
            )

    def arbitrate(
        self,
        order: FittingOrder,
        assignments: dict[str, OrthoAssignment],
        manifest: ManifestVersion,
        cfg_sha256: str,
        baseline_arm: str = "baseline",
    ) -> OrthoMatrixVerdict:
        rules = list(self.sync_manifest(manifest, cfg_sha256))
        verdict = solve_ortho_conflicts(
            order=order,
            assignments=assignments,
            rules=rules,
            cfg_sha256=cfg_sha256,
            baseline_arm=baseline_arm,
        )
        if manifest.circuit_fallbacks:
            patched = dict(verdict.final_layer_arms)
            for layer_slug, fb_saddler in sorted(manifest.circuit_fallbacks.items()):
                if layer_slug in patched:
                    patched[layer_slug] = fb_saddler
            return OrthoMatrixVerdict(
                rider_horse_id=verdict.rider_horse_id,
                cfg_sha256=verdict.cfg_sha256,
                top_rule_slug=verdict.top_rule_slug,
                fired_rules=verdict.fired_rules,
                arbitration_trace=verdict.arbitration_trace,
                final_layer_arms=patched,
                window_collisions=verdict.window_collisions,
                diag_code=verdict.diag_code,
            )
        return verdict
