"""R1-R7 checks, verdicts and BLOCKED conditions on hand-built metrics tables."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest
import yaml

from conftest import MAN, MODEL, THR, declare_and_lock, start_and_complete
from ctgate.gate.decide import blocking_reasons, decide
from ctgate.gate.requirements import ThresholdsConfig, evaluate_requirements
from ctgate.ledger import ledger as L
from phantoms import REPO_CONFIG

CFG = ThresholdsConfig.model_validate(yaml.safe_load((REPO_CONFIG / "thresholds.yaml").read_text()))


def _m(
    metric: str,
    value: float,
    *,
    pop: str = "retained",
    ds: str = "saros",
    scope: str | None = "l3",
    lo: float | None = None,
    hi: float | None = None,
    n: int = 40,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "metric": metric,
        "population": pop,
        "dataset": ds,
        "scope": scope,
        "n_cases": n,
        "n_values": n,
        "value": value,
        "ci_lo": value if lo is None else lo,
        "ci_hi": value if hi is None else hi,
        **extra,
    }


def good_metrics(**override: float) -> pd.DataFrame:
    v = {
        "dice_median": 0.93,
        "dice_p5": 0.85,
        "hd95": 3.0,
        "bias": 1.0,
        "loa_lo": -6.0,
        "loa_hi": 8.0,
        "within": 0.97,
        "excl": 0.1,
        **override,
    }
    rows = []
    for pop in ("retained", "all_scans"):
        rows += [
            _m("dice_median", v["dice_median"], pop=pop, lo=v["dice_median"] - 0.01),
            _m("dice_p5", v["dice_p5"], pop=pop),
            _m("hd95_median_mm", v["hd95"], pop=pop),
            _m("sma_rel_error_bias_pct", v["bias"], pop=pop),
            _m("sma_rel_error_loa_low_pct", v["loa_lo"], pop=pop),
            _m("sma_rel_error_loa_high_pct", v["loa_hi"], pop=pop),
            _m("l3_within_fraction", v["within"], pop=pop, ds="totalseg", scope=None),
            _m(
                "dice_median_subgroup",
                v["dice_median"],
                pop=pop,
                n=25,
                subgroup_var="vendor",
                subgroup_level="siemens",
                evidence="sufficient",
            ),
            _m(
                "dice_median_subgroup",
                0.5,
                pop=pop,
                n=3,
                subgroup_var="vendor",
                subgroup_level="philips",
                evidence="INSUFFICIENT_EVIDENCE",
            ),
        ]
    rows.append(_m("excluded_fraction", v["excl"], pop="all_scans", scope=None))
    rows += infra_rows()
    return pd.DataFrame(rows)


def infra_rows(saros: int = 0, totalseg: int = 0, n: int = 40) -> list[dict[str, Any]]:
    """`infrastructure_failures` rows as summarise() writes them (always present)."""
    return [
        _m("infrastructure_failures", k / n, pop=pop, ds=ds, scope=None, n=n) | {"n_values": k}
        for pop in ("retained", "all_scans")
        for ds, k in (("saros", saros), ("totalseg", totalseg))
    ]


def _status(results: list[Any]) -> dict[str, str]:
    return {r.id: r.status for r in results}


def test_all_pass_is_releasable() -> None:
    results = evaluate_requirements(good_metrics(), CFG)
    assert _status(results) == {
        "R1": "PASS",
        "R2": "PASS",
        "R3": "PASS",
        "R4": "PASS",
        "R5": "PASS",
        "R6": "PASS",
        "R7": "REPORTED",
    }
    d = decide(results, CFG)
    assert d.verdict == "RELEASABLE" and d.failed == []
    r4 = next(r for r in results if r.id == "R4")
    assert "vendor=philips (n=3)" in r4.detail  # small subgroup listed as a known gap


@pytest.mark.parametrize(
    ("override", "fails"),
    [
        ({"dice_median": 0.89}, "R1"),
        ({"dice_p5": 0.79}, "R1"),
        ({"hd95": 5.1}, "R2"),
        ({"bias": -5.5}, "R3"),
        ({"loa_hi": 10.5}, "R3"),
        ({"within": 0.94}, "R6"),
        ({"excl": 0.21}, "R5"),
    ],
)
def test_each_gated_requirement_can_fail(override: dict[str, float], fails: str) -> None:
    results = evaluate_requirements(good_metrics(**override), CFG)
    d = decide(results, CFG)
    assert d.verdict == "NOT_RELEASABLE"
    assert fails in d.failed
    failed = next(r for r in results if r.id == fails)
    assert min(failed.margin.values()) < 0  # "by how much" is recorded


def test_threshold_boundary_is_inclusive() -> None:
    d = decide(evaluate_requirements(good_metrics(dice_median=0.90, hd95=5.0), CFG), CFG)
    assert d.verdict == "RELEASABLE"


def test_r4_subgroup_drop_fails() -> None:
    m = good_metrics()
    m.loc[(m["subgroup_level"] == "siemens"), "value"] = 0.87  # 0.06 below overall 0.93
    d = decide(evaluate_requirements(m, CFG), CFG)
    assert d.verdict == "NOT_RELEASABLE" and "R4" in d.failed


def test_missing_data_is_insufficient_not_pass() -> None:
    m = good_metrics()
    m = m[m["dataset"] != "totalseg"]
    results = evaluate_requirements(m, CFG)
    assert _status(results)["R6"] == "INSUFFICIENT_EVIDENCE"
    d = decide(results, CFG)
    assert d.verdict == "NOT_RELEASABLE" and d.not_passed == {"R6": "INSUFFICIENT_EVIDENCE"}


def test_ci_bound_statistic_is_stricter() -> None:
    cfg = CFG.model_copy(
        update={"decision": CFG.decision.model_copy(update={"statistic": "ci_bound"})}
    )
    m = good_metrics(dice_median=0.905)  # point passes, CI lower bound (0.895) does not
    assert decide(evaluate_requirements(m, CFG), CFG).verdict == "RELEASABLE"
    assert "R1" in decide(evaluate_requirements(m, cfg), cfg).failed


def test_blocked_overrides_everything() -> None:
    d = decide(evaluate_requirements(good_metrics(), CFG), CFG, ["manifest changed"])
    assert d.verdict == "BLOCKED" and d.blocked_reasons == ["manifest changed"]


# --------------------------------------------------------------------------- BLOCKED


def _ledger(tmp_path: Any) -> tuple[list[dict[str, Any]], L.VerifyResult]:
    path = tmp_path / "l.jsonl"
    declare_and_lock(path, "run-1")
    start_and_complete(path, "run-1")
    return L.verify_lines(L.read_lines(path))


def test_not_blocked_when_hashes_match(tmp_path: Any) -> None:
    entries, vr = _ledger(tmp_path)
    entries[0]["payload"]["files"] = {"thresholds.yaml": THR}
    assert blocking_reasons(entries, vr, "run-1", {"thresholds.yaml": THR}, MAN) == []


def test_blocked_on_changed_config_or_manifest(tmp_path: Any) -> None:
    entries, vr = _ledger(tmp_path)
    entries[0]["payload"]["files"] = {"thresholds.yaml": THR}
    r = blocking_reasons(entries, vr, "run-1", {"thresholds.yaml": "0" * 64}, "1" * 64)
    assert "config/thresholds.yaml changed since thresholds_declared" in r
    assert "manifest changed since manifest_locked" in r


def test_blocked_on_late_declaration_and_broken_chain(tmp_path: Any) -> None:
    common = {"actor": "n", "run_id": "run-1", "ts": "2026-11-29T15:02:11Z"}
    prev, out = None, []
    for spec in (
        {"event": "manifest_locked", "data_manifest_sha256": MAN},
        {"event": "run_started", "model": MODEL, "data_manifest_sha256": MAN},
        {"event": "thresholds_declared", "thresholds_sha256": THR},
    ):
        prev = L.build_entry(prev=prev, **common, **spec)
        out.append(L.serialize_entry(prev))
    entries, vr = L.verify_lines(out)
    r = blocking_reasons(entries, vr, "run-1", {}, MAN)
    assert any("thresholds_declared (seq 2) logged after run_started" in x for x in r)
    assert any(x.startswith("ledger:") for x in r)
    assert decide([], CFG, r).verdict == "BLOCKED"


def test_r5_counts_reporting_not_values() -> None:
    """Both populations reported with n=0 is a data gap (R1 insufficient), not an R5 FAIL."""
    m = good_metrics()
    m.loc[m["metric"].isin(["dice_median", "dice_p5"]), ["value", "n_cases"]] = [None, 0]
    res = {r.id: r.status for r in evaluate_requirements(m, CFG)}
    assert res["R5"] == "PASS" and res["R1"] == "INSUFFICIENT_EVIDENCE"
    m = m[~((m["metric"] == "dice_median") & (m["population"] == "retained"))]
    assert {r.id: r.status for r in evaluate_requirements(m, CFG)}["R5"] == "FAIL"


def test_r4_not_assessed_variable_is_named_never_measured() -> None:
    m = good_metrics()
    extra = [
        _m("dice_median_subgroup", float("nan"), pop=pop, n=40, subgroup_var="contrast_phase",
           subgroup_level="not assessed", evidence="NOT_ASSESSED")
        for pop in ("retained", "all_scans")
    ]  # fmt: skip
    m = pd.concat([m, pd.DataFrame(extra)], ignore_index=True)
    r4 = next(r for r in evaluate_requirements(m, CFG) if r.id == "R4")
    assert "not assessed: contrast_phase" in r4.detail
    assert not any("contrast_phase" in k for k in r4.measured)
    assert r4.status == "PASS"  # decided by the assessed subgroups, as before


# --------------------------------------------------------------------------- incomplete evidence
# Incident 2026-11-30: 56 of 89 TotalSegmentator test predictions failed (EMFILE) and R6 still
# PASSed on the 13 retained cases left. Infrastructure failures never shrink a denominator.


def _with_infra(saros: int = 0, totalseg: int = 0, **override: float) -> pd.DataFrame:
    m = good_metrics(**override)
    m = m[m["metric"] != "infrastructure_failures"]
    return pd.concat([m, pd.DataFrame(infra_rows(saros, totalseg))], ignore_index=True)


def test_r6_pass_on_reduced_evidence_is_insufficient_not_pass() -> None:
    results = evaluate_requirements(_with_infra(totalseg=56, within=1.0), CFG)
    r6 = next(r for r in results if r.id == "R6")
    assert r6.status == "INSUFFICIENT_EVIDENCE"
    assert r6.evidence_reason == "infrastructure_failure"
    assert "would have been PASS" in r6.detail and r6.measured["fraction_within"] == 1.0
    # SAROS evidence untouched: R1-R5 keep their own status
    assert {r.id: r.status for r in results if r.id in ("R1", "R2", "R3", "R5")} == {
        "R1": "PASS", "R2": "PASS", "R3": "PASS", "R5": "PASS",
    }  # fmt: skip
    d = decide(results, CFG)
    assert d.verdict == "NOT_RELEASABLE" and d.not_passed == {"R6": "INSUFFICIENT_EVIDENCE"}


def test_saros_failures_demote_every_saros_requirement_including_fail() -> None:
    results = evaluate_requirements(_with_infra(saros=1, dice_median=0.5), CFG)
    st = _status(results)
    for rid in ("R1", "R2", "R3", "R4", "R5"):
        assert st[rid] == "INSUFFICIENT_EVIDENCE", rid  # a FAIL on partial evidence too
    assert st["R6"] == "PASS" and st["R7"] == "REPORTED"
    r1 = next(r for r in results if r.id == "R1")
    assert "would have been FAIL" in r1.detail


def test_missing_failure_count_fails_closed() -> None:
    m = good_metrics()
    m = m[m["metric"] != "infrastructure_failures"]
    results = evaluate_requirements(m, CFG)
    assert all(
        r.status == "INSUFFICIENT_EVIDENCE" and r.evidence_reason == "infrastructure_not_recorded"
        for r in results
        if r.id != "R7"
    )
    assert decide(results, CFG).verdict == "NOT_RELEASABLE"


def test_any_failed_prediction_blocks_releasable_even_if_every_rule_passes() -> None:
    """The ledger's run_completed says a prediction failed although the metrics show none
    (e.g. a case outside every gated population): still never RELEASABLE."""
    from ctgate.gate.decide import incomplete_reasons

    results = evaluate_requirements(good_metrics(), CFG)
    assert decide(results, CFG).verdict == "RELEASABLE"
    completed = {"seq": 7, "payload": {"n_cases": 128, "readout_status": {"prediction_failed": 1}}}
    reasons = incomplete_reasons(completed, good_metrics())
    assert reasons == ["1 of 128 predictions failed (run_completed seq 7)"]
    d = decide(results, CFG, incomplete=reasons)
    assert d.verdict == "NOT_RELEASABLE" and d.incomplete_reasons == reasons
    # metrics alone are also a source
    assert incomplete_reasons(None, _with_infra(totalseg=3)) == [
        "totalseg: 3 of 40 cases have no evidence (infrastructure failure)"
    ]
    assert incomplete_reasons({"payload": {"readout_status": {"ok": 5}}}, good_metrics()) == []
