"""Declaration scopes: fixed case lists in hashed config, degraded reuse without inference,
scope shown in ledger / gate output / report. Synthetic data only, except the one test marked
as needing the real SAROS CSV and TotalSegmentator meta.csv (skipped without paths.local.yaml).
"""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from ctgate import cli
from ctgate.config import load_paths, resolve_data_path
from ctgate.data import manifest as mf
from ctgate.gate.scope import (
    ScopeError,
    load_scope,
    parse_scope,
    scope_runs,
    scope_status_line,
)
from ctgate.hashing import sha256_file
from ctgate.ledger import ledger as L
from test_cli_gate import WideL3Adapter, _cli, env  # noqa: F401  (fixture)

runner = CliRunner()
REPO = Path(__file__).resolve().parents[1]
LICENCES = {
    "allowed": ["CC BY 3.0", "CC BY 4.0"],
    "collections": {
        "A-coll": {"licence": "CC BY 3.0"},
        "B-coll": {"licence": "CC BY 4.0"},
        "NC-coll": {"licence": "CC BY-NC 3.0"},
    },
}


def _info(n_per: int = 12) -> list[dict[str, str]]:
    rows = []
    for coll in ("A-coll", "B-coll", "NC-coll"):
        for i in range(n_per):
            rows.append(
                {
                    "id": f"case_{coll[0]}{i:02d}",
                    "tcia_collection": coll,
                    "tcia_case_id": f"{coll}-{i}",
                    "tcia_series_instance_uid": f"1.2.{ord(coll[0])}.{i}",
                    "anatomic_region": "abdomen" if i % 6 else "thorax",
                    "gender": "female",
                    "split": "fold-1",
                }
            )
    return rows


# --------------------------------------------------------------------------- selection


def test_stratified_selection_deterministic_and_honest() -> None:
    per = {"A-coll": 4, "B-coll": 3}
    a = mf.select_saros_stratified(_info(), LICENCES, per_collection=per, seed=7)
    b = mf.select_saros_stratified(_info(), LICENCES, per_collection=per, seed=7)
    c = mf.select_saros_stratified(_info(), LICENCES, per_collection=per, seed=8)
    ids = [r["id"] for r in a.rows]
    assert ids == [r["id"] for r in b.rows] and ids == sorted(ids)
    assert ids != [r["id"] for r in c.rows]
    assert sum(r["tcia_collection"] == "A-coll" for r in a.rows) == 4
    assert sum(r["tcia_collection"] == "B-coll" for r in a.rows) == 3
    # every other case is accounted for with a reason (rule 4), non-CC-BY rejected (rule 3)
    assert len(a.rows) + len(a.rejected) == len(_info())
    reasons = {r["case_id"]: r["reason"] for r in a.rejected}
    assert "CC BY-NC" in reasons["case_N01"]
    assert reasons["case_A00"].startswith("region=thorax")


def test_stratified_subset_only_from_parent() -> None:
    per = {"A-coll": 4, "B-coll": 4}
    parent = mf.select_saros_stratified(_info(), LICENCES, per_collection=per, seed=7)
    pids = {r["id"] for r in parent.rows}
    sub = mf.select_saros_stratified(
        _info(), LICENCES, per_collection={"A-coll": 2, "B-coll": 2}, seed=9, among=pids
    )
    assert {r["id"] for r in sub.rows} <= pids and len(sub.rows) == 4


def test_stratified_refuses_too_few_eligible() -> None:
    with pytest.raises(mf.ManifestError, match="eligible"):
        mf.select_saros_stratified(_info(), LICENCES, per_collection={"A-coll": 11}, seed=1)


# --------------------------------------------------------------------------- scope files


def _scope_dict(**over: Any) -> dict[str, Any]:
    d: dict[str, Any] = {
        "schema_version": 1,
        "scope": "primary",
        "description": "test",
        "models": ["totalseg", "degraded"],
        "reuses_predictions": {"degraded": "totalseg"},
        "saros": {
            "selection": {"seed": 7, "per_collection": {"A-coll": 2}},
            "case_ids": ["case_A01", "case_A02"],
        },
        "totalseg": {"case_ids": ["s0001"]},
    }
    d.update(over)
    return d


@pytest.mark.parametrize(
    ("over", "msg"),
    [
        ({"models": ["degraded", "totalseg"]}, "must come before"),
        ({"reuses_predictions": {"degraded": "comp2comp"}}, "both must be in models"),
        ({"device": {"comp2comp": "mps"}}, "not in models"),
        ({"totalseg": {"case_ids": []}}, "not_used_reason"),
        ({"totalseg": {"case_ids": ["s1", "s1"]}}, "duplicates"),
        ({"extra_key": 1}, "extra"),
        ({"scope": "other"}, "declares scope"),
    ],
)
def test_invalid_scope_files_refused(over: dict[str, Any], msg: str) -> None:
    with pytest.raises(ScopeError, match=msg):
        parse_scope("primary", _scope_dict(**over))


def test_saros_count_must_match_selection() -> None:
    bad = _scope_dict()
    bad["saros"]["case_ids"] = ["case_A01"]
    with pytest.raises(ScopeError, match="selection asks for 2"):
        parse_scope("primary", bad)


def test_repo_scopes() -> None:
    """The committed declarations: primary 20+20 SAROS + 89 TotalSeg test on MPS, degraded
    reusing totalseg; comparator Comp2Comp on 10+10 of primary's SAROS cases, no TotalSeg."""
    p = load_scope(REPO / "config", "primary")
    c = load_scope(REPO / "config", "comparator")
    assert p.models == ["totalseg", "degraded"]
    assert p.reuses_predictions == {"degraded": "totalseg"}
    assert p.device == {"totalseg": "mps"} and "device_test.md" in (p.device_evidence or "")
    assert p.saros is not None and c.saros is not None
    assert p.saros.selection.per_collection == {"C4KC-KiTS": 20, "Pancreas-CT": 20}
    assert len(p.saros.case_ids) == 40 and len(p.totalseg.case_ids) == 89
    assert c.models == ["comp2comp"] and c.totalseg.case_ids == []
    assert "training" in (c.totalseg.not_used_reason or "")
    assert c.saros.selection.from_scope == "primary"
    assert c.saros.selection.per_collection == {"C4KC-KiTS": 10, "Pancreas-CT": 10}
    assert set(c.saros.case_ids) <= set(p.saros.case_ids) and len(c.saros.case_ids) == 20
    assert c.comp2comp_sanity_dir == "comp2comp-sanity"


@pytest.mark.skipif(
    not (REPO / "config" / "paths.local.yaml").exists(), reason="needs real SAROS/TotalSeg CSVs"
)
def test_repo_scope_lists_rederive_from_real_data() -> None:
    """Real data: the committed lists are exactly the seeded selection / the test split."""
    cfg = REPO / "config"
    paths = load_paths(cfg)
    ds = paths["datasets"]
    if not resolve_data_path(paths, ds["saros"]["info_csv"]).is_file():
        pytest.skip("SAROS CSV not present")
    with resolve_data_path(paths, ds["saros"]["info_csv"]).open(newline="") as fh:
        info = list(csv.DictReader(fh))
    lic = yaml.safe_load((cfg / "saros_collection_licences.yaml").read_text())
    for name in ("primary", "comparator"):
        sc = load_scope(cfg, name)
        sel = cli._scope_saros_selection(sc, info, lic, cfg)  # raises on any mismatch
        assert len(sel.rows) == len(sc.saros.case_ids)  # type: ignore[union-attr]
    meta = mf.read_totalseg_meta(resolve_data_path(paths, ds["totalseg"]["meta_csv"]))
    test_ids = sorted(m["image_id"] for m in meta if m["split"] == "test")
    assert sorted(load_scope(cfg, "primary").totalseg.case_ids) == test_ids


# --------------------------------------------------------------------------- CLI, scoped


class ReusableAdapter(WideL3Adapter):
    """Counts inference calls; hands over finished outputs like the TotalSeg adapter."""

    calls = 0

    def predict(self, ct: Path, out_dir: Path) -> dict[str, Path]:
        ReusableAdapter.calls += 1
        out = super().predict(ct, out_dir)
        (out_dir / "done").write_text("x")
        return out

    def finished_masks(self, ct: Path, out_dir: Path) -> dict[str, Path] | None:
        if not (out_dir / "done").is_file():
            return None
        return {p.name.removesuffix(".nii.gz"): p for p in out_dir.glob("*.nii.gz")}


def _write_scopes(e: dict[str, Any]) -> None:
    rows = list(csv.DictReader(e["manifest"].open()))
    saros = [r["case_id"] for r in rows if r["dataset"] == "saros"]
    ts = [r["case_id"] for r in rows if r["dataset"] == "totalseg"]
    (e["cfg"] / "scopes").mkdir()
    primary = _scope_dict(
        saros={"selection": {"seed": 7, "per_collection": {"Pancreas-CT": len(saros)}},
               "case_ids": saros},
        totalseg={"case_ids": ts},
    )  # fmt: skip
    (e["cfg"] / "scopes" / "primary.yaml").write_text(yaml.safe_dump(primary))
    comparator = _scope_dict(
        scope="comparator",
        models=["comp2comp"],
        reuses_predictions={},
        saros=None,
        totalseg={"case_ids": [], "not_used_reason": "training overlap"},
        comp2comp_sanity_dir="comp2comp-sanity",
    )
    (e["cfg"] / "scopes" / "comparator.yaml").write_text(yaml.safe_dump(comparator))
    sanity = e["runs"] / "comp2comp-sanity"
    sanity.mkdir(parents=True)
    (sanity / "s0004_overlay.png").write_bytes(b"\x89PNG fake")


def _declare_and_lock(e: dict[str, Any], run: str) -> None:
    r = _cli_no_runs(e, "gate", "declare", "--run-id", run, "--actor", "nina", "--scope", "primary")
    assert r.exit_code == 0, r.output
    sc = load_scope(e["cfg"], "primary")
    L.append(
        e["ledger"],
        event="manifest_locked",
        actor="nina",
        run_id=run,
        data_manifest_sha256=sha256_file(e["manifest"]),
        payload={
            "manifest_path": str(e["manifest"]),
            "scope": cli._scope_payload(sc, sha256_file(e["cfg"] / "scopes" / "primary.yaml")),
        },
    )


def _cli_no_runs(e: dict[str, Any], *args: str) -> Any:
    opts = ["--config-dir", str(e["cfg"]), "--ledger", str(e["ledger"])]
    return runner.invoke(cli.app, [*args, *opts])


@pytest.fixture
def scoped(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:  # noqa: F811
    monkeypatch.setitem(cli.ADAPTER_FACTORIES, "totalseg", lambda _c: ReusableAdapter())
    ReusableAdapter.calls = 0
    _write_scopes(env)
    return env


def _run_totalseg(e: dict[str, Any]) -> None:
    _declare_and_lock(e, "p-ts")
    for step in (["qc", "--run", "p-ts"], ["predict", "--run", "p-ts", "--model", "totalseg"]):
        r = _cli(e, *step)
        assert r.exit_code == 0, r.output


def test_scope_recorded_in_declaration(scoped: dict[str, Any]) -> None:
    _declare_and_lock(scoped, "p-ts")
    d = L.latest_event(L.read_entries(scoped["ledger"]), "p-ts", "thresholds_declared")
    assert d is not None
    assert d["payload"]["files"]["scopes/primary.yaml"] == sha256_file(
        scoped["cfg"] / "scopes" / "primary.yaml"
    )
    assert d["payload"]["scope"]["name"] == "primary"
    assert d["payload"]["scope"]["models"] == ["totalseg", "degraded"]


def test_degraded_reuses_totalseg_without_inference(scoped: dict[str, Any]) -> None:
    _run_totalseg(scoped)
    n_cases = ReusableAdapter.calls
    assert n_cases > 0
    _declare_and_lock(scoped, "p-deg")
    assert _cli(scoped, "qc", "--run", "p-deg").exit_code == 0

    r = _cli(scoped, "predict", "--run", "p-deg", "--model", "degraded")
    assert r.exit_code == 2 and "--reuse-predictions-from" in r.output
    r = _cli(scoped, "predict", "--run", "p-deg", "--model", "degraded",
             "--reuse-predictions-from", "nope")  # fmt: skip
    assert r.exit_code == 2 and "no run_completed" in r.output

    r = _cli(scoped, "predict", "--run", "p-deg", "--model", "degraded",
             "--reuse-predictions-from", "p-ts")  # fmt: skip
    assert r.exit_code == 0, r.output
    assert ReusableAdapter.calls == n_cases  # no inference by the degraded run
    started = L.latest_event(L.read_entries(scoped["ledger"]), "p-deg", "run_started")
    assert started is not None
    assert started["payload"]["reuses_predictions_of"]["run"] == "p-ts"
    assert started["payload"]["scope"]["name"] == "primary"
    assert not list((scoped["runs"] / "p-deg").rglob("inner"))

    assert _cli(scoped, "evaluate", "--run", "p-deg").exit_code == 0
    r = _cli(scoped, "gate", "check", "--run", "p-deg")
    assert r.exit_code == 3 and "NOT_RELEASABLE" in r.output and "scope=primary" in r.output
    gate = L.latest_event(L.read_entries(scoped["ledger"]), "p-deg", "gate_evaluated")
    assert gate is not None and gate["payload"]["scope"]["name"] == "primary"


def test_model_outside_scope_refused(scoped: dict[str, Any]) -> None:
    _declare_and_lock(scoped, "p-x")
    assert _cli(scoped, "qc", "--run", "p-x").exit_code == 0
    r = _cli(scoped, "predict", "--run", "p-x", "--model", "comp2comp")
    assert r.exit_code == 2 and "not in scope primary" in r.output


def test_scope_device_must_be_settable(scoped: dict[str, Any]) -> None:
    f = scoped["cfg"] / "scopes" / "primary.yaml"
    d = yaml.safe_load(f.read_text())
    d["device"] = {"totalseg": "mps"}
    f.write_text(yaml.safe_dump(d))
    _declare_and_lock(scoped, "p-dev")
    assert _cli(scoped, "qc", "--run", "p-dev").exit_code == 0
    r = _cli(scoped, "predict", "--run", "p-dev", "--model", "totalseg")
    assert r.exit_code == 2 and "declares a device" in r.output


def test_scope_file_edit_after_run_blocks(scoped: dict[str, Any]) -> None:
    _run_totalseg(scoped)
    assert _cli(scoped, "evaluate", "--run", "p-ts").exit_code == 0
    f = scoped["cfg"] / "scopes" / "primary.yaml"
    f.write_text(f.read_text() + "\n# edited\n")
    r = _cli(scoped, "gate", "check", "--run", "p-ts")
    assert r.exit_code == 3 and "BLOCKED" in r.output
    assert "config/scopes/primary.yaml changed since thresholds_declared" in r.output


def test_report_shows_scope_and_comparator_not_yet_run(scoped: dict[str, Any]) -> None:
    _run_totalseg(scoped)
    assert _cli(scoped, "evaluate", "--run", "p-ts").exit_code == 0
    _cli(scoped, "gate", "check", "--run", "p-ts")
    r = _cli(scoped, "report", "--run", "p-ts")
    assert r.exit_code == 0, r.output
    html = (scoped["runs"] / "p-ts" / "report.html").read_text()
    assert "Declaration scope" in html and "<strong>primary</strong>" in html
    assert "comparator: declared separately, not yet run" in html
    assert "Comp2Comp sanity check (not evidence)" in html and "s0004" in html


def test_scope_status_lines() -> None:
    entries = [
        {"seq": 1, "run_id": "c1", "event": "thresholds_declared",
         "payload": {"scope": {"name": "comparator"}}},
    ]  # fmt: skip
    assert scope_status_line("comparator", []) == "comparator: declared separately, not yet run"
    line = scope_status_line("comparator", scope_runs(entries, "comparator"))
    assert line == "comparator: declared separately (c1 (seq 1)), not yet run"
    entries += [
        {"seq": 2, "run_id": "c1", "event": "run_completed", "payload": {}},
        {"seq": 3, "run_id": "c1", "event": "gate_evaluated",
         "payload": {"verdict": "NOT_RELEASABLE"}},
    ]  # fmt: skip
    assert scope_status_line("comparator", scope_runs(entries, "comparator")) == (
        "comparator: c1: NOT_RELEASABLE"
    )


# --------------------------------------------------------------------------- manifest build


@pytest.fixture
def mcfg(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    with (data / "info.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(_info()[0]))
        w.writeheader()
        w.writerows(_info())
    cfg = tmp_path / "config"
    (cfg / "scopes").mkdir(parents=True)
    (cfg / "saros_collection_licences.yaml").write_text(yaml.safe_dump(LICENCES))
    (cfg / "label_map.yaml").write_bytes((REPO / "config" / "label_map.yaml").read_bytes())
    (cfg / "paths.yaml").write_text(
        yaml.safe_dump(
            {
                "data_root": str(data),
                "datasets": {
                    "saros": {
                        "info_csv": "info.csv",
                        "segmentations": "segs",
                        "native_nifti": "native",
                    },
                    "totalseg": {"root": "ts", "meta_csv": "ts/meta.csv"},
                },
            }
        )
    )
    sel = mf.select_saros_stratified(_info(), LICENCES, per_collection={"A-coll": 3}, seed=5)
    sc = _scope_dict(
        models=["totalseg"],
        reuses_predictions={},
        saros={"selection": {"seed": 5, "per_collection": {"A-coll": 3}},
               "case_ids": [r["id"] for r in sel.rows]},
        totalseg={"case_ids": [], "not_used_reason": "test"},
    )  # fmt: skip
    (cfg / "scopes" / "primary.yaml").write_text(yaml.safe_dump(sc))
    return cfg


def _build(cfg: Path, tmp_path: Path, *extra: str) -> Any:
    return runner.invoke(
        cli.app,
        ["manifest", "build", "--run", "r1", "--config-dir", str(cfg),
         "--ledger", str(tmp_path / "l.jsonl"), "--out", str(tmp_path / "m.csv"), *extra],
    )  # fmt: skip


def test_manifest_build_refuses_hand_edited_scope_list(mcfg: Path, tmp_path: Path) -> None:
    f = mcfg / "scopes" / "primary.yaml"
    d = yaml.safe_load(f.read_text())
    eligible = [
        r["id"] for r in _info() if r["tcia_collection"] == "A-coll" and int(r["id"][-2:]) % 6
    ]
    d["saros"]["case_ids"][0] = next(c for c in eligible if c not in d["saros"]["case_ids"])
    f.write_text(yaml.safe_dump(d))
    r = _build(mcfg, tmp_path, "--scope", "primary")
    assert r.exit_code == 2 and "not the seeded selection" in r.output
    assert not (tmp_path / "l.jsonl").exists()  # nothing locked


def test_manifest_build_scope_refuses_missing_downloads(mcfg: Path, tmp_path: Path) -> None:
    native = tmp_path / "data" / "native"
    native.mkdir()
    (native / mf.NATIVE_INDEX).write_text("case_id,status,reason,image,sha256\n")
    r = _build(mcfg, tmp_path, "--scope", "primary")
    assert r.exit_code == 2 and "no converted CT yet" in r.output
    assert not (tmp_path / "l.jsonl").exists()


def test_manifest_build_scope_excludes_dataset_flags(mcfg: Path, tmp_path: Path) -> None:
    r = _build(mcfg, tmp_path, "--scope", "primary", "--dataset", "saros")
    assert r.exit_code == 2 and "--scope fixes" in r.output


def test_totalseg_case_ids_must_be_test_split(tmp_path: Path) -> None:
    meta = [{"image_id": "s1", "split": "test"}, {"image_id": "s2", "split": "train"}]
    with pytest.raises(mf.LeakageError, match="s2"):
        mf.build_totalseg_manifest("ts", meta, resolve=lambda p: tmp_path / p, case_ids=["s2"])


# --------------------------------------------------------------------------- trimmed .tcia


def _load_script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_trimmed_tcia_keeps_header_and_only_listed_series() -> None:
    m = _load_script("make_tcia_manifest")
    src = "downloadServerUrl=x\nmanifestVersion=3.0\nListOfSeriesToDownload=\n1.1\n1.2\n1.3\n"
    out = m.trimmed_manifest(src, ["1.3", "1.1"])
    assert out == "downloadServerUrl=x\nmanifestVersion=3.0\nListOfSeriesToDownload=\n1.3\n1.1\n"
    with pytest.raises(ValueError, match="not in the source"):
        m.trimmed_manifest(src, ["9.9"])


# --------------------------------------------------------------------------- rejected at conversion


def _native_index(mcfg: Path, tmp_path: Path, skip: str | None, failed: str | None) -> None:
    """Converted CTs + index for the scope's cases; `failed` downloaded but not convertible,
    `skip` absent from the index (not downloaded)."""
    ids = load_scope(mcfg, "primary").saros.case_ids  # type: ignore[union-attr]
    native = tmp_path / "data" / "native"
    native.mkdir(exist_ok=True)
    fields = ["case_id", "status", "reason", "image", "sha256"]
    with (native / mf.NATIVE_INDEX).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for c in ids:
            if c == skip:
                continue
            if c == failed:
                reason = "non-uniform slice spacing (41 slices; spacing 4.16..5.0 mm)"
                w.writerow({"case_id": c, "status": "failed", "reason": reason})
                continue
            (native / f"{c}.nii.gz").write_bytes(c.encode())
            w.writerow(
                {"case_id": c, "status": "ok", "reason": "", "image": f"{c}.nii.gz",
                 "sha256": sha256_file(native / f"{c}.nii.gz")}
            )  # fmt: skip


def test_conversion_failure_locked_as_exclusion_not_download_refused(
    mcfg: Path, tmp_path: Path
) -> None:
    ids = load_scope(mcfg, "primary").saros.case_ids  # type: ignore[union-attr]
    _native_index(mcfg, tmp_path, skip=ids[1], failed=ids[0])
    r = _build(mcfg, tmp_path, "--scope", "primary")
    assert r.exit_code == 2 and "no converted CT yet" in r.output and ids[1] in r.output

    _native_index(mcfg, tmp_path, skip=None, failed=ids[0])
    r = _build(mcfg, tmp_path, "--scope", "primary")
    assert r.exit_code == 0, r.output
    assert "selected but rejected (counted as excluded)" in r.output
    locked = L.latest_event(L.read_entries(tmp_path / "l.jsonl"), "r1", "manifest_locked")
    assert locked is not None
    assert locked["payload"]["excluded_after_selection"] == [
        {
            "dataset": "saros",
            "case_id": ids[0],
            "source_collection": "A-coll",
            "reason": "conversion: non-uniform slice spacing (41 slices; spacing 4.16..5.0 mm)",
        }
    ]
    manifest_ids = {row["case_id"] for row in csv.DictReader((tmp_path / "m.csv").open())}
    assert manifest_ids == set(ids[1:])  # rule 3: no row without a path and hash


REJECT = {
    "dataset": "saros",
    "case_id": "case_187",
    "source_collection": "C4KC-KiTS",
    "reason": "conversion: non-uniform slice spacing (41 slices; spacing 4.16..5.0 mm)",
}


def test_rejected_case_counted_in_denominators_and_report(
    scoped: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    real_append = L.append

    def append(path: Path, **kw: Any) -> Any:  # add the rejection to manifest_locked
        if kw.get("event") == "manifest_locked":
            kw["payload"] = {**kw["payload"], "excluded_after_selection": [REJECT]}
        return real_append(path, **kw)

    monkeypatch.setattr(L, "append", append)
    _run_totalseg(scoped)
    monkeypatch.setattr(L, "append", real_append)
    n_saros = sum(r["dataset"] == "saros" for r in csv.DictReader(scoped["manifest"].open()))

    import pandas as pd

    qc = pd.read_parquet(scoped["runs"] / "p-ts" / "qc.parquet")
    row = qc[qc["case_id"] == "case_187"].iloc[0]
    assert row["route"] == "exclude" and row["flag"] == "rejected_at_conversion"
    readout = pd.read_parquet(scoped["runs"] / "p-ts" / "readout.parquet")
    assert readout.set_index("case_id").loc["case_187", "status"] == "rejected_at_conversion"

    assert _cli(scoped, "evaluate", "--run", "p-ts").exit_code == 0
    m = pd.read_parquet(scoped["runs"] / "p-ts" / "metrics.parquet")
    excl = m[m["metric"] == "excluded_fraction"].iloc[0]
    assert excl["n_cases"] == n_saros + 1  # all-scans denominator includes case_187
    assert excl["n_values"] >= 1  # ... and the R5 numerator does too
    _cli(scoped, "gate", "check", "--run", "p-ts")
    assert _cli(scoped, "report", "--run", "p-ts").exit_code == 0
    html = (scoped["runs"] / "p-ts" / "report.html").read_text()
    assert "saros/case_187" in html and "non-uniform slice spacing" in html


# --------------------------------------------------------------------------- QC on the L3 window


@pytest.fixture
def l3scoped(scoped: dict[str, Any]) -> dict[str, Any]:
    """Scope routes on the totalseg L3 window; case_000 has metal on L3 slices 21-22 only,
    inside the TotalSeg L3 (8..22) but outside the provisional window (9..20)."""
    import SimpleITK as sitk

    f = scoped["cfg"] / "scopes" / "primary.yaml"
    d = yaml.safe_load(f.read_text())
    d["qc_l3_window"] = {"scope": "primary", "model": "totalseg"}
    f.write_text(yaml.safe_dump(d))
    path = next(
        resolve
        for r in csv.DictReader(scoped["manifest"].open())
        if r["case_id"] == "case_000"
        for resolve in [scoped["cfg"].parent / "data" / r["image_path"]]
    )
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img)  # z, y, x
    # file is LPS (SimpleITK default); QC loads RAS, so x and y flip: y 95..97 here is just
    # anterior of the posterior torso edge in RAS, inside the spine box
    arr[21:23, 95:98, 62:65] = 3000  # 9 voxels x 2 slices x 5 mm^3 = 90 mm^3: soft
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(img)
    sitk.WriteImage(out, str(path))
    return scoped


def _routes(e: dict[str, Any], run: str) -> dict[str, str]:
    import pandas as pd

    c = pd.read_parquet(e["runs"] / run / "metrics_cases.parquet")
    return dict(zip(c["case_id"], c["route"], strict=True))


def test_same_l3_window_routes_every_model_alike(l3scoped: dict[str, Any]) -> None:
    import pandas as pd

    e = l3scoped
    _run_totalseg(e)
    r = _cli(e, "evaluate", "--run", "p-ts")
    assert r.exit_code == 1 and "--l3-from-run" in r.output  # refuses without L3-window QC
    r = _cli(e, "qc", "--run", "p-ts", "--l3-from-run", "p-ts")
    assert r.exit_code == 0, r.output
    assert _cli(e, "evaluate", "--run", "p-ts").exit_code == 0

    _declare_and_lock(e, "p-deg")
    assert _cli(e, "qc", "--run", "p-deg").exit_code == 0
    r = _cli(e, "qc", "--run", "p-deg", "--l3-from-run", "p-deg")
    assert r.exit_code == 2  # not a totalseg run of the primary scope
    r = _cli(e, "qc", "--run", "p-deg", "--l3-from-run", "p-ts")
    assert r.exit_code == 0, r.output
    r = _cli(e, "predict", "--run", "p-deg", "--model", "degraded",
             "--reuse-predictions-from", "p-ts")  # fmt: skip
    assert r.exit_code == 0, r.output
    assert _cli(e, "evaluate", "--run", "p-deg").exit_code == 0

    qc = pd.read_parquet(e["runs"] / "p-ts" / "qc_l3window.parquet")
    c0 = qc[qc["case_id"] == "case_000"]
    assert set(c0[c0["l3_source"] == "provisional"]["route"]) == {"retain"}
    assert set(c0[c0["l3_source"] == "model"]["route"]) == {"review"}
    model_rows = c0[c0["l3_source"] == "model"]
    assert (model_rows["l3_lo"].iloc[0], model_rows["l3_hi"].iloc[0]) == (8, 22)

    assert _routes(e, "p-ts")["case_000"] == "review"  # metrics use the L3-window result
    assert _routes(e, "p-ts") == _routes(e, "p-deg")  # same retained set for every model

    entry = L.latest_event(L.read_entries(e["ledger"]), "p-deg", "qc_completed")
    assert entry is not None and entry["payload"]["l3_source"] == "model"
    w = entry["payload"]["l3_window"]
    assert (w["from_run"], w["model_choice"], w["scope"]) == ("p-ts", "totalseg", "primary")
    assert "vertebral-body" in w["basis"]


def test_report_states_window_and_q3_count(l3scoped: dict[str, Any]) -> None:
    e = l3scoped
    _run_totalseg(e)
    assert _cli(e, "qc", "--run", "p-ts", "--l3-from-run", "p-ts").exit_code == 0
    assert _cli(e, "evaluate", "--run", "p-ts").exit_code == 0
    _cli(e, "gate", "check", "--run", "p-ts")
    assert _cli(e, "report", "--run", "p-ts").exit_code == 0
    html = (e["runs"] / "p-ts" / "report.html").read_text()
    assert "TotalSegmentator L3 window" in html and "from run <code>p-ts</code>" in html
    assert "decided on the TotalSegmentator L3 window" in html  # case_000 in the gallery
    # case_000's 90 mm^3 is soft on the L3 window; the provisional window misses it
    assert "Q3 fired on 1 of" in html and "(1 soft, 0 hard)" in html
    assert "on the provisional window it fired on 0 of" in html


# --------------------------------------------------------------------------- Q5 phase + L3 readout


class NoL3Adapter(ReusableAdapter):
    """ReusableAdapter that finds no L3 in images named *nol3* (TotalSegmentator missed L3)."""

    def predict(self, ct: Path, out_dir: Path) -> dict[str, Path]:
        import numpy as np
        import SimpleITK as sitk

        out = super().predict(ct, out_dir)
        if "nol3" in ct.name:
            img = sitk.ReadImage(str(out["vertebrae_L3"]))
            empty = sitk.GetImageFromArray(np.zeros_like(sitk.GetArrayFromImage(img)))
            empty.CopyInformation(img)
            sitk.WriteImage(empty, str(out["vertebrae_L3"]))
        return out


ESTIMATES = {  # image file -> what the fake totalseg_get_phase says
    "s0.nii.gz": ("arterial_late", 1.0, None),
    "s1.nii.gz": ("native", 1.0, None),  # never asked: case_001 has phase metadata
    "s2.nii.gz": ("portal_venous", 0.7, None),
    "s3_nol3.nii.gz": (None, None, "scan contains brain (9000 mm^3): task 776 not installed"),
}
ESTIMATOR_INFO = {
    "available": True,
    "name": "totalseg_get_phase",
    "totalsegmentator": "2.18.0",
    "xgboost": "3.2.0",
    "task_id": 297,
    "weights_sha256": "e" * 64,
    "classifier_sha256": "f" * 64,
    "device": "mps",
}


@pytest.fixture
def phasescoped(
    env: dict[str, Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Primary scope routed on the totalseg L3 window, with a fake phase estimator.

    case_000: no metadata; arm beside the torso on slices 21-22 only (inside the TotalSeg L3
    8..22, outside the provisional window 9..20). case_001: phase from metadata. case_003:
    TotalSegmentator finds no L3 there (provisional fallback) and the estimator has no estimate.
    """
    import pandas as pd
    import SimpleITK as sitk

    from ctgate.qc.flags import PhaseEstimate

    data = env["cfg"].parent / "data"
    img_path = data / "imgs" / "s0.nii.gz"
    img = sitk.ReadImage(str(img_path))
    arr = sitk.GetArrayFromImage(img)  # z, y, x
    arr[21:23, 58:71, 4:17] = 40  # 13 x 13 mm muscle-HU blob, lateral, not touching the torso
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(img)
    sitk.WriteImage(out, str(img_path))
    (data / "imgs" / "s3.nii.gz").rename(data / "imgs" / "s3_nol3.nii.gz")
    m = pd.read_csv(env["manifest"], dtype=str, keep_default_na=False)
    m.loc[m["case_id"] == "case_003", "image_path"] = "imgs/s3_nol3.nii.gz"
    m["contrast_phase"] = ""
    m.loc[m["case_id"] == "case_001", "contrast_phase"] = "portal_venous"
    m.to_csv(env["manifest"], index=False)

    calls: list[str] = []

    def fake(ct: Path) -> PhaseEstimate:
        calls.append(ct.name)
        phase, prob, unavailable = ESTIMATES.get(ct.name, ("native", 1.0, None))
        return PhaseEstimate(phase, prob, {"pi_time_s": 42.0}, unavailable)

    monkeypatch.setattr(cli, "_phase_estimator", lambda _c, _s: (fake, "", ESTIMATOR_INFO))
    monkeypatch.setitem(cli.ADAPTER_FACTORIES, "totalseg", lambda _c: NoL3Adapter())
    ReusableAdapter.calls = 0
    _write_scopes(env)
    f = env["cfg"] / "scopes" / "primary.yaml"
    d = yaml.safe_load(f.read_text())
    d["qc_l3_window"] = {"scope": "primary", "model": "totalseg"}
    f.write_text(yaml.safe_dump(d))
    return {**env, "calls": calls}


def test_phase_estimated_without_metadata_and_r4_builds_phase_subgroup(
    phasescoped: dict[str, Any],
) -> None:
    import json

    import pandas as pd

    e = phasescoped
    _run_totalseg(e)
    n_cases = len(list(csv.DictReader(e["manifest"].open())))
    assert len(e["calls"]) == n_cases - 1  # every case but the one with metadata
    assert "s1.nii.gz" not in e["calls"]
    assert _cli(e, "qc", "--run", "p-ts", "--l3-from-run", "p-ts").exit_code == 0
    assert len(e["calls"]) == n_cases - 1  # the L3-window QC reuses the provisional phase

    qc = pd.read_parquet(e["runs"] / "p-ts" / "qc_l3window.parquet")
    q5 = qc[qc["flag"] == "Q5_contrast_phase"].set_index(["l3_source", "case_id"])
    ev0 = json.loads(q5.loc[("provisional", "case_000"), "evidence_json"])
    assert q5.loc[("provisional", "case_000"), "value_str"] == "arterial"
    assert (ev0["estimator_phase"], ev0["probability"]) == ("arterial_late", 1.0)
    assert q5.loc[("provisional", "case_001"), "value_str"] == "portal_venous"
    assert json.loads(q5.loc[("provisional", "case_001"), "evidence_json"])["source"] == "metadata"
    ev3 = json.loads(q5.loc[("provisional", "case_003"), "evidence_json"])
    assert q5.loc[("provisional", "case_003"), "value_str"] == "unknown"
    assert "contains brain" in " ".join(ev3["tried"])
    ev_l3 = json.loads(q5.loc[("model", "case_000"), "evidence_json"])
    assert ev_l3["probability"] == 1.0 and "provisional qc_completed" in ev_l3["reused_from"]

    entries = L.read_entries(e["ledger"])
    prov = next(x for x in entries if x["event"] == "qc_completed" and x["run_id"] == "p-ts")
    assert prov["payload"]["phase_estimator"]["weights_sha256"] == "e" * 64
    assert prov["payload"]["contrast_phase"]["sources"]["metadata"] == 1

    assert _cli(e, "evaluate", "--run", "p-ts").exit_code == 0
    m = pd.read_parquet(e["runs"] / "p-ts" / "metrics.parquet")
    ph = m[m["subgroup_var"] == "contrast_phase"]
    assert set(ph["subgroup_level"]) >= {"arterial", "portal_venous"}  # a real phase subgroup
    assert set(ph["evidence"]) == {"INSUFFICIENT_EVIDENCE"}  # n < 10 everywhere, never PASS
    _cli(e, "gate", "check", "--run", "p-ts")
    gate = L.latest_event(L.read_entries(e["ledger"]), "p-ts", "gate_evaluated")
    assert gate is not None
    r4 = next(r for r in gate["payload"]["results"] if r["id"] == "R4")
    assert r4["status"] != "PASS"

    assert _cli(e, "report", "--run", "p-ts").exit_code == 0
    html = (e["runs"] / "p-ts" / "report.html").read_text()
    assert "Phase is not ground truth" in html and "model estimate" in html
    assert "Source collection (all SAROS scans" in html  # phase x collection cross-table
    assert "Pancreas-CT: 2 of 4 estimated portal_venous" in html and "do not agree" in html
    assert "arterial_late" in html  # the estimator's own label, per case


def test_readout_restriction_from_l3_window_for_every_model(phasescoped: dict[str, Any]) -> None:
    import pandas as pd

    e = phasescoped
    _run_totalseg(e)
    n_inference = ReusableAdapter.calls
    assert _cli(e, "qc", "--run", "p-ts", "--l3-from-run", "p-ts").exit_code == 0
    r = _cli(e, "evaluate", "--run", "p-ts")
    assert r.exit_code == 0, r.output
    assert "recomputed from finished masks (no inference): ['saros/case_000']" in r.output
    assert "provisional Q2: ['saros/case_003']" in r.output  # fallback is logged

    _declare_and_lock(e, "p-deg")
    for step in (
        ["qc", "--run", "p-deg"],
        ["qc", "--run", "p-deg", "--l3-from-run", "p-ts"],
        ["predict", "--run", "p-deg", "--model", "degraded", "--reuse-predictions-from", "p-ts"],
        ["evaluate", "--run", "p-deg"],
    ):
        r = _cli(e, *step)
        assert r.exit_code == 0, r.output
    assert ReusableAdapter.calls == n_inference  # post-processing only, no new inference

    for run in ("p-ts", "p-deg"):
        before = pd.read_parquet(e["runs"] / run / "readout.parquet").set_index("case_id")
        after = pd.read_parquet(e["runs"] / run / "readout_l3window.parquet").set_index("case_id")
        # Q2 fired only on the L3 window: provisional readout unrestricted, final restricted
        assert not before.loc["case_000", "torso_restricted"]
        assert after.loc["case_000", "torso_restricted"]
        assert after.loc["case_000", "torso_restricted_at_predict"] == False  # noqa: E712
        assert after.loc["case_000", "torso_restriction_window"] == "l3_window"
        if run == "p-ts":  # the arm is inside this model's L3 slab (8..22): SMA drops
            assert after.loc["case_000", "sma_mean_cm2"] < before.loc["case_000", "sma_mean_cm2"]
        assert after.loc["case_003", "torso_restriction_window"] == "provisional_fallback"
        for c in ("case_001", "case_002"):  # unchanged restriction: same values
            assert after.loc[c, "sma_mean_cm2"] == before.loc[c, "sma_mean_cm2"]
    # identical restriction rule for both models (the degraded L3 10..20 misses the arm, so its
    # SMA is unchanged, but the restriction is the same)
    ts = pd.read_parquet(e["runs"] / "p-ts" / "readout_l3window.parquet")
    deg = pd.read_parquet(e["runs"] / "p-deg" / "readout_l3window.parquet")
    cols = ["case_id", "torso_restriction_window"]
    assert ts[cols].equals(deg[cols])
    ok = ts["status"].isin(["ok", "l3_fragmented"]) & deg["status"].isin(["ok", "l3_fragmented"])
    assert ts.loc[ok, "torso_restricted"].tolist() == deg.loc[ok, "torso_restricted"].tolist()

    _cli(e, "gate", "check", "--run", "p-ts")
    gate = L.latest_event(L.read_entries(e["ledger"]), "p-ts", "gate_evaluated")
    assert gate is not None and gate["payload"]["readout_l3window_sha256"] == sha256_file(
        e["runs"] / "p-ts" / "readout_l3window.parquet"
    )
    assert _cli(e, "report", "--run", "p-ts").exit_code == 0
    html = (e["runs"] / "p-ts" / "report.html").read_text()
    assert "uses the same L3-window result for every model" in html
    assert "predict-time (provisional) restriction for: saros/case_000" in html
    assert "provisional fallback (no TotalSegmentator L3) for saros/case_003" in html


# --------------------------------------------------------------------------- --declare-only


def test_declare_only_then_resume_without_redeclaring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--declare-only locks and declares every run of the scope, then stops before QC and
    inference; the normal run with the same --tag resumes there and declares nothing again."""
    m = _load_script("run_full_evaluation")
    ledger = tmp_path / "ledger" / "ledger.jsonl"
    calls: list[tuple[str, ...]] = []

    def fake_ctgate(*args: str) -> int:
        calls.append(args)
        run = args[args.index("--run") + 1] if "--run" in args else args[args.index("--run-id") + 1]
        if args[:2] == ("manifest", "build"):
            L.append(ledger, event="manifest_locked", actor="nina", run_id=run,
                     data_manifest_sha256="b" * 64)  # fmt: skip
        elif args[:2] == ("gate", "declare"):
            L.append(ledger, event="thresholds_declared", actor="nina", run_id=run,
                     thresholds_sha256="a" * 64)  # fmt: skip
        return 0

    monkeypatch.setattr(m, "ctgate", fake_ctgate)
    monkeypatch.setattr(m, "preflight", lambda _sc, _c: [])
    monkeypatch.setattr(m, "estimate", lambda *_a: "estimate")
    monkeypatch.chdir(tmp_path)
    base = ["run_full_evaluation.py", "--scope", "primary", "--tag", "t1", "--actor", "nina",
            "--config-dir", str(REPO / "config"), "--ledger", str(ledger),
            "--runs-dir", str(tmp_path / "runs")]  # fmt: skip

    monkeypatch.setattr("sys.argv", [*base, "--declare-only"])
    assert m.main() == 0
    assert [c[:2] for c in calls] == [("manifest", "build"), ("gate", "declare")] * 2
    entries = L.read_entries(ledger)
    assert {(e["run_id"], e["event"]) for e in entries} == {
        (f"primary-t1-{model}", ev)
        for model in ("totalseg", "degraded")
        for ev in ("manifest_locked", "thresholds_declared")
    }
    assert not (tmp_path / "runs").exists()  # nothing beyond the declarations

    calls.clear()
    monkeypatch.setattr("sys.argv", base)
    m.main()
    assert calls and not any(c[:2] in {("manifest", "build"), ("gate", "declare")} for c in calls)
    assert calls[0][:3] == ("qc", "--run", "primary-t1-totalseg")
    assert len(L.read_entries(ledger)) == len(entries)  # not re-declared


def test_declaration_files_are_committable() -> None:
    """The ledger and the locked manifest are the audit trail: never gitignored."""
    import shutil
    import subprocess

    if shutil.which("git") is None or not (REPO / ".git").exists():
        pytest.skip("not a git checkout")
    paths = ["ledger/ledger.jsonl", "manifests/primary-2026-11-30.csv"]
    res = subprocess.run(
        ["git", "check-ignore", *paths], cwd=REPO, capture_output=True, text=True, check=False
    )
    assert res.stdout.strip() == "", f"gitignored: {res.stdout}"
    for ignored in ("ledger/ledger.jsonl.lock", "runs/x/readout.parquet", "ledger/demo.jsonl"):
        assert subprocess.run(["git", "check-ignore", "-q", ignored], cwd=REPO).returncode == 0
