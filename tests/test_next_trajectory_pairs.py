"""Only generated labels, coverage, aggregate locks and outer predictions."""

from hashlib import sha256
import json

import numpy as np
import pytest
from scipy.special import expit

from scripts.next_hl import decide, order_pairs, trajectory_pairs as tp


@pytest.fixture
def generated(tmp_path, monkeypatch):
    """Five unequal folds, each with >64 positives, ties and ineligible rows."""
    monkeypatch.setattr(tp, "PUBLIC", tmp_path)
    monkeypatch.setattr(order_pairs, "PUBLIC", tmp_path)
    monkeypatch.setattr(decide, "OOF", tmp_path / "outer")
    rng = np.random.default_rng(4283)
    counts = [100, 101, 103, 109, 110]
    labels, folds, coverage, cases = [], [], [], []
    records = {k: [] for k in (*tp.SHARED_FN_MODELS, "G", *tp.ARMS)}
    for outer, count in enumerate(counts):
        pos, neg = count + 4, outer + 5
        y = np.zeros((pos + neg + 3, 5), int)
        y[:pos, 1] = y[pos:-3, 3] = 1
        y[-3, [1, 3]] = y[-2, [0, 1]] = y[-1, 0] = 1
        labels.append(y)
        folds.extend([outer] * len(y))
        design = np.zeros((len(y), 165))
        design[:, :93] = 1.  # the C prefix must never imply G support
        design[::3, 156] = .125  # final G lead pair, irrespective of label
        coverage.append(design)
        paths = {}
        for name in records:
            raw = np.zeros_like(y, dtype="<f8")
            raw[:, 1] = rng.integers(-3, 4, len(y))
            if name in tp.SHARED_FN_MODELS:
                raw[:count, 1] = np.minimum(raw[:count, 1], 0.)
                raw[count:pos, 1] = 0.
                for j, rescuer in enumerate(("T", "A", "C", "E")):
                    if name == rescuer:
                        raw[count+j, 1] = 1.
            p = expit(raw)
            folder = decide.OOF / name
            folder.mkdir(parents=True, exist_ok=True)
            np.savez(folder / f"{outer}.npz", scores=raw, prob=p, best=0, inner_auc=np.array([.5]))
            paths[name] = raw[:, 1]
            diff = raw[:pos, 1, None] - raw[None, pos:-3, 1]
            target = dict(pairs=pos * neg, loss=float((.5 - .5 * np.sign(diff)).sum()))
            records[name].append(dict(fold=outer, scores_sha256=sha256(raw.tobytes()).hexdigest(),
                                      probabilities_sha256=sha256(p.tobytes()).hexdigest(),
                                      groups={"MI_only": target}))
        cases.append((pos, neg, paths))
    monkeypatch.setattr(tp, "index", lambda: (np.vstack(labels), np.array(folds)))
    monkeypatch.setattr(tp.order, "additions", lambda: {"G": np.vstack(coverage)})
    for stage, names in (("first", ("T", "A", "B", "E")), ("second", ("T", "C", "D")),
                         ("order", ("T", "C", "G")), ("trajectory", tp.MODELS)):
        data = {"folds": {k: records[k] for k in names}}
        (tmp_path / f"grouped_{stage}.json").write_text(json.dumps(data), encoding="utf-8")
    locked = dict(folds=[dict(fold=i, events=n) for i, n in enumerate(counts)],
                  all_shared_fn=dict(events=523))
    path = tmp_path / "balanced_neighbors.json"
    path.write_text(json.dumps({"groups": {"MI_only": locked}}), encoding="utf-8")
    return cases


def test_all_seven_paths_match_independent_scalar_intersections(generated):
    report = tp.analyze()
    encoded = json.dumps(report, allow_nan=False)
    assert all(k not in encoded for k in ('"fit_index"', '"scores"', '"prob"', "_joint"))
    total = report["total"]
    assert total["shared_fn"] == 523
    assert total["pairs"] == sum(p*n for p, n, _ in generated)
    for row, (p, n, scores) in zip(report["folds"], generated, strict=True):
        assert row["pairs"] == p*n and row["shared_fn"] == p-4
        losses = []
        for i in range(p):
            for j in range(p, p+n):
                value = {k: .5 - .5*np.sign(scores[k][i] - scores[k][j]) for k in tp.MODELS}
                losses.append((i % 3 == 0, value))
        for name in tp.ARMS:
            arm = row["arms"][name]
            for ref in ("T", "C", "G"):
                assert arm["fixed_vs_" + ref.lower()] == sum(max(v[ref]-v[name], 0) for _, v in losses)
                assert arm["introduced_vs_" + ref.lower()] == sum(max(v[name]-v[ref], 0) for _, v in losses)
            for ref, step in (("T", "C"), ("C", "G")):
                kept = sum(max(v[ref] - max(v[step], v[name]), 0) for _, v in losses)
                base = sum(max(v[ref] - v[step], 0) for _, v in losses)
                field = "retained_" + step.lower()
                assert arm[field] == kept and arm[field + "_fraction"] == kept / base
            assert arm["recovered_shared_fn"] == int((scores[name][:p-4] > 0).sum())
            target = np.arange(p+n) < p
            before = (scores["C"][:p+n] > 0) != target
            after = (scores[name][:p+n] > 0) != target
            assert arm["wins_vs_c"] == (before & ~after).sum()
            assert arm["losses_vs_c"] == (after & ~before).sum()
            for key, supported in (("with_pair", True), ("without_pair", False)):
                cell = row["positive_support"][key]
                part = [v for ok, v in losses if ok == supported]
                assert cell["pairs"] == len(part)
                assert cell["shared_cg"] == sum(min(v["C"], v["G"]) for v in part)
                a = cell["arms"][name]
                assert a["fixed_vs_c"] == sum(max(v["C"] - v[name], 0) for v in part)
                assert a["introduced_vs_c"] == sum(max(v[name] - v["C"], 0) for v in part)
                assert a["fixed_shared_cg"] == sum(max(min(v["C"], v["G"]) - v[name], 0) for v in part)
        for k, ref in (("Hphase", "Hsort"), ("Hloop", "Hphase"), ("Hloop", "Habs")):
            d = row["direct"][f"{k}_vs_{ref}"]
            assert d["fixed"] == sum(max(v[ref]-v[k], 0) for _, v in losses)
            assert d["introduced"] == sum(max(v[k]-v[ref], 0) for _, v in losses)
    for name in tp.ARMS:
        for key, ref, field in (("retained_c", "C", "fixed_vs_t"), ("retained_g", "G", "fixed_vs_c")):
            kept = sum(r["arms"][name][key] for r in report["folds"])
            assert total["arms"][name][key + "_fraction"] == kept / total["arms"][ref][field]


def test_no_cross_fold_pairs_and_empty_repair_denominators():
    rows = []
    for label in (True, False):
        truth = np.full(3, label)
        score = {k: np.zeros(3) for k in tp.MODELS}
        prob = {k: np.full(3, .5) for k in tp.MODELS}
        rows.append(tp._fold(truth, np.ones(3, bool), score, prob, truth))
    total = tp._sum_counts(rows)
    tp._finish(total)
    assert total["pairs"] == total["shared_cg"] == 0
    assert total["positive"] == total["negative"] == 3
    assert all(a["retained_c_fraction"] is None and a["retained_g_fraction"] is None
               for a in total["arms"].values())
    for cell in total["positive_support"].values():
        assert all(a["fixed_shared_cg_fraction"] is None for a in cell["arms"].values())


@pytest.mark.parametrize("name,field", [("Hloop", "scores"), ("Hsort", "prob"), ("A", "prob")])
def test_changed_primary_or_original_cache_fails(generated, name, field):
    path = decide.OOF / name / "1.npz"
    with np.load(path, allow_pickle=False) as data:
        changed = dict(data)
    changed[field][0, 3] += .01  # even outside the MI column
    np.savez(path, **changed)
    with pytest.raises(ValueError, match=f"Changed predictions for {name}"):
        tp.analyze()


def test_reference_drift_changed_fold_counts_and_wrong_registered_loss(generated, tmp_path):
    path = tmp_path / "grouped_trajectory.json"
    original = json.loads(path.read_bytes())
    for k in ("T", "C", "G"):
        changed = json.loads(json.dumps(original))
        changed["folds"][k][2]["probabilities_sha256"] = "drift"
        path.write_text(json.dumps(changed), encoding="utf-8")
        with pytest.raises(ValueError, match="Changed trajectory reference"):
            tp.analyze()
    original["folds"]["Habs"][3]["groups"]["MI_only"]["loss"] += 1
    path.write_text(json.dumps(original), encoding="utf-8")
    with pytest.raises(ValueError, match="Registered MI pairs differ"):
        tp.analyze()
    path = tmp_path / "balanced_neighbors.json"
    data = json.loads(path.read_bytes())
    counts = data["groups"]["MI_only"]["folds"]
    counts[0]["events"] += 1
    counts[1]["events"] -= 1
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Original MI shared miss count"):
        tp.analyze()
