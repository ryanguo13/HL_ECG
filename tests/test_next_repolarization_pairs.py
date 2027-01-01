"""Generated outer folds only, with independent scalar accounting for both groups."""

from hashlib import sha256
import json

import numpy as np
import pytest
from scipy.special import expit

from scripts.next_hl import decide, repolarization_pairs as rp


@pytest.fixture
def generated(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "PUBLIC", tmp_path)
    monkeypatch.setattr(decide, "OOF", tmp_path / "outer")
    rng = np.random.default_rng(612)
    labels, folds, cases = [], [], []
    records = {k: [] for k in rp.MODELS}
    for outer, n in enumerate((1, 3, 5, 7, 65)):
        y = np.zeros((2*n+6, 5), int)
        y[:2*n, 1] = y[n:2*n, 2] = y[2*n:2*n+3, 3] = 1
        y[-3:, 0] = y[-2:, 1] = y[-1, 2] = 1
        labels.append(y)
        folds.extend([outer] * len(y))
        # NORM is excluded from MI_only. STTC_MI requires MI on both sides.
        groups = {"MI_only": (1, list(range(n)), list(range(2*n, 2*n+3))),
                  "STTC_MI": (2, [*range(n, 2*n), len(y)-1], [*range(n), len(y)-2])}
        paths = {}
        for k in rp.MODELS:
            raw = rng.integers(-2, 3, y.shape).astype("<f8")
            prob = expit(raw)
            paths[k] = raw
            folder = decide.OOF / k
            folder.mkdir(parents=True, exist_ok=True)
            np.savez(folder / f"{outer}.npz", scores=raw, prob=prob, best=0, inner_auc=np.array([.8]))
            row = dict(fold=outer, scores_sha256=sha256(raw.tobytes()).hexdigest(),
                       probabilities_sha256=sha256(prob.tobytes()).hexdigest(), groups={})
            for name, (c, pos, neg) in groups.items():
                loss = .5 - .5*np.sign(raw[pos, c, None] - raw[neg, c])
                row["groups"][name] = dict(pairs=loss.size, loss=float(loss.sum()))
            records[k].append(row)
        cases.append((groups, paths))
    monkeypatch.setattr(rp, "index", lambda: (np.vstack(labels), np.array(folds)))
    for stage, names in (("trajectory", rp.REFERENCES), ("repolarization", rp.MODELS)):
        path = tmp_path / f"grouped_{stage}.json"
        path.write_text(json.dumps({"folds": {k: records[k] for k in names}}), encoding="utf-8")
    return cases


def test_two_group_half_losses_decisions_and_repair_intersections(generated):
    report = rp.analyze()
    assert set(report["groups"]) == {"MI_only", "STTC_MI"}
    assert '"scores"' not in json.dumps(report, allow_nan=False)
    for group, result in report["groups"].items():
        pairs = 0
        for row, (groups, paths) in zip(result["folds"], generated, strict=True):
            c, pos, neg = groups[group]
            losses = [{k: .5 - .5*np.sign(x[i, c]-x[j, c]) for k, x in paths.items()}
                      for i in pos for j in neg]
            assert row["pairs"] == len(losses)
            pairs += len(losses)
            for name in ("Iwave", "Isort", "Irel", "Iamp"):
                a = row["arms"][name]
                for ref in ("T", "Hloop"):
                    assert a["fixed_vs_" + ref.lower()] == sum(max(d[ref]-d[name], 0) for d in losses)
                    assert a["introduced_vs_" + ref.lower()] == sum(max(d[name]-d[ref], 0) for d in losses)
                kept = sum(max(d["T"] - max(d["Hloop"], d[name]), 0) for d in losses)
                restored = sum(max(d["Hloop"] - max(d["T"], d[name]), 0) for d in losses)
                assert (a["retained_hloop"], a["repaired_hloop_new"]) == (kept, restored)
                truth = np.arange(len(pos+neg)) < len(pos)
                old = (paths["Hloop"][pos+neg, c] > 0) != truth
                new = (paths[name][pos+neg, c] > 0) != truth
                assert (a["wins_vs_hloop"], a["losses_vs_hloop"]) == ((old & ~new).sum(), (new & ~old).sum())
            for name, ref in (("Iwave", "Isort"), ("Irel", "Iwave"), ("Irel", "Iamp")):
                direct = row["direct"][f"{name}_vs_{ref}"]
                assert direct["fixed"] == sum(max(d[ref]-d[name], 0) for d in losses)
                assert direct["introduced"] == sum(max(d[name]-d[ref], 0) for d in losses)
        assert result["total"]["pairs"] == pairs
        total = result["total"]["arms"]
        for k, a in total.items():
            for key, denom in (("retained_hloop", "fixed_vs_t"), ("repaired_hloop_new", "introduced_vs_t")):
                numerator = sum(r["arms"][k][key] for r in result["folds"])
                assert a[key + "_fraction"] == numerator / total["Hloop"][denom]


def test_single_class_folds_do_not_make_cross_fold_pairs_or_invent_fractions():
    rows = []
    x = np.zeros((len(rp.MODELS), 4))
    for i in rp.FOLDS:
        rows.append(rp._fold(np.full(4, i == 0), x, x + .5))
    total = rp._summary(rows)["total"]
    assert total["pairs"] == 0 and total["positive"] == 4 and total["negative"] == 16
    for arm in total["arms"].values():
        assert arm["fn"] == 4 and arm["fp"] == 0
        assert arm["retained_hloop_fraction"] is arm["repaired_hloop_new_fraction"] is None


@pytest.mark.parametrize("name,field", [("Iamp", "prob"), ("Iwave", "scores"), ("C", "scores")])
def test_prediction_changes_outside_target_column_are_rejected(generated, name, field):
    path = decide.OOF / name / "1.npz"
    with np.load(path, allow_pickle=False) as data:
        changed = dict(data)
    changed[field][0, 4] += .01
    np.savez(path, **changed)
    with pytest.raises(ValueError, match=f"Changed predictions for {name}"):
        rp.analyze()


def test_prior_reference_and_both_registered_group_checks(generated, tmp_path):
    path = tmp_path / "grouped_repolarization.json"
    original = path.read_bytes()
    for group in ("MI_only", "STTC_MI"):
        changed = json.loads(original)
        changed["folds"]["Irel"][0]["groups"][group]["loss"] += .5
        path.write_text(json.dumps(changed), encoding="utf-8")
        with pytest.raises(ValueError, match=f"Registered losses differ for Irel, {group}"):
            rp.analyze()
    path.write_bytes(original)
    path = tmp_path / "grouped_trajectory.json"
    changed = json.loads(path.read_bytes())
    changed["folds"]["Hloop"][1]["probabilities_sha256"] = "changed"
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="Changed predictions for Hloop"):
        rp.analyze()
