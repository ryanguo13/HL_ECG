"""No experiment inputs. Compare J/K blockwise counts with dense synthetic pairs."""

from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
import pytest
from scipy.special import expit

from scripts.next_hl import constraint_pairs as cp, decide


@pytest.fixture
def generated(tmp_path, monkeypatch):
    monkeypatch.setattr(decide, "OOF", tmp_path)
    rng = np.random.default_rng(654)
    names = cp.REFERENCES + cp.constraint.NAMES + ("Kpruned",)
    folds = {k: [] for k in names}
    batches = []
    for outer, n in enumerate((1, 2, 3, 4, 65)):
        labels = np.zeros((2*n + 5, 5), bool)
        labels[:2*n, 1] = labels[n:2*n, 2] = True
        labels[-5:, :] = np.eye(5, dtype=bool)[[3, 3, 4, 2, 0]]
        labels[-5, 4] = True
        mi = list(range(n))
        groups = dict(MI_only=(1, mi, [-5, -4, -3, -2]),
                      STTC_MI=(2, list(range(n, 2*n)), mi),
                      HYP_CD=(4, [-5], [-4]),
                      HYP_no_STTC=(4, [-5, -3], [*mi, -4, -1]))
        scores, costs = {}, {k: {} for k in groups}
        for name in names:
            raw = rng.integers(-2, 3, labels.shape).astype("<f8")
            if name in ("Jnone", "Jall"):
                raw = scores["Hloop" if name == "Jnone" else "Irel"].copy()
            scores[name] = raw
            p = expit(raw)
            folder = tmp_path / name
            folder.mkdir(exist_ok=True)
            np.savez(folder / f"{outer}.npz", scores=raw, prob=p, best=0, inner_auc=np.array([.81]))
            row = dict(fold=outer, scores_sha256=sha256(raw.tobytes()).hexdigest(),
                       probabilities_sha256=sha256(p.tobytes()).hexdigest(), groups={})
            for key, (c, pos, neg) in groups.items():
                cost = .5 - .5 * np.sign(raw[pos, c, None] - raw[neg, c])
                costs[key][name] = cost
                row["groups"][key] = dict(positive=len(pos), negative=len(neg),
                                          pairs=cost.size, loss=float(cost.sum()),
                                          fn=int((raw[pos, c] <= 0).sum()), fp=int((raw[neg, c] > 0).sum()))
            folds[name].append(row)
        batches.append((labels, groups, scores, costs))
    y = np.vstack([r[0] for r in batches])
    fold = np.repeat(cp.FOLDS, [len(r[0]) for r in batches])
    monkeypatch.setattr(cp, "index", lambda: (y, fold))
    monkeypatch.setattr(cp.constraint, "published", lambda: {"folds": folds})
    return folds, batches


def test_primary_groups_tie_costs_strict_decisions_and_fold_weighting(generated):
    _, batches = generated
    report = cp.analyze()
    assert report["models"] == list(cp.REFERENCES + cp.constraint.NAMES)
    assert set(report["groups"]) == {"MI_only", "STTC_MI", "HYP_CD", "HYP_no_STTC"}
    assert '"scores"' not in json.dumps(report, allow_nan=False)
    for key, group in report["groups"].items():
        for row, (_, groups, scores, costs) in zip(group["folds"], batches, strict=True):
            c, pos, neg = groups[key]
            assert row["pairs"] == len(pos) * len(neg)
            truth = np.arange(len(pos + neg)) < len(pos)
            errors = {k: (s[pos + neg, c] > 0) != truth for k, s in scores.items()}
            for k, arm in row["arms"].items():
                a = costs[key][k]
                for ref, d in arm["vs"].items():
                    r = costs[key][ref]
                    assert d["fixed"] == np.clip(r-a, 0, None).sum()
                    assert d["introduced"] == np.clip(a-r, 0, None).sum()
                    assert d["kept_correct"] == (1-np.maximum(a, r)).sum()
                    for ancestor in cp.REFERENCES[:cp.REFERENCES.index(ref)]:
                        retained = np.clip(costs[key][ancestor] - np.maximum(a, r), 0, None)
                        assert d["retained_over_" + ancestor] == retained.sum()
                    assert d["wins"] == np.count_nonzero(errors[ref] & ~errors[k])
                    assert d["losses"] == np.count_nonzero(~errors[ref] & errors[k])
                    assert d["both_wrong"] == np.count_nonzero(errors[ref] & errors[k])
        assert group["total"]["pairs"] == sum(r["pairs"] for r in group["folds"])
        for name in cp.constraint.NAMES:
            expected = np.mean([costs[key][name].mean() for *_, costs in batches])
            assert group["mean_rate"][name] == pytest.approx(expected)
        for name, ref in (("Jnone", "Hloop"), ("Jall", "Irel")):
            d = group["total"]["arms"][name]["vs"][ref]
            assert d["introduced"] == d["fixed"] == d["wins"] == d["losses"] == 0
            assert d["retained_over_T_fraction"] in (None, 1.)
    expected = sum(np.count_nonzero(((s["K"][:, 1] > 0) == y[:, 1])
                                    & ((s["T"][:, 1] > 0) != y[:, 1])) for y, _, s, _ in batches)
    assert report["class_decisions"]["K"]["T"]["MI"]["wins"] == expected


def test_pruning_retains_full_arm_repairs_and_checks_reference(generated):
    folds, batches = generated
    subset = {k: folds[k] for k in (*cp.REFERENCES, "K", "Kpruned")}
    report = cp.compare_pruned("K", "Kpruned", subset)
    for key, group in report["groups"].items():
        pairs = [costs[key] for *_, costs in batches]
        kept = sum(np.clip(d["T"] - np.maximum(d["K"], d["Kpruned"]), 0, None).sum() for d in pairs)
        full = sum(np.clip(d["T"] - d["K"], 0, None).sum() for d in pairs)
        result = group["total"]["arms"]["Kpruned"]["vs"]["K"]
        assert result["retained_over_T"] == kept
        assert result["retained_over_T_fraction"] == (kept / full if full else None)
        assert result["introduced"] == sum(np.clip(d["Kpruned"]-d["K"], 0, None).sum() for d in pairs)
    with pytest.raises(ValueError, match="registered candidate"):
        cp.compare_pruned("Jswap", "Jswappruned", subset)
    changed = deepcopy(subset)
    changed["K"][2]["scores_sha256"] = "changed"
    with pytest.raises(ValueError, match="Changed pruning reference K"):
        cp.compare_pruned("K", "Kpruned", changed)


def test_no_cross_fold_pairs_or_fabricated_fractions():
    a = np.full((3, 4), .5)
    rows = [cp._fold(np.full(4, i == 0), a, a, cp.REFERENCES, cp.REFERENCES) for i in cp.FOLDS]
    result = cp._summary(rows)
    assert result["total"]["pairs"] == 0 and result["mean_rate"]["T"] is None
    arm = result["total"]["arms"]["Irel"]
    assert arm["fn"] == 4 and arm["fp"] == 0
    assert arm["vs"]["Hloop"]["retained_over_T_fraction"] is None


@pytest.mark.parametrize("field", ["scores", "prob"])
def test_digest_covers_all_columns_before_masking(generated, tmp_path, field):
    path = tmp_path / "Jswap/0.npz"
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    data[field][0, 0] += .01
    np.savez(path, **data)
    with pytest.raises(ValueError, match="Changed predictions for Jswap"):
        cp.analyze()


def test_registered_hyp_counts_are_checked(generated):
    generated[0]["Kmis"][0]["groups"]["HYP_no_STTC"]["fp"] += 1
    with pytest.raises(ValueError, match="Registered counts differ for Kmis, HYP_no_STTC"):
        cp.analyze()
