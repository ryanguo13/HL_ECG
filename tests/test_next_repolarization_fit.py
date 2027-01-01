"""Synthetic-only repolarization gate, alignment and command routing tests."""

from copy import deepcopy
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.next_hl import repolarization as study


def _summary(gain):
    return dict(auroc=.93 + gain, delta=gain, positive_folds=4,
                by_class={"MI": gain, "STTC": gain, "HYP": -.002},
                groups={"MI_only": {"rate": .1 - gain}, "STTC_MI": {"rate": .15 - gain}})


def _table():
    gains = dict(T=0., C=.0003, C_joint=.0004, G=.0005, Hloop=.0006, Hloop_joint=.0015,
                 Iwave=.001, Isort=.0007, Irel=.0012, Iamp=.0011)
    rows = {k: _summary(v) for k, v in gains.items()}
    rows.update({k + "_joint": _summary(gains[k] - .0002) for k in study.NAMES})
    return rows


@pytest.mark.parametrize("arm", ["Iwave", "Irel"])
def test_common_floors_empty_groups_and_strict_mechanism_controls(arm):
    summary = _table()
    assert study.gate(summary, arm)["pass_fit"]
    for patch in ({"delta": .0009999}, {"positive_folds": 3}):
        alt = deepcopy(summary)
        alt[arm].update(patch)
        assert not study.gate(alt, arm)["pass_fit"]
    for label, value in (("MI", 0.), ("STTC", 0.), ("HYP", -.00201)):
        alt = deepcopy(summary)
        alt[arm]["by_class"][label] = value
        assert not study.gate(alt, arm)["pass_fit"]
    for group in ("MI_only", "STTC_MI"):
        for name, other in ((arm, "T"), ("T", arm)):
            for value in (None, summary[other]["groups"][group]["rate"]):
                alt = deepcopy(summary)
                alt[name]["groups"][group]["rate"] = value
                assert not study.gate(alt, arm)["pass_fit"]
    for ref in study.CONTROLS[arm]:
        for field in ("macro", "sttc", "target", "missing"):
            alt = deepcopy(summary)
            if field == "macro":
                alt[ref]["auroc"] = alt[arm]["auroc"]
            elif field == "sttc":
                alt[ref]["by_class"]["STTC"] = alt[arm]["by_class"]["STTC"]
            else:
                rate = None if field == "missing" else alt[arm]["groups"]["STTC_MI"]["rate"]
                alt[ref]["groups"]["STTC_MI"]["rate"] = rate
            assert not study.gate(alt, arm)["pass_fit"]
    joint = study.contrasts(summary, arm, "_joint")
    assert set(joint) == {k + "_joint" for k in study.CONTROLS[arm]}
    assert all(v < 0 for v in joint["Hloop_joint"].values())


def test_candidate_specific_groups_do_not_become_extra_gates():
    summary = _table()
    summary["Isort"] = _summary(.002)
    summary["Iamp"]["by_class"]["MI"] = .003
    summary["Hloop"]["groups"]["MI_only"]["rate"] = .01
    assert study.gate(summary, "Irel")["pass_fit"]
    assert not study.gate(summary, "Iwave")["pass_fit"]
    with pytest.raises(KeyError):
        study.gate(summary, "Isort")


def test_hloop_prefix_and_iwave_pairing(monkeypatch):
    rng = np.random.default_rng(200)
    hloop = rng.normal(size=(3, 351))
    phase = hloop[:, :285]
    wave = np.column_stack((hloop, rng.normal(size=(3, 144))))
    data = dict(C=hloop[:, :93], Hphase=phase, Hsort=phase, Hloop=hloop,
                Habs=np.column_stack((phase, abs(hloop[:, 285:]))),
                Iwave=wave, Isort=np.column_stack((hloop, rng.normal(size=(3, 144)))),
                Irel=np.column_stack((wave, rng.normal(size=(3, 144)))),
                Iamp=np.column_stack((wave, rng.normal(size=(3, 144)))))
    def load(letters):
        assert letters == ["I", "H", "C"]
        return data

    monkeypatch.setattr(study.blocks, "load_blocks", load)
    assert tuple(study.additions()) == study.NAMES
    for k, col in (("Isort", 350), ("Irel", 351), ("Iamp", 494), ("Iwave", 0)):
        other = {**data, k: data[k].copy()}
        other[k][0, col] += 1.
        with pytest.raises(ValueError, match=k):
            study.check_design(other, hloop)
    with pytest.raises(ValueError, match="Iamp"):
        study.check_design({**data, "Iamp": data["Iamp"][:, :-1]}, hloop)
    data["Irel"][1, -1] = np.nan
    with pytest.raises(ValueError, match="Irel"):
        study.additions()


def test_stages_bind_references_new_predictions_and_outputs(tmp_path, monkeypatch):
    summary = _table()
    rows = {k: [dict(fold=i, digest=f"{k}-{i}") for i in study.FOLDS] for k in summary}
    prior = {k: rows[k] for k in ("T", "C", "C_joint", "G")}
    refs = {**prior, "Hloop": rows["Hloop"], "Hloop_joint": rows["Hloop_joint"]}
    (tmp_path / "grouped_trajectory.json").write_text(json.dumps(dict(folds=refs)))
    monkeypatch.setattr(study, "PUBLIC", tmp_path)
    monkeypatch.setattr(study.trajectory, "references", lambda: prior)
    monkeypatch.setattr(study, "prediction", lambda k, i: (None, None, dict(digest=f"{k}-{i}")))
    monkeypatch.setattr(study, "publish", lambda k, d: (tmp_path / (k + ".json")).write_text(json.dumps(d)))
    monkeypatch.setattr(study, "additions", lambda: dict.fromkeys(study.NAMES, "synthetic"))
    calls = []
    monkeypatch.setattr(study.order, "fit_design", lambda names, load: calls.append((names, load())))
    study.fit()
    assert calls == [(study.NAMES, study.additions())]

    def assess(names):
        assert names == tuple(refs) + study.OUTPUTS
        return dict(folds=rows, summary=summary)

    monkeypatch.setattr(study, "assess", assess)
    study.score()
    scored = json.loads((tmp_path / "grouped_repolarization.json").read_bytes())
    assert set(scored["decisions"]) == {"Iwave", "Irel"}
    assert set(scored["contrasts"]) == {"Iwave", "Irel", "Iwave_joint", "Irel_joint"}
    monkeypatch.setattr(study.verify, "replay", lambda selected, data: [list(selected), list(data)])
    study.replay()
    assert json.loads((tmp_path / "repolarization_replay.json").read_bytes()) == [
        list(study.OUTPUTS), list(study.NAMES)]
    monkeypatch.setitem(sys.modules, "scripts.next_hl.repolarization_pairs",
                        SimpleNamespace(analyze=lambda: {"synthetic": True}))
    study.pairs()
    assert json.loads((tmp_path / "repolarization_pairs.json").read_bytes()) == {"synthetic": True}

    def changed(k, i):
        return None, None, dict(digest="changed" if k in ("Iamp_joint", "Hloop") else f"{k}-{i}")

    monkeypatch.setattr(study, "prediction", changed)
    with pytest.raises(ValueError, match="Hloop"):
        study.references()
    monkeypatch.setattr(study, "references", lambda: refs)
    with pytest.raises(ValueError, match="Iamp_joint"):
        study.pairs()
    rows["Hloop"] = []
    with pytest.raises(ValueError, match="Hloop"):
        study.score()
