"""Fixed-input swaps, angle accounting and aggregate-only grouped-fit regression."""

import numpy as np
import pytest

from scripts.next_hl import aq_margins as audit


def _fixture():
    rng = np.random.default_rng(73)
    prefix = rng.normal(size=(5, 336))
    source = dict(AObase=prefix, AO=np.zeros((5, 672)))
    target = {k: np.zeros((5, 672)) for k in ("AQ", *audit.CONTROLS)}
    target["AQbase"] = prefix
    ao, aq = np.zeros((2, 5, 3, 2, 3))
    ao[:, :, :, 0] = aq[:, :, :, 0] = np.array([0, 4, 5, 8, 13])[:, None, None]
    for k in ("AQ", *audit.CONTROLS, "AO"):
        (source if k == "AO" else target)[k][:, :336] = prefix
    expected = np.zeros((5, 336))
    for j, side in enumerate(audit.SIDES):
        u, e = rng.uniform(-1., 1., size=(2, 5, (side.stop-side.start)//12, 6))
        u[:2] = e[:2] = 0
        u[:, -1] = abs(u[:, -1])
        e[:, -1] = abs(e[:, -1])
        u[2:, 0, 3] = 0
        theta = rng.uniform(0, np.pi/2, size=u.shape)
        theta[u == 0] = 0
        g = theta[:, -1:]
        moved = np.concatenate((np.roll(theta[:, :-1], (u.shape[1]-1)//2, axis=1), g), axis=1)
        xy = np.concatenate((u, e), axis=2)
        for data, values in ((ao, xy), (aq, u)):
            norm = np.linalg.norm(values.reshape(5, -1), axis=1)
            data[:, :, j, 2] = norm[:, None]
            den = np.sqrt(2*(norm**2+1))[:, None, None]
            if data is ao:
                source["AO"][:, 336:][:, side] = (xy/den).reshape(5, -1)
        expected[:, side].reshape(5, -1, 12)[:, :, :6] = u/den
        for k, a in zip(("AQ", *audit.CONTROLS), (theta, g, moved), strict=True):
            x = np.concatenate((u*np.cos(a), u*np.sin(a)), axis=2)
            target[k][:, 336:][:, side] = (x/den).reshape(5, -1)
    return (source, target, ao, aq), expected


def test_recover_signed_prediction_zero_steps_and_terminal_fraction():
    data, expected = _fixture()
    support, lengths, neutral, report = audit._geometry(*data)
    np.testing.assert_array_equal(support, [False, False, True, True, True])
    np.testing.assert_allclose(neutral, expected, atol=1e-16)
    assert lengths["AQ"].shape == (5, 2)
    for k in "QR":
        assert max(report[k]["rotation_error"].values()) < 1e-15
        assert report[k]["unscaled_error"] < 1e-14


@pytest.mark.parametrize("kind", ["beats", "base", "flat_sign", "shift", "last", "divisor"])
def test_geometry_rejects_corruption_including_equal_energy(kind):
    (a, b, ao, aq), _ = _fixture()
    if kind == "beats":
        ao[2, 0, 0, 0] += 1
    elif kind == "base":
        b["AQ"][2, 0] += 1
    elif kind == "flat_sign":
        b["AQflat"][2, 336] *= -1
    elif kind == "shift":
        b["AQshift"][3, [528, 534]] = b["AQshift"][3, [534, 528]]
    elif kind == "last":
        b["AQflat"][3, -1] = np.nextafter(b["AQflat"][3, -1], 1.)
    else:
        aq[3, 0, 1, 2] += .1
    with pytest.raises(ValueError):
        audit._geometry(a, b, ao, aq)


def test_route_closes_each_column_group_without_reinterpreting_residual_as_net():
    (a, b, _, _), neutral = _fixture()
    codes = {k: x[:, 336:] for k, x in {**a, **b}.items()}
    rng = np.random.default_rng(91)
    w = {k: rng.normal(size=(336, 2)) for k in ("AO", "AQ")}
    train, held = np.arange(3), np.arange(5) >= 3
    pieces = audit._route(codes, w, neutral, train, held)
    delta = audit._parts(codes["AQ"], w["AQ"])-audit._parts(codes["AO"], w["AO"])
    np.testing.assert_allclose(sum(pieces.values()), (delta-delta[train].mean(0))[held], atol=1e-14)
    assert not pieces["local_angle"][:, :, 1::2].any()
    assert not pieces["remove_E"][:, :, (0, 1, 4, 5)].any()
    for k in ("denominator", "U_slope"):
        assert not pieces[k][:, :, (2, 3, 6, 7)].any()


def test_half_ties_on_the_same_layers_and_endpoint_counts():
    labels = np.array([1, 0, 0], bool)
    al = np.array([0., 1., -1.])
    ao, aq = -al, np.zeros(3)
    d = audit._attribution(labels, al, ao, aq, al)
    for k in ("lost", "recovered", "kept_repair", "kept_new"):
        assert d[k] == dict(n=.5, reversed=.5, positive=1, negative=1)
    assert d["net"] == 0
    assert d["fresh_new"]["n"] == d["fresh_repair"]["n"] == 0


def test_switch_uses_source_then_target_head_with_opposite_anchor():
    labels = np.array([1, 0], bool)
    delta = np.zeros((2, 8, 2))
    delta[0, 4] = (2., -1.)
    d = audit._switch(labels, np.array([-1., 0.]), np.zeros(2), delta)
    assert d["Q"] == d["last"] == [0., 0.]
    assert d["R"] == d["R_return_time"] == d["both"] == [1., -.5]


@pytest.mark.parametrize("name", ["AQ", "AQq", "AQr", "AQbase", "AO"])
def test_alignment_of_retained_columns_and_mi_only_mask(name):
    layout = (audit.prior if name == "AO" else audit.fit).solver.LAYOUT[name]
    w = np.zeros((4310+len(layout), 2))
    w[4007:-639] = 1.
    scale = np.ones(3350)
    _, extra = audit._weights(name, w, scale)
    np.testing.assert_array_equal(np.flatnonzero(extra[:, 0]), layout[336:]-336)
    w[2711] = 1.
    with pytest.raises(ValueError):
        audit._weights(name, w, scale)


@pytest.fixture(scope="module")
def released():
    return audit._read("aq_margins")


def test_release_layout_and_checks(released):
    assert released["split"] == "fit" and released["n"] == 17072 and released["supported"] == 17033
    assert released["grid"] == [10, 10]
    assert set(released["groups"]) == set(audit.PANELS)
    for key, names in (("terms", audit.TERMS), ("detail", audit.DETAIL), ("route_terms", audit.ROUTE)):
        assert released[key] == list(names)
    for i, part in enumerate(released["partitions"]):
        assert part["outer"] == i and part["held"]+part["train"] == 17072
        assert max(part["errors"].values()) < 1.e-12
        for v in part["sharing"].values():
            for check in [v, *([v["with_kept"]] if "with_kept" in v else [])]:
                assert check["normal"] < 1.e-7 and check["energy_error"] < 2.e-10
                assert all(0 <= x <= 1 for x in check["shared"])
    for k in audit.CONTROLS:
        assert released["geometry"][k]["delta2"][1::2] == [0.]*4


@pytest.mark.parametrize("group", audit.PANELS)
def test_release_efficiency_and_same_pair_closure(released, group):
    rows = released["groups"][group]
    assert len(rows) == 5
    for row in rows:
        assert row["positive"]*row["negative"] == row["pairs"] > 0
        comparisons = row["comparisons"]
        for name, cell in comparisons.items():
            for k in ("contributions", "detail", "endpoints"):
                assert sum(cell[k]) == pytest.approx(cell["net"], abs=1.e-7)
            if name.split("-")[0] in audit.CONTROLS:
                assert cell["fixed_input"]["last"] == [0., 0.]
        for model, what in zip(audit.DELETIONS, ("Q", "R", "both"), strict=True):
            delete = row["deletion"][model]
            assert delete["fixed"] == row["fixed_drop"][what]
            assert delete["refit"] == (-comparisons["AQ-AQbase"]["net"] if what == "both"
                                       else comparisons[model+"-AQ"]["net"])
        route = row["route"]
        for k in ("contributions", "endpoint"):
            assert sum(route[k]) == pytest.approx(comparisons["AQ-AO"]["net"], abs=1.e-7)
        for key in ("Q", "R", "both"):
            assert route["angle"][key][1] == -comparisons["AQflat-AQ"]["fixed_input"][key][0]
            e = route["remove_E"][key]
            assert sum(e["endpoint"]) == pytest.approx(e["net"], abs=1.e-7)
            assert e["fresh_repair"]["n"]+e["recovered"]["n"]-e["lost"]["n"]-e["fresh_new"]["n"] == route["net"]
            for kind in ("lost", "kept_repair", "recovered", "kept_new", "fresh_repair", "fresh_new"):
                assert 0 <= e[kind]["reversed"] <= e[kind]["n"]


def test_release_support_and_ao_subtractions(released):
    g = released["groups"]
    target, others = g["HYP_no_STTC_01_both"], g["HYP_no_STTC_other_both"]
    assert sum(r["positive"] for r in target) == 227
    assert [r["pairs"] for r in target] == [100573, 153280, 99036, 83545, 106965]
    assert [r["route"]["net"] for r in target] == [-42, -93, 150, -310, -421]
    for rows, actual, residual in ((target, -716, [91, -703, -663]), (others, 954, [-611, 807, 193])):
        assert sum(r["route"]["net"] for r in rows) == actual
        assert [sum(r["route"]["remove_E"][k]["net"] for r in rows) for k in ("Q", "R", "both")] == residual
    for i in range(5):
        assert target[i]["pairs"]+others[i]["pairs"] == g["HYP_no_STTC_both"][i]["pairs"]
        for name in target[i]["comparisons"]:
            a, b, c = [rows[i]["comparisons"][name]["net"] for rows in (target, others, g["HYP_no_STTC_both"])]
            assert a+b == c
