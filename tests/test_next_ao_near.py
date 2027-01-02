import json
from pathlib import Path

import numpy as np

from scripts.next_hl.ao_near import _proportions, _dist, _rms


def test_sign_scale_and_silent_phases():
    v = np.arange(3*26*6.).reshape(3, 26, 6)
    v[:, 0] = 0.
    np.testing.assert_allclose(_proportions(v, -3*v), 0., atol=1e-15)
    assert not _proportions(v, v*0.).any()
    assert _rms(v).shape == (3, 12)
    a, b = np.eye(6)[:2]
    assert (_proportions(v*a, v*b) == 1.).all()
    np.testing.assert_allclose(_dist(v[:, 2], -v[:, 2]), 2.)


def test_published_match_pools():
    r = json.loads(Path("arena/next/ao_near.json").read_bytes())
    assert r['available'] == 13309
    for key, n in (("H", 675), ("S", 804)):
        assert sum(i[key]["used"] for i in r["folds"]) == n
        for i in r["folds"]:
            group = i[key]
            assert group['used'] < group['distinct'] <= group['used']*3
            counts = np.array(group['nearer_wrong'])+group['nearer_right']
            assert (counts <= group['used']).all()
            rho = np.array(group['correlations'])
            assert rho.shape == (2, len(r['names']))
            np.testing.assert_allclose(np.diag(rho[:, :2]), 1.)
            assert (abs(rho) <= 1.).all()
