"""Phase-specific first-order Fisher codes on the same descriptors as Y."""

# Half-open windows in 500 Hz samples relative to the F3 energy center.
# QRS spans [-80, 100) ms and repolarization spans [100, 400) ms.
_WINDOWS = (("qrs", -40, 50), ("repol", 50, 200))
for _phase, _lo, _hi in _WINDOWS:
    FEATURE_NAMES += tuple(
        f"u.{_phase}.fv.mean.g{k:02d}.pc{j:02d}"
        for k in range(N_COMPONENTS) for j in range(N_PCS)
    ) + (f"u.{_phase}.missing",)


def _phase_masks(anchors):
    # Assign each descriptor to the latest QRS window that has started.
    # Thus the next QRS truncates the previous repolarization at fast rates.
    owner = np.searchsorted(anchors + _WINDOWS[0][1], CENTERS, side="right") - 1
    lag = CENTERS - anchors[np.maximum(owner, 0)]
    return tuple((lag >= lo) & (lag < hi) for _, lo, hi in _WINDOWS)


def fisher(patches, dictionary, anchors):
    z, q = _project(patches, dictionary)
    global_code = _pool(z, q, dictionary, SECOND_ORDER)
    local = np.zeros((len(_WINDOWS), N_COMPONENTS * N_PCS + 1))
    local[:, -1] = 1.
    if anchors is not None and anchors.size:
        for row, mask in zip(local, _phase_masks(anchors)):
            if mask.any():
                row[:-1] = _pool(z[mask], q[:, mask], dictionary, False)
                row[-1] = 0.
    return np.concatenate((global_code, local.ravel()))
