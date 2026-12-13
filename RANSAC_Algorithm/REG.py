import numpy as np
from RANSAC_Algorithm.U2fdlt import u2fdlt
from RANSAC_Algorithm.Fsampson import fsampson
from RANSAC_Algorithm.Nsamples import nsamples


def reg(u, th, th4=None, conf=0.99, ss=8):
    """
    Robust estimation of the epipolar geometry via RANSAC

    Parameters:
    -----------
    u : numpy.ndarray (6xN)
        Point pairs in homogeneous coordinates
    th : float
        Inlier tolerance threshold in pixels
    th4 : float, optional
        Currently not used (kept for compatibility)
    conf : float, optional (default=0.99)
        Confidence level
    ss : int, optional (default=8)
        Sample size
    """

    MAX_SAM = 100000

    len_pts = u.shape[1]

    if th4 is None:
        th4 = th

    max_i = 5
    max_sam = MAX_SAM
    no_sam = 0
    th = 2 * th ** 2

    inls = np.zeros(len_pts, dtype=bool)  # safe default: all outliers
    F = None

    while no_sam < max_sam:
        # np.random.choice is faster than manual Fisher-Yates for small ss
        sample_idx = np.random.choice(len_pts, ss, replace=False)
        no_sam += 1

        # Hypothesis from the 8-point algorithm with isotropic normalisation and
        # rank 2. The earlier un-normalised, rank-3 estimate on pixel coordinates
        # gave poor hypotheses: on clean synthetic data (0.3 px noise, where every
        # point fits within 1.1 px) RANSAC kept only 20-50% of the points and
        # stopped early, believing the data were half outliers.
        try:
            sF = u2fdlt(u[:, sample_idx], True)
        except np.linalg.LinAlgError:
            continue
        errs = fsampson(sF, u)
        v = errs < th
        # Local optimisation (LO-RANSAC): refit F to the current consensus set
        # and re-score, while the consensus keeps growing. A minimal sample of 8
        # noisy points rarely gives a model that fits all inliers; the refit does.
        for _ in range(3):
            if np.sum(v) < ss:
                break
            try:
                rF = u2fdlt(u[:, v], True)
            except np.linalg.LinAlgError:
                break
            rv = fsampson(rF, u) < th
            if np.sum(rv) <= np.sum(v):
                break
            sF, v = rF, rv
        no_i = np.sum(v)

        if max_i < no_i:
            inls = v
            F = sF
            max_i = no_i
            max_sam = min(max_sam, nsamples(max_i, len_pts, ss, conf))

    # Safety check: if no model was ever found, raise clearly
    if F is None or np.sum(inls) < ss:
        if F is None:
            raise ValueError("RANSAC failed to find any valid model (all iterations had ≤5 inliers)")
        print(f"WARNING: No valid model found with more than {max_i} inliers")
        return F, inls

    # Refine using all inliers with normalization, and re-score with the refined
    # F until the consensus stops growing (MATLAB RansacM refits F but returns the
    # inlier set of the minimal sample; the mex rEG in MultiCamSelfCal/Ransac
    # re-scores after its refit, which this follows).
    F = u2fdlt(u[:, inls], True)
    for _ in range(5):
        v = fsampson(F, u) < th
        if np.sum(v) <= np.sum(inls):
            break
        inls = v
        F = u2fdlt(u[:, inls], True)

    if no_sam == MAX_SAM:
        print(f"WARNING: RANSAC - termination forced after {no_sam} samples")
    else:
        print(f"RANSAC: {no_sam} samples, {np.sum(inls)} inliers out of {len_pts} points")

    return F, inls
