"""
Joint projective bundle adjustment with radial lens distortion.

Estimates, for every camera, a radial distortion (Caltech/Bouguet model, distortion
centre at the image centre) TOGETHER with the projective cameras and the 3-D points,
by minimising the reprojection error of the RAW (distorted) image measurements.

Unlike goradf, nothing here depends on the metric upgrade: radial distortion is not a
projective transformation, so it is observable in the projective frame. The camera
matrices may be projective or Euclidean; their focal length is not used.

Distortion is expressed with a FIXED normalisation scale s (half the larger image side):
    x_n = (x - c) / s,     x_d = x_n * (1 + k1 r^2 + k2 r^4),   r^2 = |x_n|^2
so the matching calibration matrix for undoradial() is K_s = [[s,0,cx],[0,s,cy],[0,0,1]].
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


def radial_bundle_adjustment(W_raw, vis, P, X, centres, scales, kc0=None, n_k=1,
                             est_centre=False, offset0=None, max_nfev=200, verbose=False):
    """
    W_raw   : (3m, n) raw (distorted) pixel measurements, homogeneous, NaN where missing
    vis     : (m, n) bool, measurement used
    P       : (3m, 4) cameras mapping X to undistorted PIXEL coordinates (the
              pipeline's in_result['Pe'])
    X       : (4, n) points
    centres : (m, 2) distortion centres (image centres) in pixels
    scales  : (m,) normalisation scale s per camera, pixels
    kc0     : (m, 2) start values [k1, k2] in the s-normalisation (default 0)
    n_k     : 1 -> estimate k1 only; 2 -> k1 and k2
    est_centre : also estimate each camera's distortion centre (else the image centre)
    offset0 : (m, 2) start value of the centre offset in pixels (default 0)
    Returns dict: kc (m,2), K_s list, P (3m,4), X (4,n), rms_before, rms_after (px), nfev
    """
    m, n = vis.shape
    centres = np.asarray(centres, float); scales = np.asarray(scales, float)
    kc0 = np.zeros((m, 2)) if kc0 is None else np.asarray(kc0, float).copy()

    # ---- normalised problem: image coords (x - c)/s, points normalised isotropically
    obs_i, obs_j = np.nonzero(vis)
    xo = np.empty((len(obs_i), 2))
    for t, (i, j) in enumerate(zip(obs_i, obs_j)):
        w = W_raw[3*i:3*i+3, j]
        xo[t] = (w[:2] / w[2] - centres[i]) / scales[i]

    Xe = X[:3] / X[3]
    mu = Xe.mean(axis=1, keepdims=True)
    sc = np.sqrt(2.0) / np.mean(np.linalg.norm(Xe - mu, axis=0))   # 3-D normalisation
    T = np.diag([sc, sc, sc, 1.0]); T[:3, 3] = -sc * mu.ravel()
    Tinv = np.linalg.inv(T)
    Xn = sc * (Xe - mu)                                             # (3, n)
    Pn = []
    for i in range(m):
        Ci = np.array([[1.0, 0, -centres[i, 0]], [0, 1.0, -centres[i, 1]], [0, 0, 1.0]])
        Pi = np.diag([1/scales[i], 1/scales[i], 1.0]) @ Ci @ P[3*i:3*i+3] @ Tinv
        Pn.append(Pi / np.linalg.norm(Pi))
    Pn = np.array(Pn)                                               # (m, 3, 4)

    nd = n_k + (2 if est_centre else 0)              # distortion parameters per camera

    def unpack(p):
        Ps = p[:12*m].reshape(m, 3, 4)
        Xs = p[12*m:12*m+3*n].reshape(n, 3)
        ds = p[12*m+3*n:].reshape(m, nd)
        return Ps, Xs, ds

    def project(Ps, Xs, ds):
        Xh = np.hstack([Xs[obs_j], np.ones((len(obs_j), 1))])
        u = np.einsum('tab,tb->ta', Ps[obs_i], Xh)
        xu = u[:, :2] / u[:, 2:3]
        c = ds[obs_i, n_k:n_k+2] if est_centre else 0.0     # centre offset (normalised)
        v = xu - c
        r2 = np.sum(v**2, axis=1)
        f = 1.0 + ds[obs_i, 0] * r2
        if n_k > 1:
            f = f + ds[obs_i, 1] * r2**2
        return c + v * f[:, None]

    def residuals(p):
        Ps, Xs, ds = unpack(p)
        return ((project(Ps, Xs, ds) - xo) * scales[obs_i, None]).ravel()   # pixels

    d0 = np.zeros((m, nd)); d0[:, :n_k] = kc0[:, :n_k]
    if est_centre and offset0 is not None:
        d0[:, n_k:n_k+2] = np.asarray(offset0, float) / scales[:, None]
    p0 = np.concatenate([Pn.ravel(), Xn.T.ravel(), d0.ravel()])
    nres = 2 * len(obs_i); npar = p0.size
    S = lil_matrix((nres, npar), dtype=int)
    for t, (i, j) in enumerate(zip(obs_i, obs_j)):
        for r in (2*t, 2*t+1):
            S[r, 12*i:12*i+12] = 1
            S[r, 12*m+3*j:12*m+3*j+3] = 1
            S[r, 12*m+3*n+nd*i:12*m+3*n+nd*i+nd] = 1
    r0 = residuals(p0)
    sol = least_squares(residuals, p0, jac_sparsity=S, method='trf', x_scale='jac',
                        max_nfev=max_nfev, verbose=2 if verbose else 0)
    Ps, Xs, ds = unpack(sol.x)
    off = ds[:, n_k:n_k+2] * scales[:, None] if est_centre else np.zeros((m, 2))

    # back to the pipeline's frame (centred pixels, original 3-D frame)
    P_out = np.vstack([np.array([[1.0, 0, centres[i, 0]], [0, 1.0, centres[i, 1]], [0, 0, 1.0]])
                       @ np.diag([scales[i], scales[i], 1.0]) @ Ps[i] @ T for i in range(m)])
    X_out = np.vstack([Xs.T / sc + mu, np.ones((1, n))])
    kc = np.zeros((m, 2)); kc[:, :n_k] = ds[:, :n_k]
    K_s = [np.array([[scales[i], 0, centres[i, 0] + off[i, 0]],
                     [0, scales[i], centres[i, 1] + off[i, 1]], [0, 0, 1.0]]) for i in range(m)]
    rms = lambda r: float(np.sqrt(np.mean(r.reshape(-1, 2)**2) * 2))
    return dict(kc=kc, K_s=K_s, centre_offset=off, P=P_out, X=X_out, rms_before=rms(r0),
                rms_after=rms(sol.fun), nfev=sol.nfev, success=sol.success)
