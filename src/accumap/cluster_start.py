"""Cluster-arrangement starting layout for large shared-bead arrays: a count-only version of the start recipe in SCOPE's code
(Leiden clusters -> PAGA cluster graph -> arranged clusters as the initialization of a UMAP on per-bead nearest partners).

  similarity      S = A + A^T with A = diag(1 / (row sum + column sum)) C (SCOPE's normalization), diagonal dropped.
  clusters        Leiden (modularity, no size cap; python-igraph) on the union of every bead's GRAPH_K strongest partners.
  nearest         beads with at least KCORE partners (k-core of S's pattern); per bead its PAGA_K strongest partners,
                  distance -log(x'), x' = 101 S / (100 S + 1) (the shape of SCOPE's fitted similarity -> distance curve, which
                  -log follows within 0.5 of its 4.3 spread on the eye chart; UMAP is invariant to a per-bead shift and scale of
                  distances). Beads with fewer partners are padded with random same-cluster beads beyond the largest distance.
  PAGA            connectivities (scanpy's PAGA v1.2) of the clusters on the PAGA_K-nearest pattern.
  arrangement     N_ARRANGE candidates: weighted Fruchterman-Reingold layout of the PAGA graph (connectivities >= 0.5),
                  scored count-only by layout consistency (fraction of each cluster's CONSIST_K most-linked clusters among its
                  CONSIST_K nearest); the best is kept. SCOPE's code re-lays this out as an unweighted spring layout of its
                  Delaunay graph (ARRANGE_SPRING): on the eye chart that step folds the arrangement, and the folds survive
                  into accumap's result. Beads start at their cluster's position plus a little noise.
  UMAP            UMAP_NEIGHBORS nearest (self included), min_dist 0.15, repulsion 5, local_connectivity 2, negative sample
                  rate 2, UMAP_EPOCHS epochs. Eye chart (12-01): 100 / 500 gives the same final reconstruction as 250 / 1000
                  (log-likelihood -3.411e9 vs -3.408e9) in less than half the UMAP time. This module's start, eye chart:
                  20 min on 16 threads (host peak 105 GB), final log-likelihood -3.415e9, AUC .877.
  leftovers       beads outside the k-core go to the similarity-weighted mean of their placed partners.
  footprint       if given (polygon), the layout is stretched towards the footprint's proportions, as far as the count
                  likelihood prefers (select_stretch; STRETCH_SELECT), then multilevel.twist_repair for footprints with aspect
                  >= TWIST_ASPECT_MIN. Beads need not fill the footprint: the eye chart's cloud is 1.64:1 in its 2.39:1
                  rectangle; the full stretch overshot (start ll -3.69e9 vs -3.63e9 unstretched) and twisted the right letters
                  (16-25% rotated > 20 deg vs < 1%); the likelihood peaks near aspect 1.6 (-3.609e9), and at the full stretch
                  (= true aspect) on simulated 2.4:1 - 5:1 rectangles (12-03); it under-stretches 6:1 / 8:1 strips (8:1 then
                  shatters), so footprints beyond STRETCH_SELECT_MAX_ASPECT always get the full stretch. Simulated arrays (12-02):
                  unstretched starts (e.g. 1.5:1 for a 2.4:1 array) shatter in accumap (1.5-2.5 mm); stretched, accumap +
                  relocation reach 14.6 / 16.8 / 20.5 / 12.5 um on 2.4:1 / 3:1 / 4:1 / 5:1 rectangles (multilevel start 16.5 /
                  17.1 / 18.9 / 13.0) but 28.7 / 27.5 um on 6:1 / 8:1 strips (17.6 / 13.2), with a ~20 s start instead of ~1600 s.

  start_layout(C, shared, side/diam/footprint)   large-array start: cluster_layout for shared beads up to CLUSTER_MAX_ASPECT
                                      (needs python-igraph), the multilevel start otherwise (long strips, distinct beads)
  cluster_layout(C, footprint=None)   shared beads (square counts C, n x n) -> (n, 2) start, info (arbitrary units without a
                                      footprint, footprint units with one; reconstruct rescales either way)
UMAP runs multi-threaded without a fixed seed (umap-learn is single-threaded when seeded), so starts are not exactly
reproducible; `seed` fixes the clustering and the arrangement."""
import time, random
import numpy as np, scipy.sparse as sp
from .multilevel import njit, _topk_nb

GRAPH_K = 50          # Leiden graph: union of each bead's GRAPH_K strongest partners
KCORE = 20            # beads with fewer partners (iteratively) are placed after UMAP
PAGA_K = 250          # nearest partners per bead for PAGA (and the pool for UMAP_NEIGHBORS)
PAGA_LINK_K = None    # PAGA connectivities from only the first PAGA_LINK_K of them (None: all PAGA_K)
                      # 12-05: GRAPH_K = PAGA_LINK_K = 20 fixes the background-heavy 12 mm Hu sim (fold 994 -> 15.7 um) but
                      # breaks shared beads: eye chart final ll -3.88e9 vs -3.41e9 (right letters rot>20 deg 94% vs 7.5%),
                      # shape I1 2446 vs 12.5 um, shape A start 225 vs 106 um. Keep 50 / None for shared beads
N_ARRANGE = 20        # cluster arrangements tried
CONSIST_K = 6         # consistency score: most-linked vs nearest clusters
PAGA_THRESHOLD = 0.5  # PAGA edges kept for the first layout (scanpy's pl.paga threshold in SCOPE's code)
ARRANGE_SPRING = False   # True: SCOPE's second step (unweighted spring layout of the Delaunay graph of the first layout).
                         # Eye chart (12-01), vs the reference's cluster centroids: the weighted first layout is fold-free in 19
                         # of 20 runs (0% mirrored 6-cluster patches, relative error 0.20); the spring step folds it (6.5-28%,
                         # 0.29-0.67), as does the atlas s6 arrangement (7.5%, 0.30)
UMAP_NEIGHBORS = 100  # including the bead itself
UMAP_EPOCHS = 500
UMAP_KW = dict(min_dist=0.15, repulsion_strength=5.0, local_connectivity=2, learning_rate=1.0, negative_sample_rate=2)
INIT_NOISE = 1e-3     # bead jitter around its cluster's position (arrangement scaled to [-1, 1]); SCOPE: 0.1 on [-100, 100]
LEIDEN_ITERATIONS = 2
IMPLICIT_S = True     # 12-04: never build S = A + A^T (nor S[core][:, core]); k-core / strongest partners merge rows of A and A^T
                      # (A shares C's index arrays). Eye chart (942M nonzero): S alone had 1.9B nonzero; host peak was 105 GB
STRETCH_SELECT = True     # with a footprint: choose how far to stretch by the count likelihood (select_stretch), not always fully
STRETCH_SELECT_MAX_ASPECT = 5.0   # longer footprints: always the full stretch (12-03: likelihood-chosen 0.66 / 0.41 on 6:1 / 8:1
                                  # strips -> 35.9 um / shattered 2245 um vs 28.7 / 27.5 full; the unrepaired strip start is twisted)
STRETCH_T = (0.0, 0.5, 1.0)   # stretch fractions scored (aspect a0^(1-t) * af^t); the best is refined by a parabola through 3 points


def similarity(C):
    """SCOPE's normalization of shared-bead counts: row i divided by bead i's row + column sum, then A + A^T."""
    C = sp.csr_matrix(C, dtype=np.float64)
    s = np.asarray(C.sum(1)).ravel() + np.asarray(C.sum(0)).ravel()
    A = (sp.diags(1.0 / np.where(s > 0, s, 1)) @ C).tocsr()
    S = (A + A.T).tocsr(); S.setdiag(0); S.eliminate_zeros(); S.sort_indices()
    S.data = S.data.astype(np.float32)
    return S


def similarity_parts(C):
    """(A, A^T) of SCOPE's normalization (similarity: S = A + A^T, diagonal dropped), A float32 sharing C's index arrays."""
    C = sp.csr_matrix(C)
    if not C.has_sorted_indices:
        C = C.copy(); C.sort_indices()
    s = np.asarray(C.sum(1), np.float64).ravel() + np.asarray(C.sum(0), np.float64).ravel()
    inv = (1.0 / np.where(s > 0, s, 1)).astype(np.float64)
    A = sp.csr_matrix((_scale_rows_nb(C.indptr, C.data, inv), C.indices, C.indptr), shape=C.shape)
    AT = A.T.tocsr(); AT.sort_indices()
    return A, AT


@njit(cache=True)
def _scale_rows_nb(indptr, data, inv):
    out = np.empty(len(data), np.float32)
    for i in range(len(indptr) - 1):
        for p in range(indptr[i], indptr[i + 1]):
            out[p] = np.float32(data[p] * inv[i])
    return out


@njit(cache=True)
def _union_row(ap, ai, ad, bp, bi, bd, i, cols, vals):
    """Row i of S = A + B (B = A^T; sorted indices), diagonal dropped, into cols / vals -> length."""
    p, pe, q, qe, m = ap[i], ap[i + 1], bp[i], bp[i + 1], 0
    while p < pe or q < qe:
        if q >= qe or (p < pe and ai[p] < bi[q]):
            j = ai[p]; v = np.float64(ad[p]); p += 1
        elif p >= pe or bi[q] < ai[p]:
            j = bi[q]; v = np.float64(bd[q]); q += 1
        else:
            j = ai[p]; v = np.float64(ad[p]) + np.float64(bd[q]); p += 1; q += 1
        if j != i:
            cols[m] = j; vals[m] = np.float32(v); m += 1
    return m


@njit(cache=True)
def _kcore_union_nb(ap, ai, ad, bp, bi, bd, k):
    """_kcore_nb on the pattern of A + A^T (diagonal dropped) without forming it."""
    n = len(ap) - 1; deg = np.empty(n, np.int64); alive = np.ones(n, np.bool_)
    w = 0
    for i in range(n):
        w = max(w, ap[i + 1] - ap[i] + bp[i + 1] - bp[i])
    cols = np.empty(w, np.int64); vals = np.empty(w, np.float32)
    stack = np.empty(n, np.int64); top = 0
    for i in range(n):
        deg[i] = _union_row(ap, ai, ad, bp, bi, bd, i, cols, vals)
        if deg[i] < k:
            alive[i] = False; stack[top] = i; top += 1
    while top > 0:
        top -= 1; i = stack[top]
        m = _union_row(ap, ai, ad, bp, bi, bd, i, cols, vals)
        for t in range(m):
            j = cols[t]
            if alive[j]:
                deg[j] -= 1
                if deg[j] < k:
                    alive[j] = False; stack[top] = j; top += 1
    return alive


@njit(cache=True)
def _topk_union_nb(ap, ai, ad, bp, bi, bd, k, rows, local):
    """_topk_rows_nb on rows `rows` of S = A + A^T restricted to columns with local[j] >= 0 (renumbered to local[j])."""
    n = len(rows); ind = np.full((n, k), -1, np.int64); val = np.zeros((n, k), np.float32); cnt = np.zeros(n, np.int64)
    w = 0
    for i in range(len(ap) - 1):
        w = max(w, ap[i + 1] - ap[i] + bp[i + 1] - bp[i])
    cols = np.empty(w, np.int64); vals = np.empty(w, np.float32); cc = np.empty(w, np.int64); vv = np.empty(w, np.float32)
    for r in range(n):
        m = _union_row(ap, ai, ad, bp, bi, bd, rows[r], cols, vals); mm = 0
        for t in range(m):
            if local[cols[t]] >= 0:
                cc[mm] = local[cols[t]]; vv[mm] = vals[t]; mm += 1
        if mm > 0:
            sel = np.argsort(-vv[:mm])[:k]
            for t in range(len(sel)):
                ind[r, t] = cc[sel[t]]; val[r, t] = vv[sel[t]]
            cnt[r] = len(sel)
    return ind, val, cnt


@njit(cache=True)
def _kcore_nb(indptr, indices, k):
    n = len(indptr) - 1; deg = np.empty(n, np.int64); alive = np.ones(n, np.bool_)
    stack = np.empty(n, np.int64); top = 0
    for i in range(n):
        deg[i] = indptr[i + 1] - indptr[i]
        if deg[i] < k:
            alive[i] = False; stack[top] = i; top += 1
    while top > 0:
        top -= 1; i = stack[top]
        for p in range(indptr[i], indptr[i + 1]):
            j = indices[p]
            if alive[j]:
                deg[j] -= 1
                if deg[j] < k:
                    alive[j] = False; stack[top] = j; top += 1
    return alive


@njit(cache=True)
def _topk_rows_nb(indptr, indices, data, k):
    """Per row, the k largest entries in decreasing order -> (ind (n, k), val (n, k), count); unused slots -1 / 0."""
    n = len(indptr) - 1; ind = np.full((n, k), -1, np.int64); val = np.zeros((n, k), np.float32); cnt = np.zeros(n, np.int64)
    for i in range(n):
        a, b = indptr[i], indptr[i + 1]
        if b > a:
            sel = np.argsort(-data[a:b])[:k]
            for t in range(len(sel)):
                ind[i, t] = indices[a + sel[t]]; val[i, t] = data[a + sel[t]]
            cnt[i] = len(sel)
    return ind, val, cnt


@njit(cache=True)
def _pad_nb(ind, cnt, lab, order, starts, ends, seed):
    """Fill the unused slots of each short row with distinct random same-cluster beads (not the bead, not already listed)."""
    np.random.seed(seed)
    n, k = ind.shape; mark = np.zeros(n, np.bool_)
    for i in range(n):
        if cnt[i] >= k:
            continue
        for t in range(cnt[i]):
            mark[ind[i, t]] = True
        a, b = starts[lab[i]], ends[lab[i]]; m = b - a; off = np.random.randint(0, m); t = cnt[i]
        for q in range(m):
            if t >= k:
                break
            j = order[a + (off + q) % m]
            if j != i and not mark[j]:
                ind[i, t] = j; t += 1
        cnt[i] = t
        for q in range(t):
            mark[ind[i, q]] = False
    return ind, cnt


def leiden(S, k=None, seed=0, parts=None):
    """Leiden (modularity, no size cap) on the union of each bead's k strongest partners (weights from S; or from
    parts = (A, A^T) of S = A + A^T without forming S)."""
    try:
        import igraph as ig
    except ImportError as e:
        raise ImportError("cluster_layout needs python-igraph (pip install igraph)") from e
    k = k or GRAPH_K
    if parts is not None:
        A, AT = parts; n = A.shape[0]
        ind, val, cnt = _topk_union_nb(A.indptr, A.indices, A.data, AT.indptr, AT.indices, AT.data, k,
                                       np.arange(n, dtype=np.int64), np.arange(n, dtype=np.int64))
        ok = ind >= 0; r = np.repeat(np.arange(n), ok.sum(1))
        P = sp.csr_matrix((val[ok], (r, ind[ok])), shape=(n, n)); del ind, val, ok, r
        U = sp.triu(P.maximum(P.T), 1).tocoo()                       # S is symmetric: either direction carries S_ij
    else:
        r, c = _topk_nb(S.indptr, S.indices, S.data, k)
        P = sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=S.shape)
        U = sp.triu(S.multiply((P + P.T) > 0), 1).tocoo()
    try:
        g = ig.Graph(n=U.shape[0], edges=np.c_[U.row, U.col], directed=False)
    except Exception:                                              # older python-igraph: edge list only
        g = ig.Graph(n=U.shape[0], edges=np.c_[U.row, U.col].tolist(), directed=False)
    g.es["weight"] = U.data.astype(np.float64).tolist()
    random.seed(seed)                                              # python-igraph draws from Python's random module
    part = g.community_leiden(objective_function="modularity", weights="weight", n_iterations=LEIDEN_ITERATIONS)
    return np.asarray(part.membership, np.int64), int(U.nnz)


def paga_connectivities(lab, ind):
    """scanpy's PAGA v1.2 connectivities of clusters `lab` on the directed neighbour pattern `ind` (n, k); also the symmetric
    inter-cluster link counts."""
    KC = int(lab.max()) + 1; n, k = ind.shape; ns = np.bincount(lab, minlength=KC)
    a = np.repeat(lab, k); b = lab[ind.ravel()]; m = a != b
    inner = np.bincount(a[~m], minlength=KC)
    inter = sp.coo_matrix((np.ones(int(m.sum())), (a[m], b[m])), shape=(KC, KC)).tocsr(); inter.sum_duplicates()
    es = inner + np.asarray(inter.sum(1)).ravel()
    raw = (inter + inter.T).toarray()
    expv = (es[:, None] * ns[None, :] + es[None, :] * ns[:, None]) / (n - 1)
    conn = np.where(expv > 0, np.minimum(raw / np.where(expv > 0, expv, 1), 1.0), 0.0)
    np.fill_diagonal(conn, 0); np.fill_diagonal(raw, 0)
    return conn, raw


def _fr(A, pos, k, iters, threshold=1e-4):
    """networkx's dense Fruchterman-Reingold (spring_layout), rescaled to [-1, 1]."""
    pos = np.array(pos, float); n = len(pos)
    t = max(np.ptp(pos[:, 0]), np.ptp(pos[:, 1])) * 0.1; dt = t / (iters + 1)
    for _ in range(iters):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.maximum(np.linalg.norm(delta, axis=-1), 0.01)
        disp = np.einsum("ijk,ij->ik", delta, k * k / dist ** 2 - A * dist / k)
        length = np.linalg.norm(disp, axis=-1); length = np.where(length < 0.01, 0.1, length)
        step = disp * (t / length)[:, None]; pos += step; t -= dt
        if np.linalg.norm(step) / n < threshold:
            break
    pos -= pos.mean(0)
    return pos / max(np.abs(pos).max(), 1e-12)


def _delaunay_adj(P):
    n = len(P); A = np.zeros((n, n))
    if n < 4:
        return 1.0 - np.eye(n)
    from scipy.spatial import Delaunay
    for s in Delaunay(P).simplices:
        for i in range(3):
            for j in range(i + 1, 3):
                A[s[i], s[j]] = A[s[j], s[i]] = 1.0
    return A


def consistency(P, raw, k=None):
    """Fraction of each cluster's k most-linked clusters among its k nearest in the arrangement P."""
    from scipy.spatial import cKDTree
    KC = len(P); k = min(k or CONSIST_K, KC - 1)
    if k < 1:
        return 1.0
    _, nn = cKDTree(P).query(P, k + 1); nn = nn[:, 1:]
    top = np.argsort(-raw, 1, kind="stable")[:, :k]
    return float(np.mean([len(np.intersect1d(top[i], nn[i])) / k for i in range(KC)]))


def arrange(conn, raw, n_try=None, seed=0):
    """Best-consistency cluster arrangement over n_try candidates -> (positions (KC, 2) in [-1, 1], scores)."""
    KC = len(conn); A0 = np.where(conn >= PAGA_THRESHOLD, conn, 0.0); cands, scores = [], []
    for r in range(n_try or N_ARRANGE):
        rng = np.random.default_rng([seed, r])
        P = _fr(A0, rng.random((KC, 2)), 1 / np.sqrt(KC), 500)
        if ARRANGE_SPRING:
            P = _fr(_delaunay_adj(P), rng.random((KC, 2)), 1.0, 200, threshold=1e-8)
        cands.append(P); scores.append(consistency(P, raw))
    return cands[int(np.argmax(scores))], scores, cands


def prepare(C, seed=0, verbose=True, S=None):
    """Everything before UMAP -> dict (S, core, lab, ind / dist (PAGA_K nearest, padded), P arrangement, init, info)."""
    t0 = time.time(); info = {}
    log = (lambda m: print(f"  cluster start [{time.time() - t0:6.0f} s] {m}", flush=True)) if verbose else (lambda m: None)
    implicit = IMPLICIT_S and S is None
    if implicit:
        A, AT = similarity_parts(C); n = A.shape[0]; S = (A, AT)
        log(f"similarity parts: {n:,} beads, A {A.nnz:,} nonzero (S = A + A^T not formed)")
        lab_all, n_edges = leiden(None, seed=seed, parts=S)
        log(f"Leiden: {lab_all.max() + 1} clusters on {n_edges:,} edges")
        alive = _kcore_union_nb(A.indptr, A.indices, A.data, AT.indptr, AT.indices, AT.data, KCORE); core = np.nonzero(alive)[0]
    else:
        S = similarity(C) if S is None else S; n = S.shape[0]
        log(f"similarity: {n:,} beads, {S.nnz:,} nonzero")
        lab_all, n_edges = leiden(S, seed=seed)
        log(f"Leiden: {lab_all.max() + 1} clusters on {n_edges:,} edges")
        core = np.nonzero(_kcore_nb(S.indptr, S.indices, KCORE))[0]
    _, lab = np.unique(lab_all[core], return_inverse=True); lab = lab.astype(np.int64); KC = int(lab.max()) + 1
    kp = min(PAGA_K, len(core) - 1)
    if implicit:
        local = np.full(n, -1, np.int64); local[core] = np.arange(len(core))
        ind, val, cnt = _topk_union_nb(A.indptr, A.indices, A.data, AT.indptr, AT.indices, AT.data, kp, core.astype(np.int64), local)
        del local
    else:
        Sk = S[core][:, core].tocsr(); Sk.sort_indices()
        ind, val, cnt = _topk_rows_nb(Sk.indptr, Sk.indices, Sk.data, kp); del Sk
    short = cnt < kp
    x = 101 * val.astype(np.float64) / (100 * val + 1)
    dist = np.where(ind >= 0, -np.log(np.maximum(x, 1e-30)), 0.0)
    pad_d = float(dist[ind >= 0].max()) + np.log(2.0)
    if short.any():
        order = np.argsort(lab, kind="stable"); starts = np.searchsorted(lab[order], np.arange(KC))
        ends = np.searchsorted(lab[order], np.arange(KC), side="right")
        cnt0 = cnt.copy()
        ind, cnt = _pad_nb(ind, cnt, lab, order, starts, ends, seed)
        slot = np.arange(kp)[None, :]
        dist = np.where(slot >= cnt0[:, None], pad_d, dist)
    del val, x
    log(f"k-core: {len(core):,} beads; {int(short.sum()):,} with < {kp} partners padded within their cluster")
    ok = ind >= 0                                                  # (a cluster smaller than kp can leave slots empty)
    kl = ind.shape[1] if PAGA_LINK_K is None else min(PAGA_LINK_K, ind.shape[1])
    conn, raw = paga_connectivities(lab, np.where(ok, ind, np.arange(len(core))[:, None])[:, :kl])
    P, scores, cands = arrange(conn, raw, seed=seed)
    info.update(clusters=KC, kcore_beads=int(len(core)), arrangement_consistency=round(max(scores), 4),
                arrangement_chosen=int(np.argmax(scores)))
    log(f"{KC} clusters arranged; consistency best {max(scores):.3f} (median {np.median(scores):.3f})")
    rng = np.random.default_rng(seed)
    init = (P[lab] + rng.normal(0, INIT_NOISE, (len(core), 2))).astype(np.float32)
    info["sec_prepare"] = round(time.time() - t0)
    return dict(S=S, core=core, lab=lab, ind=ind, dist=dist, pad_d=pad_d, P=P, init=init, info=info, conn=conn, raw=raw,
                candidates=cands, scores=scores)


def embed(ind, dist, init, pad_d, n_neighbors=None, n_epochs=None):
    """UMAP on the nearest partners (self prepended) from `init` -> (n_core, 2)."""
    nn = n_neighbors or UMAP_NEIGHBORS; ep = n_epochs or UMAP_EPOCHS; m = min(nn - 1, ind.shape[1]); nk = len(ind)
    kind = np.c_[np.arange(nk), ind[:, :m]]; kdst = np.c_[np.zeros(nk), dist[:, :m]].astype(np.float32)
    kdst[kind < 0] = pad_d                                         # (UMAP skips index -1)
    import umap
    return umap.UMAP(n_neighbors=m + 1, n_epochs=ep, n_components=2, init=init, precomputed_knn=(kind, kdst), low_memory=False,
                     **UMAP_KW).fit_transform(sp.csr_matrix((nk, 1), dtype=np.float32)).astype(np.float32)


def place_leftovers(S, core, Yk):
    """Full layout: k-core beads at Yk, the others at the similarity-weighted mean of their placed partners (S, or (A, A^T)
    of S = A + A^T)."""
    parts = isinstance(S, tuple)
    n = S[0].shape[0] if parts else S.shape[0]
    Y = np.full((n, 2), np.nan, np.float32); Y[core] = Yk
    placed = np.zeros(n, bool); placed[core] = True
    for _ in range(10):                                            # leftovers: weighted mean of placed partners
        todo = np.nonzero(~placed)[0]
        if len(todo) == 0:
            break
        R = (S[0][todo] + S[1][todo]).tocsr() if parts else S[todo].tocsr()
        R = R.multiply(placed[None, :]).tocsr(); w = np.asarray(R.sum(1)).ravel(); got = w > 0
        if not got.any():
            break
        Yp = np.nan_to_num(Y)
        Y[todo[got]] = ((R @ Yp)[got] / w[got, None]).astype(np.float32); placed[todo[got]] = True
    Y[~placed] = np.nanmedian(Yk, 0)
    return Y, int((~placed).sum())


def _fp_frame(fp, n=200000):
    from matplotlib.path import Path
    lo, hi = fp.min(0), fp.max(0)
    P = np.random.default_rng(0).uniform(lo, hi, (n, 2)); P = P[Path(fp).contains_points(P)]
    return np.linalg.eigvalsh(np.cov(P.T))


def partial_stretch(Y, fp, t):
    """Y in its principal frame with aspect a0^(1-t) * af^t (a0 Y's, af the footprint's) and the footprint's principal-axis area;
    t = 1 is multilevel.stretch_to_footprint."""
    Yc = np.asarray(Y, float) - np.mean(Y, 0); ly, Vy = np.linalg.eigh(np.cov(Yc.T)); lf = _fp_frame(fp)
    a = np.sqrt(ly[1] / ly[0]) ** (1 - t) * np.sqrt(lf[1] / lf[0]) ** t; g = (lf[0] * lf[1]) ** 0.25
    return (Yc @ Vy) / np.sqrt(ly) * (g * np.array([a ** -0.5, a ** 0.5]))


def select_stretch(C, Y, fp, ts=None, device=None, verbose=True):
    """Stretch fraction t in [0, 1] (partial_stretch) maximizing accumap's maximized Poisson log-likelihood of the start
    (count_model.log_likelihood; layout centred and scaled to the footprint's RMS radius), scored at `ts` and refined by a
    parabola through the best and its neighbours -> (t, {t: ll}). Large arrays need count_model.LENGTH_REF_UM set (counts
    streamed / compact on the GPU); with the default None the eye chart's counts do not fit an 8 GB GPU."""
    from . import count_model as cm
    ts = STRETCH_T if ts is None else ts
    rms = float(np.sqrt(_fp_frame(fp).sum())); diam = float(np.max(np.linalg.norm(fp[:, None] - fp[None], axis=-1)))
    lls = []
    for t in ts:
        Ys = partial_stretch(Y, fp, t); Ys = Ys * (rms / float(np.sqrt((Ys ** 2).sum(1).mean())))
        lls.append(float(cm.log_likelihood(C, Ys, diam, shared=True, device=device)))
        if verbose:
            print(f"  stretch t={t:.2f}: log-likelihood {lls[-1]:.6g}", flush=True)
    i = int(np.argmax(lls)); t = float(ts[i])
    if 0 < i < len(ts) - 1:
        h0, h1 = ts[i] - ts[i - 1], ts[i + 1] - ts[i]
        if abs(h0 - h1) < 1e-9:
            den = lls[i - 1] - 2 * lls[i] + lls[i + 1]
            if den < 0:
                t = float(np.clip(ts[i] + 0.5 * h0 * (lls[i - 1] - lls[i + 1]) / den, ts[i - 1], ts[i + 1]))
    return t, {round(float(a), 3): v for a, v in zip(ts, lls)}


def cluster_layout(C, seed=0, n_neighbors=None, n_epochs=None, verbose=True, footprint=None, device=None):
    """Count-only cluster-arrangement start for shared beads (square counts C, n x n) -> (Y (n, 2), info). With a polygon
    `footprint`, the layout is stretched towards its proportions as far as the count likelihood prefers (select_stretch;
    needs a GPU for large arrays) and twist-repaired if elongated."""
    t0 = time.time()
    d = prepare(C, seed=seed, verbose=verbose); info = d["info"]
    Yk = embed(d["ind"], d["dist"], d["init"], d["pad_d"], n_neighbors, n_epochs)
    if verbose:
        print(f"  cluster start [{time.time() - t0:6.0f} s] UMAP done", flush=True)
    Y, info["unplaced_after_partners"] = place_leftovers(d["S"], d["core"], Yk)
    del d, Yk          # 12-04: A, A^T and the partner tables (~18 GB on the eye chart) before the stretch likelihoods (peak 55 -> ~40 GB)
    if footprint is not None:
        from . import multilevel as ml
        fp = np.asarray(footprint, float)
        if STRETCH_SELECT and ml.footprint_aspect(fp) <= STRETCH_SELECT_MAX_ASPECT:
            t, info["stretch_ll"] = select_stretch(C, Y, fp, device=device, verbose=verbose)
            Y = partial_stretch(Y, fp, t); info["stretch_t"] = round(t, 3)
        else:
            Y = ml.stretch_to_footprint(np.asarray(Y, float), fp)
        info["start_aspect"] = round(float(ml._aspect(np.asarray(Y, float))), 2)
        aspect = ml.footprint_aspect(fp); info["footprint_aspect"] = round(float(aspect), 2)
        if ml.TWIST_REPAIR and aspect >= ml.TWIST_ASPECT_MIN:
            Y, tinfo = ml.twist_repair(C, np.asarray(Y, float), aspect, verbose=verbose)
            info["twist_repair"] = tinfo
        Y = np.asarray(Y, np.float32)
    info["sec_cluster_start"] = round(time.time() - t0)
    return Y, info


CLUSTER_MAX_ASPECT = 5.0   # start_layout: cluster_layout for footprints up to this aspect, the multilevel start beyond (12-03:
                           # cluster start + stretch 28.7 / 27.5 um on 6:1 / 8:1 strips vs multilevel 17.6 / 13.2)
CLUSTER_DISTINCT = False   # distinct beads (Hu design) use the multilevel start: on the calibrated 12 mm Hu simulation (878k
                           # receivers, ~49 partners each, 20-45% uniform background) cluster_layout_distinct folds the disc
                           # (arrangement consistency .51 vs .77-.84 on SCOPE-like data): start 1092 um, after accumap 994 um
                           # (robust medians; multilevel ~22 um after accumap)
DISC_VERTICES = 128        # disc footprints become this regular polygon for cluster_layout's stretch


def _footprint_polygon(side, diam, footprint):
    from . import multilevel as ml
    d, fp = ml._footprint(side, diam, footprint)
    if isinstance(fp, str):                            # "disc"
        a = np.linspace(0, 2 * np.pi, DISC_VERTICES, endpoint=False); fp = 0.5 * d * np.c_[np.cos(a), np.sin(a)]
    return d, fp


def cluster_layout_distinct(C, footprint, seed=0, device=None, verbose=True, **kw):
    """cluster_layout for distinct receivers and senders (C: receivers x senders): joint nodes (multilevel.joint_nodes),
    cluster_layout on them, each receiver at its node's position (receivers without counts at the centre). Not the default
    (CLUSTER_DISTINCT): folds the 12 mm Hu simulation.
    -> (n_receiver, 2) receiver start, info."""
    from . import multilevel as ml
    t0 = time.time(); lab, S = ml.joint_nodes(C)
    if verbose:
        print(f"  joint nodes: {C.shape[0]:,} receivers + {C.shape[1]:,} senders -> {S.shape[0]:,} nodes, {S.nnz:,} nonzero "
              f"({time.time() - t0:.0f} s)", flush=True)
    Y, info = cluster_layout(S, seed=seed, footprint=footprint, device=device, verbose=verbose, **kw)
    E = np.zeros((C.shape[0], 2), np.float32); ok = lab >= 0
    E[ok] = Y[lab[ok]]
    info["joint_nodes"] = int(S.shape[0])
    return E, info


def start_layout(C, shared=True, side=None, diam=None, footprint=None, seed=0, device="cuda:0", verbose=True):
    """Starting layout for a large array: cluster_layout for shared beads with footprints up to CLUSTER_MAX_ASPECT when
    python-igraph is available, else the multilevel start (multilevel_layout; distinct receivers x senders always
    multilevel_layout_distinct, see CLUSTER_DISTINCT). Footprint as multilevel_layout: square `side`, or `footprint` "disc" (with `diam`) or a
    polygon. -> (n, 2) start (receivers for distinct beads), info (info["start"] = "cluster" or "multilevel")."""
    from . import multilevel as ml
    d, fp = _footprint_polygon(side, diam, footprint)
    aspect = ml.footprint_aspect(fp)
    try:
        import igraph  # noqa: F401
        have_igraph = True
    except ImportError:
        have_igraph = False
    if have_igraph and aspect <= CLUSTER_MAX_ASPECT and (shared or CLUSTER_DISTINCT):
        Y, info = (cluster_layout(C, seed=seed, footprint=fp, device=device, verbose=verbose) if shared else
                   cluster_layout_distinct(C, fp, seed=seed, device=device, verbose=verbose))
        info["start"] = "cluster"
    else:
        if verbose and not have_igraph:
            print("  start_layout: python-igraph not installed -> multilevel start", flush=True)
        Y, info = (ml.multilevel_layout(C, side=side, diam=diam, footprint=footprint, seed=seed, device=device, verbose=verbose)
                   if shared else ml.multilevel_layout_distinct(C, d, footprint=footprint if footprint is not None else
                                                                 (fp if side is not None else "disc"),
                                                                 seed=seed, device=device, verbose=verbose))
        info["start"] = "multilevel"
    return Y, info
