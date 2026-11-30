"""Multilevel starting layout for large arrays (with count_model.LENGTH_REF_UM set), and relocation of misplaced beads.

Coarsening: heavy-edge matching (as in multilevel graph partitioning) on the symmetrized counts, restricted to each node's
MATCH_K strongest size-normalized partners (optionally mutual pairs only, MATCH_MUTUAL), roughly halving the number of nodes
per round until at most `target` super-beads remain; super-bead counts are summed.
Coarsest level: UMAP (paper settings) + accumap. For elongated polygon footprints (aspect >= COARSE_ASPECT_MIN), UMAP's
default spectral initialization folds the array (rectangles longer than ~2:1), so COARSE_RANDOM_TRIES random-init UMAPs are
also tried, each followed by accumap, and the layout with the least density excess (folds crowd beads) is kept.
Back up the levels: each node starts at its coarse node's position and accumap is re-run on every level of at most `finest`
nodes, with LENGTH_REF_UM scaled to that level's node spacing (level_scale); finer levels are prolonged only.
Relocation (polygon footprints): beads outside the posed footprint, or far from all their strongest partners, are moved to the
median of their well-placed strongest partners, from the edge of each misplaced patch inward (relocate, relocate_passes);
applied at the end of the start, and usable on accumap's result.
Twist repair (elongated footprints, aspect >= TWIST_ASPECT_MIN): a segment of a long strip can come out mirrored across the
strip's width (a twist; abrupt or spread over a few hundred um). Each boundary along the layout's long axis is tested by
embedding a window about one strip-width long from its own counts (2-D spectral) and comparing the handedness of the layout's
left and right halves against it; the minority orientation is mirrored back (twist_repair). Applied at the end of the start.

  multilevel_layout(C, footprint=polygon or diam=...)   shared beads -> (n, 2) start, info
  multilevel_layout_distinct(C, diam, footprint=None)   distinct receivers x senders (joint nodes) -> (n_receivers, 2), info
  relocate_passes(C, Y, footprint)                      relocation passes on any layout -> (Y, beads flagged)
  twist_repair(C, Y, aspect)                            mirror twisted segments of a strip layout back -> (Y, info)
Positions are in the caller's units (those of the footprint or diameter)."""
import time, numpy as np, scipy.sparse as sp
from . import count_model as cm


class level_scale:
    """Context: count_model.LENGTH_REF_UM scaled for a level of n_nodes super-beads of an n_beads array by
    sqrt(n_beads / n_nodes) (the node spacing relative to the bead spacing), so local lengths match the nodes:
    coarse levels fall back to the published relative scaling (reference larger than the array)."""
    def __init__(self, n_beads, n_nodes):
        self.f = float(np.sqrt(n_beads / n_nodes))

    def __enter__(self):
        self.old = cm.LENGTH_REF_UM
        if self.old is not None:
            cm.LENGTH_REF_UM = self.old * self.f
        return self

    def __exit__(self, *exc):
        cm.LENGTH_REF_UM = self.old
        return False


COARSE_ASPECT_MIN = 1.5    # footprints at least this elongated: the coarsest level tries the default UMAP (spectral init) and
COARSE_RANDOM_TRIES = 16   # this many random-init UMAPs (UMAP's default epochs), each followed by accumap; keeps the layout with the
COARSE_ELONGATED_SELECT = "density"   # lowest density excess (folds/overlaps crowd beads). Spectral init folds rectangles longer than
                           # ~2:1 (the 2nd long-axis harmonic precedes the short-axis mode). Eye chart 2.4:1 coarsest level
                           # (2,778 nodes), two pools (12 at 500 epochs, 24 at 400): minimum density excess picked the lowest-error
                           # layout both times (255 / 273 um; spectral ~2,350); log-likelihood only once (Spearman 0.79 / 0.43);
                           # near-zero excess in 3/12 random inits at 500 epochs vs 2/24 at 400.


def _aspect(P):
    """Principal-axis aspect ratio (1st-99th percentile extents) of a point set."""
    P = np.asarray(P, float); P = P - P.mean(0)
    _, V = np.linalg.eigh(np.cov(P.T)); Z = P @ V
    ext = np.percentile(Z, 99, 0) - np.percentile(Z, 1, 0)
    return float(max(ext) / max(min(ext), 1e-12))


def footprint_aspect(sq):
    """Aspect ratio of a polygon footprint (points sampled inside it), as _aspect; None for "disc" or no footprint."""
    if sq is None or isinstance(sq, str):
        return None
    from matplotlib.path import Path
    sq = np.asarray(sq, float); lo, hi = sq.min(0), sq.max(0)
    g = np.stack(np.meshgrid(np.linspace(lo[0], hi[0], 200), np.linspace(lo[1], hi[1], 200)), -1).reshape(-1, 2)
    return _aspect(g[Path(sq).contains_points(g)])


def _graph_fiedler(Cc, k):
    """First nontrivial eigenvector (normalized Laplacian, log1p weights) of the graph of each node's k strongest partners."""
    from scipy.sparse.linalg import eigsh
    S = sparsify(Cc, k); W = (S + S.T).tocsr().astype(float); W.setdiag(0); W.eliminate_zeros(); W.data = np.log1p(W.data)
    d = np.asarray(W.sum(1)).ravel(); Dm = sp.diags(1 / np.sqrt(np.maximum(d, 1e-12)))
    w, U = eigsh(sp.eye(W.shape[0]) - Dm @ W @ Dm, k=3, sigma=-1e-3, which="LM")
    return (Dm @ U[:, np.argsort(w)])[:, 1]


def _footprint_fiedler(fp, n_pts=6000, seed=1):
    """Points sampled inside a footprint polygon and the first nontrivial eigenvector of their 8-NN graph."""
    from matplotlib.path import Path
    from scipy.spatial import cKDTree
    from scipy.sparse.linalg import eigsh
    fp = np.asarray(fp, float); lo, hi = fp.min(0), fp.max(0); rng = np.random.default_rng(seed); pts, n = [], 0
    while n < n_pts:
        q = rng.uniform(lo, hi, (n_pts, 2)); q = q[Path(fp).contains_points(q)]; pts.append(q); n += len(q)
    G = np.concatenate(pts)[:n_pts]
    _, ii = cKDTree(G).query(G, 9); r = np.repeat(np.arange(len(G)), 8)
    A = sp.csr_matrix((np.ones(len(r)), (r, ii[:, 1:].ravel())), shape=(len(G), len(G))); A = ((A + A.T) > 0).astype(float)
    Dm = sp.diags(1 / np.sqrt(np.asarray(A.sum(1)).ravel()))
    w, U = eigsh(sp.eye(len(G)) - Dm @ A @ Dm, k=3, sigma=-1e-3, which="LM")
    return G, (Dm @ U[:, np.argsort(w)])[:, 1]


COARSE_FIEDLER = True   # polygon footprints: coarsest candidates started from the coarse graph's Fiedler vector (which orders the
                        # nodes along an elongated array even when the graph is noisy): "fiedler" = Fiedler rank as the long-axis
                        # coordinate; "fp-match" = nodes placed, in Fiedler order, onto footprint points in the order of the
                        # footprint's own Fiedler vector (follows bends, e.g. an L). Shape tests (coarsest level, after accumap):
                        # 2.4:1 spectral 1,659 / fiedler 48 / fp-match 168 um; 4:1 1,566 / 28 / 26 um.


COARSE_STRETCH = True   # elongated polygon footprints: also try each Fiedler / fp-match candidate after an affine map of its
                        # principal axes onto the footprint's (stretch_to_footprint). UMAP layouts come out much rounder than
                        # long arrays, and the coarsest accumap (local warp) can't stretch them, so the density prior folds
                        # them into the footprint. 11-27, coarsest level after accumap, fiedler k10 without / with stretch:
                        # 6:1 2,153 / 47 um (final start 2,094 -> 38.6 um), 5:1 2,110 / 40 um (1,502 -> 43.5 um). Not a
                        # fix for U-shapes (an affine map can't straighten a bend).


def stretch_to_footprint(Y, fp, n_pts=200000, seed=0):
    """Affine map of a layout's principal axes onto a footprint polygon's: whiten Y in its principal frame, then scale each
    axis to the footprint's spread along its matching (same-rank) principal axis. Orientation is the footprint's principal
    frame; accumap poses the footprint itself."""
    from matplotlib.path import Path
    fp = np.asarray(fp, float); lo, hi = fp.min(0), fp.max(0)
    P = np.random.default_rng(seed).uniform(lo, hi, (n_pts, 2)); P = P[Path(fp).contains_points(P)]
    lf = np.linalg.eigvalsh(np.cov(P.T))
    Y = np.asarray(Y, float); Yc = Y - Y.mean(0); ly, Vy = np.linalg.eigh(np.cov(Yc.T))
    return ((Yc @ Vy) / np.sqrt(ly) * np.sqrt(lf)).astype(np.float32)


def coarse_candidates(Cs, seed, target_aspect=None, Cc=None, footprint=None):
    """Coarsest-level UMAP starts: [(name, layout)], the default (spectral init); for polygon footprints (COARSE_FIEDLER) UMAPs
    initialized from the Fiedler vector of Cc (Fiedler rank; footprint matched); for elongated footprints also
    COARSE_RANDOM_TRIES random-init UMAPs (cm.umap_layout settings, UMAP's default epochs)."""
    out = [(f"spectral s{seed}", cm.umap_layout(Cs, seed=seed, shared=True))]
    poly = footprint is not None and not isinstance(footprint, str)
    elongated = target_aspect is not None and target_aspect >= COARSE_ASPECT_MIN
    if not ((poly and COARSE_FIEDLER and Cc is not None) or (elongated and COARSE_RANDOM_TRIES)):
        return out
    import umap
    S = (Cs + Cs.T).tocsr().astype(np.float32); S.data = np.log1p(S.data)

    def run(init, s):
        return umap.UMAP(random_state=s, metric="cosine", n_neighbors=25, min_dist=0.99, n_components=2,
                         init=init).fit_transform(S).astype(np.float32)
    if poly and COARSE_FIEDLER and Cc is not None:
        m = Cs.shape[0]; rng = np.random.default_rng(seed)
        G, gf = _footprint_fiedler(footprint, seed=seed + 1); order_g = np.argsort(gf)
        for k in (10, 30):
            try:
                f = _graph_fiedler(Cc, k)
            except Exception:                          # (eigensolver failure on a degenerate graph: skip)
                continue
            order_n = np.argsort(f)
            if k == 10:                                # Fiedler rank as the long-axis coordinate
                y = (np.argsort(order_n) / m - 0.5) * 10.0
                asp = target_aspect if target_aspect else 1.0
                out.append((f"fiedler k{k}", run(np.c_[rng.normal(0, 10.0 / asp / 4, m), y], seed)))
            pos = np.empty((m, 2)); idx = np.linspace(0, len(G) - 1, m).round().astype(int)
            pos[order_n] = G[order_g[idx]] + rng.normal(0, 1e-3 * np.ptp(G, 0).max(), (m, 2))
            out.append((f"fp-match k{k}", run((pos - pos.mean(0)) / pos.std() * 3.0, seed)))
        if elongated and COARSE_STRETCH:              # stretched copies, before the random tries
            out += [(f"{name} stretched", stretch_to_footprint(E, footprint)) for name, E in out
                    if name.startswith(("fiedler", "fp-match"))]
    if elongated and COARSE_RANDOM_TRIES:
        for t in range(COARSE_RANDOM_TRIES):
            out.append((f"random s{seed + 1 + t}", run("random", seed + 1 + t)))
    return out


RELOCATE_K = 10            # relocation: strongest partners per node used to place misplaced nodes
RELOCATE_MIN_GOOD = 3      # a misplaced node is placed once this many of its strongest partners are well placed
RELOCATE_POSE_FRAC = 0.97  # footprint posed to contain this fraction of nodes, then widened by RELOCATE_MARGIN of its short side;
RELOCATE_MARGIN = 0.01     # nodes outside it are misplaced (eye chart, after accumap: margin 0.03 / 0.01 / 0.005 -> beads > 1 mm
                           # 0.47 / 0.07 / 0.01%, robust median 50.0 / 50.8 / 50.9 um: edge beads pulled to their partners)
RELOCATE_DIST = 4.0        # ... as are nodes farther than this many median partner distances from their partners' median
RELOCATE_FLOOR = 0.02      # (and at least this fraction of the footprint's short side, if a polygon footprint is given)
RELOCATE_MAX_OUTSIDE = 0.15   # outside test used only if the posed footprint leaves at most this fraction of nodes outside
RELOCATE_AFTER = True          # for callers (e.g. run scripts): also relocate accumap's result (polygon footprints)
RELOCATE_PASSES = (4.0, 3.0)   # multilevel start, polygon footprints: relocation passes on the beads at the end (RELOCATE_DIST per
                               # pass; footprint test in the first). Eye chart run-6 result: beads > 1 mm 2.53% -> 0.84% -> 0.52%
                               # (flagged beads 16.8 mm -> 126 um); () = off


def relocate(C, Y, footprint=None, verbose=True, outside=True):
    """Move misplaced nodes (outside the posed footprint, or far from all their strongest partners) to the median of their
    well-placed strongest partners, from the boundary of each misplaced patch inward (a node is placed once
    RELOCATE_MIN_GOOD of its RELOCATE_K strongest partners are well placed; placed nodes count as well placed in later
    rounds), so coherent misplaced patches are moved piece by piece. -> (Y, number relocated)"""
    C = sp.csr_matrix(C)
    r, c = _topk_nb(C.indptr, C.indices, C.data, int(RELOCATE_K))   # native dtypes (64-bit copies: +16 B per nonzero)
    n = C.shape[0]
    order = np.argsort(r, kind="stable"); r, c = r[order], c[order]
    ptr = np.zeros(n + 1, np.int64); np.add.at(ptr, r + 1, 1); ptr = np.cumsum(ptr)
    Y = np.array(Y, float)
    med = np.full((n, 2), np.nan)
    for i in range(n):                                  # partners' median position per node
        if ptr[i + 1] > ptr[i]:
            med[i] = np.median(Y[c[ptr[i]:ptr[i + 1]]], 0)
    d = np.linalg.norm(Y - med, axis=1)
    thr = RELOCATE_DIST * np.nanmedian(d)
    poly = footprint is not None and not isinstance(footprint, str)
    if poly:
        from matplotlib.path import Path
        fpa = np.asarray(footprint, float)
        posed = cm._pose_polygon(Y, fpa - cm.polygon_centroid(fpa), frac=RELOCATE_POSE_FRAC)
        ctr = cm.polygon_centroid(posed); V = posed - ctr
        short = float(np.sqrt(np.linalg.eigvalsh(np.cov(V.T))[0]) * 2 * np.sqrt(3))
        thr = max(thr, RELOCATE_FLOOR * short)          # prolonged starts: beads of a node coincide, so the median is ~0
    bad = np.isfinite(d) & (d > thr)
    if poly and outside:
        grown = ctr + V * (1 + 2 * RELOCATE_MARGIN * short / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9))
        out_ = ~Path(grown).contains_points(Y)
        if out_.mean() <= RELOCATE_MAX_OUTSIDE:         # a pose that leaves many nodes outside has failed (layout not
            bad |= out_                                 # shaped like the footprint): skip the outside test
        elif verbose:
            print(f"  relocate: footprint pose left {100 * out_.mean():.0f}% of nodes outside; outside test skipped", flush=True)
    n_bad = int(bad.sum())
    good = ~bad
    for _ in range(1000):
        idx = np.nonzero(~good)[0]
        if not len(idx):
            break
        moved = []
        for i in idx:
            nb = c[ptr[i]:ptr[i + 1]]; g = nb[good[nb]]
            if len(g) >= RELOCATE_MIN_GOOD:
                moved.append((i, np.median(Y[g], 0)))
        if not moved:
            break
        for i, p in moved:
            Y[i] = p; good[i] = True
    if verbose:
        print(f"  relocate: {n_bad:,} misplaced nodes ({100 * n_bad / n:.2f}%), {int(good.sum() - (n - n_bad)):,} relocated", flush=True)
    return Y, n_bad


COARSE_STOP_AT_ZERO = True   # density selection, serial path: stop at the first candidate with zero density excess. Selection
                             # keeps the first lowest score (strict <), so no later candidate can replace it (for the same
                             # scores; GPU runs vary slightly, so a rerun can pick another zero-excess candidate). 3 x 7.2 mm
                             # notebook array, 11-25, off / on: seed 0 794 / 559 s (6 of 10 candidates run), robust median
                             # 23.25 / 23.86 um; seed 1 797 / 376 s (2 of 10), 26.76 / 26.87 um (same candidate kept)
COARSE_DEVICES = None   # e.g. ["cuda:0", "cuda:1"]: the coarsest candidates (accumap each) run in worker processes, one per device
                        # (processes, not threads: reconstruct sets module-level state). None: one after another on `device`.
                        # Workers are spawned and re-import the calling script: guard its code with if __name__ == "__main__":

_W_SETTINGS = {}


def _settings_snapshot():
    """count_model's simple module settings (upper-case names) in effect, for worker processes."""
    out = {}
    for k, v in vars(cm).items():
        if k.isupper() and (v is None or isinstance(v, (bool, int, float, str, tuple))):
            out[k] = v
    out["MULTI_GPU"] = None
    return out


def _worker_init(settings):
    for k, v in settings.items():
        setattr(cm, k, v)


def _coarse_job(Cs, Ec, diam, sq, device, select):
    """One coarsest candidate in a worker: accumap from Ec, scored as in multilevel_layout. -> (score, layout)"""
    Yk = np.asarray(cm.reconstruct(Cs, Ec, diam, shared=True, rounds=1, footprint=sq, verbose=False, device=device,
                                   n_starts=COARSE_STARTS)["receivers"], float)
    sc = density_excess(Yk) if select == "density" else -cm.log_likelihood(Cs, Yk, diam, shared=True, device=device)
    return sc, Yk


COARSE_STARTS = 1  # UMAP starts at the coarsest level (accumap n_starts: the highest-likelihood layout is kept)
COARSE_SEEDS = 1   # UMAP seeds tried at the coarsest level, each followed by accumap; the best by COARSE_SELECT is kept
COARSE_SELECT = "density"   # "density": least density excess (fraction of nodes above 1.6x the median 10-NN density;
                            # folded regions overlap their neighbours); "loglik": highest maximized log-likelihood


def density_excess(Y):
    """Fraction of nodes whose local density (10-NN) exceeds 1.6x the median (overlap from folds)."""
    from scipy.spatial import cKDTree
    Y = np.asarray(Y, float); Y = Y[np.isfinite(Y).all(1)]
    rho = 1 / cKDTree(Y).query(Y, 11)[0][:, -1] ** 2
    return float((rho > 1.6 * np.median(rho)).mean())
SPARSIFY_K = 30   # coarse levels: keep each node's SPARSIFY_K strongest partners (union over both directions) before
                  # reconstructing; super-beads pool background counts, so coarse graphs are nearly dense (18 mm: 61%
                  # of pairs at 17k nodes, 100% at 4.3k) and the neighbour signal is diluted. None: keep all.


def sparsify(Cc, k=None, mutual=False):
    """Counts of each node's k strongest partners (by symmetrized count), union over both directions (mutual=True:
    only pairs each in the other's k strongest)."""
    k = SPARSIFY_K if k is None else k
    if k is None:
        return Cc
    Cc = Cc.tocsr()
    if not Cc.has_sorted_indices:
        Cc = Cc.copy(); Cc.sort_indices()
    T = Cc.tocsc()                                     # column i of Cc = row i of Cc^T (sorted)
    # each row's top k by symmetrized count, merging row i of Cc and of Cc^T on the fly: no Cc + Cc^T, no 64-bit copies
    # (11-27: the old path peaked at +61 B per nonzero on the full 18 mm matrix, 27 GB; same selection, test_sparsify.py)
    r, c = _topk_sym_nb(Cc.indptr, Cc.indices, Cc.data, T.indptr, T.indices, T.data, int(k))
    del T
    M = sp.csr_matrix((np.ones(len(r), bool), (r, c)), shape=Cc.shape)
    M = (M.multiply(M.T) if mutual else (M + M.T)).astype(bool).tocsr(); M.sort_indices()
    keep = _in_pattern_nb(Cc.indptr, Cc.indices, M.indptr, M.indices)
    indptr = np.zeros(Cc.shape[0] + 1, np.int64); np.cumsum(_row_counts_nb(Cc.indptr, keep), out=indptr[1:])
    out = sp.csr_matrix((Cc.data[keep], Cc.indices[keep], indptr), shape=Cc.shape)
    out.eliminate_zeros()
    return out


try:                                                   # compiled per-node loops (numba); pure Python otherwise
    from numba import njit
except Exception:                                      # pragma: no cover
    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]


@njit(cache=True)
def _heavy_edge_nb(indptr, indices, data, order):
    n = len(indptr) - 1; match = np.full(n, -1, np.int64)
    for i in order:
        if match[i] >= 0:
            continue
        best, bw = -1, -1.0
        for p in range(indptr[i], indptr[i + 1]):
            j = indices[p]
            if match[j] < 0 and j != i and data[p] > bw:
                bw = data[p]; best = j
        if best >= 0:
            match[i] = best; match[best] = i
        else:
            match[i] = i
    return match


@njit(cache=True)
def _topk_nb(indptr, indices, data, k):
    n = len(indptr) - 1; cnt = np.zeros(n, np.int64)
    for i in range(n):
        cnt[i] = min(k, indptr[i + 1] - indptr[i])
    off = np.zeros(n + 1, np.int64)
    for i in range(n):
        off[i + 1] = off[i] + cnt[i]
    rows = np.empty(off[n], np.int64); cols = np.empty(off[n], np.int64)
    for i in range(n):
        a, b = indptr[i], indptr[i + 1]
        if b > a:
            sel = np.argsort(-data[a:b])[:cnt[i]]
            for t in range(cnt[i]):
                rows[off[i] + t] = i; cols[off[i] + t] = indices[a + sel[t]]
    return rows, cols


@njit(cache=True)
def _topk_sym_nb(ip, ix, dx, jp, jx, dj, k):
    """Per row i, the k largest (sorted by column, ties as np.argsort) of the merged row i of A and of A^T (A^T row i given
    as A's CSC column i), summed where both have a column, diagonal and zeros dropped. -> (rows, cols)."""
    n = len(ip) - 1; cnt = np.zeros(n, np.int64)
    width = 0
    for i in range(n):
        width = max(width, (ip[i + 1] - ip[i]) + (jp[i + 1] - jp[i]))
    bc = np.empty(width, np.int64); bv = np.empty(width, np.float64)
    rows_l = np.empty(n * k, np.int64); cols_l = np.empty(n * k, np.int64); m = 0
    for i in range(n):
        a, ae, b, be = ip[i], ip[i + 1], jp[i], jp[i + 1]; L = 0
        while a < ae or b < be:
            if b >= be or (a < ae and ix[a] < jx[b]):
                col = ix[a]; v = np.float64(dx[a]); a += 1
            elif a >= ae or jx[b] < ix[a]:
                col = jx[b]; v = np.float64(dj[b]); b += 1
            else:
                col = ix[a]; v = np.float64(dx[a]) + np.float64(dj[b]); a += 1; b += 1
            if col != i and v != 0:
                bc[L] = col; bv[L] = v; L += 1
        if L > 0:
            sel = np.argsort(-bv[:L])[:min(k, L)]
            for t in range(len(sel)):
                rows_l[m] = i; cols_l[m] = bc[sel[t]]; m += 1
    return rows_l[:m], cols_l[:m]


@njit(cache=True)
def _in_pattern_nb(ip, ix, mp, mx):
    """Boolean mask over A's stored entries: is (i, ix) in the pattern of M (both CSR, sorted)."""
    keep = np.zeros(len(ix), np.bool_)
    for i in range(len(ip) - 1):
        a, b, be = ip[i], mp[i], mp[i + 1]
        while a < ip[i + 1] and b < be:
            if ix[a] < mx[b]:
                a += 1
            elif mx[b] < ix[a]:
                b += 1
            else:
                keep[a] = True; a += 1; b += 1
    return keep


@njit(cache=True)
def _row_counts_nb(ip, keep):
    n = len(ip) - 1; out = np.zeros(n, np.int64)
    for i in range(n):
        s = 0
        for p in range(ip[i], ip[i + 1]):
            s += keep[p]
        out[i] = s
    return out


@njit(cache=True)
def _argmax_rows_nb(indptr, indices, data):
    n = len(indptr) - 1; out = np.full(n, -1, np.int64)
    for i in range(n):
        a, b = indptr[i], indptr[i + 1]
        if b > a:
            best = a
            for p in range(a + 1, b):
                if data[p] > data[best]:
                    best = p
            out[i] = indices[best]
    return out


def _footprint(side=None, diam=None, footprint=None):
    """(diameter, footprint for count_model.reconstruct) from a square side, or an explicit footprint: "disc" (needs diam) or a
    polygon (k, 2) in caller units, whose diameter (largest vertex distance) is used when diam is not given."""
    if side is not None:
        return side * np.sqrt(2), np.array([[0, 0], [side, 0], [side, side], [0, side]], float) - side / 2
    if footprint is None or (isinstance(footprint, str) and footprint == "disc"):
        assert diam is not None, "a disc footprint needs diam"
        return float(diam), "disc"
    fp = np.asarray(footprint, float); fp = fp - cm.polygon_centroid(fp)
    d = float(np.max(np.linalg.norm(fp[:, None] - fp[None], axis=-1))) if diam is None else float(diam)
    return d, fp


def heavy_edge_round(S, rng):
    """One matching round on symmetric S (CSR, zero diagonal): cluster label per node."""
    n = S.shape[0]
    match = _heavy_edge_nb(S.indptr.astype(np.int64), S.indices.astype(np.int64), S.data.astype(np.float64), rng.permutation(n).astype(np.int64))
    rep = np.minimum(np.arange(n), match)
    _, lab = np.unique(rep, return_inverse=True)
    return lab


FULL_BELOW = 70000   # with PRUNE_K0: levels with at most this many nodes (the ones multilevel_layout reconstructs) carry full
                     # aggregated counts; larger levels carry the pruned matching graph only (raised to `finest` when larger)
LIGHT_ABOVE = 70000          # multilevel_layout levels with more nodes than this (reached with a larger `finest`) use a light
LIGHT_FIT_ITERS = 100        # schedule: finest warp grid only (LIGHT_WARP_SCHEDULE, None = last entry of WARP_SCHEDULE), one pass
LIGHT_REFINE_ROUNDS = 2      # (no isotropy stage), a short kernel fit and capped refinement -- they only need to sort out local
LIGHT_WARP_SCHEDULE = None   # arrangement under a global shape the coarser levels already set
PRUNE_K0 = 30   # coarsen() first keeps each node's PRUNE_K0 strongest partners (count matrix symmetrized); the scipy operations
                # on the full matrix (443M nonzeros at 18 mm) dominated coarsening time. None: no pruning
MATCH_WEIGHT = "sqrt"   # edge weight for MATCH_K: "sqrt" (count / sqrt(size_i size_j)) or "excess" (count minus the
                        # background expectation k_i k_j / sum k, as in modularity)
MATCH_MUTUAL = False    # True: mutual_round (pairs only of mutual MATCH_K-strongest neighbours; leftovers join their
                        # strongest neighbour's group)
MATCH_K = 6   # heavy-edge matching only among each node's MATCH_K strongest size-normalized neighbours (count /
              # sqrt(size_i size_j)); None: all neighbours (the original rule). Unrestricted matching merged distant pieces
              # through pooled background counts (coarsest nodes with members > 1 mm away: Hu 12 mm 91%, shared 18 mm 42%).


def mutual_round(W, rng):
    """One coarsening round on symmetric weights W (each node's MATCH_K strongest kept, union): heavy-edge matching
    restricted to mutual pairs (each among the other's MATCH_K strongest), then every node left unmatched joins the
    group of its single strongest neighbour (instead of pairing with whatever free node remains)."""
    n = W.shape[0]
    Wm = W.multiply(sparsify(W, MATCH_K, mutual=True) > 0).tocsr()        # mutual edges only
    lab = heavy_edge_round(Wm, rng)                                          # pairs; unmatched nodes are singletons
    cnt = np.bincount(lab)
    single = np.flatnonzero(cnt[lab] == 1)
    strongest = _argmax_rows_nb(W.indptr.astype(np.int64), W.indices.astype(np.int64), W.data.astype(np.float64))
    ok = strongest[single] >= 0
    lab[single[ok]] = lab[strongest[single[ok]]]                             # join the strongest neighbour's group
    _, lab = np.unique(lab, return_inverse=True)
    return lab


def coarsen(C, target=5000, seed=0, verbose=True, keep_levels=False, level_k=None):
    """Labels (bead -> super-bead) and the coarse count matrix; keep_levels: also the list of (labels, counts) of
    every level (labels map level k-1 nodes to level k nodes; level 0 = beads). level_k: full-count levels are stored as
    sparsify(counts, level_k) (only the current full level is held for aggregating the next; 11-27: the full levels held
    6.0 GB at 18 mm, 1.7x the bead counts, e.g. 272M nonzeros at 53,632 nodes)."""
    rng = np.random.default_rng(seed)
    C = C.tocsr(); lab = np.arange(C.shape[0]); Cc = C; levels = []
    Cfull = None                                        # full counts of the current level (once at or below FULL_BELOW nodes)
    if PRUNE_K0 is not None:                            # matching only uses a node's strongest partners: prune once
        Cc = sparsify(C, PRUNE_K0)                      # (symmetric union) so the matching levels are cheap
        if verbose:
            print(f"  coarsen: pruned to each node's {PRUNE_K0} strongest partners: {C.nnz:,} -> {Cc.nnz:,} nonzero", flush=True)
    size = np.ones(C.shape[0])                          # beads per node
    while Cc.shape[0] > target:
        t0 = time.time()
        Sc = (Cc + Cc.T).tocsr(); Sc.setdiag(0); Sc.eliminate_zeros()
        if MATCH_K is not None:
            r_ = np.repeat(np.arange(Sc.shape[0]), np.diff(Sc.indptr))
            if MATCH_WEIGHT == "excess":               # count above its expectation from node totals alone (background)
                k_ = np.asarray(Sc.sum(1)).ravel(); w = Sc.data - k_[r_] * k_[Sc.indices] / k_.sum()
                w = np.maximum(w, 0.0)
            else:                                      # "sqrt": count / sqrt(size_i size_j)
                w = Sc.data / np.sqrt(size[r_] * size[Sc.indices])
            Sc = sp.csr_matrix((w, Sc.indices, Sc.indptr), shape=Sc.shape); Sc.eliminate_zeros()
            Sc = sparsify(Sc, MATCH_K)
        if MATCH_MUTUAL:
            l = mutual_round(Sc, rng)
        else:
            l = heavy_edge_round(Sc, rng)
        size = np.bincount(l, size)
        P = sp.csr_matrix((np.ones(len(l), np.float32), (np.arange(len(l)), l)))
        Cc = (P.T @ Cc @ P).tocsr(); Cc.setdiag(0); Cc.eliminate_zeros()
        lab = l[lab]
        if PRUNE_K0 is not None:
            # the coarse reconstructions need full counts (pruned graphs keep only adjacent nodes): aggregate the full
            # matrix once, directly to the first level at or below FULL_BELOW nodes, then level by level from there
            if Cfull is None and Cc.shape[0] <= FULL_BELOW:
                Pt = sp.csr_matrix((np.ones(len(lab), np.float32), (np.arange(len(lab)), lab)), shape=(len(lab), Cc.shape[0]))
                Cfull = (Pt.T @ C @ Pt).tocsr(); Cfull.setdiag(0); Cfull.eliminate_zeros()
            elif Cfull is not None:
                Cfull = (P.T @ Cfull @ P).tocsr(); Cfull.setdiag(0); Cfull.eliminate_zeros()
        levels.append((l, (sparsify(Cfull, level_k) if level_k is not None else Cfull) if Cfull is not None else Cc))
        if verbose:
            print(f"  coarsen: {len(l):,} -> {Cc.shape[0]:,} nodes ({time.time() - t0:.0f} s)", flush=True)
        if Cc.shape[0] > 0.9 * len(l):
            break
    Cout = Cfull if Cfull is not None else Cc
    return (lab, Cout, levels) if keep_levels else (lab, Cout)


PROLONG = "own"   # "own": each node at its own coarse node's position (diag_prolong.py: 3x lower error than "mean" at 18 mm);
                  # "mean": count-weighted mean position of all partners' coarse nodes (pulled to the centre by background counts)


def prolong(C_fine, labels, Y_coarse, how=None):
    """Positions for the nodes of a finer level from the coarse positions (PROLONG)."""
    if (how or PROLONG) == "own":
        return np.asarray(Y_coarse, np.float32)[labels]
    S = (C_fine + C_fine.T).tocsr(); S = S + sp.identity(S.shape[0], format="csr") * float(np.median(S.data))
    P = sp.csr_matrix((np.ones(len(labels)), (np.arange(len(labels)), labels)), shape=(len(labels), len(Y_coarse)))
    W = S @ P
    W = sp.diags(1 / np.asarray(W.sum(1)).ravel()) @ W
    return np.asarray(W @ Y_coarse, np.float32)


def multilevel_layout(C, side=None, target=5000, finest=70000, seed=0, device="cuda:0", verbose=True, target_beads=None, on_level=None,
                      diam=None, footprint=None, n_beads=None):
    """Multilevel start: coarsen to <= target nodes; reconstruct the coarsest level (UMAP + accumap); then, level by
    level back up, prolong and re-run accumap on that level's counts, while the level has <= finest nodes; finally
    prolong to the beads. Each level runs with LENGTH_REF_UM scaled to its node spacing (level_scale).
    side: square array; or footprint: "disc" (with diam) or a polygon in caller units (diam derived if not given).
    n_beads: beads behind C's nodes (default C.shape[0]).
    -> (n, 2) start in caller units, info."""
    if target_beads is not None:                       # coarsest nodes of about target_beads beads each
        target = C.shape[0] / target_beads
    global FULL_BELOW
    keep_full = FULL_BELOW
    FULL_BELOW = max(FULL_BELOW, int(min(finest, C.shape[0] - 1)))   # every level reconstructed needs full aggregated counts
    try:
        lab, Cc, levels = coarsen(C, target, seed, verbose, keep_levels=True, level_k=SPARSIFY_K)   # levels pre-sparsified
    finally:
        FULL_BELOW = keep_full
    diam, sq = _footprint(side, diam, footprint)        # square side, disc + diam, or any polygon (caller units)
    t0 = time.time(); n = C.shape[0] if n_beads is None else n_beads   # beads behind the nodes (level scaling)
    with level_scale(n, Cc.shape[0]):
        Cs = sparsify(Cc)
        best = None
        fa = footprint_aspect(sq)
        cands = [c for k in range(COARSE_SEEDS) for c in coarse_candidates(Cs, seed + 1000 * k, fa, Cc=Cc, footprint=sq)]
        poly = sq is not None and not isinstance(sq, str)
        select = COARSE_ELONGATED_SELECT if (poly and len(cands) > COARSE_SEEDS) else COARSE_SELECT
        if on_level is not None:                       # diagnostic hook: coarsest UMAP before accumap
            on_level(f"{len(levels)} umap", cands[0][1], levels)
        if COARSE_DEVICES and len(cands) > 1:          # candidates in worker processes, one per device
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            ctx = mp.get_context("spawn"); st = _settings_snapshot()
            pools = [ProcessPoolExecutor(1, mp_context=ctx, initializer=_worker_init, initargs=(st,)) for _ in COARSE_DEVICES]
            try:
                futs = [pools[k % len(pools)].submit(_coarse_job, Cs, Ec, diam, sq, COARSE_DEVICES[k % len(pools)], select)
                        for k, (name, Ec) in enumerate(cands)]
                scored = [(f.result(), name) for f, (name, _) in zip(futs, cands)]
            finally:
                for pl in pools:
                    pl.shutdown()
        else:
            scored = []
            for name, Ec in cands:
                Yk = np.asarray(cm.reconstruct(Cs, Ec, diam, shared=True, rounds=1, footprint=sq,
                                               verbose=False, device=device, n_starts=COARSE_STARTS)["receivers"], float)
                sc = 0.0 if len(cands) == 1 else (density_excess(Yk) if select == "density" else
                                                  -cm.log_likelihood(Cs, Yk, diam, shared=True, device=device))
                scored.append(((sc, Yk), name))
                if COARSE_STOP_AT_ZERO and select == "density" and len(cands) > 1 and sc <= 0:
                    if verbose and len(scored) < len(cands):
                        print(f"  coarsest {name}: density excess 0, remaining {len(cands) - len(scored)} candidates skipped",
                              flush=True)
                    break
        for (sc, Yk), name in scored:                  # selection at the coarsest level (seeds and/or random inits)
            if verbose and len(cands) > 1:
                print(f"  coarsest {name}: {select} score {sc:.6g}", flush=True)
            if best is None or sc < best[0]:
                best = (sc, Yk, name)
        Y = best[1]
        if verbose and len(cands) > 1:
            print(f"  coarsest: kept {best[2]} ({select})", flush=True)
    if verbose:
        print(f"  level {len(levels)}: {Cc.shape[0]:,} nodes reconstructed ({time.time() - t0:.0f} s)", flush=True)
    if on_level is not None:                           # diagnostic hook: (level, layout, levels)
        on_level(len(levels), Y, levels)
    for lev in range(len(levels) - 1, -1, -1):          # levels[i] = (labels level i -> i+1, counts of level i+1)
        C_lev = C.tocsr() if lev == 0 else levels[lev - 1][1]
        Y = prolong(C_lev, levels[lev][0], Y)
        if 0 < lev and C_lev.shape[0] <= finest:       # intermediate level small enough: re-run accumap on it
            t0 = time.time()
            light = LIGHT_ABOVE is not None and C_lev.shape[0] > LIGHT_ABOVE
            kw = dict(n_passes=1, fit_iters=LIGHT_FIT_ITERS, refine_rounds=LIGHT_REFINE_ROUNDS) if light else {}
            old_sched = cm.WARP_SCHEDULE
            if light:                                  # finest warp grid only (the coarser levels fixed the global shape)
                cm.WARP_SCHEDULE = tuple(LIGHT_WARP_SCHEDULE) if LIGHT_WARP_SCHEDULE else (cm.WARP_SCHEDULE[-1],)
            try:
                with level_scale(n, C_lev.shape[0]):
                    Y = np.asarray(cm.reconstruct(C_lev, Y, diam, shared=True, rounds=1, footprint=sq, verbose=False, device=device,
                                                  **kw)["receivers"], float)
            finally:
                cm.WARP_SCHEDULE = old_sched
            if verbose:
                print(f"  level {lev}: {C_lev.shape[0]:,} nodes reconstructed{' (light)' if light else ''} ({time.time() - t0:.0f} s)",
                      flush=True)
            if on_level is not None:
                on_level(lev, Y, levels)
    Y, n_reloc = relocate_passes(C, Y, sq, verbose)    # misplaced patches (beads) moved next to their well-placed partners
    Y = spread_stacks(Y, seed=seed, verbose=verbose)    # beads sharing a position (prolonged nodes, relocation medians) spread out
    Y, tw = twist_repair(C, Y, fa, verbose=verbose)     # strip segments mirrored across the width, mirrored back
    return Y.astype(np.float32), {"coarse_nodes": int(Cc.shape[0]), "relocated": int(n_reloc), "twist_bins": tw["flipped_bins"]}


TWIST_REPAIR = True       # 11-27, after COARSE_STRETCH: 5:1-8:1 strips (6 cases) kept one mirrored segment each, 5-17% of beads
TWIST_ASPECT_MIN = 3.0    # > 1 mm; repair on the start -> 0.01-0.6% (final, after accumap + relocation: 0.0-0.4%, medians
TWIST_BINS = 40           # 17-23 um, were 20-58); 2.4:1-4:1 rectangles: nothing flagged. Bins along the layout's long axis.
TWIST_MAX_GROUPS = 4      # more twists than this = not a strip-like layout (e.g. a crumpled 12:1 start): leave it alone
TWIST_MIN_WINDOW = 200    # beads per window, at least


def _spectral2(A):
    from scipy.sparse.linalg import eigsh
    A = A.maximum(A.T).tocsr(); d = np.asarray(A.sum(1)).ravel(); d[d == 0] = 1
    Dm = sp.diags(1 / np.sqrt(d)); w, V = eigsh(Dm @ A @ Dm, k=3, which="LA", tol=1e-6, maxiter=5000)
    return (V[:, np.argsort(-w)] / np.sqrt(d)[:, None])[:, 1:3]


def _affine_det_sign(P, Q):
    P1 = np.c_[P - P.mean(0), np.ones(len(P))]
    M = np.linalg.lstsq(P1, Q - Q.mean(0), rcond=None)[0]
    return np.sign(np.linalg.det(M[:2]))


def twist_repair(C, Y, aspect, n_bins=None, verbose=True):
    """Mirror twisted segments of a strip layout back (see module docstring). aspect = the footprint's aspect ratio (repair
    only if >= TWIST_ASPECT_MIN and the layout itself is at least half as elongated). C: shared-bead counts (n x n).
    -> (Y, info) with info["flipped_bins"] (of n_bins along the layout's long axis) and info["flags"] (flagged boundaries)."""
    info = {"flipped_bins": [], "flags": []}
    Y = np.asarray(Y, float)
    if not TWIST_REPAIR or aspect is None or aspect < TWIST_ASPECT_MIN:
        return Y.astype(np.float32), info
    n_bins = TWIST_BINS if n_bins is None else n_bins
    ok = np.isfinite(Y).all(1); c0 = Y[ok].mean(0); Vt = np.linalg.svd(Y[ok] - c0, full_matrices=False)[2]
    S = (Y - c0) @ Vt.T
    if _aspect(S[ok]) < 0.5 * aspect:
        if verbose:
            print("  twist repair: layout not strip-like, skipped", flush=True)
        return Y.astype(np.float32), info
    lo, hi = S[ok, 0].min(), S[ok, 0].max(); blen = (hi - lo) / n_bins
    b = np.clip(((S[:, 0] - lo) / blen).astype(int), 0, n_bins - 1); b[~ok] = -1
    width = np.subtract(*np.percentile(S[ok, 1], [95, 5])); h = max(1, int(round(0.45 * width / blen)))
    C = C.tocsr(); on = []
    for k in range(h, n_bins - h + 1):
        idx = np.flatnonzero((b >= k - h) & (b < k + h)); L = b[idx] < k
        if L.sum() < TWIST_MIN_WINDOW // 2 or (~L).sum() < TWIST_MIN_WINDOW // 2:
            continue
        E = _spectral2(C[idx][:, idx])
        if _affine_det_sign(Y[idx[L]], E[L]) != _affine_det_sign(Y[idx[~L]], E[~L]):
            on.append(k)
    groups = []                                           # overlapping windows flag one twist at 1-3 consecutive boundaries
    for k in on:
        if groups and k == groups[-1][-1] + 1:
            groups[-1].append(k)
        else:
            groups.append([k])
    info["flags"] = on
    if not groups or len(groups) > TWIST_MAX_GROUPS:
        if verbose:
            print(f"  twist repair: {len(groups)} twists flagged{', skipped' if groups else ''}", flush=True)
        return Y.astype(np.float32), info
    sigma = np.ones(n_bins, int)
    for g in groups:
        sigma[g[len(g) // 2]:] *= -1
    cnt = np.bincount(b[ok], minlength=n_bins)
    flip = np.flatnonzero(sigma == (-1 if cnt[sigma == -1].sum() <= cnt[sigma == 1].sum() else 1))
    mid = np.array([np.median(S[ok & (b == k), 1]) if np.any(ok & (b == k)) else 0.0 for k in range(n_bins)])
    sel = ok & np.isin(b, flip); Sm = S[sel].copy(); Sm[:, 1] = 2 * mid[b[sel]] - Sm[:, 1]
    Y = Y.copy(); Y[sel] = Sm @ Vt + c0; info["flipped_bins"] = flip.tolist()
    if verbose:
        print(f"  twist repair: {len(groups)} twist(s), mirrored bins {flip.min()}-{flip.max()} of {n_bins} ({sel.sum():,} beads)",
              flush=True)
    return Y.astype(np.float32), info


START_SPREAD = 0.5   # spread_stacks: stacked beads spread uniformly over a disc of this fraction of the distance from their position
                     # to the nearest other distinct position (0: off). Real eye chart start: 1.44M beads at 97k distinct positions
                     # (largest stack 2,248) -> crowded near-field cells made the warp >7x slower than on the simulated eye chart


def spread_stacks(Y, frac=None, seed=0, verbose=True):
    """Beads that share an exact position (e.g. all beads of a prolonged coarse node, or beads relocated to the same partner
    median) spread uniformly over a disc of radius frac x the distance from that position to the nearest other distinct
    position, so the start has no stacks (crowded cells are slow, and identical positions carry no information)."""
    from scipy.spatial import cKDTree
    frac = START_SPREAD if frac is None else frac
    Y = np.array(Y, float)
    ok = np.isfinite(Y).all(1)
    if not frac or ok.sum() < 3:
        return Y
    key, inv, cnt = np.unique(np.round(Y[ok], 6), axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    stacked = cnt[inv] > 1
    if not stacked.any() or len(key) < 2:
        return Y
    r = frac * cKDTree(key).query(key, 2)[0][:, 1]   # per distinct position: fraction of its nearest-neighbour distance
    rng = np.random.default_rng(seed)
    m = int(stacked.sum()); rad = r[inv[stacked]] * np.sqrt(rng.uniform(0, 1, m)); th = rng.uniform(0, 2 * np.pi, m)
    Z = Y[ok]; Z[stacked] += np.c_[rad * np.cos(th), rad * np.sin(th)]; Y[ok] = Z
    if verbose:
        print(f"  spread_stacks: {m:,} beads at {int((cnt > 1).sum()):,} shared positions spread (largest stack {int(cnt.max()):,})", flush=True)
    return Y


def relocate_passes(C, Y, footprint, verbose=True):
    """RELOCATE_PASSES relocation passes (RELOCATE_DIST per pass; footprint test in the first) for polygon footprints.
    Used at the end of the multilevel start and, optionally, on accumap's result. -> (Y, nodes flagged)"""
    n_reloc = 0
    if not RELOCATE_PASSES or footprint is None or isinstance(footprint, str):
        return Y, 0
    t0 = time.time(); keep = RELOCATE_DIST
    try:
        for k, dist in enumerate(RELOCATE_PASSES):
            globals()["RELOCATE_DIST"] = dist
            Y, nb = relocate(C, Y, footprint=footprint, verbose=verbose, outside=k == 0)
            n_reloc += nb
    finally:
        globals()["RELOCATE_DIST"] = keep
    if verbose:
        print(f"  relocation ({len(RELOCATE_PASSES)} passes): {time.time() - t0:.0f} s", flush=True)
    return Y, n_reloc


def coarse_layout(C, side=None, target=5000, seed=0, device="cuda:0", verbose=True, diam=None, footprint=None):
    lab, Cc = coarsen(C, target, seed, verbose)
    diam, sq = _footprint(side, diam, footprint)
    Cs = sparsify(Cc)
    Ec = cm.umap_layout(Cs, seed=seed, shared=True)
    with level_scale(C.shape[0], Cc.shape[0]):
        Rc = cm.reconstruct(Cs, Ec, diam, shared=True, rounds=1, footprint=sq, verbose=False, device=device)
    Y = np.asarray(Rc["receivers"], float)
    S = (C + C.T).tocsr(); S = S + sp.identity(S.shape[0], format="csr") * float(np.median(S.data))
    P = sp.csr_matrix((np.ones(len(lab)), (np.arange(len(lab)), lab)), shape=(len(lab), Cc.shape[0]))
    W = S @ P                                          # bead x super-bead count weights
    W = sp.diags(1 / np.asarray(W.sum(1)).ravel()) @ W
    return np.asarray(W @ Y, np.float32), {"coarse_nodes": int(Cc.shape[0]), "coarse_layout": Y, "labels": lab}


def joint_nodes(C, return_kept=False):
    """Distinct-bead counts (receivers x senders) -> shared-bead counts over joint nodes: node o = sender o plus the
    receivers whose strongest partner it is. Returns (receiver -> node labels, square node x node counts: summed
    counts of a node's receivers to each sender; within-node counts sit on the diagonal and are dropped as self pairs)."""
    C = C.tocsr()
    lab = _argmax_rows_nb(C.indptr.astype(np.int64), C.indices.astype(np.int64), C.data.astype(np.float64))
    ok = lab >= 0
    P = sp.csr_matrix((np.ones(ok.sum(), np.float32), (lab[ok], np.flatnonzero(ok))), shape=(C.shape[1], C.shape[0]))
    S = (P @ C).tocsr(); S.setdiag(0); S.eliminate_zeros()
    # drop isolated nodes (senders with no counts and no attached receivers): they never merge, survive to the coarsest
    # level (15% of its nodes at 12 mm) and come back unplaced
    live = (np.asarray(S.sum(1)).ravel() > 0) | (np.asarray(S.sum(0)).ravel() > 0)
    new_id = np.full(len(live), -1, np.int64); new_id[live] = np.arange(live.sum())
    S = S[live][:, live].tocsr()
    lab = np.where(lab >= 0, new_id[np.maximum(lab, 0)], -1)
    return (lab, S, np.flatnonzero(live)) if return_kept else (lab, S)


def multilevel_layout_distinct(C, diam, footprint=None, seed=0, device="cuda:0", verbose=True, **kw):
    """Multilevel start for distinct receivers and senders: joint nodes (joint_nodes), the shared-bead multilevel start
    on them, then each receiver at its node's position (receivers without counts at the array centre).
    -> (n_receiver, 2) receiver start in caller units, info."""
    t0 = time.time()
    lab, S = joint_nodes(C)
    if verbose:
        print(f"  joint nodes: {C.shape[0]:,} receivers + {C.shape[1]:,} senders -> {S.shape[0]:,} nodes, {S.nnz:,} nonzero ({time.time() - t0:.0f} s)", flush=True)
    Y, info = multilevel_layout(S, diam=diam, footprint=footprint, seed=seed, device=device, verbose=verbose,
                                n_beads=C.shape[0] + C.shape[1], **kw)
    E = np.zeros((C.shape[0], 2), np.float32); ok = lab >= 0
    E[ok] = Y[lab[ok]]
    info["joint_nodes"] = int(S.shape[0])
    return E, info
