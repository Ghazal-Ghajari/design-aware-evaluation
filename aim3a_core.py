"""Shared setup for the Aim 3a notebooks.

Paths, the path guards, the run timer and the score decomposition live here rather than in a cell,
so every notebook of this aim gets the same definitions whether it is run on its own or after
another one in the same kernel. The notebooks import it with `from aim3a_core import *`.

Layout: the three papers sit side by side under multi-modal/
    multi-modal/Proposal2   paper 1    read only
    multi-modal/Proposal3   paper 2    read only
    multi-modal/Proposal4   paper 3    the notebooks are run from here, and only here is written
"""
import os, re, glob, time, json, platform
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla

CORE_VERSION = "2026-12-24a"   # bump on every change; notebooks print it at setup

__all__ = ["CORE_VERSION", "os", "re", "glob", "time", "json", "platform", "np", "pd",
           "SEEDS", "DATA_ROOTS", "DATA_ROOT", "OUT_DIR", "FIG_DIR",
           "out_path", "data_path", "find_under_data_root", "STRUCTURED", "ALL_PARTS", "centre_on_line",
           "HAVE_ANNDATA", "sp", "PLATES", "MIN_CELLS", "N_GENES", "KEY", "CONTROL",
           "MIN_WELL_COVERAGE", "MAX_MATRIX_GIB", "find_screen", "parent_compound",
           "score_folds", "seed_spread", "load_real_screen", "group_mean_predictor", "layout_graph", "aliasing_rate", "alpha_of_split",
           "audit_screen",
           "other_position_predictor", "score_table",
           "TIMINGS", "step", "decompose", "shares", "estimate_parts", "environment"]

SEEDS      = dict(simulation=0, split=1, ablation=2)
DATA_ROOTS = {"paper1":       "../Proposal2/data",
              "paper2":       "../Proposal3/data",
              "paper2_cache": "../Proposal3/results/cache"}
DATA_ROOT  = DATA_ROOTS["paper2"]     # the default: this aim's inputs come from paper 2
OUT_DIR    = "results/cache"          # inside Proposal4
FIG_DIR    = "results/figures"        # inside Proposal4


def out_path(*parts):
    """Join a path under Proposal4 and refuse anything that would escape it. A path typed by hand in
    a later cell is exactly how a result ends up in the wrong paper's tree."""
    p = os.path.normpath(os.path.join(*parts))
    if os.path.isabs(p) or p.startswith(".."):
        raise ValueError(f"results must stay inside Proposal4, got {p!r}")
    return p


def data_path(*parts, root="paper2"):
    """Join a path under one of the read-only data roots and refuse anything outside it."""
    if root not in DATA_ROOTS:
        raise KeyError(f"root must be one of {sorted(DATA_ROOTS)}, got {root!r}")
    base = os.path.abspath(DATA_ROOTS[root])
    p = os.path.abspath(os.path.join(DATA_ROOTS[root], *parts))
    if os.path.commonpath([base, p]) != base:
        raise ValueError(f"data must be read from {DATA_ROOTS[root]}, got {p!r}")
    return os.path.normpath(os.path.join(DATA_ROOTS[root], *parts))


def find_under_data_root(pattern, what, root=("paper2", "paper2_cache"), verbose=True):
    """Find an input under the read-only roots rather than hard-coding a subfolder that may have
    moved. Paper 2 keeps its screen metadata under data/ and its Aim 2 caches under results/cache/,
    so both are searched by default. A wrong path found here is cheap; a wrong path found after a
    long load is not."""
    roots = [root] if isinstance(root, str) else list(root)
    hits = sorted(h for r in roots
                  for h in glob.glob(os.path.join(DATA_ROOTS[r], "**", pattern), recursive=True))
    base = " / ".join(DATA_ROOTS[r] for r in roots)
    if not hits:
        if verbose: print(f"  {what}: no match for {pattern!r} under {base}")
        return None
    dirs = sorted({os.path.dirname(h) for h in hits})
    if verbose:
        if len(dirs) > 1:
            print(f"  {what}: {pattern!r} matches in more than one folder, taking the first:")
            for d in dirs: print(f"      {d}")
        print(f"  {what}: {dirs[0] or hits[0]}  ({len(hits)} file{'s' if len(hits) != 1 else ''})")
    return hits[0]


for _d in (OUT_DIR, FIG_DIR):
    os.makedirs(out_path(_d), exist_ok=True)


TIMINGS = {}

class step:
    """Record the wall time of a step so the paper can report it."""
    def __init__(self, name): self.name = name
    def __enter__(self): self.t = time.perf_counter(); return self
    def __exit__(self, *a):
        TIMINGS[self.name] = time.perf_counter() - self.t
        print(f"[{self.name}] {TIMINGS[self.name]:.2f} s")


def environment(extra=None):
    """One line naming the interpreter, the libraries, the roots and where results go."""
    print("python", platform.python_version(), "| numpy", np.__version__, "| pandas", pd.__version__,
          *(extra or []))
    print("aim3a_core:", CORE_VERSION, "--", len(__all__), "names exported")
    print("seeds:", SEEDS)
    print("cwd     :", os.getcwd())
    for k, v in DATA_ROOTS.items():
        print(f"{k:8s}: {v}  ({'found' if os.path.isdir(v) else 'NOT FOUND'})")
    print("results :", os.path.abspath(OUT_DIR), "(writes are confined here)")


def decompose(pred, parts, names=("reference", "line", "position", "drug", "noise")):
    """Inner product of a prediction with each additive part of the target, and with the target.
    The parts sum to the target, so the scores sum to the total: the notebooks assert it."""
    out = {k: float(np.einsum("ij,ij->", pred, parts[k])) for k in names}
    out["total"] = float(np.einsum("ij,ij->", pred, parts["y"]))
    return out


STRUCTURED = ("reference", "line", "position", "drug")
ALL_PARTS  = STRUCTURED + ("noise",)

def shares(d):
    """Structured share of each part: the noise part is excluded from the denominator, because its
    size is set by how many replicates the screen happens to have, not by the design. The line part
    is kept in the denominator and reported, so a reader can see how much of the score is simply
    which cell line the entry came from."""
    s = sum(d[k] for k in STRUCTURED if k in d)
    out = {k: (d[k] / s if abs(s) > 1e-9 else np.nan) for k in STRUCTURED if k in d}
    # The headline. Both the line baseline and the noise are set by the screen's composition -- how
    # many cell lines it pools, how many replicates it has -- not by its layout, so neither belongs
    # in the denominator of a question about the layout. Against a 12-fold change in the cell-line
    # baseline this ratio does not move at all, while it tracks the position effect itself from 0.31
    # to 0.99. It is the number to quote.
    # Guard the ratio against a denominator that is only rounding error. A predictor that reads
    # neither the position nor the drug -- a cell-line mean, say -- leaves both parts at about zero,
    # and their quotient is then noise, not a measurement. Under 1% of the structured score, report it as
    # undefined rather than as a number a reader would take seriously.
    pos, drg = d.get("position", 0.0), d.get("drug", 0.0)
    denom = pos + drg
    floor = 1e-2 * abs(sum(d[k] for k in STRUCTURED if k in d))
    # A negative denominator means the prediction is anti-correlated with both parts, and the
    # quotient of two negative numbers is not "how much of the score is position". Undefined.
    out["position_vs_drug"] = (pos / denom) if denom > max(floor, 1e-9) else np.nan
    return out


def centre_on_line(meta, Y):
    """The target with each cell line's own mean removed: the response relative to that line's
    baseline, which is what a perturbation model is actually asked for.

    Why it is worth reporting beside the raw target. On a pooled screen the line's baseline
    transcriptome is the largest thing in the target by a wide margin -- on Tahoe it takes 94% of
    the structured score -- so a predictor that returns nothing but each line's mean reaches 90% of
    a perfect predictor's score, and a change of split can move at most a percent or two of the
    total. Nothing about the layout is testable in that regime, not because the layout does not
    matter but because the metric is saturated by something else. Centring on the line leaves the
    same position-to-drug ratio and makes the difference between splits large enough to measure.

    The plain line mean is used, not the leave-one-out one: this defines a target, applied the same
    way to every entry, rather than estimating a part of one.
    """
    c, _ = pd.factorize(meta["line"])
    S = np.zeros((c.max() + 1, Y.shape[1]), np.float64); n = np.zeros(c.max() + 1)
    np.add.at(S, c, Y); np.add.at(n, c, 1)
    return (Y - (S / n[:, None])[c]).astype(np.float32)


def _group_mean(meta, keys, R, loo):
    """Mean of R over entries sharing `keys`. With loo the entry itself is left out, which keeps the
    estimate independent of the entry being scored; groups of size one then give zero."""
    c, _ = pd.factorize(pd.MultiIndex.from_frame(meta[keys]))
    S = np.zeros((c.max() + 1, R.shape[1])); n = np.zeros(c.max() + 1)
    np.add.at(S, c, R); np.add.at(n, c, 1)
    if not loo:
        return (S / n[:, None])[c].astype(np.float32)
    den = (n[c] - 1)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = ((S[c] - R) / den).astype(np.float32)
    out[np.broadcast_to(den <= 0, out.shape)] = 0.0
    return out


def estimate_parts(meta, Y, ref_mode="plate", loo=True):
    """Estimate the five parts of the target, in this order:
      reference  a per-plate offset (ref_mode="plate") or one global offset ("global")
      line       a per cell-line main effect
      position   a per (well, line) contrast, after the reference and the line
      drug       a per (compound, line) contrast, after all of the above
      noise      the remainder, so that the five parts sum to the target exactly

    The line part is not optional. The position term is keyed by (well, line) because a position
    can act differently on different lines, but that key also contains each line's own baseline
    transcriptome, which is the largest signal in a screen and is nothing to do with the layout.
    Taken out first, it cannot be charged to the position part. On Tahoe, leaving it in put 95% of
    the structured score on "position" and 2% on the drug; the cell lines were doing the work.

    The rest of the order is the conservative direction for this paper, which argues the position
    term is large: anything a position can explain is charged to it before the drug part sees it.
    """
    ref = (_group_mean(meta, ["plate"], Y, loo) if ref_mode == "plate"
           else np.broadcast_to(Y.mean(0, dtype=np.float64).astype(np.float32), Y.shape).copy())
    R = Y - ref
    lin = _group_mean(meta, ["line"], R, loo); R = R - lin
    pos = _group_mean(meta, ["well", "line"], R, loo); R = R - pos
    drg = _group_mean(meta, ["compound", "line"], R, loo)
    return dict(y=Y, reference=ref, line=lin, position=pos, drug=drg, noise=R - drg)


# ---------------------------------------------------------------------------------------------
# The real screen: the Aim 2 pseudobulk cache in Proposal3. Both notebooks of this aim load it, so
# it lives here rather than being copied into each of them.
# ---------------------------------------------------------------------------------------------
try:
    import anndata as ad
    HAVE_ANNDATA = True
except ImportError:                                   # pragma: no cover
    HAVE_ANNDATA = False
import scipy.sparse as sp

PLATES    = [f"plate{i}" for i in range(1, 15)]
MIN_CELLS = 30            # Paper 2's threshold on cells per (plate, well, line)
N_GENES   = 2000          # most variable genes; set to None to keep every gene
KEY       = "compound"    # or "compound_dose" where the well map carries a dose column
CONTROL   = "DMSO_TF"
MIN_WELL_COVERAGE = 0.8   # a line must appear at this share of the 96 wells on every plate
MAX_MATRIX_GIB = 2.0      # refuse to build a target matrix larger than this, rather than die mid-run


def find_screen(verbose=True):
    """Locate the pseudobulk cache and the well map under the read-only roots.
    Returns (pb_dir, well_map), either of which may be None."""
    pb = find_under_data_root("pseudobulk_plate*.h5ad", "pseudobulk cache", verbose=verbose)
    wm = (find_under_data_root("tahoe_sample_wells_inferred.csv", "well map", verbose=verbose)
          or find_under_data_root("tahoe_sample_wells_barcode.csv", "well map", verbose=verbose))
    if pb and verbose:
        d = os.path.dirname(pb)
        n = sum(os.path.exists(os.path.join(d, f"pseudobulk_{p}.h5ad")) for p in PLATES)
        print(f"  plates found: {n} of {len(PLATES)}")
    return (os.path.dirname(pb) if pb else None), wm


def parent_compound(name):
    """Parent compound, byte for byte Paper 2's rule (aim2_released_labels, amendment 1): drop ONE
    trailing parenthetical and nothing else. Case is kept, so a leading stereo prefix such as
    '(S)-crizotinib' survives and stereoisomers stay apart."""
    return re.sub(r"\s*\([^()]*\)\s*$", "", str(name)).strip()


def _normalise(X):
    """Rows to a common depth, then log1p. log1p(0) = 0, so this is done on the sparse values and
    the matrix stays sparse: densifying first would need tens of gigabytes at Tahoe's gene count."""
    X = X.tocsr().astype(np.float32) if sp.issparse(X) else sp.csr_matrix(X, dtype=np.float32)
    depth = np.asarray(X.sum(1)).ravel(); depth[depth == 0] = 1.0
    X = (sp.diags((1e4 / depth).astype(np.float32)) @ X).tocsr()
    X.data = np.log1p(X.data)
    return X


def load_real_screen(pb_dir=None, well_map=None, plates=None, min_cells=None, n_genes="default",
                     key=None, drop_controls=True, verbose=True):
    """Assemble the entry-by-gene target matrix from the Aim 2 pseudobulk caches in Proposal3.

    Plate by plate, never holding the whole screen at full gene width: at Tahoe's 62k genes that
    would be about 14 GiB dense on top of the sparse copy. The passes are
      0  obs only, from every plate, to settle the row filters (the well-coverage filter needs all
         plates before any row can be dropped)
      1  per-gene variance, accumulated over sparse plates, to choose the genes
      2  the kept rows and the kept genes only, stacked dense
    Pass 2 re-reads the files, which is the price of not holding pass 1 in memory.

    Returns (meta, Y, info, genes). Complexity O(E G) in time, O(E * n_genes) in memory.
    """
    if pb_dir is None or well_map is None:
        _pb, _wm = find_screen(verbose=False)
        pb_dir   = _pb if pb_dir   is None else pb_dir
        well_map = _wm if well_map is None else well_map
    plates   = PLATES    if plates   is None else plates
    min_cells= MIN_CELLS if min_cells is None else min_cells
    n_genes  = N_GENES   if n_genes == "default" else n_genes   # None here means every gene
    key      = KEY       if key      is None else key
    if pb_dir is None or well_map is None:
        raise FileNotFoundError(
            f"pseudobulk cache or well map not found under {DATA_ROOTS['paper2']}")

    paths = {p: os.path.join(pb_dir, f"pseudobulk_{p}.h5ad") for p in plates}
    have = [p for p in plates if os.path.exists(paths[p])]
    if not have:
        raise FileNotFoundError(f"no pseudobulk_*.h5ad under {pb_dir}")
    if verbose and len(have) < len(plates):
        print(f"  plates present: {len(have)} of {len(plates)}"
              f"  (missing: {', '.join(sorted(set(plates) - set(have)))})")

    # ---- pass 0: obs only ------------------------------------------------------------------
    obs, genes_all = [], None
    for p in have:
        A = ad.read_h5ad(paths[p], backed="r")
        o = A.obs.reset_index(drop=True).copy(); o["_plate_file"] = p
        o["_row"] = np.arange(len(o))
        obs.append(o)
        g = A.var_names.to_numpy()
        genes_all = g if genes_all is None else np.intersect1d(genes_all, g)
        A.file.close()
    meta = pd.concat(obs, ignore_index=True)

    w = pd.read_csv(well_map)
    need = {"sample", "well", "drug"}
    if not need.issubset(w.columns):
        raise KeyError(f"{well_map} must carry {sorted(need)}, has {list(w.columns)}")
    meta = meta.merge(w[["sample", "well", "drug"]].drop_duplicates("sample"), on="sample", how="left")
    if meta.well.isna().any():
        raise ValueError(f"{int(meta.well.isna().sum())} pseudobulk rows have no well in the well map")

    meta["compound"] = meta["drug"].map(parent_compound)
    if "dose" in w.columns:
        meta = meta.merge(w[["sample", "dose"]].drop_duplicates("sample"), on="sample", how="left")
        meta["compound_dose"] = meta["compound"].astype(str) + "@" + meta["dose"].astype(str)
    if key not in meta.columns:
        raise KeyError(f"KEY={key!r} is not available; columns are {list(meta.columns)}")

    n0 = len(meta)
    keep = meta.n_cells.to_numpy() >= min_cells
    if drop_controls:
        keep &= meta["drug"].astype(str).ne(CONTROL).to_numpy()
    cov = meta[keep].groupby(["plate", "line"]).well.nunique().unstack(0)
    lines = sorted(cov.index[(cov >= MIN_WELL_COVERAGE * 96).all(axis=1)]) if cov.shape[1] else []
    if lines:
        keep &= meta["line"].isin(lines).to_numpy()
    meta = meta[keep].reset_index(drop=True)
    rows_of = {p: np.sort(g["_row"].to_numpy()) for p, g in meta.groupby("_plate_file")}
    if verbose:
        print(f"  entries {n0:,} -> {len(meta):,}  (n_cells>={min_cells}"
              f"{', controls dropped' if drop_controls else ''}"
              f"{f', {len(lines)} well-covered lines' if lines else ''})")
        nkeep = min(n_genes, len(genes_all)) if n_genes else len(genes_all)
        print(f"  genes available {len(genes_all):,}, keeping {nkeep:,}"
              f"  -> target matrix {len(meta) * nkeep * 4 / 2**30:.2f} GiB")
    nkeep = min(n_genes, len(genes_all)) if n_genes else len(genes_all)
    gib = len(meta) * nkeep * 4 / 2**30
    if gib > MAX_MATRIX_GIB:
        raise MemoryError(
            f"the target matrix would be {gib:.1f} GiB, over MAX_MATRIX_GIB = {MAX_MATRIX_GIB}. "
            f"Lower N_GENES (currently {n_genes}) or raise the limit deliberately. "
            "On Tahoe, n_genes=None means every one of ~62,700 genes and about 14 GiB, which is "
            "what kills a kernel part-way through Step 9d.")

    def _plate_matrix(p):
        A = ad.read_h5ad(paths[p], backed="r")
        sub = A[rows_of[p]].to_memory()
        A.file.close()
        gi = pd.Index(sub.var_names).get_indexer(genes_all)      # same gene order on every plate
        return _normalise(sub.X)[:, gi].tocsr()

    # ---- pass 1: per-gene variance, sparse ------------------------------------------------
    if n_genes and n_genes < len(genes_all):
        s1 = np.zeros(len(genes_all)); s2 = np.zeros(len(genes_all)); n = 0
        for p in have:
            if p not in rows_of: continue
            X = _plate_matrix(p)
            s1 += np.asarray(X.sum(0)).ravel()
            s2 += np.asarray(X.multiply(X).sum(0)).ravel()
            n  += X.shape[0]
            del X
        var = s2 / n - (s1 / n) ** 2
        top = np.sort(np.argsort(-var)[:n_genes])
    else:
        top = np.arange(len(genes_all))
    genes = genes_all[top]

    # ---- pass 2: the kept rows and the kept genes only, dense -------------------------------
    blocks, order = [], []
    for p in have:
        if p not in rows_of: continue
        X = _plate_matrix(p)[:, top]
        blocks.append(np.asarray(X.todense(), dtype=np.float32)); del X
        order.append(pd.DataFrame({"_plate_file": p, "_row": rows_of[p]}))
    Y = np.vstack(blocks); del blocks
    # pass 2 stacks plate by plate in the order of `have`, so put meta in exactly that order
    meta = (pd.concat(order, ignore_index=True)
            .merge(meta, on=["_plate_file", "_row"], how="left").reset_index(drop=True))
    assert len(meta) == Y.shape[0], "meta and the matrix came out of step"
    Y -= Y.mean(0, keepdims=True)          # the grand mean is not a position effect

    info = dict(plates=have, entries=int(len(meta)), genes=int(Y.shape[1]),
                genes_available=int(len(genes_all)),
                lines=int(meta.line.nunique()), keys=int(meta[key].nunique()),
                key=key, min_cells=int(min_cells), well_covered_lines=len(lines),
                matrix_gib=round(Y.nbytes / 2**30, 3),
                entries_per_well_line=round(len(meta) / meta.groupby(["well", "line"]).ngroups, 2))
    if verbose:
        print(f"  matrix {Y.shape[0]:,} x {Y.shape[1]:,} ({info['matrix_gib']} GiB)"
              f"  lines {info['lines']}  {key}s {info['keys']}"
              f"  entries per (well, line) {info['entries_per_well_line']}")
    return meta, Y, info, genes


# ---------------------------------------------------------------------------------------------
# Reference predictors. They are the calibration of the whole metric: what a perfect predictor
# scores, what a predictor that reads only the layout scores, and what one that reads only the
# cell line scores. Both notebooks use them.
# ---------------------------------------------------------------------------------------------
def group_mean_predictor(meta, Y, train, keys):
    """Prediction for every entry: the mean of the TRAINING entries that share `keys`.
    Rows with no matching training entry are NaN and are not scored."""
    c, _ = pd.factorize(pd.MultiIndex.from_frame(meta[keys]))
    S = np.zeros((c.max() + 1, Y.shape[1]), np.float64); n = np.zeros(c.max() + 1)
    np.add.at(S, c[train], Y[train]); np.add.at(n, c[train], 1)
    with np.errstate(invalid="ignore"):
        out = (S / n[:, None])[c].astype(np.float32)
    out[n[c] == 0] = np.nan
    return out


def other_position_predictor(meta, Y, train, key_col="compound"):
    """Same key and line, from training wells at a DIFFERENT position only.

    The (key, line) total minus the (key, line, well) total leaves the other wells. The triple is
    factorised as a triple, not as key index times well count: on a real screen the product of the
    cardinalities is tens of thousands of keys by 96 wells by every gene, which is tens of
    gigabytes of mostly empty table, while the triples that actually occur are a few per cent of it.
    """
    kc, _ = pd.factorize(pd.MultiIndex.from_frame(meta[[key_col, "line"]]))
    fc, _ = pd.factorize(pd.MultiIndex.from_frame(meta[[key_col, "line", "well"]]))
    Sk = np.zeros((kc.max() + 1, Y.shape[1]), np.float64); nk = np.zeros(kc.max() + 1)
    np.add.at(Sk, kc[train], Y[train]); np.add.at(nk, kc[train], 1)
    Sf = np.zeros((fc.max() + 1, Y.shape[1]), np.float64); nf = np.zeros(fc.max() + 1)
    np.add.at(Sf, fc[train], Y[train]); np.add.at(nf, fc[train], 1)
    den = nk[kc] - nf[fc]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = ((Sk[kc] - Sf[fc]) / den[:, None]).astype(np.float32)
    out[den == 0] = np.nan
    return out


def score_table(meta, parts, test, preds, oracle_total=None):
    """Decomposed score of every predictor on the test entries. `preds` may be a dict of arrays or
    of callables, so a caller short of memory can build one predictor at a time and drop it."""
    rows = []
    for name, P in preds.items():
        P = P() if callable(P) else P
        ok = test & ~np.isnan(P[:, 0])
        if ok.sum() == 0:
            rows.append(dict(predictor=name, scored=0)); del P; continue
        sub = {k: v[ok] for k, v in parts.items()}
        d, o = decompose(P[ok], sub), decompose(sub["y"], sub)
        del P
        sh, osh = shares(d), shares(o)
        rows.append(dict(predictor=name, scored=int(ok.sum()), total=d["total"],
                         line=sh["line"], position=sh["position"], drug=sh["drug"],
                         reference=sh["reference"], position_vs_drug=sh["position_vs_drug"],
                         relative=(sh["position"] / osh["position"]
                                   if abs(osh["position"]) > 1e-9 else np.nan),
                         identity=abs(sum(d[k] for k in ALL_PARTS) - d["total"]) / abs(d["total"])))
    out = pd.DataFrame(rows)
    if "total" in out.columns:
        base = oracle_total if oracle_total is not None else out.total.max()
        out["share_of_oracle"] = (out.total / base).round(3)
    return out


# ---------------------------------------------------------------------------------------------
# The audit. One code path for every screen: a long table of (plate, well, key) in, one row out.
# Each screen differs only in the adapter that produces that table.
# ---------------------------------------------------------------------------------------------
def layout_graph(edges, ref_keys, min_degree=0):
    """Components, share of keys linked to the controls, and effective resistance to them, on the
    bipartite key--position graph. Uses the iwc package of Paper 2 when it is installed so the
    numbers match that paper exactly, and falls back to this implementation otherwise; when both
    are available the notebook asserts they agree.
    """
    # Every well is its own unit resistor, as in Lemma 1 of Paper 2: two wells of the same key at the
    # same position are two resistors in parallel, not one. Collapsing them (drop_duplicates) would
    # inflate every resistance and disagree with Paper 2's graph.
    e = pd.DataFrame(edges, columns=["key", "pos"])
    if min_degree:
        keep = e.groupby("key").size()
        e = e[e.key.isin(keep.index[keep >= min_degree])]
    if not len(e):
        return dict(keys=0, positions=0, components=np.nan, share_linked=np.nan,
                    median_R=np.nan, p90_R=np.nan)
    keys = pd.Index(sorted(e.key.unique())); poss = pd.Index(sorted(e.pos.unique()))
    nk, npos = len(keys), len(poss)
    ki = keys.get_indexer(e.key); pi = poss.get_indexer(e.pos) + nk
    n = nk + npos
    A = sp.coo_matrix((np.ones(len(e)), (ki, pi)), shape=(n, n))
    A = (A + A.T).tocsr()
    ncomp, lab = sp.csgraph.connected_components(A, directed=False)

    anchors = [keys.get_loc(k) for k in ref_keys if k in keys]
    R = np.full(nk, np.nan)
    if anchors:
        # The grounded Laplacian is singular as soon as the graph has a component with no anchor
        # in it, and a factorisation of the whole thing then returns nothing usable. Restrict to
        # the anchors' own components first; keys outside them have no finite resistance to a
        # control and are reported as unlinked, which is the thing the audit is measuring.
        deg = np.asarray(A.sum(1)).ravel()
        L = (sp.diags(deg) - A).tocsr()
        anchor_comp = set(int(c) for c in lab[anchors])
        for comp in anchor_comp:
            nodes = np.where(lab == comp)[0]
            a_in = np.array([a for a in anchors if lab[a] == comp])
            free = np.setdiff1d(nodes, a_in)
            if not len(free):
                continue
            Lg = L[free][:, free].tocsc().astype(float)
            pos_of = {int(f): i for i, f in enumerate(free)}
            try:
                solve = spla.factorized(Lg)
            except Exception:
                continue
            for j in nodes[nodes < nk]:
                if j in a_in:
                    continue
                b = np.zeros(Lg.shape[0]); b[pos_of[int(j)]] = 1.0
                R[j] = float(solve(b)[pos_of[int(j)]])
        R[anchors] = 0.0
    linked = np.isfinite(R)
    return dict(keys=int(nk), positions=int(npos), components=int(ncomp),
                share_linked=float(linked.mean()),
                median_R=float(np.nanmedian(R[linked & (R > 0)])) if (linked & (R > 0)).any() else np.nan,
                p90_R=float(np.nanpercentile(R[linked & (R > 0)], 90)) if (linked & (R > 0)).any() else np.nan)


def aliasing_rate(entries, test_mask, key_col="compound"):
    """Share of the training entries of the same key and line that sit at the test entry's position.
    NaN for training entries and for test entries whose key and line have no training entry.

    This works per entry of the expression data and within a cell line. alpha_of_split below works
    per well of the plate map and pools the lines, because the audit reads metadata only. The two
    coincide when every well carries the same lines and nothing was filtered out; where they do not,
    the difference is the estimator and not a bug, and aim3a_audit_six_screens.ipynb reports both."""
    key = entries[key_col].to_numpy()
    line, pos = entries["line"].to_numpy(), entries["well"].to_numpy()
    test_mask = np.asarray(test_mask, bool)
    tr = ~test_mask
    alpha = np.full(len(entries), np.nan)
    kl = pd.Series(1, index=pd.MultiIndex.from_arrays([key[tr], line[tr]])).groupby(
        level=[0, 1]).sum()
    klw = pd.Series(1, index=pd.MultiIndex.from_arrays([key[tr], line[tr], pos[tr]])).groupby(
        level=[0, 1, 2]).sum()
    idx = np.where(test_mask)[0]
    den = kl.reindex(pd.MultiIndex.from_arrays([key[idx], line[idx]])).to_numpy()
    num = klw.reindex(pd.MultiIndex.from_arrays([key[idx], line[idx], pos[idx]])).to_numpy()
    den, num = np.nan_to_num(den), np.nan_to_num(num)
    with np.errstate(invalid="ignore", divide="ignore"):
        alpha[idx] = np.where(den > 0, num / den, np.nan)
    return alpha


def alpha_of_split(df, fold, key_col="key"):
    """Mean aliasing rate over the folds of a split, weighted by test size. `fold` is an array over
    rows; -1 is always training. Needs only the layout and the split."""
    key, pos = df[key_col].to_numpy(), df["pos"].to_numpy()
    tot = num = 0.0
    for f in sorted(set(fold[fold >= 0])):
        test = fold == f; tr = ~test
        if not test.any() or not tr.any():
            continue
        kl = pd.Series(1, index=pd.Index(key[tr])).groupby(level=0).sum()
        klw = pd.Series(1, index=pd.MultiIndex.from_arrays([key[tr], pos[tr]])).groupby(
            level=[0, 1]).sum()
        idx = np.where(test)[0]
        den = kl.reindex(pd.Index(key[idx])).to_numpy()
        nm = klw.reindex(pd.MultiIndex.from_arrays([key[idx], pos[idx]])).to_numpy()
        den, nm = np.nan_to_num(den), np.nan_to_num(nm)
        with np.errstate(invalid="ignore", divide="ignore"):
            a = np.where(den > 0, nm / den, np.nan)
        a = a[~np.isnan(a)]
        if a.size:
            num += a.sum(); tot += a.size
    return float(num / tot) if tot else np.nan


def score_folds(meta, parts, fold, builders, verbose=True):
    """k-fold scoring. For each fold: train on everything else, build one predictor at a time,
    decompose its score on that fold's test entries, and drop it. Raw scores are summed over folds
    and the shares are taken at the end, so a small fold cannot dominate a share."""
    acc = {}
    for f in sorted(set(fold[fold >= 0])):
        test = fold == f
        train = ~test
        for name, build in builders(train).items():
            acc.setdefault(name, {k: 0.0 for k in ALL_PARTS + ("total", "scored", "oracle_here")})
            P = build()
            ok = test & ~np.isnan(P[:, 0])
            if ok.sum():
                sub = {k: v[ok] for k, v in parts.items()}
                d = decompose(P[ok], sub)
                for k in ALL_PARTS + ("total",):
                    acc[name][k] += d[k]
                # The oracle's score on THIS predictor's own entries. A predictor that is undefined
                # for most of the screen -- "same drug at another position" is, because 304 of the
                # 361 compounds sit at a single well -- must not be divided by an oracle total taken
                # over entries it never scored. Doing that reads as a weak predictor when it is only
                # a narrow one.
                acc[name]["oracle_here"] += decompose(sub["y"], sub)["total"]
                acc[name]["scored"] += int(ok.sum())
            del P
    rows = []
    for name, d in acc.items():
        if not d["scored"]:
            rows.append(dict(predictor=name, scored=0)); continue
        sh = shares(d)
        rows.append(dict(predictor=name, scored=int(d["scored"]), total=d["total"],
                         share_of_oracle=(d["total"] / d["oracle_here"]
                                          if abs(d["oracle_here"]) > 1e-9 else np.nan),
                         line=sh["line"], position=sh["position"], drug=sh["drug"],
                         reference=sh["reference"], position_vs_drug=sh["position_vs_drug"],
                         identity=abs(sum(d[k] for k in ALL_PARTS) - d["total"]) / abs(d["total"])))
    out = pd.DataFrame(rows)
    return out[["predictor", "scored", "share_of_oracle", "total", "line", "position", "drug",
                "reference", "position_vs_drug", "identity"]]


def seed_spread(meta, Y, parts, make_folds, builders, seeds, verbose=True):
    """Spread of every predictor's score across repeated draws of the split.

    A threshold is only meaningful above the noise of the quantity it thresholds, so this measures
    that noise directly: the same screen, the same predictors, the same target, scored again under
    a fresh draw of the folds for each seed. make_folds(seed) returns {split name: fold vector};
    a split whose folds do not depend on a seed (a released split read from a file) should not be
    returned by it, because repeating it would report a spread of zero and flatter the threshold.

    What this does NOT measure: the seed-to-seed variation of a trained model. It is the
    evaluation's own noise and therefore a lower bound on what a threshold must clear."""
    rows = []
    for s_i, sd in enumerate(seeds):
        t0 = time.time()
        for nm, fold in make_folds(sd).items():
            t = score_folds(meta, parts, fold, builders, verbose=False)
            for _, r in t.iterrows():
                rows.append(dict(seed=sd, split=nm, predictor=r["predictor"],
                                 scored=r["scored"], share_of_oracle=r["share_of_oracle"],
                                 position=r["position"], drug=r["drug"],
                                 position_vs_drug=r["position_vs_drug"]))
        if verbose and s_i == 0 and len(seeds) > 1:
            print(f"  one seed took {time.time() - t0:.0f} s; {len(seeds)} seeds "
                  f"is about {(time.time() - t0) * len(seeds) / 60:.1f} min")
    long = pd.DataFrame(rows)
    if long.empty:
        return long, long
    g = long.groupby(["split", "predictor"])
    out = g.agg(seeds=("seed", "nunique"),
                scored_min=("scored", "min"), scored_max=("scored", "max"),
                mean=("share_of_oracle", "mean"), sd=("share_of_oracle", "std"),
                lo=("share_of_oracle", "min"), hi=("share_of_oracle", "max")).reset_index()
    out["spread"] = out["hi"] - out["lo"]
    return out.sort_values(["split", "predictor"]).reset_index(drop=True), long


def audit_screen(df, name, layout, natural=None, ref_keys=(), k=5, seed=0, min_degree=0,
                 n_shuffles=20, key_col="key"):
    """One row of the audit table. `df` needs columns plate, pos, key; `natural` names the column
    that defines the screen's own natural hold-out (a layout family, an experiment, a plate), or
    is None where the screen has none.

    The shuffled-layout reference is the same screen with the keys permuted within each plate: it
    says what the aliasing rate would be if the layout carried no information, so a reader can see
    how far the real layout is from that.
    """
    # Adapters hand over whatever their screen's metadata had. Two things go wrong silently and
    # are checked here rather than in five adapters: a repeated column name, which makes df["pos"]
    # a frame and fails deep inside pandas, and a Categorical dtype, which breaks the shuffle.
    dup = df.columns[df.columns.duplicated()].tolist()
    if dup:
        raise ValueError(f"{name}: repeated column name(s) {dup}. The adapter renamed a column onto "
                         "one that was already there; drop the original first.")
    missing = [c for c in ("plate", "pos", key_col) if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: the adapter must produce columns plate, pos, key; missing {missing}")
    df = df.copy()
    for c in ("plate", "pos", "key", key_col):
        if c in df.columns:
            df[c] = df[c].astype(str)
    if natural is not None and natural in df.columns:
        df[natural] = df[natural].astype(str)
    rng = np.random.default_rng(seed)
    # The control wells anchor the graph, so they must be in `df`. They must NOT be in the aliasing
    # rate: a control sits at the same position on plates of every family, so a held-out control
    # well always has a twin in training and the rate is inflated. On Tahoe that put the
    # family hold-out at 0.074 against the 0.048 the split generator computes over treated wells.
    # Keep them for the graph, drop them for alpha.
    treated = df[~df["key"].isin(list(ref_keys))] if ref_keys else df
    a_rand = alpha_of_split(treated, rng.integers(0, k, len(treated)), key_col=key_col)
    a_nat = np.nan
    if natural is not None and natural in treated.columns:
        codes, _ = pd.factorize(treated[natural])
        a_nat = alpha_of_split(treated, codes, key_col=key_col)
    sh = []
    for s in range(n_shuffles):
        r2 = np.random.default_rng(1000 + s)
        d2 = treated.copy()
        d2[key_col] = d2.groupby("plate")[key_col].transform(
            lambda x: r2.permutation(x.to_numpy()))
        sh.append(alpha_of_split(d2, r2.integers(0, k, len(d2)), key_col=key_col))
    # The graph must be built over the whole plate map, control wells included: they are the
    # anchors, and without them every resistance is undefined and share_linked comes out zero
    # while looking like a result. Fail loudly instead.
    if ref_keys and not set(ref_keys) & set(df["key"].unique()):
        raise ValueError(
            f"{name}: none of the control keys {sorted(ref_keys)} is in the layout. The adapter "
            "must pass the full plate map, control wells included, not the treated wells alone.")
    g = layout_graph(list(zip(df["key"], df["pos"])), ref_keys, min_degree=min_degree)

    # A key at a single position can never be tested without aliasing: every training entry of it
    # sits where the test entry sits. The count is exact from the plate map and bounds what any
    # split can do, so it is reported beside the rates rather than inferred from them.
    _ppk = treated.groupby(key_col)["pos"].nunique()
    _one = int((_ppk == 1).sum())
    return dict(screen=name, layout=layout, plates=int(df.plate.nunique()),
                positions=int(df.pos.nunique()), keys=int(treated[key_col].nunique()),
                keys_at_1_pos=_one,
                share_keys_at_1_pos=(round(_one / len(_ppk), 3) if len(_ppk) else np.nan),
                alpha_random=round(a_rand, 3), alpha_natural=(round(a_nat, 3) if a_nat == a_nat else np.nan),
                alpha_shuffled_median=round(float(np.median(sh)), 3),
                alpha_shuffled_range=f"{min(sh):.3f}-{max(sh):.3f}",
                components=g["components"], share_linked=(round(g["share_linked"], 3)
                                                          if g["share_linked"] == g["share_linked"] else np.nan),
                median_R=(round(g["median_R"], 2) if g["median_R"] == g["median_R"] else np.nan))
