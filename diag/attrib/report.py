"""Tables and figures for the attribution experiments, regenerated from cached outputs.

All methods are evaluated with the same scene-grouped folds (run.fold_of). Learned components
(rule precisions, logistic regression, Platt maps of the LLM attributor) are fitted on the other folds.
"""
from __future__ import annotations

import collections
import json
import pathlib
import time

import numpy as np

from diag.attrib import run as R
from diag.attrib.baselines import LogRegAttributor, RuleAttributor
from diag.attrib.features import FEATURES, feature_matrix
from diag.attrib.llm_attrib import PlattPerType
from diag.attrib.metrics import cooccurrence_confusion, evaluate, reliability
from diag.labels import ERROR_TYPES

SHORT = dict(stale_graph="stale", missed_detection="missed", misclassification="misclass",
             room_segmentation="room", ambiguous_instruction="ambig", retrieval_failure="retrieval",
             llm_reasoning="llm")
# validated reference palette, first three categorical slots (all-pairs safe in light mode)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

FEATURE_GROUPS = {
    "graph-match": ["n_cls_nodes", "n_ref_nodes", "ref_absent", "room_name_in_graph", "n_cls_in_room", "n_matches",
                    "n_match_no_room", "n_match_no_ref", "n_rooms", "largest_room_frac"],
    "retrieval": ["k", "top1_score", "topk_mean_score", "score_gap", "n_dangling_retrieved", "n_matches_retrieved",
                  "n_matches_not_retrieved"],
    "choice": ["chosen_in_matches", "chosen_cls_ok", "chosen_room_ok", "chosen_ref_ok"],
    "confidence": ["verbal_conf", "token_prob", "min_token_prob"],
    "node-meta": ["chosen_log_support", "chosen_age_frac", "cls_mean_log_support"],
}


def cv(make, X, Y, folds):
    P = np.zeros(Y.shape)
    for f in sorted(set(folds)):
        te = folds == f
        P[te] = make().fit(X[~te], Y[~te]).predict_proba(X[te])
    return P


def llm_predictions(cache_path, eps, Y, folds):
    """Raw and CV-Platt-calibrated LLM probabilities for the episodes present in the cache."""
    cache = R.read_cache(cache_path)
    idx = np.array([i for i, e in enumerate(eps) if e["episode_id"] in cache])
    if len(idx) == 0:
        return None
    raw = np.array([[cache[eps[i]["episode_id"]]["probs"][t] for t in ERROR_TYPES] for i in idx])
    cal = np.zeros_like(raw)
    for f in sorted(set(folds[idx])):
        te = folds[idx] == f
        cal[te] = PlattPerType().fit(raw[~te], Y[idx][~te]).predict_proba(raw[te])
    lat = [cache[eps[i]["episode_id"]]["latency_s"] for i in idx]
    valid = np.mean([cache[eps[i]["episode_id"]]["valid"] for i in idx])
    return dict(idx=idx, raw=raw, cal=cal, latency=float(np.median(lat)), valid=float(valid))


def fmt_row(name, r, extra=""):
    return (f"| {name} | {r['n']} | {r['mAP']:.3f} | {r['mean_auroc']:.3f} | {r['mean_brier']:.3f} | {r['mean_nll']:.3f} | "
            f"{r['mean_ece']:.3f} | {r['subset_accuracy']:.3f} | {r['hamming_loss']:.3f} | {r['micro_f1']:.3f} | "
            f"{r['macro_f1']:.3f} | {r['top1_hit']:.3f} |{extra}")


HEADER = ("| Method | n | mAP | AUROC | Brier | NLL | ECE | Subset acc. | Hamming | micro-F1 | macro-F1 | Top-1 hit |\n"
          "|---|---|---|---|---|---|---|---|---|---|---|---|")


def report(a):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = pathlib.Path(a.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    all_eps = [json.loads(l) for l in open(a.dataset)]
    eps = [e for e in all_eps if not e["success"]]
    env = R.env_for(eps)
    fold_map = R.fold_of(sorted({e["scene"] for e in eps}))
    folds = np.array([fold_map[e["scene"]] for e in eps])
    Y = R.labels_matrix(eps)
    X = feature_matrix(eps, env["graphs"])
    nlab = Y.sum(1)
    cdir = R.cache_dir(a.dataset)
    md = [f"# Attribution results: `{pathlib.Path(a.dataset).name}`", "",
          f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `diag-attrib report`. {len(all_eps)} episodes, "
          f"{len(eps)} failed (evaluated). Scenes: {', '.join(sorted(fold_map))}; {R.N_FOLDS} scene-grouped folds "
          f"(fold of each scene: {dict(sorted(fold_map.items()))}).", ""]

    # ---------------- methods
    preds = {}
    t0 = time.perf_counter()
    preds["(a) rules"] = cv(RuleAttributor, X, Y, folds)
    t_rules = (time.perf_counter() - t0) / len(eps)
    t0 = time.perf_counter()
    preds["(b) logistic + Platt"] = cv(LogRegAttributor, X, Y, folds)
    t_lr = (time.perf_counter() - t0) / len(eps)
    preds["(b) logistic, uncalibrated"] = cv(lambda: LogRegAttributor(calibrate=False), X, Y, folds)
    llm_runs = {}
    for p in sorted(cdir.glob("llm_*.jsonl")):
        r = llm_predictions(p, eps, Y, folds)
        if r is not None:
            llm_runs[p.stem] = r
    oracle = R.read_cache(cdir / "oracle_single.jsonl")
    if oracle:
        oi = np.array([i for i, e in enumerate(eps) if e["episode_id"] in oracle])
        preds_or = np.array([[oracle[eps[i]["episode_id"]][t] for t in ERROR_TYPES] for i in oi])

    # ---------------- table 1: all failed episodes, non-LLM methods
    md += ["## 1. Methods on all failed episodes", "", HEADER]
    for name, P in preds.items():
        md.append(fmt_row(name, evaluate(Y, P, list(ERROR_TYPES))))
    if oracle:
        md.append(fmt_row("(d) oracle replay, single stage", evaluate(Y[oi], preds_or, list(ERROR_TYPES))))
    md.append("")

    # ---------------- table 2: LLM subset, all methods incl. LLM variants
    if llm_runs:
        full = max(len(r["idx"]) for r in llm_runs.values())
        complete = {k: r for k, r in llm_runs.items() if len(r["idx"]) == full}
        partial = {k: r for k, r in llm_runs.items() if len(r["idx"]) < full}
        common = np.array(sorted(set.intersection(*[set(r["idx"].tolist()) for r in complete.values()])))
        partial_txt = ", ".join("%s: %d" % (k, len(r["idx"])) for k, r in partial.items())
        md += ["## 2. LLM attributor vs. baselines", "",
               f"{len(common)} failed episodes attributed by every complete LLM run. Calibrated = per-type Platt "
               "scaling fitted on the other folds."
               + (f" Incomplete runs ({partial_txt} episodes) are listed in section 2b on their own episodes."
                  if partial else ""), "", HEADER]
        for name in ("(a) rules", "(b) logistic + Platt"):
            md.append(fmt_row(name, evaluate(Y[common], preds[name][common], list(ERROR_TYPES))))
        for name, r in complete.items():
            pos = {i: j for j, i in enumerate(r["idx"])}
            sel = [pos[i] for i in common]
            md.append(fmt_row(f"(c) {name} raw", evaluate(Y[common], r["raw"][sel], list(ERROR_TYPES))))
            md.append(fmt_row(f"(c) {name} calibrated", evaluate(Y[common], r["cal"][sel], list(ERROR_TYPES))))
        if oracle:
            pos = {i: j for j, i in enumerate(oi)}
            sel = [pos[i] for i in common if i in pos]
            md.append(fmt_row("(d) oracle replay, single stage",
                              evaluate(Y[[i for i in common if i in pos]], preds_or[sel], list(ERROR_TYPES))))
        md.append("")
        if partial:
            md += ["### 2b. Incomplete LLM runs (own episodes only; not comparable row-to-row with section 2)", "", HEADER]
            for name, r in partial.items():
                md.append(fmt_row(f"(c) {name} raw", evaluate(Y[r["idx"]], r["raw"], list(ERROR_TYPES))))
                md.append(fmt_row(f"(c) {name} calibrated", evaluate(Y[r["idx"]], r["cal"], list(ERROR_TYPES))))
            md.append("")

    # ---------------- table 3: single vs multi error
    md += ["## 3. Single-error vs. multi-error failed episodes", "", HEADER]
    for subset_name, m in (("single (1 label)", nlab == 1), ("multi (2+ labels)", nlab >= 2)):
        for name in ("(a) rules", "(b) logistic + Platt"):
            md.append(fmt_row(f"{name}, {subset_name}", evaluate(Y[m], preds[name][m], list(ERROR_TYPES))))
        for name, r in llm_runs.items():
            mm = m[r["idx"]]
            if mm.sum() > 1:
                md.append(fmt_row(f"(c) {name} cal., {subset_name}", evaluate(Y[r["idx"]][mm], r["cal"][mm], list(ERROR_TYPES))))
        if oracle:
            mm = m[oi]
            md.append(fmt_row(f"(d) oracle, {subset_name}", evaluate(Y[oi][mm], preds_or[mm], list(ERROR_TYPES))))
    md.append("")

    # ---------------- table 4: per-type metrics of the main methods
    main = {"(a) rules": preds["(a) rules"], "(b) logistic + Platt": preds["(b) logistic + Platt"]}
    best_llm = None
    if llm_runs:
        best_llm = max(llm_runs, key=lambda k: evaluate(Y[llm_runs[k]["idx"]], llm_runs[k]["cal"], list(ERROR_TYPES))["mAP"])
    md += ["## 4. Per-type metrics", "",
           "| Method | Type | Prevalence | AUROC | AP | Brier | NLL | ECE |", "|---|---|---|---|---|---|---|---|"]
    rows = list(main.items())
    if best_llm:
        rows.append((f"(c) {best_llm} cal.", None))
    for name, P in rows:
        if P is None:
            r = evaluate(Y[llm_runs[best_llm]["idx"]], llm_runs[best_llm]["cal"], list(ERROR_TYPES))
        else:
            r = evaluate(Y, P, list(ERROR_TYPES))
        for t in ERROR_TYPES:
            v = r["per_type"][t]
            md.append(f"| {name} | {t} | {v['prevalence']:.2f} | {v['auroc']:.3f} | {v['ap']:.3f} | {v['brier']:.3f} | "
                      f"{v['nll']:.3f} | {v['ece']:.3f} |")
    md.append("")

    # ---------------- table 5: feature-group ablation for (b)
    md += ["## 5. Ablation: evidence feature groups for (b) logistic + Platt", "",
           "| Features | mAP | AUROC | Brier | ECE |", "|---|---|---|---|---|"]
    r = evaluate(Y, preds["(b) logistic + Platt"], list(ERROR_TYPES))
    md.append(f"| all ({len(FEATURES)}) | {r['mAP']:.3f} | {r['mean_auroc']:.3f} | {r['mean_brier']:.3f} | {r['mean_ece']:.3f} |")
    keep_form = [FEATURES.index("has_room"), FEATURES.index("has_ref")]
    for g, names in FEATURE_GROUPS.items():
        cols = [i for i, f in enumerate(FEATURES) if f not in names]
        r = evaluate(Y, cv(LogRegAttributor, X[:, cols], Y, folds), list(ERROR_TYPES))
        md.append(f"| without {g} | {r['mAP']:.3f} | {r['mean_auroc']:.3f} | {r['mean_brier']:.3f} | {r['mean_ece']:.3f} |")
    for g, names in FEATURE_GROUPS.items():
        cols = sorted(set(keep_form) | {FEATURES.index(f) for f in names})
        r = evaluate(Y, cv(LogRegAttributor, X[:, cols], Y, folds), list(ERROR_TYPES))
        md.append(f"| only {g} (+ instruction form) | {r['mAP']:.3f} | {r['mean_auroc']:.3f} | {r['mean_brier']:.3f} | {r['mean_ece']:.3f} |")
    md.append("")

    # ---------------- table 6: navigation success per planned category
    md += ["## 6. Navigation success per planned error combination (all episodes)", "",
           "| Planned errors | Episodes | Success |", "|---|---|---|"]
    by = collections.defaultdict(list)
    for e in all_eps:
        by[" + ".join(SHORT[x] for x in e["planned"]) or "clean"].append(e["success"])
    for k, v in by.items():
        md.append(f"| {k} | {len(v)} | {np.mean(v):.1%} |")
    md.append("")

    # ---------------- table 7: oracle replay as a label check
    if oracle:
        sel = [eps[i] for i in oi]
        none_ok = np.mean([oracle[e["episode_id"]]["_none"] == 0 for e in sel])
        all_ok = np.mean([oracle[e["episode_id"]]["_all"] == 1 for e in sel])
        md += ["## 7. Counterfactual oracle replay as a label check", "",
               f"- replay without oracles reproduces the failure: {none_ok:.1%} of {len(sel)} failed episodes",
               f"- all 7 oracles together fix the failure: {all_ok:.1%}", "",
               "| Type | Labelled | Fixed by its own oracle (recall of labels) | Oracle fixes but not labelled |",
               "|---|---|---|---|"]
        for k, t in enumerate(ERROR_TYPES):
            lab = Y[oi][:, k] == 1
            fix = preds_or[:, k] == 1
            md.append(f"| {t} | {lab.sum()} | {fix[lab].mean() if lab.any() else float('nan'):.1%} | {(fix & ~lab).sum()} |")
        md.append("")
        sh = R.read_cache(cdir / "oracle_shapley.jsonl")
        if sh:
            md += ["Exact Shapley values (7 oracles, 128 replays each) on multi-error failures: mean credit per type, "
                   "for episodes where the type is labelled vs. not.", "",
                   "| Type | Mean φ when labelled | Mean φ when not labelled |", "|---|---|---|"]
            ids = {e["episode_id"]: i for i, e in enumerate(eps)}
            for k, t in enumerate(ERROR_TYPES):
                on = [s[t] for eid, s in sh.items() if Y[ids[eid], k]]
                off = [s[t] for eid, s in sh.items() if not Y[ids[eid], k]]
                md.append(f"| {t} | {np.mean(on) if on else float('nan'):.3f} ({len(on)}) | "
                          f"{np.mean(off) if off else float('nan'):.3f} ({len(off)}) |")
            md.append("")

    # ---------------- table 8: cost
    md += ["## 8. Cost per failed episode", "", "| Method | Median latency | Notes |", "|---|---|---|",
           f"| (a) rules | {t_rules * 1e3:.2f} ms | CPU; feature extraction not included |",
           f"| (b) logistic + Platt | {t_lr * 1e3:.2f} ms | CPU, fit + predict amortised |"]
    for name, r in llm_runs.items():
        md.append(f"| (c) {name} | {r['latency']:.2f} s | GPU; valid JSON {r['valid']:.1%} |")
    if oracle:
        md.append("| (d) oracle single-stage | ≈ 9 navigator re-runs | needs ground truth; not deployable |")
    md.append("")

    # ---------------- figures
    def style(ax):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)

    fig_methods = [("(a) rules", Y, preds["(a) rules"]), ("(b) logistic + Platt", Y, preds["(b) logistic + Platt"])]
    if best_llm:
        r = llm_runs[best_llm]
        fig_methods.append((f"(c) {best_llm} cal.", Y[r["idx"]], r["cal"]))
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), sharex=True, sharey=True)
    for k, t in enumerate(ERROR_TYPES):
        ax = axes.flat[k]
        style(ax)
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
        for c, (name, Yk, Pk) in enumerate(fig_methods):
            pts = reliability(Yk[:, k], Pk[:, k])
            ax.plot([p[1] for p in pts], [p[2] for p in pts], "-o", color=SERIES[c], lw=2, ms=5,
                    markeredgecolor="white", markeredgewidth=1.2, label=name)
        ax.set_title(t.replace("_", " "), fontsize=10, color=INK)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes.flat[-1].axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(h, l, loc="center", frameon=False, fontsize=9, labelcolor=INK)
    fig.supxlabel("mean predicted probability", color=MUTED)
    fig.supylabel("observed frequency", color=MUTED)
    fig.suptitle("Reliability per error type (failed episodes, scene-grouped CV)", color=INK)
    fig.tight_layout()
    fig.savefig(out / "figures" / "reliability.png", dpi=120)
    plt.close(fig)

    name, Yc, Pc = fig_methods[-1]
    C = cooccurrence_confusion(Yc, Pc, list(ERROR_TYPES))
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(C, cmap="Blues", vmin=0, vmax=1)
    labels = [SHORT[t] for t in ERROR_TYPES]
    ax.set_xticks(range(7), labels, rotation=30, color=INK, fontsize=9)
    ax.set_yticks(range(7), labels, color=INK, fontsize=9)
    for i in range(7):
        for j in range(7):
            if not np.isnan(C[i, j]):
                ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if C[i, j] > 0.6 else INK)
    ax.set_xlabel("predicted (p ≥ 0.5)", color=MUTED)
    ax.set_ylabel("true type present", color=MUTED)
    ax.set_title(f"Co-occurrence confusion: {name}", color=INK, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(out / "figures" / "cooccurrence.png", dpi=120)
    plt.close(fig)

    cats = sorted(by.items(), key=lambda kv: np.mean(kv[1]))
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(cats) + 1.2))
    style(ax)
    ax.barh(range(len(cats)), [np.mean(v) * 100 for _, v in cats], color=SERIES[0], height=0.7)
    ax.set_yticks(range(len(cats)), [k for k, _ in cats], fontsize=8, color=INK)
    for i, (_, v) in enumerate(cats):
        ax.text(np.mean(v) * 100 + 1, i, f"{np.mean(v):.0%}", va="center", fontsize=7, color=MUTED)
    ax.set_xlim(0, 100)
    ax.set_xlabel("navigation success (%)", color=MUTED)
    ax.set_title("Navigation success by planned error combination", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "figures" / "nav_success.png", dpi=120)
    plt.close(fig)

    md += ["## Figures", "", "![reliability](figures/reliability.png)", "",
           "![co-occurrence](figures/cooccurrence.png)", "", "![navigation success](figures/nav_success.png)", ""]
    (out / "results.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out / 'results.md'} and {out / 'figures'}")
