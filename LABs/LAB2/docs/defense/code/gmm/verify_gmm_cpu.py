"""Independent CPU checks for a sealed frozen-GMM supplement; never fit.

Recompute geometry with sklearn on exactly the recorded scopes. Check Gaussian
densities against scipy.stats.norm on fixed random and extreme diagnostic rows.
Write a separate verification directory, leaving source artifacts untouched.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm
from sklearn import metrics
from threadpoolctl import threadpool_limits

from gmm_anomaly import FEATURES, FEATURE_HASH, INDEX_HASH, P2, TERMS, align, digest, read_json, require, save_json


def verify(source, output):
    require(not output.exists(), "choose a new verification directory")
    summary = read_json(source / "summary.json")
    require(summary["device"] == "cpu" and summary["metric_dtype"] == "float64"
            and summary["CPU_supplement_not_CUDA_replay"]
            and summary["full_interventions_executed"] and summary["all_metrics_ok"], "not a complete CPU supplement")
    original = {str(p.relative_to(source)): digest(p) for p in source.rglob("*") if p.is_file()}
    sealed = read_json(source / "artifact_hashes.json")
    for key, value in sealed.items():
        require(digest(source / Path(key.replace("\\", "/"))) == value, "artifact mismatch: " + key)
    for key, value in summary["input_sha256"].items():
        require(digest(Path(key)) == value, "input changed: " + key)
    require(digest(FEATURES) == FEATURE_HASH and digest(P2 / "diagnostic_indices.npy") == INDEX_HASH,
            "feature/subset identity mismatch")
    with np.load(FEATURES, allow_pickle=False) as z:
        X = z["X"].astype(np.float64)
    sample = np.load(P2 / "diagnostic_indices.npy", allow_pickle=False)
    points = dict(np.load(source / "point_diagnostics.npz", allow_pickle=False))
    labels = dict(np.load(source / "intervention_labels.npz", allow_pickle=False))
    np.testing.assert_array_equal(np.load(source / "density_indices.npy", allow_pickle=False), np.arange(len(X)))
    for name in ("normal", "special"):
        ll = points[name + "_ll"]
        np.testing.assert_allclose(sum(points[name + "_" + t] for t in TERMS), ll, rtol=1e-10, atol=1e-8)
        np.testing.assert_array_equal(points[name + "_labels"], labels["archived_" + name])
    np.testing.assert_array_equal(labels["original"], labels["archived_special"])
    delta = points["special_ll"] - points["normal_ll"]
    np.testing.assert_allclose(delta.mean(), summary["density_groups"]["all"]["mean_delta_ll"], atol=1e-10)
    # Fixed verification sample plus extremes; NOT a replacement silhouette subset.
    random = np.random.default_rng(20261125).choice(len(X), 32, replace=False)
    indices = np.unique(np.r_[random, np.argsort(delta)[:32], np.argsort(delta)[-32:]])
    density_checks = {}
    for name, key in (("normal", "gmm_k10_seed17"), ("special", "gmm_k10_seed20261123")):
        with np.load(P2 / "candidates" / key / "model.npz", allow_pickle=False) as model:
            w, mu, v = [model[n].astype(np.float64) for n in ("weights", "means", "variances")]
        q = np.log(w) + norm.logpdf(X[indices, None, :], loc=mu, scale=np.sqrt(v)).sum(2)
        independent = logsumexp(q, axis=1)
        np.testing.assert_allclose(independent, points[name + "_ll"][indices], rtol=1e-10, atol=1e-8)
        np.testing.assert_array_equal(q.argmax(1), points[name + "_labels"][indices])
        density_checks[name] = dict(n=len(indices), max_abs_ll_difference=float(np.max(np.abs(independent - points[name + "_ll"][indices]))))
    cache, checks = {}, {}
    for name, lab in labels.items():
        cache_key = lab.tobytes()
        if cache_key not in cache:
            print("Independent sklearn metrics:", name, flush=True)
            cache[cache_key] = dict(silhouette=float(metrics.silhouette_score(X[sample], lab[sample])),
                                    calinski_harabasz=float(metrics.calinski_harabasz_score(X, lab)),
                                    davies_bouldin=float(metrics.davies_bouldin_score(X, lab)))
        result = summary["interventions"][name]
        checks[name] = {}
        ids, sizes = np.unique(lab, return_counts=True)
        require(result["actual_k"] == len(ids) and result["cluster_sizes"] == sizes.tolist()
                and result["sample_covered_clusters"] == len(np.unique(lab[sample])), "cluster count mismatch")
        for metric, independent in cache[cache_key].items():
            np.testing.assert_allclose(result[metric], independent, rtol=1e-8, atol=1e-7)
            checks[name][metric] = dict(independent=independent, absolute_difference=abs(independent - result[metric]))
    np.testing.assert_array_equal(labels["original"], labels["uniform_weights"])
    np.testing.assert_array_equal(labels["shared_sphere"], labels["uniform_shared"])
    # Independent nearest-mean assignment to the FROZEN anomalous means.
    with np.load(P2 / "candidates/gmm_k10_seed20261123/model.npz", allow_pickle=False) as model:
        mu = model["means"].astype(np.float64)
    nearest, _ = metrics.pairwise_distances_argmin_min(X, mu)
    np.testing.assert_array_equal(nearest, labels["uniform_shared"])
    moved = labels["original"] != labels["shared_sphere"]
    origins, counts = np.unique(labels["original"][moved], return_counts=True)
    partition_comparison = {}
    for name in ("original", "shared_sphere"):
        aligned, mapping, table = align(labels["archived_normal"], labels[name])
        partition_comparison[name] = dict(aligned_changes_vs_normal=int(np.count_nonzero(aligned != labels["archived_normal"])),
                                           mapping_to_normal=mapping.tolist(), contingency=table.tolist())
    require(all(digest(source / relative) == value for relative, value in original.items()), "source output changed")
    output.mkdir(parents=True)
    np.save(output / "density_check_indices.npy", indices)
    result = dict(task="T0024", passed=True, source=str(source.resolve()),
                  source_summary_sha256=digest(source / "summary.json"),
                  verifier_sha256=digest(Path(__file__)), original_files_unchanged=len(original),
                  sealed_artifacts_checked=len(sealed), density_checks=density_checks,
                  density_check_seed=20261125, density_check_scope="32 random + 32 lowest/highest delta, unique rows",
                  independent_metric_checks=checks, unique_partitions_checked=len(cache),
                  nearest_frozen_mean_identity_verified=True,
                  moved_after_sphericalization=int(moved.sum()),
                  moved_original_component_counts=dict(zip(origins.astype(str).tolist(), counts.tolist())),
                  partition_comparison=partition_comparison)
    save_json(output / "verification.json", result)
    save_json(output / "artifact_hashes.json", {p.name: digest(p) for p in output.iterdir() if p.is_file()})
    print(json.dumps({k: result[k] for k in ("passed", "original_files_unchanged", "unique_partitions_checked", "moved_after_sphericalization")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        verify(args.source, args.output)
