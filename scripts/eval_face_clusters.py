"""Evaluate face clustering against LFW folder identities.

Ground truth: data/raw/faces/<Person>/*.jpg. Metrics: adjusted Rand
index, purity and completeness, plus a fragmentation report (people split
across multiple clusters) and a merge report (clusters mixing identities).

Usage:
    python -m scripts.eval_face_clusters
"""

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from app.db import SessionLocal
from app.models import Photo

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    from sklearn.metrics import adjusted_rand_score

    db = SessionLocal()
    try:
        rows = [p for p in db.query(Photo).all() if p.face_cluster_id is not None]
    finally:
        db.close()

    truth = []
    predicted = []
    for p in rows:
        parts = Path(p.path).parts
        if "faces" not in parts:
            continue
        person = parts[parts.index("faces") + 1]
        truth.append(person)
        predicted.append(int(p.face_cluster_id))

    truth = np.array(truth)
    predicted = np.array(predicted)
    n = len(truth)
    ari = adjusted_rand_score(truth, predicted)

    per_truth = defaultdict(list)
    for person, cluster in zip(truth, predicted):
        per_truth[person].append(cluster)
    purity = sum(
        Counter(clusters).most_common(1)[0][1] for clusters in per_truth.values()
    ) / n

    per_cluster = defaultdict(list)
    for person, cluster in zip(truth, predicted):
        per_cluster[cluster].append(person)
    assigned = sum(len(v) for k, v in per_cluster.items() if k >= 0)
    completeness = sum(
        Counter(persons).most_common(1)[0][1]
        for k, persons in per_cluster.items() if k >= 0
    ) / assigned

    print(f"faces clustered: {n} (noise -1: {int((predicted == -1).sum())})")
    print(f"adjusted rand index:  {ari:.3f}")
    print(f"purity:               {purity:.1%}")
    print(f"completeness:         {completeness:.1%}")

    fragments = []
    for person, clusters in per_truth.items():
        counts = Counter(clusters)
        non_noise = sum(c for c, k in counts.items() if c >= 0)
        if len(counts) > 1:
            fragments.append((person, len(counts), non_noise))
    fragments.sort(key=lambda t: -t[1])
    print(f"\npeople split across clusters: {len(fragments)}")
    for person, ncl, nassigned in fragments[:8]:
        print(f"  {person:28s} {ncl} clusters, {nassigned} photos assigned")

    merges = []
    for cluster, persons in per_cluster.items():
        if cluster >= 0 and len(set(persons)) > 1:
            merges.append((cluster, len(persons), len(set(persons))))
    merges.sort(key=lambda t: -t[1])
    print(f"\nclusters mixing identities: {len(merges)}")
    for cluster, size, npeople in merges[:8]:
        print(f"  cluster {cluster:5d} {size} photos, {npeople} identities")
    return 0


if __name__ == "__main__":
    sys.exit(main())
