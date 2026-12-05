import csv
import numpy as np

rng = np.random.default_rng(0)
n_topics, per_topic, n_layers, width = 20, 6, 8, 64
n = n_topics * per_topic
X = rng.normal(size=(n, n_layers, width)).astype(np.float32)
concept = rng.normal(size=width)
concept /= np.linalg.norm(concept)
rows = []
for i in range(n):
    y = i % 2
    X[i, 4:] += 1.5 * y * concept          # the concept appears from layer 4 on
    rows.append({"id": f"r{i}", "topic": f"t{i // per_topic}", "is_true": y,
                 "text": f"statement {i} about topic {i // per_topic}"})
np.savez("acts.npz", resid=X)
with open("labels.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["id", "topic", "is_true", "text"])
    w.writeheader()
    w.writerows(rows)
