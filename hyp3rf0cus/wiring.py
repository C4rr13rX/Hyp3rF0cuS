"""Sparse causal gates over logged votes."""

import numpy as np

ROUTES = ("forecast", "static", "outcomes", "lags", "errors", "integrated")
N = len(ROUTES)
# Source -> destination gates use earlier correctness or same-step agreement.
DELAYS = (1, 2, 3)


def signals(samples):
    votes = np.array(
        [[1 if r["votes"][k] == "Y" else -1 for k in ROUTES] for r in samples]
    )
    generation = {(r["generation"], r["lane"]): i for i, r in enumerate(samples)}
    if len(generation) != len(samples):
        raise ValueError("Duplicate proposal")
    history = np.zeros((len(samples), len(DELAYS), N))
    for i, r in enumerate(samples):
        for step, d in enumerate(DELAYS):
            j = generation.get((r["generation"] - d, r["lane"]))
            if j is not None:
                if j >= i:
                    raise ValueError("Noncausal history")
                history[i, step] = votes[j] * (1 if samples[j]["truth"] == "Y" else -1)
    return votes, history


def encode(samples):
    # Every edge modulates its destination vote. No current outcomes in features.
    v, h = signals(samples)
    agree = v[:, :, None] * v[:, None, :]
    agreement = (agree > 0).astype(float)
    agreement[:, np.arange(N), np.arange(N)] = 0
    f = np.concatenate(
        [
            np.ones((*v.shape, 1)),
            agreement,
            np.broadcast_to(h.reshape(len(v), 1, -1), (len(v), N, len(DELAYS) * N)),
        ],
        axis=2,
    )
    return f, v


def decisions(f, v, graph):
    # Inhibit inactive routes, cap amplification and fall back to static on ties.
    active = np.clip((f * graph).sum(-1), 0, 2)
    output = (v * active).sum(-1)
    return np.where(abs(output) < 1e-8, v[..., 1], np.sign(output))


def evolve(runs, lane, seed):
    rng = np.random.default_rng(seed)
    parts = [[r for r in run if r["lane"] == lane] for run in runs]
    if not parts or any(not p for p in parts):
        raise ValueError("Each run must include the lane")
    fv = [encode(p) for p in parts]
    f = np.concatenate([x for x, _ in fv])
    v = np.concatenate([x for _, x in fv])
    truth = np.array([1 if r["truth"] == "Y" else -1 for p in parts for r in p])
    # Give each seed/target equal weight. Combine decision loss and missed improvement.
    loss = []
    for p in parts:
        gap = np.array([abs(r["diff"]) for r in p])
        if not np.isfinite(gap).all() or gap.sum() == 0:
            raise ValueError("Supply finite gaps including at least one non-tie")
        loss.extend(0.4 / len(p) + 0.6 * gap / gap.sum())
    loss = np.array(loss) / len(parts)
    pop = np.zeros((48, N, f.shape[-1]))
    pop[:N, :, 0] = np.eye(N)
    pop[N:, :, 0] = rng.random((48 - N, N))
    trail = []
    for gen in range(28):
        # Evaluate all candidates with cached real pool votes.
        weights = np.einsum("srf,prf->psr", f, pop)
        totals = (weights.clip(0, 2) * v).sum(-1)
        picks = np.where(abs(totals) < 1e-8, v[:, 1], np.sign(totals))
        cost = (picks != truth) @ loss + 0.001 * np.count_nonzero(pop, axis=(1, 2))
        elite = pop[np.argsort(cost)[:8]]
        trail.append(float(cost.min()))
        a, b = elite[rng.integers(8, size=(2, 40))]
        child = np.where(rng.random((40, N, 1)) < 0.5, a, b)
        for i in range(len(child)):
            dst = rng.integers(N)
            gate = rng.integers(f.shape[-1]) if rng.random() < 0.8 else 0
            child[i, dst, gate] = rng.choice([-1, -0.5, 0, 0.25, 0.5, 1, 1.5])
            if rng.random() < 0.3:
                child[i, dst, :] = 0
        if gen >= 5 and trail[-1] == trail[-6]:
            child[-6:] = 0
            child[-6:, :, 0] = rng.random((6, N))
        pop = np.concatenate([elite, child])
    return elite[0], trail


def apply_graph(samples, graphs):
    f, v = encode(samples)
    graph = np.array([graphs[r["lane"]] for r in samples])
    for name, features in [
        ("evolved", f),
        ("noDelay", f.copy()),
        ("reverse", f.copy()),
    ]:
        if name == "noDelay":
            features[:, :, 1 + N :] = 0
        if name == "reverse":
            features[:, :, 1 + N :] = (
                f[:, :, 1 + N :]
                .reshape(len(v), N, 3, N)[:, :, ::-1]
                .reshape(len(v), N, -1)
            )
        for r, y in zip(samples, decisions(features, v, graph)):
            r["votes"][name] = "Y" if y == 1 else "N"
