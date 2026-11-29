import pytest

np = pytest.importorskip("numpy")

from dl.data import build_sample, check_no_overlap, e1_folds, pad_batch
from tgbiconn import synthetic


def e1_graphs():
    graphs = []
    for family in ("S1", "S2", "S4", "S5"):
        graphs.extend(
            synthetic.generate(family, seed, profile="e1")
            for seed in range(20)
        )
    graphs.extend(
        synthetic.generate("S9", seed, profile="e1") for seed in range(40)
    )
    return graphs


def test_e1_folds_cover_all_graphs_and_are_disjoint():
    graphs = e1_graphs()
    folds = e1_folds(graphs, seed=42)
    assert [fold.name for fold in folds] == ["A", "B"]
    for fold in folds:
        parts = (fold.train, fold.val, fold.test)
        check_no_overlap(parts)
        assert sorted(fold.train + fold.val + fold.test) == list(
            range(len(graphs))
        )
        assert fold.val


def test_e1_folds_base_split_is_14_3_3_per_family():
    graphs = e1_graphs()
    fold = e1_folds(graphs, seed=42)[0]
    for family in ("S1", "S2", "S4"):
        family_idx = {
            i for i, graph in enumerate(graphs) if graph.family == family
        }
        assert len(family_idx & set(fold.train)) == 14
        assert len(family_idx & set(fold.val)) == 3
        assert len(family_idx & set(fold.test)) == 3


def test_e1_folds_hold_out_s5_mechanism_and_s9_side():
    graphs = e1_graphs()
    fold_a, fold_b = e1_folds(graphs, seed=42)
    s5 = {i for i, graph in enumerate(graphs) if graph.family == "S5"}
    s9 = {i for i, graph in enumerate(graphs) if graph.family == "S9"}
    s5_order = {
        i for i in s5 if graphs[i].params["block"] == "order"
    }
    s5_delta = {
        i for i in s5 if graphs[i].params["block"] == "delta"
    }
    s9_triangles = {
        i for i in s9 if graphs[i].params["side"] == "triangles"
    }
    s9_cycle = {i for i in s9 if graphs[i].params["side"] == "cycle"}

    assert set(fold_a.train) & s5 == s5_order
    assert set(fold_a.test) & s5 == s5_delta
    assert set(fold_b.train) & s5 == s5_delta
    assert set(fold_b.test) & s5 == s5_order

    assert set(fold_a.train) & s9 == s9_triangles
    assert set(fold_a.test) & s9 == s9_cycle
    assert set(fold_b.train) & s9 == s9_cycle
    assert set(fold_b.test) & s9 == s9_triangles

    assert fold_a.s5_train == "order" and fold_a.s5_test == "delta"
    assert fold_a.s9_train == "triangles" and fold_a.s9_test == "cycle"
    assert fold_b.s5_train == "delta" and fold_b.s5_test == "order"
    assert fold_b.s9_train == "cycle" and fold_b.s9_test == "triangles"


def test_e1_folds_are_deterministic():
    graphs = e1_graphs()
    first = e1_folds(graphs, seed=42)
    second = e1_folds(graphs, seed=42)
    assert [
        (fold.train, fold.val, fold.test) for fold in first
    ] == [
        (fold.train, fold.val, fold.test) for fold in second
    ]


def test_train_model_returns_history_and_best_state():
    pytest.importorskip("torch")
    from dl.train import predict, train_model

    train_graphs = [
        synthetic.t_chain(length=2),
        synthetic.t_hourglass(left=2, right=2),
        synthetic.t_cycle(left=2, right=1),
    ]
    val_graphs = [
        synthetic.t_chain(length=3),
        synthetic.t_hourglass(left=1, right=2),
    ]
    train_samples = [build_sample(graph, task="pair") for graph in train_graphs]
    val_samples = [build_sample(graph, task="pair") for graph in val_graphs]

    model, state = train_model(
        train_samples,
        val_samples,
        epochs=80,
        hidden=16,
        seed=0,
        patience=40,
        eval_every=10,
    )
    assert state.epochs > 0
    assert state.best_epoch >= 1
    assert state.eval_epochs
    assert len(state.train_loss) == len(state.val_loss)
    assert len(state.train_exact) == len(state.val_exact)
    assert len(state.eval_epochs) == len(state.train_loss)
    actor_pred, event_pred = predict(model, pad_batch(val_samples))
    assert actor_pred.shape[0] == len(val_samples)
    assert event_pred.shape[0] == len(val_samples)
