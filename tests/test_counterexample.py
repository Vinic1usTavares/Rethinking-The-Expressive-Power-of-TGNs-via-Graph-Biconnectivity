from dl import counterexample as cx


def test_wl_collides_on_paper_construction():
    g = cx.two_triangles()
    gp = cx.six_cycle()
    assert g.num_actors == gp.num_actors == 6
    assert len(g) == len(gp) == 6
    for rounds in range(7):
        assert cx.wl_signature(
            g, rounds=rounds, directed=False
        ) == cx.wl_signature(gp, rounds=rounds, directed=False)


def test_corresponding_node_colors_match():
    g = cx.two_triangles()
    gp = cx.six_cycle()
    colors_g = cx.wl_colors(g, rounds=6, directed=False)
    colors_gp = cx.wl_colors(gp, rounds=6, directed=False)
    for a, b in cx.BIJECTION.items():
        assert colors_g[a] == colors_gp[b]


def test_global_actor_cuts_differ():
    _, actors_g, _ = cx.global_cuts(cx.two_triangles())
    _, actors_gp, _ = cx.global_cuts(cx.six_cycle())
    assert actors_g == set()
    assert actors_gp == set(range(6))


def test_reachability_requires_strict_time():
    # 0 -> 1 em t=1; 1 -> 2 em t=1 nao pode continuar no mesmo instante.
    stream = cx.build([(0, 1, 1), (1, 2, 1)], ("a", "b", "c"))
    assert cx.undirected_reachable(stream, 0) == {
        1
    }
    assert 2 not in cx.undirected_reachable(stream, 0)


def test_report_is_consistent():
    out = cx.report(rounds=6)
    assert out["wl_same"] is True
    assert all(out["node_colors_match"].values())
    assert out["two_triangles"]["actor_cuts"] == []
    assert sorted(out["six_cycle"]["actor_cuts"]) == sorted(cx.NAMES_CYCLE)
