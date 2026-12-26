"""Regressions for the faults found by the canonical audit."""

from __future__ import annotations

from types import SimpleNamespace

import cmenpy as cm
import numpy as np
import pytest

from menzoo import ALGORITHMS
from menzoo.operators import finite_cost

BOX = [(-10.0, 10.0)] * 5


def sphere(x):
    return float(np.sum(x * x))


def holes(value):
    """Sphere that returns ``value`` on part of the box."""
    return lambda x: value if x[0] > 3.0 else sphere(x)


def solve(name, target=sphere, box=BOX, epochs=15, pop_size=20, **kwargs):
    model = ALGORITHMS[name](seed=1, **kwargs)
    return model.solve(target, box, epochs=epochs, pop_size=pop_size)  # ty: ignore[invalid-argument-type]


def visited(name, target, epochs=30):
    seen = []

    def record(x):
        seen.append(np.array(x, dtype=float))
        return target(x)

    solve(name, record, epochs=epochs)
    return np.array(seen)


def test_finite_cost_uses_the_worst_finite_value() -> None:
    values = np.array([1.0, np.nan, 3.0, np.inf])
    np.testing.assert_array_equal(finite_cost(values, "min"), [1.0, 3.0, 3.0, 3.0])
    np.testing.assert_array_equal(finite_cost(values, "max"), [-1.0, -1.0, -3.0, -1.0])
    np.testing.assert_array_equal(finite_cost(values[[1, 3]], "min"), [0.0, 0.0])


@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("name", ["AntLionOptimizer", "DevelopedAntLionOptimizer"])
def test_ant_lion_survives_non_finite_fitness(name, value) -> None:
    best, _ = solve(name, holes(value))
    assert np.isfinite(best)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_fireworks_survives_non_finite_fitness(value) -> None:
    best, _ = solve("FireworksAlgorithm", holes(value))
    assert np.isfinite(best)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_invasive_weed_survives_non_finite_fitness(value) -> None:
    best, _ = solve("InvasiveWeedOptimization", holes(value))
    assert np.isfinite(best)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_atom_search_does_not_collapse_to_the_centre(value) -> None:
    seen = visited("AtomSearchOptimization", holes(value))
    assert not np.any(np.all(np.abs(seen) < 1e-9, axis=1))


@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize(
    "name", sorted(n for n in ALGORITHMS if n.endswith("TugOfWarOptimization"))
)
def test_tug_of_war_keeps_moving_with_non_finite_fitness(name, value) -> None:
    seen = visited(name, holes(value))
    half = seen[len(seen) // 2 :].round(9)
    assert len(np.unique(half, axis=0)) > 40


@pytest.mark.parametrize("name", ["VirusColonySearch", "DevelopedVirusColonySearch"])
def test_virus_colony_search_handles_large_populations(name) -> None:
    best, _ = solve(name, epochs=2, pop_size=400)
    assert np.isfinite(best)


def test_grid_search_handles_grids_beyond_int64() -> None:
    best, _ = solve("GridSearch", box=BOX * 8, epochs=3)
    assert np.isfinite(best)


@pytest.mark.parametrize(
    ("name", "pop_size"),
    [("CatSwarmOptimization", 3), ("RandomWalkGreyWolfOptimizer", 2)],
)
def test_scoring_blocks_larger_than_the_population(name, pop_size) -> None:
    best, _ = solve(name, pop_size=pop_size)
    assert np.isfinite(best)


@pytest.mark.parametrize("pop_size", [2, 3])
def test_fire_hawk_accepts_tiny_populations(pop_size) -> None:
    best, _ = solve("FireHawkOptimization", pop_size=pop_size)
    assert np.isfinite(best)


@pytest.mark.parametrize(
    "name", sorted(n for n in ALGORITHMS if n.endswith("QueuingSearchAlgorithm"))
)
def test_queuing_search_accepts_two_agents(name) -> None:
    best, _ = solve(name, pop_size=2)
    assert np.isfinite(best)


@pytest.mark.parametrize(
    ("name", "minimum"),
    [
        ("GainingSharingKnowledgeBasedAlgorithm", 4),
        ("DevelopedGainingSharingKnowledgeBasedAlgorithm", 4),
        ("NuclearReactionOptimization", 3),
    ],
)
def test_too_small_population_is_rejected_clearly(name, minimum) -> None:
    with pytest.raises(ValueError, match="pop_size"):
        solve(name, pop_size=minimum - 1)
    best, _ = solve(name, pop_size=minimum)
    assert np.isfinite(best)


def watch_epochs(monkeypatch, name, read, epochs=15, pop_size=20, target=sphere):
    """Run ``name`` and collect ``read(model, population)`` after every epoch."""
    cls = ALGORITHMS[name].model_class
    evolve = cls.evolve
    records = []

    def spy(self, e, ctx):
        evolve(self, e, ctx)
        records.append(read(self, cm.PopulationSwarm(ctx.buff)))

    monkeypatch.setattr(cls, "evolve", spy)
    solve(name, target, epochs=epochs, pop_size=pop_size)
    return records


@pytest.mark.parametrize(
    "name", ["BatAlgorithm", "AdaptiveBatAlgorithm", "ModifiedBatAlgorithm"]
)
def test_bat_pulse_rate_grows_from_its_initial_value(monkeypatch, name) -> None:
    rates = watch_epochs(monkeypatch, name, lambda m, _: np.array(m.rate))
    # r_i = r_0 (1 - exp(-gamma t)) with t >= 1, or r_0 before the first improvement
    assert np.min(rates) >= 0.5 * (1.0 - np.exp(-0.9)) - 1e-12
    assert np.max(rates) <= 0.5


@pytest.mark.parametrize(
    "name", ["SlimeMouldAlgorithm", "DevelopedSlimeMouldAlgorithm"]
)
def test_slime_weights_follow_the_fitness_rank(monkeypatch, name) -> None:
    cls = ALGORITHMS[name].model_class
    evolve = cls.evolve

    def check(self, e, ctx):
        fitness = np.array(cm.PopulationSwarm(ctx.buff).F, dtype=float)
        evolve(self, e, ctx)
        order = np.argsort(fitness, kind="stable")
        weights = np.array(self.weights)
        # Eq. 2.5: the better half is weighted above one, the rest below
        assert np.all(weights[order[: len(order) // 2]] >= 1.0)
        assert np.all(weights[order[len(order) // 2 + 1 :]] <= 1.0)

    monkeypatch.setattr(cls, "evolve", check)
    solve(name)


def test_dragonfly_keeps_its_step_and_aligns_with_neighbours(monkeypatch) -> None:
    cls = ALGORITHMS["DragonflyOptimization"].model_class
    do_step = cls.do_step  # ty: ignore[missing-attribute]
    calls = []

    def spy(*args):
        calls.append([np.array(a) for a in args[:4]])
        return do_step(*args)

    monkeypatch.setattr(cls, "do_step", staticmethod(spy))
    solve("DragonflyOptimization", epochs=30)
    delta, _, ali, coh = (np.vstack(column) for column in zip(*calls, strict=True))
    assert np.any(delta != 0.0)
    assert not np.allclose(ali, coh)


def assert_fitness_matches_position(monkeypatch, name) -> None:
    def shifted(x):
        return sphere(x - 1.3)

    def read(_, pop):
        return np.array(pop.X, dtype=float), np.array(pop.F, dtype=float)

    records = watch_epochs(
        monkeypatch, name, read, epochs=150, pop_size=12, target=shifted
    )
    for positions, fitness in records:
        np.testing.assert_allclose(fitness, [shifted(x) for x in positions])


def test_elitist_tlbo_stores_the_fitness_of_each_position(monkeypatch) -> None:
    assert_fitness_matches_position(
        monkeypatch, "ElitistTeachingLearningBasedOptimization"
    )


@pytest.mark.parametrize(
    "name", ["SearchAndRescueOptimization", "DevelopedSearchAndRescueOptimization"]
)
def test_search_and_rescue_restarts_stale_rescuers(monkeypatch, name) -> None:
    assert_fitness_matches_position(monkeypatch, name)


def test_water_cycle_rain_moves_rivers(monkeypatch) -> None:
    assert_fitness_matches_position(monkeypatch, "WaterCycleAlgorithm")


def test_info_draws_the_better_individual_once(monkeypatch) -> None:
    cls = ALGORITHMS["WeightedMeanOfVectors"].model_class
    evolve = cls.evolve
    draws = []

    class Rng:
        def __init__(self, rng):
            self.rng = rng

        def __getattr__(self, attr):
            return getattr(self.rng, attr)

        def integers(self, *args, **kwargs):
            if args == (2, 6):
                draws.append(args)
            return self.rng.integers(*args, **kwargs)

    def spy(self, e, ctx):
        proxy = SimpleNamespace(
            buff=ctx.buff,
            rng=Rng(ctx.rng),
            bounds=ctx.bounds,
            sense=ctx.sense,
            epochs=ctx.epochs,
        )
        evolve(self, e, proxy)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(cls, "evolve", spy)
    solve("WeightedMeanOfVectors", epochs=10)
    assert len(draws) == 10


def test_child_drawing_hand_pressure_uses_the_problem_bounds(monkeypatch) -> None:
    cls = ALGORITHMS["ChildDrawingDevelopmentOptimization"].model_class
    draw, greedy = cls.draw, cls.greedy  # ty: ignore[missing-attribute]
    drawn, taken = [], []

    def spy_draw(*args):
        drawn.append(np.array(draw(*args)))
        return drawn[-1].copy()

    def spy_greedy(buff, pop, candidates, sense):
        rows = np.clip(drawn[-1], 100.0, 200.0)
        taken.append(int(np.sum(np.all(np.isclose(candidates, rows), axis=1))))
        greedy(buff, pop, candidates, sense)

    monkeypatch.setattr(cls, "draw", staticmethod(spy_draw))
    monkeypatch.setattr(cls, "greedy", staticmethod(spy_greedy))
    # a box far from zero: a pressure drawn in [0, pop_size) never reaches it
    solve("ChildDrawingDevelopmentOptimization", box=[(100.0, 200.0)] * 5)
    assert sum(taken) > 0


def test_improved_lco_children_do_not_share_one_point(monkeypatch) -> None:
    cls = ALGORITHMS["ImprovedLifeChoiceBasedOptimization"].model_class
    greedy = cls.greedy  # ty: ignore[missing-attribute]
    distinct = []

    def spy(buff, pop, candidates, sense):
        distinct.append(len(np.unique(np.array(candidates).round(12), axis=0)))
        greedy(buff, pop, candidates, sense)

    monkeypatch.setattr(cls, "greedy", staticmethod(spy))
    solve("ImprovedLifeChoiceBasedOptimization", epochs=5)
    # the last selection of each epoch holds the search-mechanism children
    per_epoch = len(distinct) // 5
    assert min(distinct[per_epoch - 1 :: per_epoch]) > 15


def test_developed_mongoose_non_leading_move_starts_at_its_own_position(
    monkeypatch,
) -> None:
    cls = ALGORITHMS["DevelopedDwarfMongooseOptimizationAlgorithm"].model_class
    scout, greedy = cls.dmoa_scout, cls.greedy  # ty: ignore[missing-attribute]
    moves, checked = [], []

    def spy_scout(x, guide, phi, cf, sign):
        out = scout(x, guide, phi, cf, sign)
        moves.append((np.array(out) - np.array(x), np.array(sign)[:, 0] > 0))
        return out

    def spy_greedy(buff, pop, candidates, sense):
        if moves:
            step, rows = moves.pop()
            expected = np.clip(np.array(pop.X, dtype=float) + step, -10.0, 10.0)
            np.testing.assert_allclose(candidates[rows], expected[rows])
            checked.append(int(rows.sum()))
        greedy(buff, pop, candidates, sense)

    monkeypatch.setattr(cls, "dmoa_scout", staticmethod(spy_scout))
    monkeypatch.setattr(cls, "greedy", staticmethod(spy_greedy))
    solve("DevelopedDwarfMongooseOptimizationAlgorithm")
    assert sum(checked) > 0


@pytest.mark.parametrize("name", ["SailfishOptimizer", "ImprovedSailfishOptimizer"])
def test_sailfish_are_the_fittest_agents(monkeypatch, name) -> None:
    cls = ALGORITHMS[name].model_class
    attack = cls.attack  # ty: ignore[missing-attribute]
    evolve = cls.evolve
    state, checks = {}, []

    def spy_attack(x, best, elite, injure, atk):
        rows = len(x)
        fittest = state["x"][state["order"][:rows]]
        leader = fittest[0]
        checks.append(np.allclose(x, fittest) and np.allclose(elite, leader))
        return attack(x, best, elite, injure, atk)

    def spy_evolve(self, e, ctx):
        pop = cm.PopulationSwarm(ctx.buff)
        state["x"] = np.array(pop.X, dtype=float)
        state["order"] = np.argsort(np.array(pop.F, dtype=float), kind="stable")
        evolve(self, e, ctx)

    monkeypatch.setattr(cls, "attack", staticmethod(spy_attack))
    monkeypatch.setattr(cls, "evolve", spy_evolve)
    solve(name)
    assert checks
    assert all(checks)


def test_qpso_moves_every_particle_and_keeps_personal_bests(monkeypatch) -> None:
    def read(model, pop):
        return (
            np.array(pop.X, dtype=float),
            np.array(pop.F, dtype=float),
            np.array(model.pbest),
        )

    records = watch_epochs(monkeypatch, "QuantumBehavedParticleSwarmOptimization", read)
    best = np.array([[sphere(x) for x in pbest] for _, _, pbest in records])
    assert np.all(np.diff(best, axis=0) <= 0.0)
    # a particle is allowed to leave its personal best
    assert any(not np.allclose(x, pbest) for x, _, pbest in records)
    for x, fitness, _ in records:
        np.testing.assert_allclose(fitness, [sphere(row) for row in x])


def test_ssdo_guides_towards_the_elite_mean_of_each_dimension(monkeypatch) -> None:
    cls = ALGORITHMS["SocialSkiDriverOptimization"].model_class
    velocity = cls.ssdo_velocity  # ty: ignore[missing-attribute]
    shapes = []

    def spy(x, local, pos_mean, c, trig):
        shapes.append(np.shape(pos_mean))
        return velocity(x, local, pos_mean, c, trig)

    monkeypatch.setattr(cls, "ssdo_velocity", staticmethod(spy))
    solve("SocialSkiDriverOptimization")
    assert set(shapes) == {(5,)}


@pytest.mark.parametrize("name", ["BeesAlgorithm", "ProbabilisticBeesAlgorithm"])
def test_bees_settle_each_site_and_scout_the_rest(monkeypatch, name) -> None:
    cls = ALGORITHMS[name].model_class
    search = cls.beesa_search  # ty: ignore[missing-attribute]
    evolve = cls.evolve
    sent = {}

    def spy_search(sites, spread, noise):
        sent["sites"] = np.array(sites)
        sent["cand"] = np.clip(np.array(search(sites, spread, noise)), -10.0, 10.0)
        return sent["cand"].copy()

    def check(self, e, ctx):
        pop = cm.PopulationSwarm(ctx.buff)
        x, f = np.array(pop.X, dtype=float), np.array(pop.F, dtype=float)
        evolve(self, e, ctx)
        after_x, after_f = np.array(pop.X), np.array(pop.F)
        order = np.argsort(f, kind="stable")
        for row in order[:5]:  # 2 elite + 3 selected sites by default
            mine = np.all(sent["sites"] == x[row], axis=1)
            found = [sphere(c) for c in sent["cand"][mine]]
            np.testing.assert_allclose(after_f[row], min([f[row], *found]))
        for row in order[5:]:  # everyone else scouts a new random point
            assert not np.allclose(after_x[row], x[row])

    monkeypatch.setattr(cls, "beesa_search", staticmethod(spy_search))
    monkeypatch.setattr(cls, "evolve", check)
    solve(name)


def test_probabilistic_bees_survive_non_finite_fitness() -> None:
    best, _ = solve("ProbabilisticBeesAlgorithm", holes(np.nan))
    assert np.isfinite(best)


@pytest.mark.parametrize("name", sorted(ALGORITHMS))
def test_stored_fitness_matches_the_position(monkeypatch, name) -> None:
    def shifted(x):
        return sphere(x - 1.3)

    def read(_, pop):
        return np.array(pop.X, dtype=float), np.array(pop.F, dtype=float)

    records = watch_epochs(
        monkeypatch, name, read, epochs=40, pop_size=12, target=shifted
    )
    for positions, fitness in records:
        np.testing.assert_allclose(fitness, [shifted(x) for x in positions])


# Faults found by this test that are still open (see docs/known-issues.md).
OPEN_FAULTS = {
    "MultiVerseOptimizer": "raises on NaN or inf",
    "DevelopedMultiVerseOptimizer": "raises on NaN or inf",
    "SuccessHistoryAdaptiveDifferentialEvolution": "never returns with inf",
    "LinearPopulationReductionSuccessHistoryAdaptiveDifferentialEvolution": (
        "never returns with inf"
    ),
}


def non_finite_cases():
    for name in sorted(ALGORITHMS):
        for value in (np.nan, np.inf):
            reason = OPEN_FAULTS.get(name, "")
            hangs = "never returns" in reason
            open_fault = bool(reason) and not (hangs and np.isnan(value))
            marks = [pytest.mark.xfail(reason=reason, run=not hangs, strict=True)]
            yield pytest.param(name, value, marks=marks if open_fault else [])


@pytest.mark.parametrize(("name", "value"), non_finite_cases())
def test_non_finite_fitness_on_part_of_the_box(name, value) -> None:
    best, _ = solve(name, holes(value))
    assert np.isfinite(best)
