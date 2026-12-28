import jax
import jax.numpy as jnp
import numpy as np

from weight_space.core.config import INPUT_DIM
from weight_space.core.models import DEFAULT_HIDDEN, init_params
from weight_space.core.weights import flatten
from weight_space.training.trajectory_training import (
    deploy,
    init_states,
    run_segment,
    segment_keys,
    steps_to_goal,
    train_trajectories,
)

LR = 1e-3


def _problem(n: int = 300, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, INPUT_DIM)).astype(np.float32)
    y = rng.integers(0, 10, n).astype(np.int32)
    return x, y


def _start(k: int = 2) -> np.ndarray:
    return np.stack(
        [np.asarray(flatten(init_params(jax.random.key(s), DEFAULT_HIDDEN))[0]) for s in range(k)]
    )


def test_optimiser_state_is_carried_across_segments() -> None:
    x, y = _problem()
    ws = jnp.asarray(_start())
    states = init_states(ws, LR)
    seeds = np.arange(2)
    ws, states = run_segment(
        ws, states, segment_keys(seeds, 0), jnp.asarray(x), jnp.asarray(y), 5, 32, LR
    )
    ws, states = run_segment(
        ws, states, segment_keys(seeds, 1), jnp.asarray(x), jnp.asarray(y), 5, 32, LR
    )
    np.testing.assert_array_equal(np.asarray(states[0].count), [10, 10])


def test_segments_use_different_batches_but_the_same_ones_for_the_same_seed() -> None:
    k0, k1 = segment_keys(np.arange(2), 0), segment_keys(np.arange(2), 1)
    assert not np.array_equal(jax.random.key_data(k0), jax.random.key_data(k1))
    np.testing.assert_array_equal(
        jax.random.key_data(segment_keys(np.arange(2), 0)), jax.random.key_data(k0)
    )


def test_no_jump_deployment_reproduces_the_baseline_trajectory() -> None:
    x, y = _problem()
    start, seeds = _start(), np.arange(2)
    traj = train_trajectories(start, seeds, x, y, n_segments=3, period=10)
    assert traj.shape == (2, 4, start.shape[1])
    out = deploy(start, seeds, x, y, x, y, n_segments=3, period=10)
    np.testing.assert_allclose(out["final_weights"], traj[:, 3], atol=1e-6)
    np.testing.assert_array_equal(out["acc_pre"], out["acc_post"])


def test_an_identity_jump_changes_nothing() -> None:
    x, y = _problem()
    start, seeds = _start(), np.arange(2)
    plain = deploy(start, seeds, x, y, x, y, n_segments=3, period=10)
    jumped = deploy(
        start,
        seeds,
        x,
        y,
        x,
        y,
        n_segments=3,
        period=10,
        jump_fn=lambda w, v, prev: w,
        horizon=20,
        max_virtual=1000,
    )
    np.testing.assert_allclose(jumped["final_weights"], plain["final_weights"], atol=1e-6)
    assert len(jumped["jump_times"]) == 3


def test_virtual_time_bookkeeping_and_the_cap_on_jumps() -> None:
    x, y = _problem()
    seen: list[tuple[int, bool]] = []

    def jump(w, v, prev):
        seen.append((v, prev is not None))
        return w

    out = deploy(
        _start(),
        np.arange(2),
        x,
        y,
        x,
        y,
        n_segments=6,
        period=10,
        jump_fn=jump,
        horizon=20,
        max_virtual=100,
    )
    # boundaries at real 10, 20, 30 land at virtual 10, 40, 70; at virtual 100, 100 + 20 > 100.
    assert out["jump_times"] == [10, 40, 70]
    assert [v for v, _ in seen] == [10, 40, 70]
    assert all(has_prev for _, has_prev in seen)
    np.testing.assert_array_equal(out["real_steps"], np.arange(7) * 10)


def test_a_jump_is_applied_to_the_weights_that_training_continues_from() -> None:
    x, y = _problem()
    start, seeds = _start(), np.arange(2)
    plain = deploy(start, seeds, x, y, x, y, n_segments=1, period=10)
    jumped = deploy(
        start,
        seeds,
        x,
        y,
        x,
        y,
        n_segments=1,
        period=10,
        jump_fn=lambda w, v, prev: w + 0.5,
        horizon=5,
        max_virtual=100,
    )
    np.testing.assert_allclose(jumped["final_weights"], plain["final_weights"] + 0.5, atol=1e-5)


def test_steps_to_goal_finds_the_first_crossing_and_marks_misses() -> None:
    acc = np.array([[0.1, 0.5, 0.9, 0.95], [0.1, 0.2, 0.3, 0.4]])
    out = steps_to_goal(acc, np.array([0, 100, 200, 300]), np.array([0.9, 0.9]))
    assert out[0] == 200 and np.isnan(out[1])
