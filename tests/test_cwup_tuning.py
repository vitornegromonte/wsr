"""The tuning protocol's split and search space."""

import numpy as np

from weight_space.experiments.cwup_tuning import DEFAULT, SPACE, sample_configs, split_seeds


def test_validation_and_report_seeds_are_disjoint_and_cover_everything() -> None:
    val, rep = split_seeds(200, 40)
    assert len(val) == 40 and len(rep) == 160
    assert not set(val) & set(rep)
    assert sorted(np.concatenate([val, rep])) == list(range(200))


def test_configs_start_with_default_are_distinct_and_in_space() -> None:
    cfgs = sample_configs(20)
    assert cfgs[0] == DEFAULT
    assert len({tuple(c.values()) for c in cfgs}) == len(cfgs) == 21
    for c in cfgs[1:]:
        assert all(c[k] in SPACE[k] for k in SPACE)
