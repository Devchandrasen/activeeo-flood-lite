from __future__ import annotations

from activeeo.data.split_utils import make_small_split


def test_make_small_split_counts() -> None:
    ids = [f"Event{i % 4}_chip_{i}" for i in range(40)]
    events = {chip_id: chip_id.split("_")[0] for chip_id in ids}
    split = make_small_split(ids, n_train=12, n_val=4, n_test=4, seed=42, events_by_id=events)
    assert len(split["train"]) == 12
    assert len(split["val"]) == 4
    assert len(split["test"]) == 4
    assert not (set(split["train"]) & set(split["val"]))
    assert not (set(split["train"]) & set(split["test"]))
