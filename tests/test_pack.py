"""Prepares batches on the CPU: needs no TPU."""
import pytest
import torch

from tpurec import HashEmbeddingBag


def table(**options):
    return HashEmbeddingBag(1024, 8, 0.1, device="cpu", **options)


def test_pack_pads_and_marks_the_feature():
    batch = table().pack([torch.tensor([[5], [6]]), torch.tensor([[7, 8, -1], [-1, -1, -1]])])
    ids = batch.ids.view(torch.int64)
    assert batch.batch == 2 and [tuple(shape) for shape in batch.shapes] == [(128, 1), (128, 4)]
    assert ids[:3].tolist() == [5, 6, -1]
    assert ids[128:136].tolist() == [7 | 1 << 56, 8 | 1 << 56, -1, -1, -1, -1, -1, -1]
    assert batch.lengths[[0, 128, 129]].flatten().tolist() == [1, 2, 1]


def test_too_many_features_are_refused():
    ids = torch.zeros(1, 1, dtype=torch.int64)
    table().pack([ids] * 128)
    with pytest.raises(ValueError, match="at most 128 features"):
        table().pack([ids] * 129)


@pytest.mark.parametrize("wrong", [dict(slots=1000), dict(slots=512), dict(dim=12), dict(mode="max"), dict(optimizer="adagrad")])
def test_wrong_options_are_refused(wrong):
    with pytest.raises(ValueError, match="must be"):
        HashEmbeddingBag(**{"slots": 1024, "dim": 8, "lr": 0.1, "device": "cpu", **wrong})
