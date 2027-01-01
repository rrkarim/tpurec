"""Save and load, on the CPU: needs no TPU."""
import pytest
import torch
from torch import nn

import tpurec


def model(slots=1 << 12, optimizer="adam"):
    m = nn.ModuleDict({"table": tpurec.HashEmbeddingBag(slots, 8, 0.1, device="cpu", optimizer=optimizer), "top": nn.Linear(8, 1)})
    return m, torch.optim.Adam(m.parameters())


def test_everything_comes_back(tmp_path):
    a, adam = model()
    a["top"](torch.randn(4, 8)).sum().backward()
    adam.step()
    t = a["table"]
    t.keys, t.last_used = torch.randint(-1, 99, t.keys.shape, dtype=torch.int32), t.last_used + 5
    t.rows, t.step = torch.randn(t.rows.shape), 7
    assert tpurec.latest(tmp_path) is None
    for step in (9, 10):
        tpurec.save(tmp_path / str(step), a, adam, epoch=step).result()
    b, adam2 = model()
    assert tpurec.load(tpurec.latest(tmp_path), b, adam2) == {"epoch": 10}
    for part in ("keys", "last_used", "rows"):
        assert getattr(b["table"], part).equal(getattr(t, part))
    assert b["table"].step == 7 and b["top"].weight.equal(a["top"].weight)
    assert adam2.state_dict()["state"][0]["exp_avg"].equal(adam.state_dict()["state"][0]["exp_avg"])


@pytest.mark.parametrize("other", [dict(slots=1 << 13), dict(optimizer="sgd")])
def test_another_table_is_refused(tmp_path, other):
    tpurec.save(tmp_path, *model()).result()
    with pytest.raises(ValueError, match="the checkpoint has"):
        tpurec.load(tmp_path, *model(**other))
