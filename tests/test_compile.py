"""Compiles the kernels for one v6e chip and for four. Needs libtpu but no TPU, so it runs in CI."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import topologies

from tpurec import kernels, sharding

SLOTS, DIM, IDS, BAGS = 1 << 20, 16, 8192, 1024
i32, f32 = jnp.int32, jnp.float32


@pytest.fixture
def tpu():
    device = topologies.get_topology_desc(topology_name="v6e:1x1", platform="tpu").devices[0]
    sharding = jax.sharding.SingleDeviceSharding(device)
    with jax.sharding.use_abstract_mesh(jax.sharding.Mesh(np.array([device]), ("x",)).abstract_mesh):
        yield lambda dtype, *shape: jax.ShapeDtypeStruct(shape, dtype, sharding=sharding)


def test_find(tpu):
    table = tpu(i32, 2 * SLOTS), tpu(i32, SLOTS), tpu(f32, SLOTS * DIM)
    fn = jax.jit(lambda *a: tuple(kernels.find(*a, DIM)), donate_argnums=(0, 1, 2))
    used = fn.lower(*table, tpu(i32, IDS), tpu(i32, IDS), tpu(i32)).compile().memory_analysis()
    assert used.temp_size_in_bytes < 16e6  # the table is updated in place, never copied


def test_lookup(tpu):
    jax.jit(lambda v, s: kernels.lookup(v, s, DIM)).lower(tpu(f32, SLOTS * DIM), tpu(i32, BAGS, 8)).compile()


def test_update(tpu):
    fn = jax.jit(lambda *a: kernels.update(*a, DIM), donate_argnums=0)
    used = fn.lower(tpu(f32, SLOTS * DIM), tpu(i32, IDS), tpu(i32, IDS), tpu(f32, BAGS, DIM)).compile().memory_analysis()
    assert used.temp_size_in_bytes < 16e6


def test_sharded():
    mesh = jax.sharding.Mesh(np.array(topologies.get_topology_desc(topology_name="v6e:2x2", platform="tpu").devices), ("chip",))
    sharding_ = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("chip"))
    part = lambda dtype, n, *shape: jax.ShapeDtypeStruct((4 * n, *shape), dtype, sharding=sharding_)  # noqa: E731
    keys, seen, vecs, batch = part(i32, 2 * SLOTS), part(i32, SLOTS), part(f32, SLOTS * DIM), part(i32, IDS)
    sent = part(i32, 4 * sharding.room(IDS, 4))
    for fn, args, donated in ((sharding.fetch, (keys, seen, vecs, part(i32, 2 * IDS), batch, part(i32, 1)), (0, 1, 2)),
                              (sharding.peek, (keys, seen, vecs, part(i32, 2 * IDS), batch), ()),
                              (sharding.push, (vecs, sent, batch, batch, part(f32, IDS, DIM)), (0,))):
        run = sharding.over(mesh, fn)
        used = jax.jit(lambda *a, run=run: run(*a, DIM), donate_argnums=donated).lower(*args).compile().memory_analysis()
        assert used.temp_size_in_bytes < 16e6
