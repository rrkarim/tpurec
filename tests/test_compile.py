"""Compiles the kernels for a v6e chip. Needs libtpu but no TPU, so it runs in CI."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import topologies

from tpurec import kernels

SLOTS, DIM, IDS, BAGS = 1 << 20, 16, 8192, 1024
i32, f32 = jnp.int32, jnp.float32


@pytest.fixture(scope="module")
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
