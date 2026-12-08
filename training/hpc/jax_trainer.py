"""Data-parallel next-token training primitives for native Capibara Flax.

Replicated parameters/optimizer; globally sharded batches. This is not
parameter sharding and is not the L-MTP auxiliary-head training objective.
"""
def build_train_step(model, mesh, accumulation=1):
    if accumulation < 1:
        raise ValueError("accumulation must be positive")
    import jax
    import jax.numpy as jnp
    import optax
    from jax.sharding import NamedSharding, PartitionSpec as P

    replicated = NamedSharding(mesh, P())
    batches = NamedSharding(mesh, P(None, "data"))

    def step(state, ids, labels, key):
        def micro(carry, inputs):
            grads_sum, loss_sum = carry
            x, y, rng = inputs
            def objective(params):
                logits = model.apply({"params": params}, x, deterministic=False,
                                     rngs={"dropout": rng})
                return optax.softmax_cross_entropy_with_integer_labels(
                    logits.astype(jnp.float32), y).mean()
            loss, grads = jax.value_and_grad(objective)(state.params)
            return (jax.tree_util.tree_map(lambda a, b: a + b, grads_sum, grads),
                    loss_sum + loss), None
        zeros = jax.tree_util.tree_map(jnp.zeros_like, state.params)
        (grads, loss), _ = jax.lax.scan(
            micro, (zeros, jnp.float32(0)),
            (ids, labels, jax.random.split(key, accumulation)))
        grads = jax.tree_util.tree_map(lambda g: g / accumulation, grads)
        return state.apply_gradients(grads=grads), loss / accumulation

    return jax.jit(step, in_shardings=(replicated, batches, batches, replicated),
                   out_shardings=(replicated, replicated))


def global_microbatches(dataset, step, accumulation, mesh):
    import jax
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P
    pairs = [dataset.batch(step * accumulation + i) for i in range(accumulation)]
    sharding = NamedSharding(mesh, P(None, "data"))
    return tuple(jax.make_array_from_process_local_data(
        sharding, np.stack([pair[i] for pair in pairs])) for i in range(2))
