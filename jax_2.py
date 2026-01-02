
import jax
import jax.numpy as jnp
import time

def mul(long_vec):
    jnp.dot(long_vec,long_vec).block_until_ready()


long_vec = jnp.arange(int(1e7))
tic_1 = time.perf_counter()
mul(long_vec)
toc_1 = time.perf_counter()
print(f" Total time = {toc_1 - tic_1:0.4f}")



