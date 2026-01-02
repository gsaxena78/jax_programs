import jax
import jax.numpy as jnp

x = jnp.arange(1,10,3) 
print(f"x = {x}, Type of x = {type(x)}")

# To run prog: $ python3 jax_1.py
# Output:x = [1 4 7], Type of x = <class 'jaxlib._jax.ArrayImpl'>

# arange() function returns a range 
# arange(start, end, step)
# Returns [start, start+step, start + 2*step, ..., till start + i * step < end]
# if 'start' omitted then starts with 0. 