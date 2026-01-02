import jax
import jax.numpy as jnp
import numpy as np

def modify_in_place(x):
    x[1] = -1
    return None

def modify_in_place(x):
    x[1] = -2
    return None

x = np.array([1,2,3,4])

modify_in_place(x)
print(x)
print(type(x))              # <class 'numpy.ndarray'>

x = jnp.array(x)            # array() function ALWAYS makes a copy
print(type(x))              # <class 'jaxlib._jax.ArrayImpl'>
modify_in_place(x)          # Throws error as JAX arrays immutable
print(x)


