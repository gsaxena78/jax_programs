import jax
import jax.numpy as jnp

def f(x,y):
    sum = jnp.sum(x**2 + y**2)
    return sum

def f_aux(x,y):
    return f(x,y), x+y

x = jnp.asarray([1.0, 2.0, 3.0, 4.0])
y = jnp.asarray([4.0, 3.0, 2.0, 1.0])

print(f"f_aux(x,y) returns = {f_aux(x,y)}")

# This return a tuple (  Array(60., dtype=float32), Array([5., 5., 5., 5.], dtype=float32) )
# First element of tuple is Array(60.,dtype=float32)
# Second element of tuple is Array([5., 5., 5., 5.], dtype=float32)
# JAX cannot find the gradient of f_aux as it returns a tuple 
# JAX has a attrubute called has_aux=True which can ignore second value of tuple 
# and compute gradient of first value 

print(f"Value & grad of f_aux is = {jax.value_and_grad(f_aux,has_aux=True,argnums=(0,1))(x,y)}")

# has_aux=True signifies that the function returns a tuple (out,aux)
# and jax.grad() should ignore the 'aux' and compute grad of 'out' only

