import jax
import jax.numpy as jnp

def f(x,y):
    expr = jnp.sum(x * y - x + y)
    return expr

x = jnp.asarray([1.0, 2.0, 3.0, 4.0])
y = jnp.asarray([4.0, 3.0, 2.0, 1.0])

# A single function called value_and_grad() can be used to find
# function value and grad wrt to parameters

print(f"Value at f and grad of f wrt x, y = {jax.value_and_grad(f,argnums=(0,1))(x,y)}")
# This returns a tuple where first element is value and second element is a tuple of (grad(x),grad(y)). 
