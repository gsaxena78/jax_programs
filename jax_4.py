import jax
import jax.numpy as jnp

def f(x,y):
    expr = jnp.sum(x ** 2 + y ** 2 - x * y) # Remember this has to be a scalar 
    return expr

x = jnp.asarray([1.0, 2.0, 3.0, 4.0])
y = jnp.asarray([-1.0, -2.0, -3.0, -4.0])

print(f"Value of function at (x,y) is = {f(x,y)}")

# For x we don't need to specify argnums as by default grad is wrt first parameter
print(f"Value of gradient of f w.r.t. x = {jax.grad(f)(x,y)}")

# argnums contains the positions of the variables wrt which we require the gradient
# Below argnums=(1) and hence we take the derivative wrt y as y is the 
# second parameter, numbering starts from 0 
print(f"Value of gradient of f w.r.t. y = {jax.grad(f,argnums=(1))(x,y)}")

# Can we differentiate w.r.t. both ? 

print(f"w.r.t. both = {jax.grad(f,argnums=(0,1))(x,y)}") 
# Yes it works, OUTPUT: w.r.t. both = (Array([ 3.,  6.,  9., 12.], dtype=float32), Array([ -3.,  -6.,  -9., -12.], dtype=float32)) 
# Returned type is 'tuple' -> (grad(x), grad(y))