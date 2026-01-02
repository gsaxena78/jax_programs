import jax
import jax.numpy as jnp
import time

def f(x):
    y = x**2       # Must be scalar, as by definition Grad(phi) then Phi must be scalar, for a single value y=x**2 same as jnp.sum(x**2) 
    return y 

# x = jnp.asarray([1.0, 2.0, 3.0, 4.0]) --> If we pass this vector then above will not work as 'y' becomes a vector, so better define y=jnp.sum(x**2)
x = 4.5

tic_1 = time.perf_counter()
print(f"f(x) at x = {f(x)}")
toc_1 = time.perf_counter()
print(f"Time for function evaluation = {toc_1 - tic_1}")

# NOTE THE SYNTAX of grad(), first function name only, then argument/s
# It means we want value of Gradient of f w.r.t. x at x = [1.0, 2.0, 3.0, 4.0]

tic_2 = time.perf_counter()
print(f"grad of f(x) w.r.t. x = {jax.grad(f)(x)}")  
toc_2 = time.perf_counter()
print(f"Time for function derivative = {toc_2-tic_2}")