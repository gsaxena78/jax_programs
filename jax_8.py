import jax
import jax.numpy as jnp

def modify_in_copy(x):
    return x.at[1].set(-77) # Returns a copy 

x = jnp.array([1,2,3,4,5])
y = modify_in_copy(x)

# Old x preserved, hence no side-effects of called function
print(f"Original x = {x}, y = {y}") 
