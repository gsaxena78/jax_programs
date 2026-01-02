import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

# Fit a linear regression model using JAX gradients
# y_true = w_true * x_data + b_true + epsilon

w_true = 3
b_true = -1

mu1, sigma1 = 0.0, 1.0 # Mean and Standard Deviation
x_data  = np.random.normal(loc=mu1,scale=sigma1,size=(100,))

mu2, sigma2 = 0.0, 0.1
epsilon = np.random.normal(loc=mu2,scale=sigma2,size=(100,))

y_true = w_true * x_data + b_true + epsilon
# plt.scatter(x_data, y_true)

