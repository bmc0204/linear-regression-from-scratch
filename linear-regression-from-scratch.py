import matplotlib.pyplot as plt
import numpy as np
import random

# Create random data.
x = np.arange(0, 40, 1)
y = []
for x_i in x:
    noise = random.uniform(-80, 80)
    y.append(3 * x_i + 10 + noise)

# Predict y based on m, x, and b.
def make_prediction(m, b, x_list):
    prediction = []
    for i in range(len(x_list)):
        prediction.append(m * x_list[i] + b)
    return prediction

# Calculate the total residuals, multiplying by x for m.
def get_residual_total(m, b, x_list, y_list):
    prediction = make_prediction(m, b, x_list)
    m_residual = 0
    b_residual = 0
    for x, y, prediction in zip(x_list, y_list, prediction):
        m_residual += x * (prediction - y)
        b_residual += (prediction - y)
    return m_residual, b_residual

# Calculate the derivatives of the loss function with respect to m and b.
def get_gradients(m, b, x_list, y_list):
    m_residual, b_residual = get_residual_total(m, b, x_list, y_list)
    dm_total = m_residual
    db_total = b_residual
    dm = (2 / len(x_list)) * dm_total
    db = (2 / len(x_list)) * db_total
    return dm, db, db_total

# Perform gradient descent on m and b using a learning rate and derivatives.
def gradient_descent(m, b, dm, db, lr):
    m -= lr * dm
    b -= lr * db
    return m, b

# Run linear regression by using many repetitions of gradient descent.
def run_lin_reg(m, b, x_list, y_list, lr, trials):
    m_list = []
    b_list = []
    db_list = []
    for i in range(trials):
        dm, db, db_total = get_gradients(m, b, x_list, y_list)
        m, b = gradient_descent(m, b, dm, db, lr)
        m_list.append(m)
        b_list.append(b)
        db_list.append(db)
    return m, b, m_list, b_list, db_list

# Initialize values and set parameters.
m = 0
b = 0
lr = 0.001
trials = 20000

# Run linear regression and print m and b.
m, b, m_list, b_list, db_list = run_lin_reg(m, b, x, y, lr, trials)
print(m)
print(b)

# Display error over trials.
plt.plot(db_list, color = "red", label = "Total Residual")
plt.show()

# Display m and b over trials.
plt.plot(m_list, color = "red", label = "m")
plt.plot(b_list, color = "blue", label = "b")
plt.legend()
plt.xlabel("Trials")
plt.title("Coefficient Convergence")
plt.show()

# Display model and data.
plt.scatter(x, y, color = "blue", label = "data")
plt.plot(x, m * x + b, color = "red", label = "model")
plt.title(f"Linear Regression: {trials} trials")
plt.legend()
plt.show()