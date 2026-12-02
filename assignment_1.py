import numpy as np

print("┌────────────────────────────────┐")
print("│             Task 1             │")
print("└────────────────────────────────┘")
"""
1. An inner and an outer product. Compute the inner product of

a = np.array([17,6,-5.5,3]) and b = np.array([-4.9,1.17,0,2]).

Use np.dot() or, preferably, the infix notation @. Computing the outer
product requires a bit of extra work. Display the shape of a, b. and b.T
(b.shape and b.T.shape). To force Python-numpy to distinguish between
column and row vectors, 1D arrays can be reshaped: Try this piece of
code interactively:

>> print(a@b)
>> a.shape = (4,1) # a matrix with 1 column (a column vector)
>> b.shape = (4,1) # a matrix with 1 column (a column vector)
>> print(a)
>> print(b)
>> print(b.shape)
>> print(b.T.shape)
>> print(a@b)
>> print(a.T@b)
>> print(float(a.T@b))
>> print(a@b.T)
"""

a = np.array([17, 6, -5.5, 3])
b = np.array([-4.9, 1.17, 0, 2])

print(f"Inner product of a and b: {np.dot(a, b):.2f}")
print(f"print(a @ b): {a @ b}")

a = a.reshape(4, 1)
b = b.reshape(4, 1)
print(f"a.shape = (4,1): {a.shape}")
print(f"b.shape = (4,1): {b.shape}")

print(f"print(a):\n{a}")
print(f"print(b):\n{b}")
print(f"print(b.shape): {b.shape}")
print(f"print(b.T.shape): {b.T.shape}")
print(f"print(a.T @ b): {a.T @ b}")
print(f"print(float(a.T @ b)): {(a.T @ b).item()}")
print(f"print(a @ b.T):\n{a @ b.T}")

print("┌────────────────────────────────┐")
print("│             Task 2             │")
print("└────────────────────────────────┘")
"""
Let t = [-3, 2, 11]^T. Compute the cross-product t*t of t and itself.
numpy has a cross-product operation, feel free to implement your own).
Let a = [-2, 6, 1]^T . Compute b = t x a and c = a*t. Then compute the
inner products t^T b and a^T b.
"""

t = np.array([-3, 2, 11])
a2 = np.array([-2, 6, 1])

print(f"np.cross(t, t): {np.cross(t, t)}")

b2 = np.cross(t, a2)
c = np.cross(a2, t)
print(f"b = np.cross(t, a): {b2}")
print(f"c = np.cross(a, t): {c}")

print(f"t @ b: {t @ b2}")
print(f"a @ b: {a2 @ b2}")

print("┌────────────────────────────────┐")
print("│             Task 3             │")
print("└────────────────────────────────┘")
"""
Write a function that takes a 3D vector t and associates the corresponding
matrix t^hat. With t and a from the previous question, compute t^hat*t (matrix
vector product) as well as t^hat*a. What do you get?
"""
def hat(t):
    return np.array([
        [0, -t[2], t[1]],
        [t[2], 0, -t[0]],
        [-t[1], t[0], 0],
    ])


t_hat = hat(t)

print(f"hat(t):\n{t_hat}")
print(f"hat(t) @ t: {t_hat @ t}")
print(f"hat(t) @ a: {t_hat @ a2}")

print("┌────────────────────────────────┐")
print("│             Task 4             │")
print("└────────────────────────────────┘")
"""
4. For a 3D vector v, the operation v -> t x v is linear. So it can be
represented by a matrix. Which one?
"""

v = np.array([1.5, -4, 7])

print(f"np.cross(t, v): {np.cross(t, v)}")
print(f"hat(t) @ v: {hat(t) @ v}")

print("┌────────────────────────────────┐")
print("│             Task 5             │")
print("└────────────────────────────────┘")
"""
5. Check that t_hat^T = -t_hat. Compute t_hat^2 = t_hat.t_hat (matrix-matrix
product). What is the transpose of t_hat^2? What about t_hat^3 =
t_hat.t_hat.t_hat? You may want first to perform numerical computations in
Python!
"""

t_hat2 = t_hat @ t_hat
t_hat3 = t_hat @ t_hat @ t_hat

print(f"t_hat.T:\n{t_hat.T}")
print(f"-t_hat:\n{-t_hat}")
print(f"t_hat.T == -t_hat: {np.array_equal(t_hat.T, -t_hat)}")
print("\n")
print(f"t_hat @ t_hat:\n{t_hat2}")
print(f"(t_hat @ t_hat).T:\n{t_hat2.T}")
print(f"t_hat2.T == t_hat2: {np.array_equal(t_hat2.T, t_hat2)}")
print("\n")
print(f"t_hat @ t_hat @ t_hat:\n{t_hat3}")
print(f"-(t @ t) * t_hat:\n{-(t @ t) * t_hat}")
print(f"t_hat3 == -(t @ t) * t_hat: {np.array_equal(t_hat3, -(t @ t) * t_hat)}")