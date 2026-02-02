import math

def dot_product(v1, v2):
    return sum(x*y for x, y in zip(v1, v2))

def mat_vec_mul(A, v):
    # A is list of rows
    return [dot_product(row, v) for row in A]

def transpose(A):
    rows = len(A)
    cols = len(A[0])
    return [[A[j][i] for j in range(rows)] for i in range(cols)]

def mat_mul(A, B):
    rows_A = len(A)
    cols_A = len(A[0])
    rows_B = len(B)
    cols_B = len(B[0])

    if cols_A != rows_B:
        raise ValueError("Matrix dimensions mismatch")

    B_T = transpose(B)
    result = []
    for i in range(rows_A):
        row_res = []
        for j in range(cols_B):
            row_res.append(dot_product(A[i], B_T[j]))
        result.append(row_res)
    return result

def vec_sub(v1, v2):
    return [x - y for x, y in zip(v1, v2)]

def vec_add(v1, v2):
    return [x + y for x, y in zip(v1, v2)]

def scalar_mul(s, v):
    return [s * x for x in v]

def format_vec(v):
    return f"[{', '.join(f'{x:.4f}' for x in v)}]"

def solve():
    print("--- START SOLUTION GENERATION ---")
    # Data from Screenshot 1
    # x: [1, 2, 4, 6, 8]
    # y: [3, 5, 9, 13, 17]
    # Model: y = w0 + w1*x
    # X matrix (5 rows, 2 cols: [1, x])
    X = [
        [1.0, 1.0],
        [1.0, 2.0],
        [1.0, 4.0],
        [1.0, 6.0],
        [1.0, 8.0]
    ]

    y = [3.0, 5.0, 9.0, 13.0, 17.0]

    # Initial weights w0=2, w1=2
    w_init = [2.0, 2.0]

    print("Data X:")
    for row in X:
        print(row)
    print(f"Data y: {y}")

    # --- Part (a) ---
    # J(w) = 0.5 * sum((y_hat - y)^2)
    # Hessian H = X^T * X
    X_T = transpose(X)
    H = mat_mul(X_T, X)

    print("\n--- Part (a): Hessian H = X^T X ---")
    for row in H:
        print(row)

    # Eigenvalues
    a = H[0][0]
    b = H[0][1]
    c = H[1][0]
    d = H[1][1]
    trace = a + d
    det = a*d - b*c
    delta = math.sqrt(trace**2 - 4*det)
    eig1 = (trace + delta) / 2
    eig2 = (trace - delta) / 2
    print(f"Eigenvalues: {eig1:.4f}, {eig2:.4f}")

    # --- Part (b) ---
    # Gradient = X^T (Xw - y)
    def get_gradient(w):
        preds = mat_vec_mul(X, w)
        errors = vec_sub(preds, y) # (Xw - y)
        grad = mat_vec_mul(X_T, errors)
        return grad

    def get_cost(w):
        preds = mat_vec_mul(X, w)
        errors = vec_sub(preds, y)
        sse = sum(e**2 for e in errors)
        return 0.5 * sse

    grad_init = get_gradient(w_init) # Not requested at w_init, but general formula is requested.
    # Actually Part (b) asks to compute gradient of loss function generally.
    # But later parts use specific values.

    # --- Part (c) ---
    # Initial w = [2, 2]

    # Scenario 1: Constant eta = 0.05
    print("\n--- Part (c.1): Constant eta = 0.05 ---")
    w_curr = list(w_init)
    eta = 0.05
    for t in range(1, 3): # 2 iterations
        grad = get_gradient(w_curr)
        cost = get_cost(w_curr)
        print(f"Iteration {t}:")
        print(f"  w_old: {format_vec(w_curr)}")
        print(f"  Grad: {format_vec(grad)}")

        step = scalar_mul(eta, grad)
        w_curr = vec_sub(w_curr, step)
        print(f"  w_new: {format_vec(w_curr)}")
        print(f"  New Cost: {get_cost(w_curr):.4f}")

    # Scenario 2: Decaying eta = 0.1 * e^(-0.4 * t)
    # t = 1, 2...
    print("\n--- Part (c.2): Decaying eta ---")
    w_curr = list(w_init)
    eta_0 = 0.1
    k = 0.4
    for t in range(1, 3):
        eta_t = eta_0 * math.exp(-k * t)
        grad = get_gradient(w_curr)
        cost = get_cost(w_curr)
        print(f"Iteration {t} (eta={eta_t:.6f}):")
        print(f"  w_old: {format_vec(w_curr)}")
        print(f"  Grad: {format_vec(grad)}")

        step = scalar_mul(eta_t, grad)
        w_curr = vec_sub(w_curr, step)
        print(f"  w_new: {format_vec(w_curr)}")
        print(f"  New Cost: {get_cost(w_curr):.4f}")

    # --- Part (e) ---
    # Minimize phi(eta) = J(w + eta * d)
    # w = [2, 2]
    # d = -Gradient(w)

    print("\n--- Part (e) Setup ---")
    grad_at_w0 = get_gradient(w_init)
    d = scalar_mul(-1.0, grad_at_w0)
    print(f"w_init: {format_vec(w_init)}")
    print(f"Gradient: {format_vec(grad_at_w0)}")
    print(f"Direction d: {format_vec(d)}")

    def phi(eta_val):
        # w_new = w + eta * d
        step = scalar_mul(eta_val, d)
        w_new = vec_add(w_init, step)
        return get_cost(w_new)

    # e(i) Binary Search
    # Interval [0, 1]
    # Compare phi(m) and phi(m + 10^-3)
    # 2 iterations

    print("\n--- Part (e.i) Binary Search ---")
    a, b = 0.0, 1.0
    epsilon = 1e-3

    for i in range(1, 3):
        m = (a + b) / 2.0
        val_m = phi(m)
        val_m_eps = phi(m + epsilon)

        print(f"Iter {i}: Interval [{a:.4f}, {b:.4f}]")
        print(f"  m = {m:.4f}, phi(m) = {val_m:.6f}")
        print(f"  m+eps = {m+epsilon:.4f}, phi(m+eps) = {val_m_eps:.6f}")

        if val_m < val_m_eps:
            # Increasing, min is to left
            print("  phi(m) < phi(m+eps) -> Left half")
            b = m
        else:
            # Decreasing, min is to right
            print("  phi(m) > phi(m+eps) -> Right half")
            a = m
        print(f"  New Interval: [{a:.4f}, {b:.4f}]")

    # e(ii) Golden Section
    # Interval [0, 1]
    # M1 = 1/4 (0.25), M2 = 3/4 (0.75)
    print("\n--- Part (e.ii) Golden Section ---")
    a, b = 0.0, 1.0

    # Iteration 1
    M1 = a + 0.25 * (b - a) # 0.25
    M2 = a + 0.75 * (b - a) # 0.75

    val_M1 = phi(M1)
    val_M2 = phi(M2)

    print(f"Iter 1: Interval [{a:.4f}, {b:.4f}]")
    print(f"  M1 = {M1:.4f}, phi(M1) = {val_M1:.6f}")
    print(f"  M2 = {M2:.4f}, phi(M2) = {val_M2:.6f}")

    if val_M1 < val_M2:
        print("  phi(M1) < phi(M2) -> New Interval [a, M2]")
        b = M2
        # For Iter 2, we need valid M1, M2.
        # Reduced is [0, 0.75].
        # Let's use 1/4 and 3/4 of this new interval to be consistent with the logic,
        # or reuse points if possible?
        # M1 (0.25) is inside [0, 0.75]. 0.25 is 1/3 of 0.75.
        # Let's just calculate fresh 1/4 and 3/4 points for simplicity and "validity".
    else:
        print("  phi(M1) > phi(M2) -> New Interval [M1, b]")
        a = M1

    print(f"  Reduced Interval: [{a:.4f}, {b:.4f}]")

    # Iteration 2
    M1_new = a + 0.25 * (b - a)
    M2_new = a + 0.75 * (b - a)

    val_M1_new = phi(M1_new)
    val_M2_new = phi(M2_new)

    print(f"Iter 2: Interval [{a:.4f}, {b:.4f}]")
    print(f"  M1 = {M1_new:.4f}, phi(M1) = {val_M1_new:.6f}")
    print(f"  M2 = {M2_new:.4f}, phi(M2) = {val_M2_new:.6f}")

    if val_M1_new < val_M2_new:
        b = M2_new
    else:
        a = M1_new
    print(f"  Reduced Interval: [{a:.4f}, {b:.4f}]")

if __name__ == "__main__":
    solve()
