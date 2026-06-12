import numpy as np

# Dormand-Prince (RK45) coefficients -- nodes
C2, C3, C4, C5, C6 = 1/5, 3/10, 4/5, 8/9, 1.0
# stage coefficients
A21 = 1/5
A31, A32 = 3/40, 9/40
A41, A42, A43 = 44/45, -56/15, 32/9
A51, A52, A53, A54 = 19372/6561, -25360/2187, 64448/6561, -212/729
A61, A62, A63, A64, A65 = 9017/3168, -355/33, 46732/5247, 49/176, -5103/18656
# 5th-order weights
B1, B3, B4, B5, B6 = 35/384, 500/1113, 125/192, -2187/6784, 11/84
# 4th-order (embedded) weights
BS1, BS3, BS4, BS5, BS6, BS7 = 5179/57600, 7571/16695, 393/640, -92097/339200, 187/2100, 1/40

def rk45_step(f, t, y, h):
    """One Dormand-Prince RK45 step.
    Returns (y_next, err): the 5th-order next state and the estimated error."""
    k1 = f(t, y)
    k2 = f(t + C2*h, y + h*(A21*k1))
    k3 = f(t + C3*h, y + h*(A31*k1 + A32*k2))
    k4 = f(t + C4*h, y + h*(A41*k1 + A42*k2 + A43*k3))
    k5 = f(t + C5*h, y + h*(A51*k1 + A52*k2 + A53*k3 + A54*k4))
    k6 = f(t + C6*h, y + h*(A61*k1 + A62*k2 + A63*k3 + A64*k4 + A65*k5))
    y5 = y + h*(B1*k1 + B3*k3 + B4*k4 + B5*k5 + B6*k6)   # 5th-order next point
    k7 = f(t + h, y5)                                     # reuse as next k1 (FSAL)
    y4 = y + h*(BS1*k1 + BS3*k3 + BS4*k4 + BS5*k5 + BS6*k6 + BS7*k7)
    err = y5 - y4                                         # local error estimate
    return y5, err

if __name__ == "__main__":
    f = lambda t, y: y           # toy test: y' = y, exact answer = e^t
    print(" h        solution-error    error-estimate   accuracy gain")
    prev = None
    for h in [0.2, 0.1, 0.05, 0.025]:
        y5, err = rk45_step(f, 0.0, np.array([1.0]), h)
        sol_err = abs(y5[0] - np.exp(h))
        est = abs(err[0])
        gain = "" if prev is None else f"x{prev/sol_err:5.0f}"
        prev = sol_err
        print(f"{h:6.4f}    {sol_err:.3e}        {est:.3e}      {gain}")