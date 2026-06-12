import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

def tb_1(t, y, parms):
    """Defines the ODEs for the Tuberculosis model."""
    S, E, I, L = y
    
    # Unpack parameters
    lambda_, beta, delta, p = parms['lambda'], parms['beta'], parms['delta'], parms['p']
    mu, k, r1, r2 = parms['mu'], parms['k'], parms['r1'], parms['r2']
    phi, gamma, d1, d2 = parms['phi'], parms['gamma'], parms['d1'], parms['d2']
    
    # Differential equations
    St = lambda_ - beta * S * (I + delta * L) - mu * S
    Et = beta * (1 - p) * S * (I + delta * L) + r2 * I - (mu + k * (1 - r1)) * E
    It = beta * p * S * (I + delta * L) + k * (1 - r1) * E + gamma * L - (mu + d1 + phi * (1 - r2) + r2) * I
    Lt = phi * (1 - r2) * I - (mu + d2 + gamma) * L
    
    return [St, Et, It, Lt]

def plot_results(t, y):
    """Generates a 2x2 grid of plots for S, E, I, and L compartments."""
    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle("Tuberculosis Model Simulation", fontsize=14, fontweight='bold')
    
    labels = ['S(t)', 'E(t)', 'I(t)', 'L(t)']
    colors = ['blue', 'green', 'red', 'purple']
    
    # Iterate through the grid and variables dynamically
    for idx, ax in enumerate(axs.flat):
        ax.plot(t, y[idx], color=colors[idx], linewidth=2)
        ax.set_title(labels[idx])
        ax.set_xlabel("t")
        ax.set_ylabel(labels[idx])
        ax.set_xlim(0, max(t))
        ax.grid(True)
        
    plt.tight_layout()
    plt.show()

def main():
    # Set simulation scenario (1: Equilibrium, no disease, 2: Endemic)
    ncase = 1
    
    parameters = {
        'lambda': 2.0, 'beta': 0.025, 'delta': 1.0, 'p': 0.3,
        'mu': 0.0101, 'k': 0.005, 'r1': 0.0, 'r2': 0.8182,
        'phi': 0.02, 'gamma': 0.01, 'd1': 0.022722, 'd2': 0.20
    }
    
    # Set initial conditions based on the selected scenario
    mu_val = parameters['mu']
    lambda_val = parameters['lambda']
    
    y0 = [0.0, 0.0, 0.0, 0.0]
    if ncase == 1:
        y0 = [lambda_val / mu_val, 0.0, 0.0, 0.0]
    elif ncase == 2:
        y0 = [lambda_val / mu_val, 1.0, 0.0, 0.0]
        
    # Time grid setup
    tf = 20.0
    nout = 41
    tm = np.linspace(0.0, tf, nout)
    
    # Solve the ODE system using LSODA
    sol = solve_ivp(
        fun=tb_1,
        t_span=(0.0, tf),
        y0=y0,
        t_eval=tm,
        args=(parameters,),
        rtol=1e-8,
        atol=1e-8,
        method='LSODA'
    )
    
    # Extract results array (Transposed for row-by-row reading)
    yn = sol.y.T
    
    # Terminal output
    print(f"\n ncase = {ncase:2d}  beta = {parameters['beta']:6.3f}\n")
    print(f"{'t':>5} {'S':>12} {'E':>12} {'I':>12} {'L':>12}")
    
    for it in range(nout):
        print(f"{tm[it]:5.2f}{yn[it, 0]:12.1f}{yn[it, 1]:12.2f}{yn[it, 2]:12.5f}{yn[it, 3]:12.5f}")
        
    # Replace the global 'ncall' with the native evaluation counter
    print(f"\n ncall = {sol.nfev}\n")
    
    # Generate visualization
    plot_results(tm, sol.y)

if __name__ == "__main__":
    main()