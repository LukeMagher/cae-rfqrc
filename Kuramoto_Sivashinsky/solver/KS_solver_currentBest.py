import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from scipy.fft import fft, ifft, fftfreq
from typing import Optional, Tuple
from scipy.optimize import curve_fit

class KS:
    """
    Pseudo-spectral solver for the 1D Kuramoto-Sivashinsky equation:
    u_t + u*u_x + u_xx + u_xxxx = 0
    
     Fourier spectral method with ETDRK4 time integration scheme.
    Periodic boundary conditions on domain [0, L].
    """
    
    def __init__(self, 
                 L: float = 22.0,
                 N: int = 512,
                 dt: Optional[float] = None,
                 lyapunov_exponent: float = 0.047,
                 seed: Optional[int] = None): #based on results: https://arxiv.org/pdf/1902.09651
        """
        Initialize the Kuramoto-Sivashinsky solver.
        
        Parameters:
        -----------
        L : float
            Domain size (default: 22.0, a typical chaotic regime)
        N : int
            Number of spatial discretization points (default: 512)
        dt : float, optional
            Time step size. If None, automatically computed based on stability
        lyapunov_exponent : float
            Largest Lyapunov exponent for the system (default: 0.043 for L=22)
        """
        # Domain parameters
        self.L = L
        self.N = N
        self.dx = L / N
        
        # Physical space grid
        self.x = np.linspace(0, L, N, endpoint=False)
        
        # Fourier space setup
        self.k = 2 * np.pi * fftfreq(N, d=self.dx)  # Wave numbers
        self.k2 = self.k**2
        self.k4 = self.k**4
        
        # Linear operator: L = k^2 - k^4
        self.linear_operator = self.k2 - self.k4
        
        # Lyapunov exponent and time
        self.lyapunov_exponent = lyapunov_exponent
        self.lyapunov_time = 1.0 / lyapunov_exponent if lyapunov_exponent > 0 else np.inf
        
        # Time stepping
        if dt is None:
            # Estimate dt based on CFL condition and diffusive stability
            dt_cfl = 0.5 * self.dx / 3.0
            dt_diffusive = 0.5 * self.dx**4
            self.dt = min(dt_cfl, dt_diffusive, 0.25)  # Cap at 0.25 for stability
        else:
            self.dt = dt
        
        
        # ETDRK4 coefficients
        self._setup_etdrk4()

        # Dealiasing mask, computed once (was rebuilt on every nonlinear_term call).
        # NOTE: with cutoff = int(2N/3) the slice [cutoff:-cutoff] is empty for every N, so no mode
        # is ever zeroed: the "2/3 rule" is a no-op. Kept as is so trajectories stay bit-identical.
        cutoff = int(self.N * 2/3)
        dealias = np.ones_like(self.k, dtype=bool)
        dealias[cutoff:-cutoff] = False
        self._dealias_zero = ~dealias
        self._apply_dealias = bool(self._dealias_zero.any())
        self._ik = 1j * self.k
        
        # Solution storage
        self.u = None
        self.u_hat = None
        self.time = 0.0
        self.time_history = []
        self.energy_history = []
        
        # Solution storage for plotting
        self.uu = []
        self.tt = []
        
        # Track a reproducibility seed and avoid relying on global NumPy RNG state.
        self.seed = seed
        self.initialize_random(seed=seed)
        
    def _setup_etdrk4(self):
        """
        Set up coefficients for ETDRK4 (Exponential Time Differencing Runge-Kutta 4th order).
        This method handles stiff linear terms exactly.
        """
        # Avoid division by zero for k=0 mode
        L = self.linear_operator
        E = np.exp(self.dt * L)
        E2 = np.exp(self.dt * L / 2)
        
        # Use Taylor series for small arguments to avoid numerical issues
        M = 16  # Number of points for contour integral approximation (match working code)
        r = np.exp(1j * np.pi * (np.arange(1, M+1) - 0.5) / M)
        
        # Initialize coefficient arrays
        self.E = E
        self.E2 = E2
        self.Q = np.zeros(self.N, dtype=complex)
        self.f1 = np.zeros(self.N, dtype=complex)
        self.f2 = np.zeros(self.N, dtype=complex)
        self.f3 = np.zeros(self.N, dtype=complex)
        
        # Use vectorized computation with error handling
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            LR = self.dt * L[:, np.newaxis] + r[np.newaxis, :]
            
            Q_terms = (np.exp(LR/2) - 1) / LR
            f1_terms = (-4 - LR + np.exp(LR) * (4 - 3*LR + LR**2)) / LR**3
            f2_terms = (2 + LR + np.exp(LR) * (-2 + LR)) / LR**3
            f3_terms = (-4 - 3*LR - LR**2 + np.exp(LR) * (4 - LR)) / LR**3
        
        # Replace NaN/Inf with appropriate values for k=0 mode
        for i in range(self.N):
            if abs(L[i]) < 1e-10:
                self.Q[i] = self.dt / 2
                self.f1[i] = self.dt / 6
                self.f2[i] = self.dt / 6
                self.f3[i] = self.dt / 6
            else:
                # Filter out any NaN/Inf values for numerical stability
                q_vals = Q_terms[i]
                f1_vals = f1_terms[i]
                f2_vals = f2_terms[i]
                f3_vals = f3_terms[i]
                
                # Replace any NaN/Inf with mean of valid values
                q_vals = q_vals[np.isfinite(q_vals)]
                f1_vals = f1_vals[np.isfinite(f1_vals)]
                f2_vals = f2_vals[np.isfinite(f2_vals)]
                f3_vals = f3_vals[np.isfinite(f3_vals)]
                
                if len(q_vals) > 0:
                    self.Q[i] = self.dt * np.real(np.mean(q_vals))
                else:
                    self.Q[i] = self.dt / 2
                    
                if len(f1_vals) > 0:
                    self.f1[i] = self.dt * np.real(np.mean(f1_vals))
                else:
                    self.f1[i] = self.dt / 6
                    
                if len(f2_vals) > 0:
                    self.f2[i] = self.dt * np.real(np.mean(f2_vals))
                else:
                    self.f2[i] = self.dt / 6
                    
                if len(f3_vals) > 0:
                    self.f3[i] = self.dt * np.real(np.mean(f3_vals))
                else:
                    self.f3[i] = self.dt / 6
                
    def initialize_random(self, seed: Optional[int] = None):
        """
        Initialize with random normally distributed initial conditions (DEFAULT).
        
        Parameters:
        -----------
        seed : int, optional
            Random seed for reproducibility
        """
        if seed is not None:
            self.seed = seed

        rng = np.random.default_rng(self.seed)

        # Generate random initial condition in physical space (DEFAULT)
        self.u = rng.standard_normal(self.N)
        
        # Transform to Fourier space
        self.u_hat = fft(self.u)
        
        # Reset time and solution storage
        self.time = 0.0
        self.time_history = [0.0]
        self.energy_history = [self.compute_energy()]
        self.uu = [self.u.copy()]
        self.tt = [0.0]
        
    def initialize_custom(self, u0: np.ndarray):
        """
        Initialize with custom initial condition.
        
        Parameters:
        -----------
        u0 : np.ndarray
            Initial condition array (must have size N)
        """
        if u0.shape[0] != self.N:
            raise ValueError(f"Initial condition must have size {self.N}")
            
        self.u = u0.copy()
        self.u_hat = fft(self.u)
        self.time = 0.0
        self.time_history = [0.0]
        self.energy_history = [self.compute_energy()]
        self.uu = [self.u.copy()]
        self.tt = [0.0]
        
    def nonlinear_term(self, u_hat: np.ndarray) -> np.ndarray:
        """
        Compute the nonlinear term N(u) = -u * u_x in Fourier space (dealiasing mask from __init__).
        Accepts a single state (N,) or a batch (..., N); FFTs act on the last axis.
        """
        if self._apply_dealias:
            u_hat = u_hat.copy()
            u_hat[..., self._dealias_zero] = 0.0

        # Transform to physical space
        u = np.real(ifft(u_hat))

        # Compute derivative explicitly
        u_x = np.real(ifft(self._ik * u_hat))
        nonlinear = -u * u_x

        # Transform back to Fourier space and apply filter
        nonlinear_hat = fft(nonlinear)
        if self._apply_dealias:
            nonlinear_hat[..., self._dealias_zero] = 0.0

        return nonlinear_hat

    def etdrk4(self, v: np.ndarray) -> np.ndarray:
        """One ETDRK4 step of u_hat; v may be (N,) or a batch (B, N) of independent states."""
        Nv = self.nonlinear_term(v)
        a = self.E2 * v + self.Q * Nv
        Na = self.nonlinear_term(a)
        b = self.E2 * v + self.Q * Na
        Nb = self.nonlinear_term(b)
        c = self.E2 * a + self.Q * (2*Nb - Nv)
        Nc = self.nonlinear_term(c)
        return self.E * v + Nv * self.f1 + 2 * (Na + Nb) * self.f2 + Nc * self.f3

    def evolve_batch(self, U: np.ndarray, n_steps: int) -> np.ndarray:
        """Advance a batch of physical states U (B, N) by n_steps without touching self.u."""
        v = fft(np.asarray(U, dtype=np.float64), axis=-1)
        for _ in range(n_steps):
            v = self.etdrk4(v)
        return np.real(ifft(v, axis=-1))

    def step(self):
        """
        Advance the solution by one time step using ETDRK4 scheme.
        """
        self.u_hat = self.etdrk4(self.u_hat)
        
        # Update physical space solution
        self.u = np.real(ifft(self.u_hat))
        
        # Check for instabilities
        if not np.isfinite(np.sum(self.u)):
            print(f"Warning: Non-finite values detected at t={self.time}.")
            return False
        
        # Update time
        self.time += self.dt
        return True
        
    def simulate(self, 
                 duration: Optional[float] = None,
                 n_lyapunov_times: Optional[float] = None,
                 store_every: int = 100,
                 keep_history: bool = False,
                 dtype=np.float64):
        """
        Run simulation for specified duration using the default random initial condition.
        
        Parameters:
        -----------
        duration : float, optional
            Simulation duration in time units
        n_lyapunov_times : float, optional
            Simulation duration in Lyapunov times
        store_every : int
            Store solution every n steps (default: 100)
        keep_history : bool
            Also append every stored snapshot to self.uu / self.tt and the energy to
            self.energy_history (needed by plot_solution / plot_energy). Off by default: it
            duplicates the whole trajectory in a Python list (0.9 GB for the grid runs).
        dtype : numpy dtype of the returned solution array (float64 keeps results bit-identical)
            
        Returns:
        --------
        times : np.ndarray
            Time points where solution was stored
        solution : np.ndarray
            Solution snapshots (shape: [n_snapshots, N])
        """
        if duration is None and n_lyapunov_times is None:
            n_lyapunov_times = 10  # Default to 10 Lyapunov times
            
        if n_lyapunov_times is not None:
            duration = n_lyapunov_times * self.lyapunov_time
            
        n_steps = int(duration / self.dt)
        n_store = n_steps // store_every + 1
        
        # Storage arrays
        times = np.zeros(n_store)
        solution = np.zeros((n_store, self.N), dtype=dtype)
        
        # Store initial condition
        times[0] = self.time
        solution[0] = self.u.copy()
        store_idx = 1
        
        # Time stepping loop
        for step in range(n_steps):
            success = self.step()
            if not success:
                print(f"Simulation stopped at step {step+1}/{n_steps}, time {self.time:.2f}")
                break
            
            # Store solution
            if (step + 1) % store_every == 0 and store_idx < n_store:
                times[store_idx] = self.time
                solution[store_idx] = self.u.copy()
                store_idx += 1
                
                # Store for plotting
                if keep_history:
                    self.uu.append(self.u.copy())
                    self.tt.append(self.time)
                
                # Print progress
                if (step + 1) % (10000 * store_every) == 0:
                    energy = self.compute_energy()
                    print(f"Step {step+1}/{n_steps}, t={self.time:.2f}, Energy={energy:.6f}")
                
            # Store energy
            if keep_history and (step + 1) % store_every == 0:
                energy = self.compute_energy()
                if np.isfinite(energy):
                    self.time_history.append(self.time)
                    self.energy_history.append(energy)
                else:
                    print(f"Warning: Non-finite energy at t={self.time}")
                
        print(f"Simulation completed: {store_idx} snapshots stored")
        return times[:store_idx], solution[:store_idx]
        
    def compute_energy(self) -> float:
        """
        Compute the L2 energy of the solution: E = (1/L) * integral(u^2)dx
        
        Returns:
        --------
        float
            L2 energy
        """
        return np.mean(self.u**2)
        
    def compute_enstrophy(self) -> float:
        """
        Compute the enstrophy (integral of (u_x)^2).
        
        Returns:
        --------
        float
            Enstrophy
        """
        u_x_hat = 1j * self.k * self.u_hat
        u_x = np.real(ifft(u_x_hat))
        return np.mean(u_x**2)
    

    def compute_lyapunov_exponents(self, 
                              m: int = 3,
                              tau: float = 2000,
                              T: float = 1.0,
                              N: int = 1000,
                              epsilon: float = 1e-6,
                              verbose: bool = True,
                              plot_convergence: bool = False,
                              plot_fraction: float = 0.05,
                              seed: Optional[int] = None) -> np.ndarray:
        """
        

        Compute the m most positive Lyapunov exponents using the Shimada-Nagashima/Benettin algorithm.
        
        Parameters:
        -----------
        m : int
            Number of the most positive exponents to compute (default: 3)
        tau : float
            Transient time to simulate before computing exponents (default: 100.0)
        T : float
            Time between reorthonormalization steps (default: 1.0)
        N : int
            Total number of reorthonormalization steps (default: 1000)
        epsilon : float
            Perturbation magnitude (default: 1e-6)
        verbose : bool
            Print progress information (default: True)
        plot_convergence : bool
            Plot the convergence of Lyapunov exponents (default: False)
        plot_fraction : float
            Fraction of steps to plot for efficiency (default: 0.05, i.e., 5% of steps)
        seed : int, optional
            Seed used to initialize tangent-space basis vectors for reproducible
            Lyapunov exponent estimates. If None, falls back to solver seed.
            
        Returns:
        --------
        np.ndarray
            Array of m Lyapunov exponents in descending order


        Paper extract:
       -->  After some testing
            of different transient times τ, we selected τ = 2000, which is smaller than some
            other studies (e.g., Wittenberg and Holmes (1999) used τ = 100 000), but
            repeatedly provided consistent and expected dynamics. A total of N = 1000
            reorthonormalisation steps are performed in the exponent computations. This
            choice of N computes fairly accurate Lyapunov exponents within a reasonable
            time frame.  https://arxiv.org/pdf/1902.09651

        --> From paper, chosing T = 2 should compute ~10 LEs accurately
        """
        
        if verbose:
            print(f"Computing {m} Lyapunov exponents...")
            print(f"Transient time: {tau}, Reorth. interval: {T}, Steps: {N}")
        
        # Save current state
        original_u = self.u.copy() if self.u is not None else None
        original_u_hat = self.u_hat.copy() if self.u_hat is not None else None
        original_time = self.time
        
        # Step 1: Compute u^(0) = u(tau) - simulate transient
        if self.u is None:
            self.initialize_random()
        
        # Reset time to 0 for transient simulation
        self.time = 0.0
        n_transient_steps = int(tau / self.dt)
        
        if verbose:
            print(f"Running transient for {tau} time units ({n_transient_steps} steps)...")
        
        for step in range(n_transient_steps):
            self.step()
            if step % 1000 == 0 and verbose:
                print(f"  Transient step {step}/{n_transient_steps}, t={self.time:.2f}")
        
        # Save reference state after transient
        u_ref = self.u.copy()
        u_hat_ref = self.u_hat.copy()
        
        # Step 2: Initialize orthogonal directions Q^(0)
        # Use random orthonormal vectors in physical space
        le_seed = self.seed if seed is None else seed
        rng = np.random.default_rng(le_seed)
        Q = np.zeros((self.N, m))
        for i in range(m):
            Q[:, i] = rng.standard_normal(self.N)
        Q, _ = np.linalg.qr(Q)  # Orthonormalize
        
        # Storage for Lyapunov exponents computation
        R_diag_sum = np.zeros(m)
        
        # Storage for convergence plot
        if plot_convergence:
            plot_every = max(1, int(N * plot_fraction))
            convergence_steps = []
            convergence_exponents = []
        
        # Step 3: Main loop over reorthonormalization steps
        if verbose:
            print(f"Computing Lyapunov exponents over {N} reorthonormalization steps...")
        
        for j in range(1, N + 1):
            # Time points
            t_j_minus_1 = tau + (j - 1) * T
            t_j = tau + j * T
            n_steps_per_interval = int(T / self.dt)
            
            # Reference trajectory u^(j) and the m perturbed trajectories w_i^(j), advanced together
            # as one (1+m, N) batch (same arithmetic per row as the former one-by-one loops).
            V = np.empty((m + 1, self.N), dtype=complex)
            V[0] = u_hat_ref
            V[1:] = fft(u_ref[None, :] + epsilon * Q.T, axis=-1)
            for _ in range(n_steps_per_interval):
                V = self.etdrk4(V)
            W_batch = np.real(ifft(V, axis=-1))

            u_j = W_batch[0].copy()
            u_hat_j = V[0].copy()

            # Approximate Psi(t_j, t_{j-1}) * q_i^(j-1)
            Psi_Q = ((W_batch[1:] - u_j[None, :]) / epsilon).T
            self.time = t_j

            # QR decomposition for reorthonormalization
            Q_new, R = np.linalg.qr(Psi_Q)
            
            # Ensure R diagonal elements are positive (for consistent log)
            for i in range(m):
                if R[i, i] < 0:
                    R[i, i] = -R[i, i]
                    Q_new[:, i] = -Q_new[:, i]
            
            # Accumulate log of R diagonal elements
            for i in range(m):
                if R[i, i] > 0:  # Safety check
                    R_diag_sum[i] += np.log(R[i, i])
                else:
                    if verbose:
                        print(f"Warning: R[{i},{i}] = {R[i,i]} at step {j}")
            
            # Store convergence data
            if plot_convergence and (j % plot_every == 0 or j == N):
                convergence_steps.append(j)
                current_exponents = R_diag_sum[:m] / (j * T)
                convergence_exponents.append(current_exponents.copy())
            
            # Update for next iteration
            Q = Q_new
            u_ref = u_j
            u_hat_ref = u_hat_j
            
            # Progress report
            if j % max(1, N // 10) == 0 and verbose:
                current_exponents = R_diag_sum[:m] / (j * T)
                print(f"  Step {j}/{N}: Current estimates: {current_exponents}")
        
        # Step 4: Compute final Lyapunov exponents
        lyapunov_exponents = R_diag_sum / (N * T)
        

        # Plot convergence if requested
        if plot_convergence and len(convergence_steps) > 0:
            convergence_exponents = np.array(convergence_exponents)
            convergence_steps = np.array(convergence_steps)
            plt.rcParams['text.usetex'] = False

            # --- New style plot ---
            # Only plot the first dominating Lyapunov exponent (LE1)
            lyapunov_exponents_dict = {'Lyap1': convergence_exponents[:, 0]}
            iterations = convergence_steps

            plt.figure(figsize=(10, 6))
            for name, values in lyapunov_exponents_dict.items():
                line = plt.plot(iterations, values, 'o-', label=name, markersize=6)
                # annotate the final value
                plt.text(iterations[-1], values[-1], f' {values[-1]:.3f}',
                         color=line[0].get_color(), fontsize=9, va='center')

            plt.xlabel('Reorthonormalization Step', fontsize=14)
            # Only show every 10% of steps as xticks for clarity
            xtick_spacing = max(1, (iterations[-1] - iterations[0]) // 10)
            xticks = np.arange(iterations[0], iterations[-1]+1, xtick_spacing)
            plt.xticks(xticks)
            plt.ylabel('Lyapunov exponent', fontsize=14)
            plt.title('Convergence of Lyapunov exponents', fontsize=14)
            plt.grid(True, alpha=0.3)
            plt.legend(loc='upper center', fontsize=10, ncol=2)
            plt.tight_layout()
            plt.show()

        
        
        # Restore original state
        if original_u is not None:
            self.u = original_u
            self.u_hat = original_u_hat
            self.time = original_time
        
        if verbose:
            print(f"\nFinal Lyapunov exponents: {lyapunov_exponents}")
            print(f"Sum of exponents: {np.sum(lyapunov_exponents):.6f}")
        
        return lyapunov_exponents
        
    def plot_solution(self, figsize=(10, 6), num_plot_points=None, frameskip=1, 
                     plot_frame=True, filename=None, vmin=-2.5, vmax=2.5):
        """
        Plot the solution as a 2D contour plot with time flowing from top to bottom
        
        Parameters:
        -----------
        figsize : tuple
            Figure size (default: (10, 6))
        num_plot_points : int, optional
            Maximum number of time points to plot. If None, plots all
        frameskip : int
            Skip every frameskip frames (default: 1)
        plot_frame : bool
            Whether to show axis labels and title (default: True)
        filename : str, optional
            If provided, saves plot as 'ks_plot_{filename}.png'
        vmin, vmax : float
            Color scale limits (default: -2.5, 2.5)
        """
        if len(self.uu) <= 1:
            raise ValueError("No solution history to plot. Run simulate(..., keep_history=True) first.")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Convert lists to numpy arrays for easier manipulation
        uu_array = np.array(self.uu)
        tt_array = np.array(self.tt)
        
        # Handle array slicing more carefully
        if num_plot_points is None:
            num_plot_points = uu_array.shape[0]
        
        time_indices = slice(0, min(num_plot_points, uu_array.shape[0]), frameskip)
        
        # Create contour plot with time flowing from top to bottom
        ct = ax.contourf(self.x, tt_array[time_indices], uu_array[time_indices],
                         61,
                         cmap=cm.RdBu,
                         vmin=vmin,
                         vmax=vmax)
        
        if plot_frame:
            ax.set_xlabel('x')
            ax.set_ylabel('t')
            ax.set_title('Solution of the KS equation')
        else:
            ax.axis('off')
            
        fig.colorbar(ct)
        
        if filename:
            plt.savefig(f'ks_plot_{filename}.png', bbox_inches='tight', dpi=600)
        
        plt.show()
        
    def plot_energy(self, figsize: Tuple[float, float] = (10, 6)):
        """
        Plot the energy evolution.
        
        Parameters:
        -----------
        figsize : tuple
            Figure size (width, height)
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        ax.plot(self.time_history, self.energy_history, 'g-', linewidth=2)
        ax.set_xlabel('t')
        ax.set_ylabel('Energy')
        ax.set_title('Energy Evolution')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


# Example usage
if __name__ == "__main__":
    # Create solver instance - automatically uses random normal initial condition
    ks = KS3(L=22.0, N=512, dt=0.25)
    
    print(f"Domain size: L = {ks.L}")
    print(f"Grid points: N = {ks.N}")
    print(f"Time step: dt = {ks.dt:.6f}")
    print(f"Lyapunov time: {ks.lyapunov_time:.2f}")
    print(f"Initial energy: {ks.compute_energy():.6f}")
    
    # Simulate for 10 Lyapunov times - uses the default random initial condition
    print("\nRunning simulation with default random initial condition...")
    times, solution = ks.simulate(n_lyapunov_times=10, store_every=100)
    
    print(f"Final time: {ks.time:.2f}")
    print(f"Final energy: {ks.compute_energy():.6f}")
    
    # Plot results
    ks.plot_solution()
    ks.plot_energy()
    
    # Example of using custom initial condition if needed
    print("\n" + "="*50)
    print("Example with custom initial condition:")
    
    # Create another instance with custom initial condition
    ks2 = KS3(L=22.0, N=512, dt=0.25)
    custom_ic = np.cos(2*np.pi*ks2.x/ks2.L) + 0.1*np.sin(4*np.pi*ks2.x/ks2.L)
    ks2.initialize_custom(custom_ic)
    
    print(f"Custom initial energy: {ks2.compute_energy():.6f}")
    
    # Run simulation with custom initial condition
    times2, solution2 = ks2.simulate(n_lyapunov_times=5, store_every=50)
    ks2.plot_solution()