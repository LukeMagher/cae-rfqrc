"""Lyapunov exponents of the KS dynamics seen through a CAE latent space (Benettin-style).

The base trajectory and the m perturbed trajectories are advanced together as one batch with
``KS.evolve_batch``.
"""
import numpy as np
import torch


def compute_latent_lyapunov_exponents(ks_solver, cae_model, device, maxnorm, latent_dim, m=3,
                                      tau=2000, T=1.0, N_steps=1000, epsilon=1e-6, verbose=True,
                                      return_history=False):
    """
    Compute Lyapunov exponents in the latent space of a CAE using a Benettin-style algorithm.
    Latent perturbations are mapped to physical space relative to the local reconstruction
    (u + D(z + eps q) - D(z)), so the reconstruction error does not enter the tangent vectors.

    return_history: also return the (N_steps, m) array of log|R_ii| of every reorthonormalisation
    step (finite-time exponents of block j are logs[j] / T); the exponents are logs.sum(0) / (N_steps T).
    """
    if verbose:
        print(f"Warming up for {tau} time units...")
    ks_solver.simulate(duration=tau, store_every=int(tau / ks_solver.dt) + 1)

    le_accum = np.zeros(m)
    logs = np.zeros((N_steps, m)) if return_history else None
    Q = np.eye(latent_dim)[:, :m]
    base_u = ks_solver.u.copy()
    n_substeps = int(T / ks_solver.dt)
    cae_model.eval()

    def enc(u_batch):
        x = torch.from_numpy(u_batch).float().unsqueeze(1).to(device) / maxnorm
        return cae_model.encoder(x).cpu().numpy()

    for step in range(N_steps):
        with torch.inference_mode():
            u_base_tensor = torch.from_numpy(base_u).float().unsqueeze(0).unsqueeze(0).to(device) / maxnorm
            z_base_tensor = cae_model.encoder(u_base_tensor)
            z_base = z_base_tensor.cpu().numpy()[0]
            u_rec = cae_model.decoder(z_base_tensor).cpu().numpy().squeeze() * maxnorm
            z_perts = z_base + epsilon * Q.T
            u_perts_rec = cae_model.decoder(torch.tensor(z_perts).float().to(device)).cpu().numpy().squeeze(1) * maxnorm

        u_perts = base_u + (u_perts_rec - u_rec)

        # Evolve base and perturbed states together, (1+m, N)
        evolved = ks_solver.evolve_batch(np.vstack((base_u[None, :], u_perts)), n_substeps)
        base_u_next, u_perts_next = evolved[0], evolved[1:]

        with torch.inference_mode():
            z_base_next = enc(base_u_next[None, :])[0]
            z_perts_next = enc(u_perts_next)

        v = (z_perts_next - z_base_next).T / epsilon
        Q_next, R_next = np.linalg.qr(v)
        log_r = np.log(np.abs(np.diag(R_next)))
        le_accum += log_r
        if return_history:
            logs[step] = log_r
        base_u = base_u_next
        Q = Q_next

        if verbose and (step + 1) % 100 == 0:
            print(f"Step {step+1}/{N_steps}, Current Latent LEs: {le_accum / ((step + 1) * T)}")

    if return_history:
        return le_accum / (N_steps * T), logs
    return le_accum / (N_steps * T)
