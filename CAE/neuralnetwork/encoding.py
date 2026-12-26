"""Memory-safe CAE inference: encoder / decoder only, in batches, under ``torch.inference_mode()``.
"""
import numpy as np
import torch


def _to_batch(U, s, e):
    x = torch.from_numpy(np.array(U[s:e])).float()       # copy: inputs may be read-only (mmap / JAX)
    if x.ndim == 2:                      # (B, N) -> (B, 1, N)
        x = x.unsqueeze(1)
    return x


def encode(cae_model, U, batch_size=50_000, device="cpu", scale=1.0):
    """Encode physical snapshots U, shape (T, N) or (T, 1, N), as ``encoder(U / scale)``.

    Returns a float32 numpy array (T, latent). Division by ``scale`` is done in float64 before the
    float32 cast, exactly like ``torch.from_numpy(U / scale).float()``.
    """
    cae_model.eval()
    out = None
    with torch.inference_mode():
        for s in range(0, U.shape[0], batch_size):
            e = min(s + batch_size, U.shape[0])
            chunk = U[s:e] if scale == 1.0 else np.asarray(U[s:e], dtype=np.float64) / scale
            z = cae_model.encoder(_to_batch(chunk, 0, e - s).to(device)).cpu().numpy()
            if out is None:
                out = np.empty((U.shape[0], z.shape[1]), dtype=z.dtype)
            out[s:e] = z
    return out


def decode(cae_model, Z, batch_size=50_000, device="cpu"):
    """Decode latents Z (T, latent) -> float32 numpy (T, 1, N)."""
    cae_model.eval()
    outs = []
    with torch.inference_mode():
        for s in range(0, Z.shape[0], batch_size):
            z = torch.from_numpy(np.array(Z[s:s + batch_size])).float().to(device)
            outs.append(cae_model.decoder(z).cpu().numpy())
    return np.concatenate(outs)


def load_cae(weight_path, latent_dim, device="cpu"):
    """Build an autoencoder2 CAE and load its weights for inference."""
    from CAE.neuralnetwork.autoencoder2 import CAE
    model = CAE(latent_dim)
    model.load_state_dict(torch.load(weight_path, weights_only=True, map_location=device))
    return model.to(device).eval()
