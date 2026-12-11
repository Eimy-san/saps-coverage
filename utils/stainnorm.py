import numpy as np
from PIL import Image


def to_lab(img_rgb):
    img = np.asarray(img_rgb).astype(np.float32) / 255.0
    # sRGB -> linear
    mask = img <= 0.04045
    lin = np.where(mask, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)
    M = np.array(
        [
            [0.412453, 0.357580, 0.180423],
            [0.212671, 0.715160, 0.072169],
            [0.019334, 0.119193, 0.950227],
        ],
        dtype=np.float32,
    )
    xyz = lin @ M.T
    xyz /= np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    eps = 216 / 24389.0
    kappa = 24389 / 27.0
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16) / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def from_lab(lab):
    fy = (lab[..., 1] + 16) / 116
    fx = lab[..., 0] / 500 + fy
    fz = fy - lab[..., 2] / 200
    eps = 0.008856

    def finv(v):
        return np.where(v**3 > eps, v**3, (3 * eps**2) * (v - 4 / 29))

    kappa = 903.3
    xyz = np.stack([finv(fx), finv(fy), finv(fz)], axis=-1)
    xyz *= np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    M = np.array(
        [
            [3.2404542, -1.5371385, -0.4985314],
            [-0.9692660, 1.8760108, 0.0415560],
            [0.0556434, -0.2040259, 1.0572252],
        ],
        dtype=np.float32,
    )
    lin = xyz @ M.T
    lin = np.clip(lin, 0, 1)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
    return (np.clip(srgb, 0, 1) * 255).astype(np.uint8)


def reinhard(img_rgb, ref_mu, ref_std):
    lab = to_lab(img_rgb)
    mu = lab.reshape(-1, 3).mean(0)
    std = lab.reshape(-1, 3).std(0) + 1e-6
    norm = (lab - mu) / std * ref_std + ref_mu
    return from_lab(norm)


def reference_stats(ref_imgs):
    labs = np.concatenate([to_lab(im).reshape(-1, 3) for im in ref_imgs])
    return labs.mean(0), labs.std(0)
