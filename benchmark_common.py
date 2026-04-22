import numpy as np
from dataclasses import dataclass
from typing import Tuple
from scipy import sparse
from scipy.sparse.linalg import spsolve


def make_simplex_grid(n: int = 101):
    x = np.linspace(0.0, 1.0, n)
    y = np.linspace(0.0, 1.0, n)
    s1, s2 = np.meshgrid(x, y, indexing='ij')
    mask = (s1 >= 0) & (s2 >= 0) & (s1 + s2 <= 1.0 + 1e-14)
    return s1, s2, mask


def simplex_phase3(s1, s2):
    return 1.0 - s1 - s2


@dataclass
class ManufacturedModel:
    T0: float = 1.0
    ell1: float = 1.0
    ell2: float = 1.3
    ell3: float = 1.1
    n1: float = 2.0
    n2: float = 2.0
    n3: float = 2.0
    beta1: float = 0.0
    beta2: float = 0.0
    beta3: float = 0.0
    a1: float = 1.0
    a2: float = 0.3
    a3: float = 0.0
    b1: float = 0.4
    b2: float = 1.2
    b3: float = 0.0
    c1: float = 0.0
    c2: float = 0.0
    d1: float = 0.0
    d2: float = 0.0

    def lam0(self, s1, s2):
        s3 = simplex_phase3(s1, s2)
        lam1 = self.ell1 * np.clip(s1, 0.0, None) ** self.n1
        lam2 = self.ell2 * np.clip(s2, 0.0, None) ** self.n2
        lam3 = self.ell3 * np.clip(s3, 0.0, None) ** self.n3
        return lam1, lam2, lam3

    def lam(self, s1, s2, T):
        lam1_0, lam2_0, lam3_0 = self.lam0(s1, s2)
        dT = T - self.T0
        lam1 = lam1_0 * np.exp(self.beta1 * dT)
        lam2 = lam2_0 * np.exp(self.beta2 * dT)
        lam3 = lam3_0 * np.exp(self.beta3 * dT)
        return lam1, lam2, lam3

    def pc1_0(self, s1, s2):
        return self.a1 * s1 + self.a2 * s2 + self.a3 * s1 * s2

    def pc2_0(self, s1, s2):
        return self.b1 * s1 + self.b2 * s2 + self.b3 * s1 * s2

    def pc1_1(self, s1, s2):
        return self.c1 * s1**2 + self.c2 * s1 * s2

    def pc2_1(self, s1, s2):
        return self.d1 * s2**2 + self.d2 * s1 * s2

    def pc(self, s1, s2, T):
        dT = T - self.T0
        pc1 = self.pc1_0(s1, s2) + dT * self.pc1_1(s1, s2)
        pc2 = self.pc2_0(s1, s2) + dT * self.pc2_1(s1, s2)
        pc3 = np.zeros_like(pc1)
        return pc1, pc2, pc3

    def dpc_ds(self, s1, s2, T):
        dT = T - self.T0
        dpc1_ds1 = self.a1 + self.a3 * s2 + dT * (2.0 * self.c1 * s1 + self.c2 * s2)
        dpc1_ds2 = self.a2 + self.a3 * s1 + dT * (self.c2 * s1)
        dpc2_ds1 = self.b1 + self.b3 * s2 + dT * (self.d2 * s2)
        dpc2_ds2 = self.b2 + self.b3 * s1 + dT * (2.0 * self.d1 * s2 + self.d2 * s1)
        z = np.zeros_like(s1)
        return (dpc1_ds1, dpc1_ds2), (dpc2_ds1, dpc2_ds2), (z, z)

    def dpc_dT(self, s1, s2):
        return self.pc1_1(s1, s2), self.pc2_1(s1, s2), np.zeros_like(s1)


def compute_A_B(model: ManufacturedModel, s1, s2, T):
    lam1, lam2, lam3 = model.lam(s1, s2, T)
    Lam = lam1 + lam2 + lam3 + 1e-30
    (dpc1_ds1, dpc1_ds2), (dpc2_ds1, dpc2_ds2), (dpc3_ds1, dpc3_ds2) = model.dpc_ds(s1, s2, T)
    dpc1_dT, dpc2_dT, dpc3_dT = model.dpc_dT(s1, s2)
    A1 = (lam1 * dpc1_ds1 + lam2 * dpc2_ds1 + lam3 * dpc3_ds1) / Lam
    A2 = (lam1 * dpc1_ds2 + lam2 * dpc2_ds2 + lam3 * dpc3_ds2) / Lam
    B = (lam1 * dpc1_dT + lam2 * dpc2_dT + lam3 * dpc3_dT) / Lam
    return A1, A2, B


def masked_central_diff(F, h, axis, mask):
    out = np.full_like(F, np.nan, dtype=float)
    if axis == 0:
        valid = mask[1:-1, :] & mask[2:, :] & mask[:-2, :]
        tmp = (F[2:, :] - F[:-2, :]) / (2.0 * h)
        out[1:-1, :][valid] = tmp[valid]
    elif axis == 1:
        valid = mask[:, 1:-1] & mask[:, 2:] & mask[:, :-2]
        tmp = (F[:, 2:] - F[:, :-2]) / (2.0 * h)
        out[:, 1:-1][valid] = tmp[valid]
    else:
        raise ValueError('axis must be 0 or 1')
    return out


def compute_local_defects_3d(A1, A2, B, s1, s2, mask, T_values):
    h = s1[1, 0] - s1[0, 0]
    nT = len(T_values)
    dA1_ds2 = np.zeros_like(A1)
    dA2_ds1 = np.zeros_like(A2)
    dB_ds1 = np.zeros_like(B)
    dB_ds2 = np.zeros_like(B)
    for k in range(nT):
        dA1_ds2[:, :, k] = masked_central_diff(A1[:, :, k], h, axis=1, mask=mask)
        dA2_ds1[:, :, k] = masked_central_diff(A2[:, :, k], h, axis=0, mask=mask)
        dB_ds1[:, :, k] = masked_central_diff(B[:, :, k], h, axis=0, mask=mask)
        dB_ds2[:, :, k] = masked_central_diff(B[:, :, k], h, axis=1, mask=mask)
    dT = T_values[1] - T_values[0]
    dA1_dT = np.full_like(A1, np.nan)
    dA2_dT = np.full_like(A2, np.nan)
    for k in range(1, nT - 1):
        dA1_dT[:, :, k] = (A1[:, :, k + 1] - A1[:, :, k - 1]) / (2.0 * dT)
        dA2_dT[:, :, k] = (A2[:, :, k + 1] - A2[:, :, k - 1]) / (2.0 * dT)
    Dss = np.abs(dA1_ds2 - dA2_ds1)
    DsT = np.maximum(np.abs(dA1_dT - dB_ds1), np.abs(dA2_dT - dB_ds2))
    for k in range(nT):
        Dss[:, :, k][~mask] = np.nan
        DsT[:, :, k][~mask] = np.nan
    return Dss, DsT


def line_integral_omega(model: ManufacturedModel, path: np.ndarray, n_sub: int = 100) -> float:
    total = 0.0
    for p0, p1 in zip(path[:-1], path[1:]):
        for q in np.linspace(0.0, 1.0, n_sub, endpoint=False):
            x0 = (1 - q) * p0 + q * p1
            x1 = (1 - (q + 1 / n_sub)) * p0 + (q + 1 / n_sub) * p1
            xm = 0.5 * (x0 + x1)
            s1m = np.array([[xm[0]]])
            s2m = np.array([[xm[1]]])
            Tm = np.array([[xm[2]]])
            A1m, A2m, Bm = compute_A_B(model, s1m, s2m, Tm)
            dx = x1 - x0
            total += A1m[0, 0] * dx[0] + A2m[0, 0] * dx[1] + Bm[0, 0] * dx[2]
    return total


def example_two_paths_same_endpoints():
    P0 = np.array([0.20, 0.20, 1.00])
    P1 = np.array([0.50, 0.25, 1.20])
    path1 = np.array([P0, np.array([0.50, 0.25, 1.00]), P1])
    path2 = np.array([P0, np.array([0.20, 0.20, 1.20]), P1])
    return path1, path2


def build_projection_system(A1, A2, s1, s2, mask):
    h = s1[1, 0] - s1[0, 0]
    idx = -np.ones(mask.shape, dtype=int)
    pts = np.argwhere(mask)
    for k, (i, j) in enumerate(pts):
        idx[i, j] = k
    n = len(pts)
    rows, cols, data, rhs = [], [], [], []
    row = 0
    for i, j in pts:
        ii = idx[i, j]
        if i + 1 < mask.shape[0] and mask[i + 1, j]:
            jj = idx[i + 1, j]
            rows.extend([row, row]); cols.extend([ii, jj]); data.extend([-1.0 / h, 1.0 / h]); rhs.append(A1[i, j]); row += 1
        if j + 1 < mask.shape[1] and mask[i, j + 1]:
            jj = idx[i, j + 1]
            rows.extend([row, row]); cols.extend([ii, jj]); data.extend([-1.0 / h, 1.0 / h]); rhs.append(A2[i, j]); row += 1
    M = sparse.coo_matrix((data, (rows, cols)), shape=(row, n)).tocsr()
    b = np.array(rhs)
    gauge = sparse.csr_matrix(np.ones((1, n)) / n)
    M_aug = sparse.vstack([M, gauge])
    b_aug = np.concatenate([b, [0.0]])
    ATA = M_aug.T @ M_aug
    ATb = M_aug.T @ b_aug
    phi = spsolve(ATA.tocsr(), ATb)
    Phi = np.full(mask.shape, np.nan)
    for k, (i, j) in enumerate(pts):
        Phi[i, j] = phi[k]
    return Phi


def compute_projection_residual(Phi, A1, A2, s1, s2, mask):
    h = s1[1, 0] - s1[0, 0]
    dPhi_ds1 = masked_central_diff(Phi, h, axis=0, mask=mask)
    dPhi_ds2 = masked_central_diff(Phi, h, axis=1, mask=mask)
    R1 = A1 - dPhi_ds1
    R2 = A2 - dPhi_ds2
    return R1, R2


def exact_model_A1():
    return ManufacturedModel(
        beta1=0.0, beta2=0.0, beta3=0.0,
        a1=1.0, a2=0.5, a3=0.0,
        b1=0.2, b2=1.1, b3=0.0,
        c1=0.0, c2=0.0, d1=0.0, d2=0.0
    )


def mixed_nonexact_model_A2():
    return ManufacturedModel(
        beta1=0.0, beta2=0.4, beta3=-0.3,
        a1=1.0, a2=0.5, a3=0.0,
        b1=0.2, b2=1.1, b3=0.0,
        c1=0.8, c2=0.3, d1=-0.6, d2=0.4
    )


def fully_nonexact_model_A3():
    return ManufacturedModel(
        beta1=0.2, beta2=-0.1, beta3=0.35,
        a1=1.0, a2=0.2, a3=0.7,
        b1=-0.3, b2=1.1, b3=0.5,
        c1=0.6, c2=-0.2, d1=0.5, d2=0.7
    )
