import numpy as np
import pandas as pd
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
from scipy import sparse
from scipy.sparse.linalg import spsolve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---- Axis labels (with units) ----
S1_LABEL = r'$s_1\;[-]$'
S2_LABEL = r'$s_2\;[-]$'
T_LABEL = r'$T\;[-]$'

# ---- Publication fonts (Benchmark A figures) ----
plt.rcParams.update({
    "font.size": 20,          # base
    "axes.labelsize": 24,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
    "legend.fontsize": 18,
    "figure.titlesize": 24,
})


def make_simplex_grid(n: int = 61):
    x = np.linspace(0.0, 1.0, n)
    y = np.linspace(0.0, 1.0, n)
    s1, s2 = np.meshgrid(x, y, indexing='ij')
    mask = (s1 >= 0.0) & (s2 >= 0.0) & (s1 + s2 <= 1.0 + 1e-14)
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
    s_dependent_lam: bool = True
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
        if not self.s_dependent_lam:
            return self.ell1*np.ones_like(s1), self.ell2*np.ones_like(s1), self.ell3*np.ones_like(s1)
        s3 = simplex_phase3(s1, s2)
        return (self.ell1*np.clip(s1,0,None)**self.n1,
                self.ell2*np.clip(s2,0,None)**self.n2,
                self.ell3*np.clip(s3,0,None)**self.n3)

    def lam(self, s1, s2, T):
        l1,l2,l3 = self.lam0(s1,s2)
        dT = T - self.T0
        return l1*np.exp(self.beta1*dT), l2*np.exp(self.beta2*dT), l3*np.exp(self.beta3*dT)

    def dpc_ds(self, s1, s2, T):
        dT = T - self.T0
        dpc1_ds1 = self.a1 + self.a3*s2 + dT*(2*self.c1*s1 + self.c2*s2)
        dpc1_ds2 = self.a2 + self.a3*s1 + dT*(self.c2*s1)
        dpc2_ds1 = self.b1 + self.b3*s2 + dT*(self.d2*s2)
        dpc2_ds2 = self.b2 + self.b3*s1 + dT*(2*self.d1*s2 + self.d2*s1)
        z = np.zeros_like(s1)
        return (dpc1_ds1,dpc1_ds2),(dpc2_ds1,dpc2_ds2),(z,z)

    def dpc_dT(self, s1, s2):
        return self.c1*s1**2 + self.c2*s1*s2, self.d1*s2**2 + self.d2*s1*s2, np.zeros_like(s1)


def compute_A_B(model, s1, s2, T):
    l1,l2,l3 = model.lam(s1,s2,T)
    Lam = l1+l2+l3 + 1e-30
    (p11,p12),(p21,p22),(p31,p32) = model.dpc_ds(s1,s2,T)
    pt1,pt2,pt3 = model.dpc_dT(s1,s2)
    A1 = (l1*p11 + l2*p21 + l3*p31)/Lam
    A2 = (l1*p12 + l2*p22 + l3*p32)/Lam
    B = (l1*pt1 + l2*pt2 + l3*pt3)/Lam
    return A1,A2,B


def masked_cdiff(F,h,axis,mask):
    out = np.full_like(F,np.nan,dtype=float)
    if axis==0:
        valid = mask[1:-1,:] & mask[2:,:] & mask[:-2,:]
        tmp = (F[2:,:]-F[:-2,:])/(2*h)
        out[1:-1,:][valid] = tmp[valid]
    else:
        valid = mask[:,1:-1] & mask[:,2:] & mask[:,:-2]
        tmp = (F[:,2:]-F[:,:-2])/(2*h)
        out[:,1:-1][valid] = tmp[valid]
    return out


def compute_local_defects(A1, A2, B, s1, s2, mask, T_values):
    h = s1[1,0] - s1[0,0]
    nT = len(T_values)

    # ---- s-derivatives (per T-slice) ----
    dA1_ds2 = np.full_like(A1, np.nan, dtype=float)
    dA2_ds1 = np.full_like(A2, np.nan, dtype=float)
    dB_ds1  = np.full_like(B,  np.nan, dtype=float)
    dB_ds2  = np.full_like(B,  np.nan, dtype=float)

    for k in range(nT):
        dA1_ds2[:, :, k] = masked_cdiff(A1[:, :, k], h, 1, mask)
        dA2_ds1[:, :, k] = masked_cdiff(A2[:, :, k], h, 0, mask)
        dB_ds1[:, :, k]  = masked_cdiff(B[:, :, k],  h, 0, mask)
        dB_ds2[:, :, k]  = masked_cdiff(B[:, :, k],  h, 1, mask)

    # ---- T-derivatives (need at least 2 temperatures) ----
    dA1_dT = np.full_like(A1, np.nan, dtype=float)
    dA2_dT = np.full_like(A2, np.nan, dtype=float)

    if nT >= 2:
        dT = T_values[1] - T_values[0]

        # forward difference at k=0
        dA1_dT[:, :, 0] = (A1[:, :, 1] - A1[:, :, 0]) / dT
        dA2_dT[:, :, 0] = (A2[:, :, 1] - A2[:, :, 0]) / dT

        # central differences in the interior
        for k in range(1, nT - 1):
            dA1_dT[:, :, k] = (A1[:, :, k+1] - A1[:, :, k-1]) / (2*dT)
            dA2_dT[:, :, k] = (A2[:, :, k+1] - A2[:, :, k-1]) / (2*dT)

        # backward difference at k=nT-1
        dA1_dT[:, :, -1] = (A1[:, :, -1] - A1[:, :, -2]) / dT
        dA2_dT[:, :, -1] = (A2[:, :, -1] - A2[:, :, -2]) / dT

    # ---- defects ----
    Dss = np.abs(dA1_ds2 - dA2_ds1)
    DsT = np.maximum(np.abs(dA1_dT - dB_ds1), np.abs(dA2_dT - dB_ds2))

    # mask outside simplex
    for k in range(nT):
        Dss[:, :, k][~mask] = np.nan
        DsT[:, :, k][~mask] = np.nan

    return Dss, DsT


def line_integral_omega(model,path,n_sub=200):
    total = 0.0
    for p0,p1 in zip(path[:-1],path[1:]):
        for q in np.linspace(0.0,1.0,n_sub,endpoint=False):
            x0 = (1-q)*p0 + q*p1
            x1 = (1-(q+1/n_sub))*p0 + (q+1/n_sub)*p1
            xm = 0.5*(x0+x1)
            A1,A2,B = compute_A_B(model, np.array([[xm[0]]]), np.array([[xm[1]]]), np.array([[xm[2]]]))
            dx = x1-x0
            total += A1[0,0]*dx[0] + A2[0,0]*dx[1] + B[0,0]*dx[2]
    return total


def example_two_paths_same_endpoints():
    P0 = np.array([0.20,0.20,1.00])
    P1 = np.array([0.50,0.25,1.20])
    return np.array([P0,[0.50,0.25,1.00],P1]), np.array([P0,[0.20,0.20,1.20],P1])


def build_projection_system(A1,A2,s1,s2,mask):
    h = s1[1,0]-s1[0,0]
    idx = -np.ones(mask.shape,dtype=int)
    pts = np.argwhere(mask)
    for k,(i,j) in enumerate(pts): idx[i,j]=k
    n=len(pts)
    rows=[]; cols=[]; data=[]; rhs=[]; row=0
    for i,j in pts:
        ii=idx[i,j]
        if i+1<mask.shape[0] and mask[i+1,j]:
            jj=idx[i+1,j]
            rows += [row,row]; cols += [ii,jj]; data += [-1/h,1/h]; rhs += [A1[i,j]]; row += 1
        if j+1<mask.shape[1] and mask[i,j+1]:
            jj=idx[i,j+1]
            rows += [row,row]; cols += [ii,jj]; data += [-1/h,1/h]; rhs += [A2[i,j]]; row += 1
    M = sparse.coo_matrix((data,(rows,cols)),shape=(row,n)).tocsr()
    b = np.array(rhs)
    gauge = sparse.csr_matrix(np.ones((1,n))/n)
    M_aug = sparse.vstack([M,gauge])
    b_aug = np.concatenate([b,[0.0]])
    phi = spsolve((M_aug.T@M_aug).tocsr(), M_aug.T@b_aug)
    Phi = np.full(mask.shape,np.nan)
    for k,(i,j) in enumerate(pts): Phi[i,j]=phi[k]
    return Phi


def compute_projection_residual(Phi,A1,A2,s1,s2,mask):
    h = s1[1,0]-s1[0,0]
    d1 = masked_cdiff(Phi,h,0,mask)
    d2 = masked_cdiff(Phi,h,1,mask)
    return A1-d1, A2-d2


def save_map(F, s1, s2, mask, stem,
             xlabel=S1_LABEL, ylabel=S2_LABEL,
             cbarlabel=r'',
             vmin=None, vmax=None):
    Fplot = np.array(F, copy=True)
    Fplot[~mask] = np.nan

    # ---- robust color scaling ----
    finite = Fplot[np.isfinite(Fplot)]
    if finite.size == 0:
        data_max = 0.0
    else:
        data_max = float(np.nanmax(finite))

    if vmin is None:
        vmin = 0.0
    if vmax is None:
        # if identically ~0, force a tiny scale so the colorbar is not [0,1]
        vmax = data_max if data_max > 0 else 1e-14

    plt.figure(figsize=(7, 6))
    im = plt.pcolormesh(s1, s2, Fplot, shading='auto', vmin=vmin, vmax=vmax)

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    cbar = plt.colorbar(im)
    if cbarlabel:
        cbar.set_label(cbarlabel)

    plt.tight_layout()
    plt.savefig(str(stem) + '.png', dpi=300)
    plt.savefig(str(stem) + '.pdf')
    plt.close()


def save_lines(x, series, labels, ylabel, stem, xlabel=T_LABEL):
    plt.figure(figsize=(8, 5))

    for y, lbl in zip(series, labels):
        plt.plot(x, y, label=lbl, linewidth=2)

    plt.xlabel(xlabel, fontsize=24)
    plt.ylabel(ylabel, fontsize=24)

    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)

    plt.legend(fontsize=18, frameon=False)
    plt.tight_layout()

    plt.savefig(str(stem) + '.png', dpi=300)
    plt.savefig(str(stem) + '.pdf')
    plt.close()


def safe_stats(arr):
    vals = arr[np.isfinite(arr)]
    if vals.size==0:
        return np.nan, np.nan
    return float(np.max(vals)), float(np.sqrt(np.mean(vals**2)))


def run_benchmark_A(output_root='outputs'):
    out = Path(output_root); out.mkdir(exist_ok=True, parents=True)
    s1,s2,mask = make_simplex_grid(201)
    T_values = np.linspace(0.8,1.2,21)
    cases = [
        ('A1_exact', ManufacturedModel(s_dependent_lam=False, ell1=1.0, ell2=1.2, ell3=0.8, beta1=0.0, beta2=0.0, beta3=0.0, a1=1.0, a2=0.4, a3=0.0, b1=-0.2, b2=0.8, b3=0.0, c1=0.0, c2=0.0, d1=0.0, d2=0.0)),
        ('A2_mixed_nonexact', ManufacturedModel(s_dependent_lam=False, ell1=1.0, ell2=1.2, ell3=0.8, beta1=0.0, beta2=0.8, beta3=-0.6, a1=1.0, a2=0.4, a3=0.0, b1=-0.2, b2=0.8, b3=0.0, c1=0.0, c2=0.0, d1=0.0, d2=0.0)),
        ('A3_fully_nonexact', ManufacturedModel(s_dependent_lam=True, ell1=1.0, ell2=1.3, ell3=1.1, n1=2.0, n2=2.0, n3=2.0, beta1=0.0, beta2=0.5, beta3=-0.4, a1=1.0, a2=0.5, a3=0.7, b1=0.2, b2=1.1, b3=-0.5, c1=0.8, c2=0.3, d1=-0.6, d2=0.4))
    ]
    summary=[]
    for cname, model in cases:
        cdir = out/cname; cdir.mkdir(exist_ok=True)
        A1=np.zeros((s1.shape[0],s1.shape[1],len(T_values)))
        A2=np.zeros_like(A1); B=np.zeros_like(A1)
        for k,Tv in enumerate(T_values):
            T=np.full_like(s1,Tv)
            A1[:,:,k],A2[:,:,k],B[:,:,k]=compute_A_B(model,s1,s2,T)
            A1[:,:,k][~mask]=np.nan; A2[:,:,k][~mask]=np.nan; B[:,:,k][~mask]=np.nan
        Dss,DsT=compute_local_defects(A1,A2,B,s1,s2,mask,T_values)
        path1,path2=example_two_paths_same_endpoints()
        I1=line_integral_omega(model,path1); I2=line_integral_omega(model,path2); delta=abs(I1-I2)
        pd.DataFrame({'path':['gamma1','gamma2','difference'],'integral':[I1,I2,delta]}).to_csv(cdir/f'{cname}_path_integrals.csv',index=False)
        rows=[]
        for k,Tv in enumerate(T_values):
            Phi=build_projection_system(A1[:,:,k],A2[:,:,k],s1,s2,mask)
            R1,R2=compute_projection_residual(Phi,A1[:,:,k],A2[:,:,k],s1,s2,mask)
            valid=np.isfinite(R1)&np.isfinite(R2)&mask
            Dproj=float(np.sqrt(np.mean(R1[valid]**2+R2[valid]**2))) if np.any(valid) else np.nan
            maxDss,l2Dss=safe_stats(Dss[:,:,k]); maxDsT,l2DsT=safe_stats(DsT[:,:,k])
            rows.append({'T':Tv,'max_Dss':maxDss,'max_DsT':maxDsT,'l2_Dss':l2Dss,'l2_DsT':l2DsT,'Dproj':Dproj,'L2_DsT':l2DsT})
        mdf=pd.DataFrame(rows)
        mdf.to_csv(cdir/f'{cname}_metrics_vs_T.csv',index=False)
        kmid=len(T_values)//2; Tmid=T_values[kmid]
        save_map(Dss[:,:,kmid], s1, s2, mask,
            stem=cdir/f'{cname}_Dss_Tmid',
            cbarlabel=r'$\mathcal{D}_{ss}\;[-]$')
        save_map(DsT[:,:,kmid], s1, s2, mask,
            stem=cdir/f'{cname}_DsT_Tmid',
            cbarlabel=r'$\mathcal{D}_{sT}\;[-]$')
        save_lines(
            T_values,
            [mdf['max_Dss'].values, mdf['max_DsT'].values],
            [r'max $\mathcal{D}_{ss}$', r'max $\mathcal{D}_{sT}$'],
            ylabel=r'defect $[-]$',
            stem=cdir/f'{cname}_max_defects_vs_T')
        save_lines(
            T_values,
            [mdf['Dproj'].values, mdf['L2_DsT'].values],
            [r'$D_{\mathrm{proj}}$', r'$\mathrm{RMS}(\mathcal{D}_{sT})$'],
            ylabel=r'defect $[-]$',
            stem=cdir/f'{cname}_Dproj_vs_T')
        summary.append({
            'case': cname,
            'path_integral_defect': delta,
            'max_Dss_over_T': mdf['max_Dss'].max(skipna=True),
            'max_DsT_over_T': mdf['max_DsT'].max(skipna=True),
            'max_Dproj_over_T': mdf['Dproj'].max(skipna=True),
            'max_L2_DsT_over_T': mdf['L2_DsT'].max(skipna=True),})
    pd.DataFrame(summary).to_csv(out/'benchmark_A_summary.csv',index=False)

if __name__=='__main__':
    run_benchmark_A()
