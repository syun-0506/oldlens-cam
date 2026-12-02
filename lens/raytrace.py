#!/usr/bin/env python3
"""
実在レンズ設計の光線追跡 → PSF アトラス生成
設計: US Patent 2,673,491 (A. W. Tronnier / Voigtländer, 出願1951・特許1954) の実施例, ガウス型 F/2
  - 曲率半径・厚み・屈折率・アッベ数: 特許の数値例 (f=1 正規化) [特許]
  - R2=1.6966, d1=0.0752, n1=1.67125: 特許OCRが判読不能のため流通している転記値を採用し、
    「f=1 になること」で検算 (近軸 EFL=0.99999) [転記+計算で検証]
  - 各面の有効径: 特許に記載なし。流通しているレンズデータ(50mm換算)の値 [仮定]
  - 分散: nd と νd から Cauchy 2項式 n(λ)=A+B/λ² [近似]
出力: atlas PNG (RGB, 8bit, sqrt符号化) と meta JSON
"""
import numpy as np, json, sys
from PIL import Image
from scipy.ndimage import gaussian_filter

F = 50.0  # mm に換算
# (radius, thickness_after, nd_after, vd_after, clear_diameter_mm)   radius=0 → 絞り
PRES = [
 ( 0.58950, 0.07520, 1.67125, 47.1, 25.2),
 ( 1.69660, 0.00235, 1.0,     0.0,  25.2),
 ( 0.38554, 0.08053, 1.67125, 47.1, 23.0),
 ( 0.81537, 0.06550, 1.69842, 30.1, 23.0),
 ( 0.25502, 0.10931, 1.0,     0.0,  18.0),
 ( 0.0,     0.09481, 1.0,     0.0,  17.1),   # 絞り (F/2 開放)
 (-0.28992, 0.02362, 1.60266, 38.4, 17.0),
 ( 0.81537, 0.12134, 1.65953, 57.0, 20.0),
 (-0.40771, 0.00376, 1.0,     0.0,  20.0),
 ( 8.74182, 0.06443, 1.71740, 48.1, 20.0),
 (-0.79459, 0.0,     1.0,     0.0,  20.0),
]
SURF = [(r*F, t*F, n, v, d) for (r,t,n,v,d) in PRES]
LF, LC, LD = 0.4861, 0.6563, 0.5876
def n_at(nd, vd, lam):
    if vd == 0.0: return 1.0
    B = (nd-1.0)/vd / (1/LF**2 - 1/LC**2); A = nd - B/LD**2
    return A + B/lam**2

def trace(o, d, lam, stop_scale=1.0):
    """o,d: (N,3). returns o,d after last surface, alive mask, stop-plane xy"""
    o = o.copy(); d = d.copy(); alive = np.ones(len(o), bool); n1 = 1.0; z = 0.0; stop_xy = None
    for (R, t, nd, vd, D) in SURF:
        if R == 0.0:
            tt = (z - o[:,2]) / d[:,2]; p = o + d*tt[:,None]
            stop_xy = p[:,:2].copy()
            alive &= (p[:,0]**2 + p[:,1]**2) <= (D*stop_scale/2)**2
            o = p
        else:
            c = np.array([0,0,z+R]); oc = o - c
            b = np.einsum('ij,ij->i', oc, d); cc = np.einsum('ij,ij->i', oc, oc) - R*R
            disc = b*b - cc; ok = disc > 0; disc = np.where(ok, disc, 0)
            tt = -b - np.sign(R)*np.sqrt(disc); p = o + d*tt[:,None]
            alive &= ok & ((p[:,0]**2 + p[:,1]**2) <= (D/2)**2)
            nrm = (p - c)/R
            n2 = n_at(nd, vd, lam); eta = n1/n2
            cosi = -np.einsum('ij,ij->i', d, nrm)
            s2 = eta*eta*(1-cosi*cosi); tir = s2 > 1; alive &= ~tir
            cost = np.sqrt(np.clip(1-s2, 0, 1))
            d = eta*d + (eta*cosi - cost)[:,None]*nrm
            d /= np.linalg.norm(d, axis=1)[:,None]
            o = p; n1 = n2
        z += t
    return o, d, alive, stop_xy, z   # z = 最終面頂点位置

def bundle(theta, lam, n=640, seed=0, stop_scale=1.0):
    rng = np.random.default_rng(seed)
    R1 = SURF[0][4]/2*1.02
    g = (np.arange(n)+0.5)/n*2-1
    X, Y = np.meshgrid(g, g); X = X.ravel(); Y = Y.ravel()
    X = X + (rng.random(X.size)-0.5)*(2/n); Y = Y + (rng.random(Y.size)-0.5)*(2/n)
    m = X*X+Y*Y <= 1; X = X[m]*R1; Y = Y[m]*R1
    d0 = np.array([0, np.sin(theta), np.cos(theta)])
    p = np.stack([X, Y, np.zeros_like(X)], 1)
    o = p - d0*40.0
    d = np.tile(d0, (len(p),1))
    return trace(o, d, lam, stop_scale) + (len(p),)

if __name__ == '__main__':
    # --- 近軸量の確認 ---
    o,d,al,sx,zl,_ = bundle(0.0, 0.545, n=200)
    r = np.hypot(sx[:,0], sx[:,1]); par = al & (np.hypot(o[:,0],o[:,1])>0) & (r < 1.0)
    # 近軸焦点: 軸に近い光線が軸と交わる z
    tz = -o[par,1]/d[par,1]; tz = tz[np.isfinite(tz)]
    print('最終面から近軸焦点まで BFL ≈ %.3f mm (設計値 0.71434*50=35.717)' % np.nanmedian((o[par,2]+d[par,2]*tz)-zl))
