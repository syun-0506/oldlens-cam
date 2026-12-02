#!/usr/bin/env python3
import numpy as np, json
from PIL import Image
from scipy.ndimage import gaussian_filter
import raytrace as rt

F = rt.F; NH = 7; NZ = 10; ZMAX = 5.0; T = 64; HMAX = 21.63
WL = {'r': [0.590, 0.620, 0.650], 'g': [0.520, 0.545, 0.570], 'b': [0.440, 0.465, 0.490]}   # [仮定] 各色の代表波長
dz_levels = np.array([np.sign(j)*ZMAX*(abs(j)/NZ)**2 for j in range(-NZ, NZ+1)])

# --- 1) 軸上・緑・開放で RMS スポット最小の面をピント面(Δz=0)にする ---
o,d,al,sx,zl,ntot = rt.bundle(0.0, 0.545, n=500)
o=o[al]; d=d[al]
def rms_at(z):
    t=(z-o[:,2])/d[:,2]; p=o+d*t[:,None]; return np.sqrt(np.mean(p[:,0]**2+p[:,1]**2))
zs=np.linspace(zl+35.0, zl+36.2, 481); r=[rms_at(z) for z in zs]; z0=zs[int(np.argmin(r))]
t0=(0-0); n_axis=al.sum()
# 入射瞳径: 軸上で通過した光線の、第1面頂点平面での最大半径
ep_r = np.sqrt(((o-d*((o[:,2]-0)/d[:,2])[:,None])[:,:2]**2).sum(1)).max() if False else None
print('ピント面: 最終面から %.3f mm, 軸上RMSスポット半径 %.1f µm' % (z0-zl, min(r)*1000))

# --- 2) 像高ごとに追跡 ---
fields = [HMAX*i/(NH-1) for i in range(NH)]
store = {}; RI = []; chief = []
for i,h in enumerate(fields):
    th = np.arctan(h/F)
    # 主光線(緑中心波長): 絞り中心に最も近い光線
    o,d,al,sx,zl,ntot = rt.bundle(th, 0.545, n=640, seed=i)
    rr = np.hypot(sx[:,0], sx[:,1]); rr[~al] = 1e9; k = int(np.argmin(rr))
    chief.append((o[k].copy(), d[k].copy()))
    RI.append(al.sum())
    for c in 'rgb':
        for lam in WL[c]:
            o2,d2,al2,_,_,_ = rt.bundle(th, lam, n=640, seed=100+i)
            store[(i,c,lam)] = (o2[al2], d2[al2])
    print('像高 %.2f mm (%.1f°): 通過 %d 本' % (h, np.degrees(th), al.sum()))
RI = np.array(RI, float); RI = RI/RI[0] * np.cos(np.arctan(np.array(fields)/F))**4
print('相対照度 RI(像高):', np.round(RI,3))

def spot(i, c, z):
    pts=[]
    co,cd = chief[i]; tc=(z-co[2])/cd[2]; cxy=(co+cd*tc)[:2]
    for lam in WL[c]:
        o2,d2 = store[(i,c,lam)]; t=(z-o2[:,2])/d2[:,2]; p=(o2+d2*t[:,None])[:,:2]-cxy
        pts.append(p)
    p=np.concatenate(pts); p[:,1] = -p[:,1]      # 像は倒立: -y が像の外向き → +y=外向き に揃える
    return p

# --- 3) タイルの視野(半幅) E(Δz)=E0+KE|Δz| を全スポットを覆うように決める ---
ext = np.zeros((NH, len(dz_levels)))
for i in range(NH):
    for j,dz in enumerate(dz_levels):
        m=0
        for c in 'rgb':
            p=spot(i,c,z0+dz); m=max(m, np.percentile(np.abs(p).max(1), 99.7))
        ext[i,j]=m
KE = 0.5/2.0*1.12
E0 = float(np.max(ext - KE*np.abs(dz_levels)[None,:]))*1.08
print('各Δzでの最大広がり(mm):', np.round(ext.max(0),3)); print('E0=%.4f mm, KE=%.4f' % (E0, KE))

# --- 4) タイル化 ---
atlas = np.zeros((NH*T, len(dz_levels)*T, 3), np.float64); gain = np.zeros((NH, len(dz_levels)))
lost = 0; tot = 0
for i in range(NH):
    for j,dz in enumerate(dz_levels):
        E = E0 + KE*abs(dz); tile = np.zeros((T,T,3))
        for ci,c in enumerate('rgb'):
            p = spot(i,c,z0+dz)
            u = (p[:,0]/(2*E)+0.5)*T - 0.5; v = (p[:,1]/(2*E)+0.5)*T - 0.5
            ok = (u>=0)&(u<T-1)&(v>=0)&(v<T-1); lost += (~ok).sum(); tot += len(u)
            u=u[ok]; v=v[ok]; iu=np.floor(u).astype(int); iv=np.floor(v).astype(int); fu=u-iu; fv=v-iv
            hst = np.zeros((T,T))
            np.add.at(hst,(iv,iu),(1-fu)*(1-fv)); np.add.at(hst,(iv,iu+1),fu*(1-fv))
            np.add.at(hst,(iv+1,iu),(1-fu)*fv);   np.add.at(hst,(iv+1,iu+1),fu*fv)
            hst = gaussian_filter(hst, 0.6)
            tile[:,:,ci] = hst/len(p)            # 和=通過光線に対する割合(≒1)
        g = tile.max(); gain[i,j] = g
        atlas[i*T:(i+1)*T, j*T:(j+1)*T, :] = np.sqrt(tile/g)
print('タイル外に落ちた光線: %.2f%%' % (100*lost/tot))
Image.fromarray((np.clip(atlas,0,1)*255+0.5).astype(np.uint8)).save('atlas_tronnier.png', optimize=True)
meta = dict(name='tronnier', NH=NH, NZ=NZ, ZMAX=ZMAX, T=T, HMAX=HMAX, E0=E0, KE=KE, gain=gain.ravel().tolist(), RI=RI.tolist(), sensor_long_mm=36.0)
json.dump(meta, open('atlas_tronnier.json','w'))

# --- 5) 比較用の理想レンズ: 収差・口径食なしの一様な円 (F/2) ---
ideal = np.zeros_like(atlas); gi = np.zeros_like(gain)
yy,xx = np.mgrid[0:T,0:T]
for i in range(NH):
    for j,dz in enumerate(dz_levels):
        E = E0 + KE*abs(dz); rad = max(abs(dz)/4.0, 0.004)            # 半径 = |Δz|/(2N), N=2
        rpx = np.hypot(xx-(T-1)/2, yy-(T-1)/2)*(2*E/T)
        tile = np.clip((rad - rpx)/(2*E/T) + 0.5, 0, 1); tile = tile/tile.sum(); g = tile.max(); gi[i,j]=g
        ideal[i*T:(i+1)*T, j*T:(j+1)*T, :] = np.sqrt(tile/g)[:,:,None]
Image.fromarray((ideal*255+0.5).astype(np.uint8)).save('atlas_ideal.png', optimize=True)
json.dump(dict(name='ideal', NH=NH, NZ=NZ, ZMAX=ZMAX, T=T, HMAX=HMAX, E0=E0, KE=KE, gain=gi.ravel().tolist(), RI=[1.0]*NH, sensor_long_mm=36.0), open('atlas_ideal.json','w'))
import os; print('atlas bytes', os.path.getsize('atlas_tronnier.png'), os.path.getsize('atlas_ideal.png'))
# 目視用: ガンマを持ち上げた拡大図
a = Image.open('atlas_tronnier.png'); a.resize((a.width, a.height)).save('atlas_view.png')
