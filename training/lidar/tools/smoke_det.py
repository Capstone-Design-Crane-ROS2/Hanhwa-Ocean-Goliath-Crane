import glob, os, time, numpy as np, torch
import sys; sys.path.insert(0, '.')
import det_lib as D, lcommon as L
fs=sorted(glob.glob('data/prep/real/train/*.npz'))[:4]
rng=np.random.default_rng(0)
batch=[]
for f in fs:
    pts,b,c,ig=D.load_frame(f); pts,b,ig=D.augment(pts,b,ig,rng); t=D.targets(b,c,ig); batch.append((pts,t))
    print(os.path.basename(f)[:40], len(pts), 'boxes',len(b),'ign',len(ig),'hm max',t[0].max(), 'pos', int((t[0]==1).sum()), 'mask0', int((t[1]==0).sum()))
m=D.Det(); x=D.rasterize([p for p,_ in batch],'cpu'); print('x',x.shape, float(x.max()))
t0=time.time(); out=m(x); print('fwd',out[0].shape,out[1].shape, round(time.time()-t0,2),'s')
T=[torch.stack([torch.from_numpy(t[k]) for _,t in batch]) for k in range(5)]
loss=D.loss_fn(out,*T); loss.backward(); print('loss',float(loss))
d=D.decode(out,0.0,10); print('dec',d[0][:2].round(2))
pts,b,c,ig=D.load_frame(fs[0]); print('gt boxes', np.round(b[:3],2), c[:3])
print('iou self', D.iou3d(b[0],b[0]))
print('params',sum(p.numel() for p in m.parameters())/1e6,'M')
