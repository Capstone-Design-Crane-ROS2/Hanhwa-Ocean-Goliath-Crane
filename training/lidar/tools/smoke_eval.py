import sys, json; sys.path.insert(0, '.')
import torch, eval_all as E, det_lib as D, train_cls as A
import lcommon as L
cm = A.PointNet().eval(); dm = D.Det().eval()
E.P = L.ROOT / 'data' / 'prep'
rows, frames, dets, gts = E.run(['real/holdout'], cm, dm, 'cpu')
r = E.summarize(rows, frames, dets, gts)
print(json.dumps(r['all'], ensure_ascii=False)); print(list(r.keys()))
