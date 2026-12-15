import numpy as np
from vcommon import *
z=np.load("static_counts.npz"); d=dict(zip(z["keys"].tolist(), z["counts"].tolist())); nw=int(z["nwin"])
for p in [(5.3,-0.2,1.0),(5.2,2.9,1.0),(5.3,-0.2,0.5),(4.3,0,1.0),(7.3,-3.4,1.0)]:
    k=vox_keys(np.array([p]),0.3)[0]; print(p, d.get(int(k),0)/nw)
c=z["counts"]/nw
print("hist of window fraction", np.histogram(c,[0,.05,.1,.2,.25,.3,.4,.5,.6,.7,.8,.9,1.01])[0])
