import os, sys, numpy as np
sys.argv=['x','999']
src=open(os.path.join('tools','icp_pose.py'),encoding='utf-8').read().split("out = []")[0]
__file__=os.path.abspath('tools/icp_pose.py'); exec(src)
for t in (5.0, 15.0):
    ks=[k for k in range(len(fs)) if abs((ts[k]-t0)/1e9-t)<0.16]; P=np.concatenate([sel(world(k)) for k in ks])
    for y,dx,dy in [(-1.5,1.025,-2.89),(-0.09,1.065,-1.79),(-0.39,0.79,-2.04)]:
        # evaluate fixed (no iterations) and refined
        Q=P@Rz(np.radians(y)).T+[dx,dy,0]; dist,_=tree.query(Q,distance_upper_bound=0.3); inl0=np.isfinite(dist).mean()
        r=icp(P,np.radians(y),np.array([dx,dy]),it=40)
        print(f"t={t} init ({y},{dx},{dy}) fixed inlier {inl0:.3f} -> refined yaw {np.degrees(r[1]):.2f} ({r[2][0]:.3f},{r[2][1]:.3f}) inlier {r[3]:.3f}")
