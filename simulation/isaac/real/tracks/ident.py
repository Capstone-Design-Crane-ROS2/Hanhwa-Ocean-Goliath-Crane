"""Identity classification of camera tracklets: LDA on (cls embedding + stripe colours + hists), trained on hand-picked prototype tracklets."""
from common import *
import pickle
PROTO = json.load(open(os.path.join(OUT, 'proto.json')))

def feats(dets):
    E = np.load(os.path.join(OUT, 'cache', 'emb.npy')).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-6
    ST = np.load(os.path.join(OUT, 'cache', 'stripes.npy'))
    ST = np.nan_to_num(ST, nan=0.0)
    HU = np.array([r['hist_u'] if r['hist_u'] is not None else np.zeros(100, np.float32) for r in dets])
    HL = np.array([r['hist_l'] if r['hist_l'] is not None else np.zeros(100, np.float32) for r in dets])
    X = np.hstack([E * 3.0, ST / 40.0, np.sqrt(HU), np.sqrt(HL)])
    return X

def lda_fit(X, y, ncls, reg=0.3):
    mu = np.array([X[y == c].mean(0) for c in range(ncls)])
    Xc = X - mu[y]
    Sw = Xc.T @ Xc / len(X)
    Sw = (1 - reg) * Sw + reg * np.eye(len(Sw)) * np.trace(Sw) / len(Sw)
    m = X.mean(0); Sb = (mu - m).T @ (mu - m) / ncls
    from scipy.linalg import eigh
    w, V = eigh(Sb, Sw)
    V = V[:, ::-1][:, :ncls - 1]
    Z = X @ V; zmu = np.array([Z[y == c].mean(0) for c in range(ncls)])
    zs = np.sqrt(((Z - zmu[y]) ** 2).mean(0))
    return V, zmu, zs

def lda_logp(X, model):
    V, zmu, zs = model
    Z = X @ V
    d2 = (((Z[:, None, :] - zmu[None]) / zs) ** 2).sum(-1)
    lp = -0.5 * d2
    lp -= lp.max(1, keepdims=True)
    return lp - np.log(np.exp(lp).sum(1, keepdims=True)), d2

def main():
    dets = pickle.load(open(os.path.join(OUT, 'cache', 'dets.pkl'), 'rb'))
    TL = pickle.load(open(os.path.join(OUT, 'cache', 'tracklets.pkl'), 'rb'))
    byk = {t['k']: t for t in TL}
    X = feats(dets)
    names = list(PROTO.keys())
    def train(excl=None):
        idx = []; y = []
        for c, nm in enumerate(names):
            for k in PROTO[nm]:
                if k == excl: continue
                cl = byk[k]['clean']
                idx += cl; y += [c] * len(cl)
        return lda_fit(X[idx], np.array(y), len(names))
    # leave-one-tracklet-out
    ok = tot = 0
    for c, nm in enumerate(names):
        for k in PROTO[nm]:
            if len(PROTO[nm]) < 2: continue
            mdl = train(excl=k)
            lp, _ = lda_logp(X[byk[k]['clean']], mdl)
            pred = int(np.argmax(lp.sum(0))); acc_det = np.mean(np.argmax(lp, 1) == c)
            ok += pred == c; tot += 1
            print(f'LOO {nm:6s} tl {k:4d} pred {names[pred]:6s} det-acc {acc_det:.2f}')
    print('LOO tracklet acc', ok, '/', tot)
    mdl = train()
    res = {}
    for t in TL:
        idx = t['clean'] if len(t['clean']) >= 3 else t['dets']
        lp, d2 = lda_logp(X[idx], mdl)
        s = lp.mean(0)
        res[t['k']] = dict(score=s, n=len(idx), dmin=float(np.median(d2.min(1))))
    pickle.dump(dict(names=names, res=res, model=mdl), open(os.path.join(OUT, 'cache', 'ident.pkl'), 'wb'))

if __name__ == '__main__':
    main()
