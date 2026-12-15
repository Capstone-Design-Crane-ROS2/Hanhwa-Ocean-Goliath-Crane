"""Per-detection appearance features: ImageNet-cls embedding + body-stripe Lab colours."""
from viz import *
import torch, time
from ultralytics import YOLO
from concurrent.futures import ThreadPoolExecutor

def stripes(img, box, n=8):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    h, w = img.shape[:2]
    x1, x2 = max(x1, 0), min(x2, w); y1, y2 = max(y1, 0), min(y2, h)
    bw = x2 - x1
    c = img[y1:y2, x1 + int(0.25 * bw):x2 - int(0.25 * bw)]
    if c.shape[0] < n or c.shape[1] < 2: return np.full(n * 6, np.nan, np.float32)
    lab = cv2.cvtColor(c, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = []
    for k in range(n):
        s = lab[int(k * c.shape[0] / n):int((k + 1) * c.shape[0] / n)].reshape(-1, 3)
        out += list(np.median(s, 0)) + list(s.std(0))
    return np.array(out, np.float32)

def main():
    dets = pickle.load(open(os.path.join(OUT, 'cache', 'dets.pkl'), 'rb'))
    model = YOLO(os.path.join(OUT, 'models', 'yolo26s-cls.pt'))
    byf = {}
    for i, r in enumerate(dets): byf.setdefault((r['si'], r['fi']), []).append(i)
    keys = sorted(byf); frame_path(0, 0)
    E = np.zeros((len(dets), 0), np.float32); emb = None
    ST = np.zeros((len(dets), 48), np.float32)
    t0 = time.time()
    def load(k): return k, imread(frame_path(*k))
    with ThreadPoolExecutor(6) as ex:
        for n, (k, img) in enumerate(ex.map(load, keys)):
            crops = []
            for i in byf[k]:
                r = dets[i]
                ST[i] = stripes(img, r['box'])
                x1, y1, x2, y2 = [int(round(v)) for v in r['box']]
                c = img[max(y1, 0):max(y2, y1 + 2), max(x1, 0):max(x2, x1 + 2)]
                c = cv2.resize(c, (96, 192)); crops.append(c)
            with torch.no_grad():
                f = model.embed(crops, imgsz=192, verbose=False, half=True)
            f = torch.stack(f).float().cpu().numpy()
            if emb is None: emb = np.zeros((len(dets), f.shape[1]), np.float16)
            emb[byf[k]] = f
            if n % 1000 == 0: print(n, time.time() - t0, flush=True)
    np.save(os.path.join(OUT, 'cache', 'emb.npy'), emb); np.save(os.path.join(OUT, 'cache', 'stripes.npy'), ST)
    print('done', emb.shape, time.time() - t0)

if __name__ == '__main__':
    main()
