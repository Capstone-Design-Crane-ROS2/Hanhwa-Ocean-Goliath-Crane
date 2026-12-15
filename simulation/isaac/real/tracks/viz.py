from common import *
import cv2, pickle
def imread(p): return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
def imwrite(p, im, q=88): cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tofile(p)
SC = scenarios()
_frame_index = None
def frame_path(si, fi):
    global _frame_index
    if _frame_index is None:
        _frame_index = {}
        for s, (d, b, p) in enumerate(SC):
            _frame_index[s] = [os.path.join(p, r['file'].replace('/', os.sep)) for r in read_csv(os.path.join(p, 'timestamps_color.csv'))]
    return _frame_index[si][fi]
def colour(i):
    rng = np.random.RandomState(i * 7 + 3)
    c = rng.randint(60, 255, 3); return tuple(int(v) for v in c)
def bev_canvas(xr=(-3, 25), yr=(-14, 14), s=30):
    Wd = int((yr[1] - yr[0]) * s); Hd = int((xr[1] - xr[0]) * s)
    B = np.zeros((Hd, Wd, 3), np.uint8) + 20
    f = lambda x, y: (int((yr[1] - y) * s), int((xr[1] - x) * s))
    for r in (5, 10, 15, 20): cv2.circle(B, f(0, 0), int(r * s), (60, 60, 60), 1)
    for u in (0, 1280):
        g = pixel_to_ground(u, 0); cv2.line(B, f(0, 0), f(g[0], g[1]), (0, 120, 120), 1)
    g1 = pixel_to_ground(0, 719); g2 = pixel_to_ground(1279, 719); cv2.line(B, f(g1[0], g1[1]), f(g2[0], g2[1]), (0, 120, 120), 1)
    return B, f
