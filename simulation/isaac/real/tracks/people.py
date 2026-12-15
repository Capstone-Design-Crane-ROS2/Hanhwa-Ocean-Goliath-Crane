"""people.json: per global id height, clothing colours (sRGB), description, representative crop."""
from viz import *
from output import GID
DESC = {
 'A': ('participant', 'brown jacket with cream-white fleece yoke/collar (colour-block), dark grey trousers, white sneakers'),
 'B': ('participant', 'grey-green puffer jacket with white fleece collar, grey trousers'),
 'C': ('participant', 'black long coat, dark grey scarf over beige inner, black trousers, white sneakers'),
 'D': ('participant', 'black jacket, long cream-white scarf, white long skirt, black boots'),
 'E': ('participant', 'black hooded puffer with hood up, white wide trousers'),
 'F': ('participant', 'black sweatshirt/jacket, light-grey trousers'),
 'G': ('participant', 'black puffer jacket, dark brown-black trousers'),
 'H': ('participant', 'black padded jacket, black cap (from ~1:07), black trousers'),
 'I': ('participant', 'black hooded padded jacket with white trim/piping, hood up, dark jeans'),
 'J': ('participant', 'black long padded coat (knee length)'),
 'K': ('participant', 'light-blue puffer jacket, black trousers, white sneakers; often right in front of the rig'),
 'X1': ('bystander', 'white/light-grey hoodie, grey wide trousers; plays basketball in the far background (15-25 m)'),
 'X2': ('bystander', 'brown printed hoodie, blue jeans; plays basketball in the far background (15-25 m)'),
}
def main():
    dets = pickle.load(open(os.path.join(OUT, 'cache', 'dets.pkl'), 'rb'))
    TL = pickle.load(open(os.path.join(OUT, 'cache', 'tracklets.pkl'), 'rb'))
    lab = {int(k): v for k, v in json.load(open(os.path.join(OUT, 'cache', 'labels.json'))).items()}
    F = pickle.load(open(os.path.join(OUT, 'cache', 'final.pkl'), 'rb'))
    byk = {t['k']: t for t in TL}
    from tracklets import iou
    byf = {}
    for i, r in enumerate(dets): byf.setdefault((r['si'], r['fi']), []).append(i)
    for v in byf.values():
        for i in v: dets[i]['maxiou'] = max([iou(dets[i]['box'], dets[j]['box']) for j in v if j != i] + [0.0])
    out = {}
    for nm, gid in GID.items():
        PROTO = json.load(open(os.path.join(OUT, 'proto.json')))
        idx_all = [i for k, v in lab.items() if v == nm for i in byk[k]['clean']]
        idx = [i for k in PROTO[nm] for i in byk[k]['clean']]  # hand-verified tracklets only
        good = [i for i in idx if dets[i]['conf'] > 0.6 and dets[i]['box'][3] < 712 and dets[i]['box'][1] > 3 and dets[i]['maxiou'] < 0.05
                and dets[i]['box'][0] > 3 and dets[i]['box'][2] < 1277]
        col = {}
        for part in ('upper', 'lower', 'shoes', 'hair'):
            pool = good
            if part == 'hair':
                big = [i for i in good if dets[i]['box'][3] - dets[i]['box'][1] > 260]
                if len(big) >= 10: pool = big
            v = np.array([dets[i]['col'][part] for i in pool if np.isfinite(dets[i]['col'][part]).all() and dets[i]['npx'][part] >= 20])
            col[part] = [int(round(c)) for c in np.median(v, 0)] if len(v) else None
        # representative crop: largest clean box, standing
        REP = {'A': 174, 'B': 175, 'C': 173, 'D': 181, 'E': 180, 'F': 165, 'G': 128, 'H': 153, 'I': 163, 'J': 154, 'K': 183, 'X1': 3, 'X2': 182}
        rg = [i for i in good if i in set(byk[REP[nm]]['clean'])] or good
        best = max(rg, key=lambda i: (dets[i]['box'][3] - dets[i]['box'][1]) * dets[i]['conf']) if rg else idx[0]
        r = dets[best]; img = imread(frame_path(r['si'], r['fi']))
        x1, y1, x2, y2 = [int(v) for v in r['box']]; pw = int(0.1 * (x2 - x1)); ph = int(0.05 * (y2 - y1))
        c = img[max(y1 - ph, 0):min(y2 + ph, 720), max(x1 - pw, 0):min(x2 + pw, 1280)]
        cp = os.path.join(OUT, 'crops', f'{gid}.jpg'); imwrite(cp, c, 95)
        role, desc = DESC[nm]
        gain = 1.65  # camera images are under-exposed (white trousers read ~140); x1.65 maps clean whites to ~230
        corr = {k: ([int(min(255, round(c * gain))) for c in v] if v else None) for k, v in col.items()}
        out[gid] = dict(role=role, height_m=round(float(F[nm]['H']), 2),
                        colors_srgb={'upper_body': corr['upper'], 'lower_body': corr['lower'], 'shoes': corr['shoes'], 'hair': corr['hair']},
                        colors_srgb_raw_image={'upper_body': col['upper'], 'lower_body': col['lower'], 'shoes': col['shoes'], 'hair': col['hair']},
                        description=desc, crop=f'real/tracks/crops/{gid}.jpg', n_detections=len(idx_all), internal_label=nm)
        print(gid, out[gid]['height_m'], col, len(idx))
    json.dump(out, open(os.path.join(OUT, 'people.json'), 'w'), indent=1)
    # crop sheet
    tiles = []
    for gid in out:
        im = imread(os.path.join(OUT, 'crops', f'{gid}.jpg')); s = 200 / im.shape[0]; im = cv2.resize(im, (max(int(im.shape[1] * s), 1), 200))
        t = np.zeros((220, 120, 3), np.uint8); t[:200, :min(120, im.shape[1])] = im[:, :120]
        cv2.putText(t, gid, (2, 215), 0, 0.5, (0, 255, 255), 1); tiles.append(t)
    imwrite(os.path.join(OUT, 'check', 'people_crops.jpg'), np.hstack(tiles))
if __name__ == '__main__':
    main()
