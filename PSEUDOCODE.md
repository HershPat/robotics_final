```text
learning where to grasp: one shot visual correspondence
pseudocode, ece 472 final project
roshana + harini

# goal: click grasp pt on ref obj -> find matching pt on diff obj of same cat
# method 1 = sift + ransac, method 2 = dino only, method 3 = dino + sam

========================================================
0. setup
========================================================

import torch, torchvision, cv2, numpy, matplotlib, pandas, PIL, time

load dinov2 from torch hub (vitb14, patch size = 14)
load sam checkpoint (vit_h if colab gpu can handle it, else vit_b)
set both models to eval mode, move to gpu

# params we sweep later
IMG_SIZE    = 448      # multiple of 14 -> 32x32 patch grid
NBR_RADIUS  = 1        # patches around ref pt to avg (1 = 3x3)
SIFT_RATIO  = 0.75     # ratio test thresh
RANSAC_THR  = 5.0      # inlier thresh in px
PCK_ALPHA   = 0.1      # correct if within 10% of obj diag

========================================================
1. dataset prep (shared)
========================================================

func load_dataset(root, categories):
    data = {}
    for each cat in categories:            # ~3 cats, ex mug, scissors, tool
        imgs = load all rgb imgs for cat   # rgb only, no depth
        kps  = load gt grasp kp for each img
        data[cat] = list of (img, kp, obj_id, bbox)
    return data

func split_data(data):
    for each cat:
        pick 1 or 2 imgs as ref imgs
        rest -> dev set and test set (~50/50)
        # dev = tuning, test = final numbers
    return ref_set, dev_set, test_set

func make_pairs(ref_set, eval_set):
    pairs = []
    for each cat:
        for each ref in ref_set[cat]:
            for each tgt in eval_set[cat]:
                if ref.obj_id != tgt.obj_id:   # diff physical obj only
                    pairs.append((ref, tgt))
    return pairs

# tgt gt kp only used in eval, never in predict funcs

========================================================
2. preprocessing
========================================================

func preprocess(img, size):
    orig_h, orig_w = img.shape
    img_rs = resize img to (size, size)
    img_t  = to tensor, normalize w imagenet mean/std   # what dino expects
    scale  = (size / orig_w, size / orig_h)             # to map pts back later
    return img_t, scale

func scale_pt(pt, scale):           # orig -> resized
    return (pt.x * scale.x, pt.y * scale.y)

func unscale_pt(pt, scale):         # resized -> orig
    return (pt.x / scale.x, pt.y / scale.y)

========================================================
3. SAM segmentation (harini)
========================================================

func get_mask(img, prompt):
    set sam image = img
    masks, scores = sam.predict(prompt)
    mask = masks[argmax(scores)]
    return mask


========================================================
4. dinov2 patch features (roshana)
========================================================

func get_patch_feats(img_t):
    with no grad:
        out = dino.forward_features(img_t)
    tokens = out["x_norm_patchtokens"]          # (1, n_patches, d), one vec per patch
    gh = gw = IMG_SIZE / 14
    feats = reshape tokens to (gh, gw, d)       # back to 2d grid
    feats = l2 normalize along d                # dot prod = cosine sim
    return feats

func pt_to_patch(pt):
    return (floor(pt.y / 14), floor(pt.x / 14))     # (row, col)

func patch_to_pt(row, col):
    return (col * 14 + 7, row * 14 + 7)             # patch center

========================================================
5. method 2 + 3: dino correspondence (roshana)
========================================================

func get_ref_vec(ref_feats, ref_pt, r):
    row, col = pt_to_patch(ref_pt)
    nbr = ref_feats[row-r : row+r+1, col-r : col+r+1]   # clip at borders
    vec = l2 normalize(mean of nbr vecs)                 # avg reduces noise
    return vec

func dino_predict(ref_img, ref_pt, tgt_img, use_sam, tgt_prompt):
    t0 = time.now()

    ref_t, ref_scale = preprocess(ref_img, IMG_SIZE)
    tgt_t, tgt_scale = preprocess(tgt_img, IMG_SIZE)
    ref_pt_rs = scale_pt(ref_pt, ref_scale)

    ref_feats = get_patch_feats(ref_t)
    tgt_feats = get_patch_feats(tgt_t)
    ref_vec = get_ref_vec(ref_feats, ref_pt_rs, NBR_RADIUS)

    sim = tgt_feats @ ref_vec          # cosine sim per tgt patch, (gh, gw)

    if use_sam:                        # method 3
        mask = get_mask(tgt_img, tgt_prompt)
        mask_small = resize mask to (gh, gw), nearest    # keep it binary
        sim[mask_small == 0] = -inf    # bg patches cant win

    row, col = argmax(sim)             # best matching patch
    pred = unscale_pt(patch_to_pt(row, col), tgt_scale)

    heatmap = upsample sim to orig tgt size (bilinear)   # viz only
    dt = time.now() - t0
    return pred, heatmap, dt

# todo if time: soft argmax over top k for sub patch precision

========================================================
6. method 1: SIFT + RANSAC baseline (harini)
========================================================

func sift_predict(ref_img, ref_pt, tgt_img):
    t0 = time.now()
    ref_gray = to grayscale(ref_img)
    tgt_gray = to grayscale(tgt_img)

    kp1, des1 = sift.detectAndCompute(ref_gray)
    kp2, des2 = sift.detectAndCompute(tgt_gray)
    if des1 or des2 is empty:
        return None, time.now() - t0

    matches = knn match(des1, des2, k=2)
    good = [m for (m, n) in matches if m.dist < SIFT_RATIO * n.dist]
    if len(good) < 4:
        return None, time.now() - t0

    src = kp1 coords for good matches
    dst = kp2 coords for good matches
    H, inliers = findHomography(src, dst, RANSAC, RANSAC_THR)
    if H is None:
        return None, time.now() - t0

    pred = apply H to ref_pt (homogeneous, divide by w)
    if pred outside tgt img:
        return None, time.now() - t0

    return pred, time.now() - t0


========================================================
7. evaluation metrics (shared, roshana did infra)
========================================================

func norm_error(pred, gt, obj_bbox):
    if pred is None: return None
    d = euclidean dist(pred, gt)
    diag = sqrt(bbox_w^2 + bbox_h^2)
    return d / diag                      # normalized by obj size

func grasp_acc(pred, gt, obj_bbox, alpha):
    # pck style: correct if err <= alpha
    if pred is None: return 0
    return 1 if norm_error(pred, gt, obj_bbox) <= alpha else 0

func evaluate(pairs, method):
    rows = []
    for (ref, tgt) in pairs:
        if method == "sift":
            pred, dt = sift_predict(ref.img, ref.kp, tgt.img)
        elif method == "dino":
            pred, _, dt = dino_predict(ref.img, ref.kp, tgt.img, False, None)
        elif method == "dino_sam":
            pred, _, dt = dino_predict(ref.img, ref.kp, tgt.img, True, tgt.bbox)

        err = norm_error(pred, tgt.kp, tgt.bbox)
        acc = grasp_acc(pred, tgt.kp, tgt.bbox, PCK_ALPHA)
        rows.append(cat, ref id, tgt id, method, pred, err, acc, dt, fail = pred is None)
    return dataframe(rows)

func summarize(df):
    group by method and cat:
        mean err, median err      # skip None
        grasp acc
        fail rate
        mean time
    return summary table

========================================================
8. param sweeps (dev set)
========================================================

sweeps = {
    "IMG_SIZE"   : [224, 336, 448, 518],
    "NBR_RADIUS" : [0, 1, 2],
    "dino_model" : [vits14, vitb14, vitl14],
    "SIFT_RATIO" : [0.6, 0.7, 0.75, 0.8, 0.9],
    "RANSAC_THR" : [1, 3, 5, 10],
}

for each param, vals in sweeps:          # one param at a time, rest default
    for each v in vals:
        set param = v
        df = evaluate(dev_pairs, relevant method(s))
        save summarize(df) w param val
    plot param val vs grasp acc, mean err, time

plot grasp acc vs alpha (0.05 to 0.25) for all 3 methods   # main comparison fig

pick best settings from dev -> evaluate on test_pairs once
save final table as csv

========================================================
9. qualitative + failure cases
========================================================

func show_result(ref, tgt, pred_dino, heatmap, pred_sift, mask):
    subplot 1: ref img + ref pt (green)
    subplot 2: tgt img + gt (green), dino pred (red), sift pred (blue)
    subplot 3: heatmap over tgt img
    subplot 4: sam mask overlay
    save fig

pick good examples per cat -> show_result
sort test df by err desc, take worst ~5 -> show_result    # failure cases
# note why each failed for report (symmetry, wrong part, bad mask, occlusion)

========================================================
10. live demo
========================================================

func demo():
    ref_img = load img
    user clicks grasp pt on ref_img      # plt.ginput
    tgt_img = load img
    user draws box around tgt obj        # sam prompt

    pred_d, heat, t_d = dino_predict(ref_img, click, tgt_img, True, box)
    pred_s, t_s       = sift_predict(ref_img, click, tgt_img)
    show_result(...)                     # no gt in demo
    print t_d, t_s

# also run on our 30-50 real photos before dec 17
```