# Project handoff
Harini and Roshana are comparing SIFT + RANSAC, DINOv2, and DINOv2 + SAM for grasp-point transfer on mugs, spoons and hammers. Audit original files first; back up notebooks and preserve existing results. Do not rerun expensive experiments without approval.

Reported existing protocol (verify against notebook and CSVs): 90 images, six physical objects, 48 development pairs, 42 test pairs. Dev/test share physical object identities; do not claim object-disjoint evaluation. Mean of five grasp keypoints. Final settings: SIFT ratio 0.6, RANSAC threshold 1 pixel, IMG_SIZE 336, NBR_RADIUS 0, DINOv2 ViT-B/14, SAM ViT-B, area mask resizing with coverage >0.3, alpha 0.1. Reported accuracy: SIFT 14.3%, DINO 35.7%, DINO+SAM 50.0%. Retain occluded mug cases.

Pending: compare notebooks, verify demo uses actual selected point and box, review prompt-aware SAM cache, distinguish cached and end-to-end timing, review empty-mask fallback, support local paths without breaking Colab, collect 30–50 real-world photos and annotate separately, review pseudocode and flowchart without replacing independently authored work. Save new results separately.

Harini: related work, SAM, SIFT/RANSAC, evaluation setup, SIFT/RANSAC sweeps. Roshana: introduction, dataset/preprocessing, DINO features/correspondence, DINO sweeps. Shared: results, failures, real-world tests, conclusion, presentation and demo.

Start with a workspace audit and list missing files. Do not invent data or results. Check actual course instructions. Report modifications and tests after each phase.
