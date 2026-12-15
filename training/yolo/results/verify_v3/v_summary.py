import json
L = json.load(open("leak.json")); E = json.load(open("eval_independent.json")); V = json.load(open("val_vs_predict.json"))
A = json.load(open("audit/manual_adjudication.json")); M = json.load(open("minibus_holdout2nd.json"))
B = json.load(open("bags.json"))
S = {
 "model": "runs/yolo26s_v3/weights/best.pt sha256 7375a3f64c60994582bab4da3fce07ec42bbec67a7e6ed17269c22a3e7db9d80",
 "leakage": {"path_overlap": L["path_overlap"], "basename_overlap": L["basename_overlap"], "train_subsets": L["train_subsets"],
             "one_continuous_recording": {sc: dict(first=B[sc]["real"]["first"], last=B[sc]["real"]["last"]) for sc in B},
             "gaps_s": {"S05->S06": (B["S06"]["real"]["first"] - B["S05"]["real"]["last"]) / 1e9, "S07->S08": (B["S08"]["real"]["first"] - B["S07"]["real"]["last"]) / 1e9,
                        "S08->S09": (B["S09"]["real"]["first"] - B["S08"]["real"]["last"]) / 1e9},
             "temporal": {k: {kk: v[kk] for kk in v if kk != "closest"} for k, v in L["temporal"].items()},
             "pixel_nn": {k: {kk: v[kk] for kk in v if kk != "closest"} for k, v in L["pixel_nn"].items()},
             "v3_1119_real_far_from_train_gt3s": E["own"]["v3"]["holdout_1119_real_subsets"]},
 "early_stopping": {"best_epoch": 32, "best_mean3": 0.8112, "best_pt_train_metrics_fitness": 0.81119, "epochs_run": 40, "early_stop_triggered": False,
                    "epoch32_single_tune": 0.8041, "epoch30_31_single_tune": [0.8150, 0.8145]},
 "eval_recompute": {"eval3_reported_v3": {"holdout_1st": [0.965, 0.9181], "holdout_2nd": [0.9675, 0.7924], "vtest_isaac": [0.9804, 0.8958], "holdout_1119_real": [0.9866, 0.9172], "holdout_1119_isaac_twin": [0.9663, 0.8784]},
                    "own_matcher": {k: [round(v["mAP50"], 4), round(v["mAP50_95"], 4)] for k, v in E["own"]["v3"].items() if "mAP50" in v},
                    "ultralytics_val": {k: [v["mAP50"], v["mAP50_95"]] for k, v in E["ultralytics_val"]["v3"].items()},
                    "val_gap_explained": V},
 "pseudo_label_audit": A,
 "regression_bootstrap": E["bootstrap"],
 "minibus_holdout_2nd": M,
}
json.dump(S, open("verify_v3_results.json", "w"), indent=1, default=str); print("ok")
