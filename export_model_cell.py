# ============================================================
# Paste this as the LAST cell of your notebook (after everything has run)
# ============================================================
import joblib

bundle = {
    "features": features,
    "disease_order": disease_order,
    "stage1_threshold": stage1_threshold,

    # Stage 1  (Healthy vs Diseased)
    "imputer_1": imputer_1_final,
    "selector_1": selector_1_final,
    "scaler_1": scaler_1_final,
    "pca_1": pca_1_final,            # 
    "model_1": final_stage1_model,

    # Stage 2  (Which CKD stage)
    "imputer_2": imputer_2,
    "selector_2": selector_2,
    "scaler_2": scaler_2,
    "pca_2": pca_2_final,
    "model_2": final_stage2_model,

    #   (Min, Median, Max)   GUI
    "ranges": {f: (float(data[f].min()), float(data[f].median()), float(data[f].max()))
               for f in features},
}

joblib.dump(bundle, "ckd_model.joblib")
print("Saved -> ckd_model.joblib")
