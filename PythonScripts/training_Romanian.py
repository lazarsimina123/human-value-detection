logits = pred_output.predictions
y_true = pred_output.label_ids
y_prob = 1 / (1 + np.exp(-logits))


global_thresholds = np.arange(0.05, 0.751, 0.01)
global_results = []

for threshold in global_thresholds:
    y_pred = (y_prob >= threshold).astype(int)
    global_results.append({
        "threshold": round(float(threshold), 3),
        "micro_f1": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "subset_accuracy": accuracy_score(y_true, y_pred)
    })

global_df = pd.DataFrame(global_results).sort_values("macro_f1", ascending=False).reset_index(drop=True)

print("\n===== GLOBAL THRESHOLD SWEEP =====")
print(global_df.head(15))

best_global_threshold = float(global_df.loc[0, "threshold"])
best_global_macro = float(global_df.loc[0, "macro_f1"])

print("\nBest global threshold:", best_global_threshold)
print("Best global macro-F1:", best_global_macro)

# =========================
# PER-LABEL THRESHOLD + SHRINKAGE
# =========================

threshold_grid = np.arange(0.05, 0.751, 0.01)

raw_label_thresholds = []

for j, label in enumerate(label_cols):
    best_t = best_global_threshold
    best_f1 = -1

    for t in threshold_grid:
        pred_j = (y_prob[:, j] >= t).astype(int)
        f1_j = f1_score(y_true[:, j], pred_j, zero_division=0)

        if f1_j > best_f1:
            best_f1 = f1_j
            best_t = float(t)

    raw_label_thresholds.append(best_t)

raw_label_thresholds = np.array(raw_label_thresholds)

shrink_results = []

for SHRINK in np.arange(0.0, 0.81, 0.05):
    final_thresholds = (1 - SHRINK) * raw_label_thresholds + SHRINK * best_global_threshold
    y_pred = (y_prob >= final_thresholds[None, :]).astype(int)

    shrink_results.append({
        "shrink": round(float(SHRINK), 2),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "micro_f1": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "subset_accuracy": accuracy_score(y_true, y_pred)
    })

shrink_df = pd.DataFrame(shrink_results).sort_values("macro_f1", ascending=False).reset_index(drop=True)

best_shrink = float(shrink_df.loc[0, "shrink"])
final_thresholds = (1 - best_shrink) * raw_label_thresholds + best_shrink * best_global_threshold

y_pred_final = (y_prob >= final_thresholds[None, :]).astype(int)

final_macro = f1_score(y_true, y_pred_final, average="macro", zero_division=0)
final_micro = f1_score(y_true, y_pred_final, average="micro", zero_division=0)
final_subset = accuracy_score(y_true, y_pred_final)

print("\n===== SHRINKAGE SWEEP =====")
print(shrink_df.head(15))

print("\n===== FINAL RESULTS =====")
print("Macro-F1:", final_macro)
print("Micro-F1:", final_micro)
print("Subset Accuracy:", final_subset)