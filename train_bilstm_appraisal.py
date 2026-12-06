"""
Pelatihan & Evaluasi Ulang Model BiLSTM Berbasis Teori Appraisal
dengan Stratified 5-Fold Cross Validation (Seed = 42).

Eksperimen yang dijalankan:
1. Baseline (Dataset Lama InSet Lexicon, LR=0.001, mask_zero=False) -> 5-Fold CV
2. Eksperimen 1 (Dataset Baru Teori Appraisal, LR=0.001, mask_zero=True) -> 5-Fold CV
3. Eksperimen 2 (Dataset Baru Teori Appraisal, LR=0.0001, mask_zero=True) -> 5-Fold CV
4. Eksperimen 3 (Dataset Baru Teori Appraisal + Class Weighting, LR=0.001, mask_zero=True) -> 5-Fold CV

Hasil lengkap disimpan ke:
- results_bilstm_appraisal.json
- best_bilstm_appraisal.keras & tokenizer_appraisal.json (dilatih dari konfigurasi terbaik)
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["PYTHONHASHSEED"] = "42"

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Bidirectional, Dense, Dropout, Embedding, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

SEED = 42
VOCAB_SIZE = 5000
MAX_LEN = 100
EMBEDDING_DIM = 64
LSTM_UNITS = 32
DROPOUT_RATE = 0.3
BATCH_SIZE = 32
EPOCHS = 15
N_SPLITS = 5
TARGET_NAMES = ["Negatif", "Netral", "Positif"]


def set_all_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_bilstm_model(learning_rate: float = 0.001, mask_zero: bool = True) -> Sequential:
    model = Sequential(
        [
            Embedding(input_dim=VOCAB_SIZE, output_dim=EMBEDDING_DIM, mask_zero=mask_zero),
            Bidirectional(LSTM(units=LSTM_UNITS)),
            Dense(32, activation="relu"),
            Dropout(DROPOUT_RATE),
            Dense(3, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def run_5fold_cv(
    exp_name: str,
    texts: np.ndarray,
    labels: np.ndarray,
    sarc_mask: np.ndarray,
    comment_ids: np.ndarray,
    learning_rate: float = 0.001,
    mask_zero: bool = True,
    use_class_weight: bool = False,
) -> dict:
    print(f"\n{'='*70}")
    print(f"MENJALANKAN: {exp_name} (LR={learning_rate}, mask_zero={mask_zero}, class_weight={use_class_weight})")
    print(f"{'='*70}")

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_true = np.zeros(len(labels), dtype=int)
    oof_pred = np.zeros(len(labels), dtype=int)
    oof_probs = np.zeros((len(labels), 3), dtype=float)
    fold_metrics = []
    fold_histories = []

    t_start = time.time()
    for fold, (train_idx, val_idx) in enumerate(skf.split(texts, labels), start=1):
        tf.keras.backend.clear_session()
        set_all_seeds(SEED + fold - 1)

        tok = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
        tok.fit_on_texts(texts[train_idx])

        X_tr = pad_sequences(
            tok.texts_to_sequences(texts[train_idx]),
            maxlen=MAX_LEN,
            padding="post",
            truncating="post",
        )
        X_va = pad_sequences(
            tok.texts_to_sequences(texts[val_idx]),
            maxlen=MAX_LEN,
            padding="post",
            truncating="post",
        )
        y_tr = labels[train_idx]
        y_va = labels[val_idx]

        cw = None
        if use_class_weight:
            classes = np.unique(y_tr)
            weights = compute_class_weight("balanced", classes=classes, y=y_tr)
            cw = {int(c): float(w) for c, w in zip(classes, weights)}

        model = build_bilstm_model(learning_rate=learning_rate, mask_zero=mask_zero)
        es = EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=0,
        )
        t_fold = time.time()
        hist = model.fit(
            X_tr,
            y_tr,
            validation_data=(X_va, y_va),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=[es],
            class_weight=cw,
            verbose=0,
        )
        probs = model.predict(X_va, verbose=0)
        preds = np.argmax(probs, axis=1)

        oof_true[val_idx] = y_va
        oof_pred[val_idx] = preds
        oof_probs[val_idx] = probs

        best_ep = int(np.argmin(hist.history["val_loss"])) + 1
        f_acc = float(accuracy_score(y_va, preds))
        f_mf1 = float(f1_score(y_va, preds, average="macro"))
        f_vloss = float(min(hist.history["val_loss"]))
        f_vacc = float(hist.history["val_accuracy"][best_ep - 1])
        sarc_va = sarc_mask[val_idx]
        sarc_total = int(sarc_va.sum())
        sarc_neg = int((preds[sarc_va] == 0).sum()) if sarc_total > 0 else 0
        sarc_pos = int((preds[sarc_va] == 2).sum()) if sarc_total > 0 else 0

        print(
            f"  Fold {fold}/{N_SPLITS} | ep={best_ep}/{len(hist.history['val_loss'])} "
            f"| best_vloss={f_vloss:.4f} | acc={f_acc:.4f} | macro_f1={f_mf1:.4f} "
            f"| sarc_neg={sarc_neg}/{sarc_total} (sarc_pos={sarc_pos}) | {time.time()-t_fold:.1f}s"
        )
        fold_metrics.append(
            {
                "fold": fold,
                "best_epoch": best_ep,
                "stopped_epoch": len(hist.history["val_loss"]),
                "best_val_loss": f_vloss,
                "best_val_accuracy": f_vacc,
                "accuracy": f_acc,
                "macro_f1": f_mf1,
                "sarc_total": sarc_total,
                "sarc_pred_neg": sarc_neg,
                "sarc_pred_pos": sarc_pos,
            }
        )
        fold_histories.append(
            {
                "loss": [float(x) for x in hist.history["loss"]],
                "val_loss": [float(x) for x in hist.history["val_loss"]],
                "accuracy": [float(x) for x in hist.history["accuracy"]],
                "val_accuracy": [float(x) for x in hist.history["val_accuracy"]],
            }
        )

    rep_dict = classification_report(oof_true, oof_pred, target_names=TARGET_NAMES, output_dict=True)
    cm = confusion_matrix(oof_true, oof_pred).tolist()
    sarc_total_all = int(sarc_mask.sum())
    sarc_pred_dist = {
        "Negatif": int((oof_pred[sarc_mask] == 0).sum()),
        "Netral": int((oof_pred[sarc_mask] == 1).sum()),
        "Positif": int((oof_pred[sarc_mask] == 2).sum()),
    }
    sarc_true_dist = {
        "Negatif": int((oof_true[sarc_mask] == 0).sum()),
        "Netral": int((oof_true[sarc_mask] == 1).sum()),
        "Positif": int((oof_true[sarc_mask] == 2).sum()),
    }

    print(f"\n--- Ringkasan OOF: {exp_name} ({time.time()-t_start:.1f}s) ---")
    print(classification_report(oof_true, oof_pred, target_names=TARGET_NAMES, digits=4))
    print(f"Sarkasme ({sarc_total_all} komentar) -> True dist: {sarc_true_dist} | Pred dist: {sarc_pred_dist}")

    # Simpan prediksi contoh WA Robin (8 baris pertama sesuai comment_id)
    sample_ids = list(comment_ids[:8])
    sample_preds = {
        cid: {
            "true_encoded": int(oof_true[i]),
            "pred_encoded": int(oof_pred[i]),
            "prob_neg": float(oof_probs[i, 0]),
            "prob_neu": float(oof_probs[i, 1]),
            "prob_pos": float(oof_probs[i, 2]),
        }
        for i, cid in enumerate(sample_ids)
    }

    return {
        "name": exp_name,
        "learning_rate": learning_rate,
        "mask_zero": mask_zero,
        "use_class_weight": use_class_weight,
        "duration_sec": round(time.time() - t_start, 2),
        "overall_accuracy": float(accuracy_score(oof_true, oof_pred)),
        "macro_precision": float(precision_score(oof_true, oof_pred, average="macro")),
        "macro_recall": float(recall_score(oof_true, oof_pred, average="macro")),
        "macro_f1": float(f1_score(oof_true, oof_pred, average="macro")),
        "weighted_f1": float(f1_score(oof_true, oof_pred, average="weighted")),
        "mean_fold_acc": float(np.mean([f["accuracy"] for f in fold_metrics])),
        "std_fold_acc": float(np.std([f["accuracy"] for f in fold_metrics])),
        "mean_fold_macro_f1": float(np.mean([f["macro_f1"] for f in fold_metrics])),
        "std_fold_macro_f1": float(np.std([f["macro_f1"] for f in fold_metrics])),
        "mean_best_val_loss": float(np.mean([f["best_val_loss"] for f in fold_metrics])),
        "classification_report": rep_dict,
        "confusion_matrix": cm,
        "sarcasm_total": sarc_total_all,
        "sarcasm_true_dist": sarc_true_dist,
        "sarcasm_pred_dist": sarc_pred_dist,
        "fold_metrics": fold_metrics,
        "fold1_history": fold_histories[0],
        "all_fold_histories": fold_histories,
        "sample_rows_pred": sample_preds,
    }


def main():
    ws = Path(r"d:\Kuliah\Semester 5\JST\MBG Bagus Ga Sih (2)\MBG Bagus Ga Sih")
    df_old = pd.read_csv(ws / "dataset_mbg_siap_pakai.csv")
    df_new = pd.read_csv(ws / "dataset_mbg_appraisal_detail.csv")

    sarc_id_set = set(df_new.loc[df_new["is_sarcasm"], "comment_id"])
    old_sarc_mask = df_old["comment_id"].isin(sarc_id_set).values

    # Verifikasi arsitektur 347,011 parameter
    set_all_seeds(SEED)
    tmp = build_bilstm_model(learning_rate=0.001, mask_zero=True)
    tmp.build(input_shape=(None, MAX_LEN))
    print("Total model params:", tmp.count_params())

    results = {}

    # 1. Baseline Dataset Lama (InSet Lexicon, LR=0.001, mask_zero=False)
    results["baseline_inset"] = run_5fold_cv(
        exp_name="Baseline InSet Lexicon (LR=0.001)",
        texts=df_old["text_clean"].astype(str).values,
        labels=df_old["label_encoded"].astype(int).values,
        sarc_mask=old_sarc_mask,
        comment_ids=df_old["comment_id"].values,
        learning_rate=0.001,
        mask_zero=False,
        use_class_weight=False,
    )

    new_texts = df_new["text_clean"].astype(str).values
    new_labels = df_new["label_encoded"].astype(int).values
    new_sarc_mask = df_new["is_sarcasm"].astype(bool).values
    new_cids = df_new["comment_id"].values

    # 2. Eksperimen 1: Appraisal + BiLSTM (LR=0.001, mask_zero=True)
    results["exp1_appraisal_lr001"] = run_5fold_cv(
        exp_name="Eksperimen 1: Appraisal + BiLSTM (LR=0.001)",
        texts=new_texts,
        labels=new_labels,
        sarc_mask=new_sarc_mask,
        comment_ids=new_cids,
        learning_rate=0.001,
        mask_zero=True,
        use_class_weight=False,
    )

    # 3. Eksperimen 2: Appraisal + BiLSTM (LR=0.0001, mask_zero=True)
    results["exp2_appraisal_lr0001"] = run_5fold_cv(
        exp_name="Eksperimen 2: Appraisal + BiLSTM (LR=0.0001)",
        texts=new_texts,
        labels=new_labels,
        sarc_mask=new_sarc_mask,
        comment_ids=new_cids,
        learning_rate=0.0001,
        mask_zero=True,
        use_class_weight=False,
    )

    # 4. Eksperimen 3: Appraisal + BiLSTM + Class Weighting (LR=0.001, mask_zero=True)
    results["exp3_appraisal_cw"] = run_5fold_cv(
        exp_name="Eksperimen 3: Appraisal + BiLSTM + Class Weight (LR=0.001)",
        texts=new_texts,
        labels=new_labels,
        sarc_mask=new_sarc_mask,
        comment_ids=new_cids,
        learning_rate=0.001,
        mask_zero=True,
        use_class_weight=True,
    )

    with open(ws / "results_bilstm_appraisal.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\nSaved results_bilstm_appraisal.json")

    # Latih model final pada seluruh data menggunakan konfigurasi macro F1 terbaik (exp1 vs exp3)
    best_key = (
        "exp1_appraisal_lr001"
        if results["exp1_appraisal_lr001"]["macro_f1"] >= results["exp3_appraisal_cw"]["macro_f1"]
        else "exp3_appraisal_cw"
    )
    use_cw_final = best_key == "exp3_appraisal_cw"
    best_epochs = int(
        round(np.mean([f["best_epoch"] for f in results[best_key]["fold_metrics"]]))
    )
    print(f"Melatih model final ({best_key}) selama {best_epochs} epoch pada 4.968 data...")

    tf.keras.backend.clear_session()
    set_all_seeds(SEED)
    final_tok = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
    final_tok.fit_on_texts(new_texts)
    X_all = pad_sequences(
        final_tok.texts_to_sequences(new_texts),
        maxlen=MAX_LEN,
        padding="post",
        truncating="post",
    )
    cw_final = None
    if use_cw_final:
        classes = np.unique(new_labels)
        weights = compute_class_weight("balanced", classes=classes, y=new_labels)
        cw_final = {int(c): float(w) for c, w in zip(classes, weights)}

    final_model = build_bilstm_model(learning_rate=0.001, mask_zero=True)
    final_model.fit(
        X_all,
        new_labels,
        epochs=max(best_epochs, 2),
        batch_size=BATCH_SIZE,
        class_weight=cw_final,
        verbose=0,
    )
    final_model.save(ws / "best_bilstm_appraisal.keras")
    with open(ws / "tokenizer_appraisal.json", "w", encoding="utf-8") as f:
        f.write(final_tok.to_json())
    print("Saved best_bilstm_appraisal.keras & tokenizer_appraisal.json!")


if __name__ == "__main__":
    main()
