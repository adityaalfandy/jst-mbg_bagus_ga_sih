"""
Membuat seluruh grafik publikasi (300 DPI, ramah cetak hitam-putih / grayscale
sesuai pedoman TemplateLaporan Informatika UNSOED) dari hasil pelatihan
BiLSTM berbasis Teori Appraisal.
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def draw_flowchart(fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.0, 6.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14)
    ax.axis("off")

    steps = [
        ("Pengumpulan Data\n(Kaggle API: 5.035 komentar YouTube)", "#FFFFFF"),
        ("Eksplorasi Data & Audit Kesalahan InSet\n(Temuan Bias Sarkasme & Hilangnya Negasi)", "#F5F5F5"),
        ("Pra-pemrosesan Sadar-Appraisal\n(NFKC, HTML Clean, Normalisasi Slang,\nRetensi Negasi/Kontras, Token Emoji)", "#FFFFFF"),
        ("Pelabelan Ulang Berbasis Teori Appraisal\n(Attitude, Engagement, Graduation & Sarkasme\n-> 4.968 Data Siap Pakai)", "#EAEAEA"),
        ("Vektorisasi & Padding Urutan\n(Tokenizer VOCAB_SIZE=5.000, MAX_LEN=100)", "#FFFFFF"),
        ("Pembagian Data Evaluasi\n(Stratified 5-Fold Cross Validation, seed=42)", "#FFFFFF"),
        ("Pelatihan Ulang Model BiLSTM\n(Embedding 64 + BiLSTM 32 + Dense 32 + Dropout 0,3\nSkenario LR 0,001, LR 0,0001, & Class Weight)", "#F5F5F5"),
        ("Evaluasi Menyeluruh & Uji Sarkasme\n(Accuracy, Macro F1, Confusion Matrix, Recall Sarkasme)", "#EAEAEA"),
    ]

    box_w, box_h = 8.4, 1.15
    cx = 5.0
    y_positions = np.linspace(12.9, 1.1, len(steps))

    for idx, ((label, fc), y) in enumerate(zip(steps, y_positions)):
        rect = mpatches.FancyBboxPatch(
            (cx - box_w / 2, y - box_h / 2),
            box_w,
            box_h,
            boxstyle="round,pad=0.08,rounding_size=0.15",
            linewidth=1.1,
            edgecolor="#111111",
            facecolor=fc,
        )
        ax.add_patch(rect)
        ax.text(cx, y, label, ha="center", va="center", fontsize=8.2, color="#111111")
        if idx < len(steps) - 1:
            y_next = y_positions[idx + 1]
            ax.annotate(
                "",
                xy=(cx, y_next + box_h / 2 + 0.08),
                xytext=(cx, y - box_h / 2 - 0.08),
                arrowprops=dict(arrowstyle="-|>", lw=1.1, color="#111111"),
            )

    plt.tight_layout(pad=0.2)
    plt.savefig(fig_dir / "fig1_tahapan_penelitian.png", bbox_inches="tight")
    plt.close(fig)


def draw_architecture(fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.0, 5.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 11.5)
    ax.axis("off")

    layers = [
        ("Input Layer\nsequence token, shape (None, 100)", "#FFFFFF"),
        ("Embedding Layer (mask_zero=True)\ninput_dim=5.000, output_dim=64 -> (None, 100, 64)\n320.000 parameter", "#F5F5F5"),
        ("Bidirectional LSTM Layer (32 unit/arah)\nForward LSTM (32)  |  Backward LSTM (32)\nconcatenate -> (None, 64) | 24.832 parameter", "#EAEAEA"),
        ("Dense Layer (ReLU)\n32 neuron -> (None, 32) | 2.080 parameter", "#FFFFFF"),
        ("Dropout Layer\nrate = 0,3 -> (None, 32) | 0 parameter", "#F5F5F5"),
        ("Output Layer (Softmax)\n3 kelas: Negatif (0) / Netral (1) / Positif (2) | 99 parameter", "#EAEAEA"),
    ]
    ys = np.linspace(10.3, 1.2, len(layers))
    box_w, box_h = 8.6, 1.15
    cx = 5.0
    for idx, ((txt, fc), y) in enumerate(zip(layers, ys)):
        rect = mpatches.FancyBboxPatch(
            (cx - box_w / 2, y - box_h / 2),
            box_w,
            box_h,
            boxstyle="round,pad=0.08,rounding_size=0.15",
            linewidth=1.1,
            edgecolor="#111111",
            facecolor=fc,
        )
        ax.add_patch(rect)
        ax.text(cx, y, txt, ha="center", va="center", fontsize=8.2, color="#111111")
        if idx < len(layers) - 1:
            ax.annotate(
                "",
                xy=(cx, ys[idx + 1] + box_h / 2 + 0.08),
                xytext=(cx, y - box_h / 2 - 0.08),
                arrowprops=dict(arrowstyle="-|>", lw=1.1, color="#111111"),
            )
    plt.tight_layout(pad=0.2)
    plt.savefig(fig_dir / "fig2_arsitektur_bilstm.png", bbox_inches="tight")
    plt.close(fig)


def draw_label_distribution(df_old: pd.DataFrame, df_new: pd.DataFrame, fig_dir: Path) -> None:
    classes = [-1, 0, 1]
    names = ["Negatif (-1)", "Netral (0)", "Positif (1)"]
    old_counts = [int((df_old["label"] == c).sum()) for c in classes]
    new_counts = [int((df_new["label"] == c).sum()) for c in classes]

    x = np.arange(len(names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    b1 = ax.bar(
        x - width / 2, old_counts, width,
        label="InSet Lexicon (Lama, n=4.969)",
        color="#BFBFBF", edgecolor="#111111", hatch="//",
    )
    b2 = ax.bar(
        x + width / 2, new_counts, width,
        label="Teori Appraisal (Baru, n=4.968)",
        color="#404040", edgecolor="#111111",
    )

    for bars, tot in [(b1, len(df_old)), (b2, len(df_new))]:
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 55,
                f"{h:,}\n({h/tot*100:.1f}%)".replace(",", "."),
                ha="center", va="bottom", fontsize=7.5, color="#111111",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Jumlah Komentar")
    ax.set_ylim(0, max(old_counts + new_counts) * 1.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.6, color="#888888")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", loc="upper left")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_distribusi_label.png", bbox_inches="tight")
    plt.close(fig)


def draw_length_distribution(df_new: pd.DataFrame, fig_dir: Path) -> None:
    lens = df_new["text_clean"].astype(str).str.split().str.len()
    clipped = np.minimum(lens.values, 150)
    pct_le_100 = (lens <= 100).mean() * 100

    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.hist(clipped, bins=30, color="#666666", edgecolor="#111111", alpha=0.88)
    ax.axvline(100, color="#111111", linestyle="--", linewidth=1.4)
    ax.text(
        103, ax.get_ylim()[1] * 0.78,
        f"MAX_LEN = 100\n({pct_le_100:.1f}% komentar\ntidak terpotong)",
        fontsize=8, color="#111111",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#888888"),
    )
    ax.set_xlabel("Jumlah Token per Komentar (nilai >150 digabung di 150)")
    ax.set_ylabel("Frekuensi")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.5, color="#888888")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig4_distribusi_panjang.png", bbox_inches="tight")
    plt.close(fig)


def draw_learning_curves(results: dict, fig_dir: Path) -> None:
    h1 = results["exp1_appraisal_lr001"]["fold1_history"]
    h2 = results["exp2_appraisal_lr0001"]["fold1_history"]
    ep1 = np.arange(1, len(h1["loss"]) + 1)
    ep2 = np.arange(1, len(h2["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3))

    # Subplot 1: Validation & Train Loss
    axes[0].plot(ep1, h1["loss"], color="#111111", linestyle="-", marker="o", markersize=4, label="Exp 1 Train (LR=0,001)")
    axes[0].plot(ep1, h1["val_loss"], color="#111111", linestyle="--", marker="s", markersize=4, label="Exp 1 Val (LR=0,001)")
    axes[0].plot(ep2, h2["loss"], color="#777777", linestyle="-", marker="^", markersize=4, label="Exp 2 Train (LR=0,0001)")
    axes[0].plot(ep2, h2["val_loss"], color="#777777", linestyle=":", marker="d", markersize=4, label="Exp 2 Val (LR=0,0001)")
    axes[0].set_title("Kurva Loss Pelatihan & Validasi (Fold 1)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Sparse Categorical Cross-Entropy")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(fontsize=7.2, loc="best")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Subplot 2: Accuracy
    axes[1].plot(ep1, h1["accuracy"], color="#111111", linestyle="-", marker="o", markersize=4, label="Exp 1 Train (LR=0,001)")
    axes[1].plot(ep1, h1["val_accuracy"], color="#111111", linestyle="--", marker="s", markersize=4, label="Exp 1 Val (LR=0,001)")
    axes[1].plot(ep2, h2["accuracy"], color="#777777", linestyle="-", marker="^", markersize=4, label="Exp 2 Train (LR=0,0001)")
    axes[1].plot(ep2, h2["val_accuracy"], color="#777777", linestyle=":", marker="d", markersize=4, label="Exp 2 Val (LR=0,0001)")
    axes[1].set_title("Kurva Akurasi Pelatihan & Validasi (Fold 1)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Akurasi")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(fontsize=7.2, loc="best")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(fig_dir / "fig5_learning_curve.png", bbox_inches="tight")
    plt.close(fig)


def draw_confusion_matrices(results: dict, best_key: str, fig_dir: Path) -> None:
    labels = ["Negatif", "Netral", "Positif"]
    cm_base = np.array(results["baseline_inset"]["confusion_matrix"])
    cm_best = np.array(results[best_key]["confusion_matrix"])

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5))
    configs = [
        (axes[0], cm_base, "Baseline InSet Lexicon (LR=0,001)\nAcc: {:.1f}% | Macro F1: {:.2f}".format(
            results["baseline_inset"]["overall_accuracy"] * 100,
            results["baseline_inset"]["macro_f1"],
        )),
        (axes[1], cm_best, "Teori Appraisal + BiLSTM (LR=0,001)\nAcc: {:.1f}% | Macro F1: {:.2f}".format(
            results[best_key]["overall_accuracy"] * 100,
            results[best_key]["macro_f1"],
        )),
    ]

    for ax, cm, title in configs:
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(cm_norm, cmap="Greys", vmin=0.0, vmax=0.95)
        ax.set_xticks(np.arange(3))
        ax.set_yticks(np.arange(3))
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Label Prediksi")
        ax.set_ylabel("Label Aktual")
        ax.set_title(title, fontsize=9)
        for i in range(3):
            for j in range(3):
                val = cm[i, j]
                pct = cm_norm[i, j] * 100
                txt_col = "white" if cm_norm[i, j] > 0.50 else "#111111"
                ax.text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center", color=txt_col, fontsize=8)

    plt.tight_layout()
    plt.savefig(fig_dir / "fig6_confusion_matrix_comparison.png", bbox_inches="tight")
    plt.close(fig)


def draw_sarcasm_comparison(results: dict, best_key: str, fig_dir: Path) -> None:
    # Compare how Baseline vs Best Appraisal BiLSTM classify the 152 sarcastic comments
    b_dist = results["baseline_inset"]["sarcasm_pred_dist"]
    n_dist = results[best_key]["sarcasm_pred_dist"]
    cats = ["Negatif\n(Seharusnya)", "Netral", "Positif\n(Salah Klasifikasi)"]
    b_vals = [b_dist["Negatif"], b_dist["Netral"], b_dist["Positif"]]
    n_vals = [n_dist["Negatif"], n_dist["Netral"], n_dist["Positif"]]

    x = np.arange(len(cats))
    w = 0.35
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    r1 = ax.bar(x - w / 2, b_vals, w, label="BiLSTM Baseline (InSet)", color="#C0C0C0", edgecolor="#111111", hatch="//")
    r2 = ax.bar(x + w / 2, n_vals, w, label="BiLSTM Baru (Teori Appraisal)", color="#333333", edgecolor="#111111")

    tot_b = sum(b_vals)
    tot_n = sum(n_vals)
    for bars, tot in [(r1, tot_b), (r2, tot_n)]:
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 2.5,
                f"{h}\n({h/tot*100:.1f}%)",
                ha="center", va="bottom", fontsize=7.8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Jumlah Komentar Sarkasme")
    ax.set_ylim(0, max(b_vals + n_vals) * 1.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig7_deteksi_sarkasme.png", bbox_inches="tight")
    plt.close(fig)


def main():
    ws = Path(r"d:\Kuliah\Semester 5\JST\MBG Bagus Ga Sih (2)\MBG Bagus Ga Sih")
    fig_dir = ws / "figures"
    fig_dir.mkdir(exist_ok=True)

    df_old = pd.read_csv(ws / "dataset_mbg_siap_pakai.csv")
    df_new = pd.read_csv(ws / "dataset_mbg_siap_pakai_appraisal.csv")
    with open(ws / "results_bilstm_appraisal.json", "r", encoding="utf-8") as f:
        results = json.load(f)

    best_key = (
        "exp1_appraisal_lr001"
        if results["exp1_appraisal_lr001"]["macro_f1"] >= results["exp3_appraisal_cw"]["macro_f1"]
        else "exp3_appraisal_cw"
    )

    draw_flowchart(fig_dir)
    draw_architecture(fig_dir)
    draw_label_distribution(df_old, df_new, fig_dir)
    draw_length_distribution(df_new, fig_dir)
    draw_learning_curves(results, fig_dir)
    draw_confusion_matrices(results, best_key, fig_dir)
    draw_sarcasm_comparison(results, best_key, fig_dir)
    print("Generated all 7 figures in", fig_dir)


if __name__ == "__main__":
    main()
