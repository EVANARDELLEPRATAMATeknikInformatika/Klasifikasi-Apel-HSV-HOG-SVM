import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
import joblib

FILE_DATA = 'dataset_apel_hsv_hog.xlsx'   # hasil ekstraksi_fitur.py
UKURAN_BLOK = 10        # jumlah foto berurutan dalam 1 blok (100 foto -> 10 blok per kelas)
N_LIPATAN = 5
RANDOM_STATE = 42


def kunci_alami(nama):
    angka = re.findall(r'\d+', nama)
    return int(angka[-1]) if angka else 0


def buat_kelompok(df):
    df = df.copy()
    df['_urut'] = df['Nama_File'].map(kunci_alami)
    df = df.sort_values(['Kelas', '_urut', 'Nama_File']).reset_index(drop=True)
    df['_posisi'] = df.groupby('Kelas').cumcount()
    df['Kelompok'] = df['Kelas'] + '_blok' + (df['_posisi'] // UKURAN_BLOK).astype(str)
    return df


def buat_pipeline(kolom_fitur):
    # HSV (sedikit fitur) dan HOG (lebih banyak fitur) diproses terpisah agar fitur warna
    # tidak "tenggelam" oleh HOG: HSV -> standarisasi, HOG -> standarisasi + PCA.
    # Semua di-fit hanya pada data latih (di dalam pipeline) agar tidak bocor.
    idx_hog = [i for i, c in enumerate(kolom_fitur) if c.startswith('HOG_')]
    idx_hsv = [i for i, c in enumerate(kolom_fitur) if not c.startswith('HOG_')]
    prapemroses = ColumnTransformer([
        ('hsv', StandardScaler(), idx_hsv),
        ('hog', Pipeline([('scaler', StandardScaler()),
                          ('pca', PCA(n_components=0.90, random_state=RANDOM_STATE))]), idx_hog),
    ])
    return Pipeline([
        ('prapemroses', prapemroses),
        ('svm', SVC(probability=True, random_state=RANDOM_STATE)),
    ])


PARAM_GRID = {
    'svm__kernel': ['linear', 'rbf'],
    'svm__C': [0.1, 1, 10, 100],
    'svm__gamma': ['scale', 0.01, 0.001],
}


def cari_model(pipe, X, y, grup):
    cv = StratifiedGroupKFold(n_splits=N_LIPATAN, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(pipe, PARAM_GRID, cv=cv, scoring='accuracy', n_jobs=-1)
    grid.fit(X, y, groups=grup)
    return grid


def main():
    df = pd.read_excel(FILE_DATA)
    df = buat_kelompok(df)
    kolom_meta = ['ID_Apel', 'Nama_File', 'Kelas', 'Kelompok', '_urut', '_posisi']
    kolom_fitur = [c for c in df.columns if c not in kolom_meta]

    X = df[kolom_fitur].values
    y = df['Kelas'].values
    grup = df['Kelompok'].values
    kelas = sorted(set(y))
    print(f"Data: {len(df)} foto | {len(kelas)} kelas | {df['Kelompok'].nunique()} blok | "
          f"{len(kolom_fitur)} fitur")
    print("Foto per kelas:", df['Kelas'].value_counts().to_dict())

    pipe = buat_pipeline(kolom_fitur)

    # --- Nested CV: lapisan luar untuk estimasi akurasi ---
    luar = StratifiedGroupKFold(n_splits=N_LIPATAN, shuffle=True, random_state=RANDOM_STATE)
    y_semua, p_semua, akurasi_lipatan = [], [], []
    for i, (idx_latih, idx_uji) in enumerate(luar.split(X, y, grup), start=1):
        grid = cari_model(pipe, X[idx_latih], y[idx_latih], grup[idx_latih])
        prediksi = grid.best_estimator_.predict(X[idx_uji])
        acc = accuracy_score(y[idx_uji], prediksi)
        akurasi_lipatan.append(acc)
        y_semua.extend(y[idx_uji])
        p_semua.extend(prediksi)
        print(f"Lipatan {i}: latih={len(idx_latih)} uji={len(idx_uji)} | "
              f"akurasi={acc * 100:.2f}% | parameter={grid.best_params_}")

    rata = np.mean(akurasi_lipatan) * 100
    std = np.std(akurasi_lipatan) * 100
    print(f"\nAKURASI RATA-RATA ({N_LIPATAN} lipatan): {rata:.2f}% +- {std:.2f}%")
    print("\nLaporan klasifikasi (gabungan semua lipatan uji):")
    print(classification_report(y_semua, p_semua, zero_division=0))

    # --- Confusion matrix ---
    cm = confusion_matrix(y_semua, p_semua, labels=kelas)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=kelas).plot(ax=ax, cmap='Blues', xticks_rotation=45)
    ax.set_title(f'Confusion Matrix SVM (rata-rata akurasi {rata:.2f}%)')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150)
    print("Gambar confusion matrix disimpan: confusion_matrix.png")

    # --- Model akhir: dilatih ulang dengan seluruh data ---
    final = cari_model(pipe, X, y, grup)
    print("\nParameter model akhir:", final.best_params_)
    joblib.dump({'model': final.best_estimator_, 'kolom_fitur': kolom_fitur, 'kelas': kelas},
                'model_apel_svm.joblib')
    print("Model disimpan: model_apel_svm.joblib")


if __name__ == '__main__':
    main()