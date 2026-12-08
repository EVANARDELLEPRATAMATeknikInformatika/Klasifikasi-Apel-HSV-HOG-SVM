import os
import re

import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog

# KONFIGURASI

FOLDER_DATASET = 'dataset'
FILE_OUTPUT = 'dataset_apel_hsv_hog.xlsx'
UKURAN_GAMBAR = (128, 128)          # semua gambar di-resize agar panjang fitur HOG sama
HUE_BINS = 16                       # jumlah bin histogram Hue
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (64, 64)
HOG_CELLS_PER_BLOCK = (1, 1)
EKSTENSI = ('.jpg', '.jpeg', '.png')



# SEGMENTASI: pisahkan apel dari background putih
def buat_mask_apel(img_bgr):
    """Mask apel = piksel yang BUKAN background putih/terang berwarna rendah."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    s, v = hsv[:, :, 1], hsv[:, :, 2]

    # background putih: saturasi rendah & kecerahan tinggi
    background = (s < 40) & (v > 200)
    mask = (~background).astype(np.uint8) * 255

    # bersihkan noise kecil dan lubang kecil
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # ambil objek terbesar saja (apel)
    n, label, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n > 1:
        terbesar = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = ((label == terbesar).astype(np.uint8)) * 255
    return mask



# FITUR WARNA (HSV)
def ekstrak_hsv(img_bgr, mask):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    area = mask > 0
    h = hsv[:, :, 0][area].astype(np.float32)   # skala OpenCV: 0-179
    s = hsv[:, :, 1][area].astype(np.float32)   # 0-255
    v = hsv[:, :, 2][area].astype(np.float32)   # 0-255

    # Hue bersifat melingkar (merah ada di ~0 dan ~179), jadi tambahkan sin/cos
    sudut = h * 2 * np.pi / 180.0
    fitur = {
        'H_mean': h.mean(), 'H_std': h.std(),
        'S_mean': s.mean(), 'S_std': s.std(),
        'V_mean': v.mean(), 'V_std': v.std(),
        'H_sin': np.sin(sudut).mean(), 'H_cos': np.cos(sudut).mean(),
    }

    # histogram Hue ternormalisasi (proporsi piksel tiap rentang warna)
    hist = np.histogram(h, bins=HUE_BINS, range=(0, 180))[0].astype(np.float32)
    hist /= hist.sum() + 1e-9
    for i, nilai in enumerate(hist):
        fitur[f'Hhist_{i}'] = nilai
    return fitur



# FITUR BENTUK (HOG)
def ekstrak_hog(img_bgr, mask):
    # background dijadikan putih agar HOG hanya menangkap kontur/struktur apel
    bersih = img_bgr.copy()
    bersih[mask == 0] = 255
    gray = cv2.cvtColor(bersih, cv2.COLOR_BGR2GRAY)

    vektor = hog(
        gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm='L2-Hys',
        feature_vector=True,
    )
    return {f'HOG_{i}': nilai for i, nilai in enumerate(vektor)}


def ekstrak_fitur(path_foto):
    img = cv2.imread(path_foto)
    if img is None:
        return None
    img = cv2.resize(img, UKURAN_GAMBAR)

    mask = buat_mask_apel(img)
    if cv2.countNonZero(mask) < 50:          # segmentasi gagal -> pakai seluruh gambar
        mask = np.full(img.shape[:2], 255, dtype=np.uint8)

    fitur = {}
    fitur.update(ekstrak_hsv(img, mask))
    fitur.update(ekstrak_hog(img, mask))
    return fitur


# PROSES UTAMA
def main():
    if not os.path.isdir(FOLDER_DATASET):
        print(f"[ERROR] Folder '{FOLDER_DATASET}' tidak ditemukan. "
              f"Jalankan skrip dari folder yang berisi '{FOLDER_DATASET}'.")
        return

    daftar_kelas = sorted(
        d for d in os.listdir(FOLDER_DATASET)
        if os.path.isdir(os.path.join(FOLDER_DATASET, d))
    )
    print("=== MULAI EKSTRAKSI FITUR HSV + HOG ===")
    print("Kelas ditemukan:", daftar_kelas)

    data_hasil = []
    for kelas in daftar_kelas:
        path_kelas = os.path.join(FOLDER_DATASET, kelas)
        print(f"\nMemproses Kelas: {kelas.upper()}...")

        for root, _, files in os.walk(path_kelas):
            for file_name in sorted(files):
                if not file_name.lower().endswith(EKSTENSI):
                    continue
                path_foto = os.path.join(root, file_name)

                # ID apel: nama sub-folder jika ada; kalau tidak, dari nama file
                # dengan membuang nomor foto di akhir (apel_07_3.jpg -> apel_07)
                nama_sub = os.path.basename(root)
                if nama_sub != kelas:
                    id_apel = nama_sub
                else:
                    stem = os.path.splitext(file_name)[0]
                    id_apel = re.sub(r'[\s_\-]*\(?\d+\)?$', '', stem) if re.search(r'[\s_\-]\(?\d+\)?$', stem) else stem
                id_apel = f"{kelas}_{id_apel}" if not id_apel.startswith(kelas) else id_apel

                fitur = ekstrak_fitur(path_foto)
                if fitur is None:
                    print(f" -> [GAGAL] {file_name} tidak terbaca.")
                    continue

                baris = {'ID_Apel': id_apel, 'Nama_File': file_name}
                baris.update(fitur)
                baris['Kelas'] = kelas
                data_hasil.append(baris)
                print(f" -> [{id_apel}] {file_name}: "
                      f"H={fitur['H_mean']:.1f}, S={fitur['S_mean']:.1f}, V={fitur['V_mean']:.1f}")

    if not data_hasil:
        print("\n[ERROR] Tidak ada foto yang berhasil diproses.")
        return

    df = pd.DataFrame(data_hasil)
    df.to_excel(FILE_OUTPUT, index=False)

    n_fitur = df.shape[1] - 3
    print("\n" + "=" * 50)
    print(f"SUKSES! {len(df)} foto berhasil diekstrak ({n_fitur} fitur per foto).")
    print(f"Jumlah apel unik (ID_Apel): {df['ID_Apel'].nunique()}")
    print(df['Kelas'].value_counts().to_string())
    print(f"File tersimpan dengan nama: {FILE_OUTPUT}")
    print("=" * 50)


if __name__ == '__main__':
    main()
