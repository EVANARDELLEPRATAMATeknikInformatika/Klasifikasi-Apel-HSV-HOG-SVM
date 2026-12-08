import os
import cv2
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from rembg import remove, new_session

# Mengimpor fungsi ekstraksi langsung dari file ekstraksi_fitur.py milikmu
# agar rumus HSV dan HOG 100% identik dengan data training
from ekstraksi_fitur import UKURAN_GAMBAR, buat_mask_apel, ekstrak_hsv, ekstrak_hog

FILE_MODEL = 'model_apel_svm.joblib'
UKURAN_RMBG = 256
MARGIN = 0.08


def bersihkan_background(path_foto, session):
    """Menghapus background foto baru agar formatnya sama dengan folder 'dataset'."""
    with Image.open(path_foto) as im:
        im = im.convert('RGB')
        hasil = remove(im, session=session)

    alpha = hasil.split()[-1]
    kotak = alpha.point(lambda p: 255 if p > 20 else 0).getbbox()
    if kotak is None:
        return None

    hasil = hasil.crop(kotak)
    w, h = hasil.size
    sisi = int(max(w, h) * (1 + 2 * MARGIN))
    kanvas = Image.new('RGB', (sisi, sisi), (255, 255, 255))
    kanvas.paste(hasil, ((sisi - w) // 2, (sisi - h) // 2), hasil.split()[-1])
    pil_final = kanvas.resize((UKURAN_RMBG, UKURAN_RMBG), Image.LANCZOS)

    # Konversi dari RGB (PIL) ke BGR (OpenCV) untuk tahap ekstraksi fitur
    img_bgr = cv2.cvtColor(np.array(pil_final), cv2.COLOR_RGB2BGR)
    return pil_final, img_bgr


def ekstrak_satu_gambar(img_bgr):
    """Mengekstrak 24 fitur HSV + 36 fitur HOG dari citra BGR yang sudah bersih."""
    img = cv2.resize(img_bgr, UKURAN_GAMBAR)
    mask = buat_mask_apel(img)
    if cv2.countNonZero(mask) < 50:
        mask = np.full(img.shape[:2], 255, dtype=np.uint8)

    fitur = {}
    fitur.update(ekstrak_hsv(img, mask))
    fitur.update(ekstrak_hog(img, mask))
    return fitur


def main():
    print("=" * 60)
    print("   UJI PREDIKSI VARIETAS APEL BARU (HSV + HOG + SVM)")
    print("=" * 60)

    if not os.path.exists(FILE_MODEL):
        print(f"[ERROR] File model '{FILE_MODEL}' tidak ditemukan!")
        print("Jalankan 'klasifikasi_svm.py' terlebih dahulu untuk melatih model.")
        return

    # 1. Memuat model SVM yang sudah dilatih
    print("Memuat model SVM dan sesi penghapus background...")
    paket_model = joblib.load(FILE_MODEL)
    model = paket_model['model']
    kolom_fitur = paket_model['kolom_fitur']
    daftar_kelas = paket_model['kelas']
    session = new_session('u2net')

    while True:
        print("\n" + "-" * 60)
        path_uji = input("Masukkan path foto apel baru (atau ketik 'keluar'): ").strip()
        # Hilangkan awalan '&' dari PowerShell serta tanda kutip saat drag-and-drop
        path_uji = path_uji.lstrip('&').strip().strip('"').strip("'")

        if path_uji.lower() in ('keluar', 'exit', 'q'):
            print("Program prediksi selesai.")
            break

        if not os.path.isfile(path_uji):
            print(f"[ERROR] File tidak ditemukan: {path_uji}")
            continue

        try:
            # 2. Hapus background & resize
            print("1/3 Menghapus background dan menyesuaikan ukuran...")
            hasil_rmbg = bersihkan_background(path_uji, session)
            if hasil_rmbg is None:
                print("[GAGAL] Objek apel tidak terdeteksi pada gambar tersebut.")
                continue
            pil_bersih, img_bgr = hasil_rmbg

            # 3. Ekstraksi fitur HSV dan HOG
            print("2/3 Mengekstrak 24 fitur warna (HSV) dan 36 fitur bentuk (HOG)...")
            dict_fitur = ekstrak_satu_gambar(img_bgr)

            # Susun fitur menjadi array 2D dengan urutan kolom persis seperti saat training
            df_uji = pd.DataFrame([dict_fitur])[kolom_fitur]
            X_uji = df_uji.values

            # 4. Prediksi kelas dan probabilitas
            print("3/3 Melakukan klasifikasi dengan model SVM...")
            prediksi_kelas = model.predict(X_uji)[0]
            probabilitas = model.predict_proba(X_uji)[0]

            # Urutkan probabilitas dari terbesar ke terkecil
            hasil_prob = sorted(zip(daftar_kelas, probabilitas), key=lambda x: x[1], reverse=True)
            keyakinan_tertinggi = hasil_prob[0][1] * 100

            print("\n" + "=" * 45)
            print(f"HASIL PREDIKSI : {prediksi_kelas.upper()}")
            print(f"TINGKAT YAKIN  : {keyakinan_tertinggi:.2f}%")
            print("-" * 45)
            print("Rincian Probabilitas Semua Varietas:")
            for nama_kelas, prob in hasil_prob:
                print(f"  - {nama_kelas:15s}: {prob * 100:6.2f}%")
            print("=" * 45)

            # 5. Tampilkan perbandingan visual untuk demo presentasi
            img_asli_rgb = Image.open(path_uji).convert('RGB')
            fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
            axes[0].imshow(img_asli_rgb)
            axes[0].set_title("Foto Uji Asli")
            axes[0].axis('off')

            axes[1].imshow(pil_bersih)
            axes[1].set_title(f"Hasil Preprocessing\nPrediksi: {prediksi_kelas} ({keyakinan_tertinggi:.1f}%)")
            axes[1].axis('off')

            plt.suptitle("Hasil Klasifikasi Varietas Apel (HSV + HOG + SVM)", fontweight='bold')
            plt.tight_layout()
            plt.show()

        except Exception as e:
            print(f"[ERROR] Terjadi kesalahan saat memproses gambar: {e}")


if __name__ == '__main__':
    main()