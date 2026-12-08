import os
from PIL import Image
from rembg import remove, new_session

FOLDER_INPUT = 'Dataset_mentah'
FOLDER_OUTPUT = 'dataset'
UKURAN = 256           # hasil akhir UKURAN x UKURAN piksel
MARGIN = 0.08          # ruang kosong di sekitar apel (8%)
EKSTENSI = ('.jpg', '.jpeg', '.png')


def proses(path_asal, session):
    with Image.open(path_asal) as im:
        im = im.convert('RGB')
        hasil = remove(im, session=session)              # RGBA, background transparan
    alpha = hasil.split()[-1]
    kotak = alpha.point(lambda p: 255 if p > 20 else 0).getbbox()
    if kotak is None:
        return None                                      # apel tidak terdeteksi

    hasil = hasil.crop(kotak)                            # potong tepat di objek apel
    w, h = hasil.size
    sisi = int(max(w, h) * (1 + 2 * MARGIN))
    kanvas = Image.new('RGB', (sisi, sisi), (255, 255, 255))
    kanvas.paste(hasil, ((sisi - w) // 2, (sisi - h) // 2), hasil.split()[-1])
    return kanvas.resize((UKURAN, UKURAN), Image.LANCZOS)  # proporsi tetap (persegi)


def main():
    if not os.path.isdir(FOLDER_INPUT):
        print(f"[ERROR] Folder '{FOLDER_INPUT}' tidak ditemukan. Jalankan konversi_heic.py dulu.")
        return

    session = new_session('u2net')
    berhasil = gagal = 0
    for root, _, files in os.walk(FOLDER_INPUT):
        rel = os.path.relpath(root, FOLDER_INPUT)
        folder_tujuan = os.path.join(FOLDER_OUTPUT, rel)
        for nama in sorted(files):
            if not nama.lower().endswith(EKSTENSI):
                continue
            os.makedirs(folder_tujuan, exist_ok=True)
            try:
                gambar = proses(os.path.join(root, nama), session)
                if gambar is None:
                    raise ValueError("apel tidak terdeteksi")
                gambar.save(os.path.join(folder_tujuan, os.path.splitext(nama)[0] + '.jpg'),
                            'JPEG', quality=95)
                berhasil += 1
                print(f" -> OK    {os.path.join(rel, nama)}")
            except Exception as e:
                gagal += 1
                print(f" -> GAGAL {os.path.join(rel, nama)}: {e}")

    print(f"\nSelesai. Berhasil: {berhasil} | Gagal: {gagal} | Hasil di folder '{FOLDER_OUTPUT}'")
    print("Cek beberapa gambar hasil secara visual sebelum lanjut ke ekstraksi_fitur.py.")


if __name__ == '__main__':
    main()
