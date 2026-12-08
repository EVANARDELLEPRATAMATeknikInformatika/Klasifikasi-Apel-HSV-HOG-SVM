import hashlib
import os
import re
import shutil

FOLDER = 'Dataset_mentah'
FOLDER_DUPLIKAT = 'Foto_duplikat'   # di luar FOLDER agar tidak ikut diproses tahap berikutnya
EKSTENSI = ('.jpg', '.jpeg', '.png', '.heic', '.heif', '.bmp')
FOTO_PER_KELAS = 100


def kunci_alami(teks):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', teks)]


def hash_file(path):
    md5 = hashlib.md5()
    with open(path, 'rb') as f:
        for blok in iter(lambda: f.read(1 << 20), b''):
            md5.update(blok)
    return md5.hexdigest()


def kumpulkan(path_kelas):
    semua = []
    for root, _, files in os.walk(path_kelas):
        for nama in files:
            if nama.lower().endswith(EKSTENSI):
                semua.append(os.path.join(root, nama))
    semua.sort(key=lambda p: kunci_alami(os.path.relpath(p, path_kelas)))
    return semua


def main():
    if not os.path.isdir(FOLDER):
        print(f"[ERROR] Folder '{FOLDER}' tidak ditemukan. Jalankan dari folder proyek.")
        return

    daftar_kelas = sorted(d for d in os.listdir(FOLDER)
                          if os.path.isdir(os.path.join(FOLDER, d)) and not d.startswith('_'))
    rencana = {}
    print("=== RENCANA ===")
    for kelas in daftar_kelas:
        path_kelas = os.path.join(FOLDER, kelas)
        terlihat, unik, duplikat = {}, [], []
        for p in kumpulkan(path_kelas):
            h = hash_file(p)
            if h in terlihat:
                duplikat.append(p)
            else:
                terlihat[h] = p
                unik.append(p)
        rencana[kelas] = (unik, duplikat)
        catatan = '' if len(unik) == FOTO_PER_KELAS else f'  <-- bukan {FOTO_PER_KELAS} foto'
        print(f"{kelas:20s}: {len(unik):4d} foto unik, {len(duplikat):3d} duplikat{catatan}")

    if input("\nLanjutkan mengganti nama? (y/n): ").strip().lower() != 'y':
        print("Dibatalkan, tidak ada file yang diubah.")
        return

    for kelas, (unik, duplikat) in rencana.items():
        path_kelas = os.path.join(FOLDER, kelas)

        # 1. pindahkan duplikat ke folder khusus
        if duplikat:
            tujuan = os.path.join(FOLDER_DUPLIKAT, kelas)
            os.makedirs(tujuan, exist_ok=True)
            for i, p in enumerate(duplikat, start=1):
                shutil.move(p, os.path.join(tujuan, f"dup_{i:03d}_{os.path.basename(p)}"))

        # 2. nama sementara (hindari bentrok nama) lalu 3. nama akhir berurutan
        sementara = []
        for i, p in enumerate(unik, start=1):
            ext = os.path.splitext(p)[1].lower()
            tmp = os.path.join(path_kelas, f"__tmp_{i:06d}{ext}")
            shutil.move(p, tmp)
            sementara.append(tmp)
        dasar = kelas.replace(' ', '_')
        for i, tmp in enumerate(sementara, start=1):
            ext = os.path.splitext(tmp)[1]
            os.rename(tmp, os.path.join(path_kelas, f"{dasar}_{i:03d}{ext}"))

        # 4. hapus sub-folder yang sudah kosong
        for root, _, _ in os.walk(path_kelas, topdown=False):
            if root != path_kelas and not os.listdir(root):
                os.rmdir(root)
        print(f" -> {kelas}: {len(unik)} foto diberi nama {dasar}_001 ...")

    print("\nSELESAI. Periksa isi folder; duplikat ada di "
          f"'{FOLDER_DUPLIKAT}' (boleh dihapus manual jika yakin).")


if __name__ == '__main__':
    main()
