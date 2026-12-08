import os
import cv2

FOLDER_INPUT = 'dataset'
FOLDER_OUTPUT = 'dataset_visual'
EKSTENSI = ('.jpg', '.jpeg', '.png')


def main():
    if not os.path.isdir(FOLDER_INPUT):
        print(f"[ERROR] Folder '{FOLDER_INPUT}' tidak ditemukan.")
        return

    jumlah = 0
    for root, _, files in os.walk(FOLDER_INPUT):
        rel = os.path.relpath(root, FOLDER_INPUT)
        for nama in sorted(files):
            if not nama.lower().endswith(EKSTENSI):
                continue
            img = cv2.imread(os.path.join(root, nama))
            if img is None:
                print(f" -> GAGAL {os.path.join(rel, nama)}")
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            # Otsu otomatis mencari ambang; INV agar apel = putih, background = hitam
            _, biner = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

            for sub, hasil in (('grayscale', gray), ('biner', biner)):
                folder = os.path.join(FOLDER_OUTPUT, sub, rel)
                os.makedirs(folder, exist_ok=True)
                cv2.imwrite(os.path.join(folder, nama), hasil)
            jumlah += 1

    print(f"Selesai. {jumlah} gambar diproses -> folder '{FOLDER_OUTPUT}'")


if __name__ == '__main__':
    main()
