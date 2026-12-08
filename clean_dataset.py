import os
import shutil

base_dir = r"C:\Proyek Pengenalan Pola\Dataset_mentah"
sub_folders = [""]

print("=" * 60)
print("MEMULAI PERATAAN FOLDER DAN RENAME OTOMATIS")
print("=" * 60)

for sub in sub_folders:
    sub_path = os.path.join(base_dir, sub)
    if not os.path.exists(sub_path):
        continue
        
    print(f"\n--- Memproses direktori utama: {sub} ---")
    
    # Masuk ke setiap folder kelas 
    for kelas_name in os.listdir(sub_path):
        kelas_path = os.path.join(sub_path, kelas_name)
        if not os.path.isdir(kelas_path):
            continue
            
        print(f"Memeriksa kelas: '{kelas_name}'")
        
        collected_files = []
        subfolders_to_remove = []
        
        # Kumpulkan semua file gambar dari dalam subfolder (Donat 1, Donat 2, dst)
        for item in os.listdir(kelas_path):
            item_path = os.path.join(kelas_path, item)
            
            if os.path.isdir(item_path):
                subfolders_to_remove.append(item_path)
                for file in os.listdir(item_path):
                    if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.heic')):
                        collected_files.append(os.path.join(item_path, file))
            elif os.path.isfile(item_path) and item.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.heic')):
                collected_files.append(item_path)

        # Jika ada subfolder yang ditemukan, lakukan perataan dan rename
        if subfolders_to_remove:
            counter = 1
            for src_path in collected_files:
                ext = os.path.splitext(src_path)[1].lower()
                if not ext:
                    ext = '.png'
                
                # Format nama baru yang bersih dan berurutan
                new_filename = f"{kelas_name.lower().replace(' ', '_')}_{counter:03d}{ext}"
                dest_path = os.path.join(kelas_path, new_filename)
                
                # Pindahkan file ke folder utama kelas
                if os.path.abspath(src_path) != os.path.abspath(dest_path):
                    shutil.move(src_path, dest_path)
                counter += 1
                
            # Hapus semua subfolder yang sudah dikosongkan
            for sf in subfolders_to_remove:
                shutil.rmtree(sf)
                print(f"  [HAPUS] Folder pecahan '{os.path.basename(sf)}' berhasil dihapus.")
                
            print(f"  [SUKSES] Semua gambar di kelas '{kelas_name}' kini sudah menyatu di satu folder dan ternama rapi.")

print("\n" + "=" * 60)
print("SELESAI! SEMUA FOLDER PECAHAN BERHASIL DIHAPUS DAN DIRATAKAN.")
print("=" * 60)