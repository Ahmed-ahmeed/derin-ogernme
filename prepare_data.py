"""
Veri hazırlama ve düzenleme için yardımcı komut dosyası
Helper script for data preparation and organization
"""

import os
import shutil
from pathlib import Path
import random


def create_data_structure(base_dir='data'):
    """
    Veriler için gerekli klasör yapısını oluşturma
    """
    directories = [
        os.path.join(base_dir, 'train', 'normal'),
        os.path.join(base_dir, 'train', 'disease'),
        os.path.join(base_dir, 'val', 'normal'),
        os.path.join(base_dir, 'val', 'disease')
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ Klasör oluşturuldu: {directory}")
    
    print(f"\nVeri yapısı başarıyla oluşturuldu!")
    print("\nŞimdi görüntüleri aşağıdaki klasörlere yerleştirebilirsiniz:")
    print(f"  - {base_dir}/train/normal/  (eğitim için sağlıklı görüntüler)")
    print(f"  - {base_dir}/train/disease/ (eğitim için hastalıklı görüntüler)")
    print(f"  - {base_dir}/val/normal/    (doğrulama için sağlıklı görüntüler)")
    print(f"  - {base_dir}/val/disease/   (doğrulama için hastalıklı görüntüler)")


def split_data(source_dir, train_ratio=0.8, output_dir='data'):
    """
    Verileri otomatik olarak tek bir klasörden train ve val'e bölme
    
    Args:
        source_dir: Her sınıf için alt klasörler içeren klasör
        train_ratio: Eğitim için veri oranı (varsayılan: 0.8 = %80)
        output_dir: Çıktı klasörü
    """
    source_path = Path(source_dir)
    
    if not source_path.exists():
        print(f"Hata: {source_dir} klasörü bulunamadı!")
        return
    
    # Veri yapısını oluşturma
    create_data_structure(output_dir)
    
    # Alt klasörleri bulma (sınıflar)
    class_dirs = [d for d in source_path.iterdir() if d.is_dir()]
    
    if not class_dirs:
        print(f"Hata: {source_dir} içinde alt klasör bulunamadı")
        print("Klasör her sınıf için alt klasörler içermeli (örnek: normal, disease)")
        return
    
    print(f"\n{len(class_dirs)} sınıf bulundu:")
    for class_dir in class_dirs:
        print(f"  - {class_dir.name}")
    
    # Her sınıfı bölme
    for class_dir in class_dirs:
        class_name = class_dir.name
        
        # Görüntüleri bulma
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.gif']
        images = []
        for ext in image_extensions:
            images.extend(list(class_dir.glob(f'*{ext}')))
            images.extend(list(class_dir.glob(f'*{ext.upper()}')))
        
        if not images:
            print(f"\nUyarı: {class_dir} içinde görüntü bulunamadı")
            continue
        
        print(f"\n{class_name}: {len(images)} görüntü")
        
        # Görüntüleri karıştırma
        random.shuffle(images)
        
        # Eğitim görüntü sayısını hesaplama
        train_count = int(len(images) * train_ratio)
        
        # Eğitim görüntülerini kopyalama
        train_dir = Path(output_dir) / 'train' / class_name
        for img in images[:train_count]:
            shutil.copy2(img, train_dir / img.name)
        
        # Doğrulama görüntülerini kopyalama
        val_dir = Path(output_dir) / 'val' / class_name
        for img in images[train_count:]:
            shutil.copy2(img, val_dir / img.name)
        
        print(f"  ✓ {train_count} görüntü eğitim için")
        print(f"  ✓ {len(images) - train_count} görüntü doğrulama için")
    
    print(f"\n✓ Veriler başarıyla bölündü!")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Tıbbi görüntü verilerini hazırlama ve düzenleme')
    parser.add_argument('--create-structure', action='store_true',
                       help='Sadece klasör yapısını oluştur')
    parser.add_argument('--split', type=str, metavar='SOURCE_DIR',
                       help='Kaynak klasörden verileri böl')
    parser.add_argument('--train-ratio', type=float, default=0.8,
                       help='Eğitim için veri oranı (varsayılan: 0.8)')
    parser.add_argument('--output', type=str, default='data',
                       help='Çıktı klasörü (varsayılan: data)')
    
    args = parser.parse_args()
    
    if args.create_structure:
        create_data_structure(args.output)
    elif args.split:
        split_data(args.split, args.train_ratio, args.output)
    else:
        print("Sadece yapıyı oluşturmak için --create-structure kullanın")
        print("veya verileri otomatik olarak bölmek için --split SOURCE_DIR kullanın")
        print("\nÖrnek:")
        print("  python prepare_data.py --create-structure")
        print("  python prepare_data.py --split my_images/ --train-ratio 0.8")


if __name__ == '__main__':
    main()
