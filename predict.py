"""
Eğitilmiş Model Kullanarak Tahmin Komut Dosyası
Prediction Script using Trained Model
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os
import argparse
from model import create_model
import numpy as np


def load_model(checkpoint_path, device):
    """Transfer Learning desteği ile eğitilmiş modeli yükleme"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Model bilgilerini çıkarma
    class_names = checkpoint.get('class_names', ['Normal', 'Disease'])
    num_classes = len(class_names)
    model_type = checkpoint.get('model_type', 'custom')
    model_name = checkpoint.get('model_name', 'custom')
    
    # Tipe göre model oluşturma
    if model_type == 'transfer':
        model = create_model(
            num_classes=num_classes,
            input_channels=3,
            pretrained=False,  # Yükleme sırasında önceden eğitilmiş ağırlıkları yüklemeye gerek yok
            model_type='transfer',
            model_name=model_name,
            freeze_backbone=False
        )
    else:
        model = create_model(
            num_classes=num_classes,
            input_channels=3,
            pretrained=False,
            model_type='custom'
        )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, class_names


def preprocess_image(image_path, img_size=224):
    """Tahmin öncesi görüntüyü işleme"""
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0)  # Batch boyutu ekleme
    
    return image_tensor, image


def predict_image(model, image_tensor, class_names, device):
    """Görüntü sınıfını tahmin etme"""
    image_tensor = image_tensor.to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    predicted_class = class_names[predicted.item()]
    confidence_score = confidence.item()
    
    # Tüm sınıflar için olasılıkları alma
    all_probs = probabilities[0].cpu().numpy()
    prob_dict = {class_names[i]: float(all_probs[i]) for i in range(len(class_names))}
    
    return predicted_class, confidence_score, prob_dict


def main():
    parser = argparse.ArgumentParser(description='Tıbbi görüntü sınıfını tahmin etme')
    parser.add_argument('--image', type=str, required=True, 
                       help='Tahmin edilecek görüntü yolu')
    parser.add_argument('--model', type=str, default='checkpoints/best_model.pth',
                       help='Eğitilmiş model dosyası yolu')
    parser.add_argument('--img_size', type=int, default=224,
                       help='Görüntü boyutu')
    
    args = parser.parse_args()
    
    # Dosyaların varlığını kontrol etme
    if not os.path.exists(args.image):
        print(f"Hata: Görüntü şu yolda bulunamadı: {args.image}")
        return
    
    if not os.path.exists(args.model):
        print(f"Hata: Model şu yolda bulunamadı: {args.model}")
        return
    
    # Cihazı belirleme
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Cihaz kullanımı: {device}")
    
    # Modeli yükleme
    print(f"Model yükleniyor: {args.model}")
    model, class_names = load_model(args.model, device)
    print(f"Model başarıyla yüklendi!")
    print(f"Mevcut sınıflar: {class_names}")
    
    # Görüntüyü işleme
    print(f"\nGörüntü işleniyor: {args.image}")
    image_tensor, original_image = preprocess_image(args.image, args.img_size)
    
    # Tahmin etme
    print("Tahmin yapılıyor...")
    predicted_class, confidence, all_probs = predict_image(
        model, image_tensor, class_names, device
    )
    
    # Sonuçları gösterme
    print("\n" + "="*50)
    print("Tahmin Sonuçları:")
    print("="*50)
    print(f"Görüntü: {args.image}")
    print(f"Tahmin Edilen Sınıf: {predicted_class}")
    print(f"Güven Seviyesi: {confidence:.4f} ({confidence*100:.2f}%)")
    print("\nTüm sınıflar için olasılıklar:")
    sorted_probs = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)
    for class_name, prob in sorted_probs:
        print(f"  {class_name}: {prob:.4f} ({prob*100:.2f}%)")
    print("="*50)


if __name__ == '__main__':
    main()
