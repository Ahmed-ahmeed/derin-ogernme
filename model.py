"""
Tıbbi Görüntü Sınıflandırması için CNN Modeli - Transfer Learning Desteği
Medical Image Classification CNN Model with Transfer Learning Support
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class MedicalImageCNN(nn.Module):
    """
    Tıbbi görüntü sınıflandırması için evrişimli sinir ağı (Sıfırdan)
    Convolutional Neural Network for Medical Image Classification (From Scratch)
    """
    
    def __init__(self, num_classes=2, input_channels=3):
        """
        Args:
            num_classes: Sınıf sayısı (örnek: 2 = "sağlıklı" ve "hastalıklı")
            input_channels: Görüntü kanal sayısı (3 renkli görüntüler için, 1 gri tonlu görüntüler için)
        """
        super(MedicalImageCNN, self).__init__()
        
        # İlk evrişim katmanı
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout2d(0.25)
        
        # İkinci evrişim katmanı
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.dropout2 = nn.Dropout2d(0.25)
        
        # Üçüncü evrişim katmanı
        self.conv5 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(128)
        self.conv6 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.dropout3 = nn.Dropout2d(0.25)
        
        # Dördüncü evrişim katmanı
        self.conv7 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn7 = nn.BatchNorm2d(256)
        self.conv8 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn8 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(2, 2)
        self.dropout4 = nn.Dropout2d(0.25)
        
        # Fully Connected katmanları
        # 4 MaxPooling katmanından sonra (2x2 boyutunda), görüntü 16 kat küçülür
        # Giriş görüntü boyutu 224x224 olduğunu varsayalım, işlemden sonra 14x14 olur
        self.fc1 = nn.Linear(256 * 14 * 14, 512)
        self.dropout5 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, 256)
        self.dropout6 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(256, num_classes)
        
    def forward(self, x):
        # İlk katman
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)
        x = self.dropout1(x)
        
        # İkinci katman
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)
        x = self.dropout2(x)
        
        # Üçüncü katman
        x = F.relu(self.bn5(self.conv5(x)))
        x = F.relu(self.bn6(self.conv6(x)))
        x = self.pool3(x)
        x = self.dropout3(x)
        
        # Dördüncü katman
        x = F.relu(self.bn7(self.conv7(x)))
        x = F.relu(self.bn8(self.conv8(x)))
        x = self.pool4(x)
        x = self.dropout4(x)
        
        # Düzleştirme
        x = x.view(x.size(0), -1)
        
        # Fully Connected katmanları
        x = F.relu(self.fc1(x))
        x = self.dropout5(x)
        x = F.relu(self.fc2(x))
        x = self.dropout6(x)
        x = self.fc3(x)
        
        return x


def create_transfer_learning_model(model_name='resnet18', num_classes=2, 
                                   pretrained=True, freeze_backbone=False):
    """
    Transfer Learning kullanarak model oluşturma
    
    Args:
        model_name: Model adı ('resnet18', 'resnet50', 'vgg16', 'densenet121', 'inception_v3')
        num_classes: Sınıf sayısı
        pretrained: ImageNet üzerinde önceden eğitilmiş modelleri kullanma
        freeze_backbone: Temel katmanları dondurma (kademeli eğitim için)
    
    Returns:
        Hazırlanan model
    """
    model = None
    
    if model_name == 'resnet18':
        model = models.resnet18(pretrained=pretrained)
        num_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
        
    elif model_name == 'resnet50':
        model = models.resnet50(pretrained=pretrained)
        num_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
        
    elif model_name == 'vgg16':
        model = models.vgg16(pretrained=pretrained)
        num_features = model.classifier[0].in_features
        model.classifier = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
        
    elif model_name == 'densenet121':
        model = models.densenet121(pretrained=pretrained)
        num_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
        
    elif model_name == 'inception_v3':
        model = models.inception_v3(pretrained=pretrained, aux_logits=False)
        num_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
        
    else:
        raise ValueError(f"Model {model_name} desteklenmiyor. Şunlardan birini seçin: resnet18, resnet50, vgg16, densenet121, inception_v3")
    
    # İstenirse temel katmanları dondurma
    if freeze_backbone:
        if model_name in ['resnet18', 'resnet50']:
            for param in model.parameters():
                param.requires_grad = False
            # Sadece son katmanı çöz
            for param in model.fc.parameters():
                param.requires_grad = True
        elif model_name == 'vgg16':
            for param in model.features.parameters():
                param.requires_grad = False
            for param in model.classifier.parameters():
                param.requires_grad = True
        elif model_name == 'densenet121':
            for param in model.features.parameters():
                param.requires_grad = False
            for param in model.classifier.parameters():
                param.requires_grad = True
    
    return model


def create_model(num_classes=2, input_channels=3, pretrained=False, 
                 model_type='custom', model_name='resnet18', freeze_backbone=False):
    """
    Model oluşturmak için yardımcı fonksiyon
    
    Args:
        num_classes: Sınıf sayısı
        input_channels: Görüntü kanal sayısı
        pretrained: Önceden eğitilmiş modelleri kullanma (Transfer Learning için)
        model_type: Model tipi ('custom' veya 'transfer')
        model_name: Model adı (Transfer Learning için): 'resnet18', 'resnet50', 'vgg16', 'densenet121', 'inception_v3'
        freeze_backbone: Temel katmanları dondurma (kademeli eğitim için)
    """
    if model_type == 'transfer':
        if input_channels != 3:
            raise ValueError("Transfer Learning renkli görüntüler gerektirir (3 kanal)")
        model = create_transfer_learning_model(
            model_name=model_name,
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone
        )
    else:
        model = MedicalImageCNN(num_classes=num_classes, input_channels=input_channels)
    
    return model
