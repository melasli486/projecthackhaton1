import cv2
import os
import numpy as np
from ultralytics import YOLO

class VisionEngine:
    def __init__(self, model_name="best.pt"     ):
        """
        Şu an test için hazır 'yolov8n.pt' modelini yüklüyoruz.
        Dosya bilgisayarda yoksa otomatik internetten indirilir.
        Arkadaşın özel modeli eğitince buraya 'best.pt' yazacağız.
        """
        if os.path.exists(model_name):
            self.model = YOLO(model_name)
        elif os.path.exists(os.path.join("backend", model_name)):
            self.model = YOLO(os.path.join("backend", model_name))
        else:
            # Model bulunamazsa çökmemesi için varsayılan olarak ana dizindeki best.pt'ye zorlar
            print(f"⚠️ {model_name} doğrudan bulunamadı, varsayılan yol deneniyor...")
            
        self.model = YOLO("../best.pt")

    def analiz_et(self, image_path: str) -> dict:
        # Güvenlik kontrolü: Görsel gerçekten var mı?
        if not os.path.exists(image_path):
            return {
                "tespit_edildi": False, 
                "risk_skoru": 0, 
                "xai_gorsel_yolu": "", 
                "tespit_detaylari": []
            }

        # 1. YOLOv8 ile Görsel Analizi (Inference)
        results = self.model(image_path)
        result = results[0]  # Tek resim gönderdiğimiz için ilk sonucu alıyoruz

        detections = []
        
        # 2. Tespit Edilen Nesneleri Döngüye Alıyoruz
        for box in result.boxes:
            conf = float(box.conf[0]) # Güven skoru (0.0 - 1.0 arası)
            cls = int(box.cls[0])     # Sınıf ID'si
            
            # %25'ten büyük güvene sahip her şeyi yakala (Hackathon için ideal eşik)
            if conf > 0.25:  
                x1, y1, x2, y2 = box.xyxy[0] # Kutunun koordinatları
                detections.append({
                    "sinif_id": cls,
                    "isim": self.model.names[cls],
                    "guven_skoru": round(conf * 100, 2), # % cinsinden
                    "koordinat": [int(x1), int(y1), int(x2), int(y2)]
                })

        # 3. Jürinin En Önem Verdiği Kısım: XAI (Görsel Kanıt Üretimi)
        # YOLOv8 tespit ettiği nesnelerin üzerine otomatik kutu çizer
        annotated_frame = result.plot()
        
        # Orijinal resmin adının başına 'xai_' ekleyerek kaydediyoruz
        base_dir, file_name = os.path.split(image_path)
        output_path = os.path.join(base_dir, f"xai_{file_name}")
        cv2.imwrite(output_path, annotated_frame)

        # 4. Matematiksel Risk Skoru Hesaplama (Deterministik Filtre)
        nesne_sayisi = len(detections)
        if nesne_sayisi > 0:
            en_yuksek_guven = max([d["guven_skoru"] for d in detections])
            # Nesne sayısı ve güven skoruna göre 0-100 arası bir aciliyet skoru
            risk_skoru = min(100, int((nesne_sayisi * 15) + (en_yuksek_guven * 0.5)))
        else:
            risk_skoru = 0

        return {
            "tespit_edildi": nesne_sayisi > 0,
            "risk_skoru": risk_skoru,
            "xai_gorsel_yolu": output_path,
            "tespit_detaylari": detections
        }  