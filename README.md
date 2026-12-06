# Derin Öğrenme ile Geri Dönüştürülebilir Atıkların Görüntü Tabanlı Sınıflandırılması

Dört derin öğrenme modeli (kendi tasarladığımız CNN, ResNet18, MobileNetV3-Small, EfficientNet-B0) ile
6 sınıflı atık görüntü sınıflandırması (cardboard, glass, metal, paper, plastic, trash).
Özgün katkı: **Grad-CAM** ile model yorumlama ve **bozulma dayanıklılığı** testi (bulanıklık, gürültü, karanlık).

## Klasör yapısı

```
├── ortak.py                 ortak yardımcılar: yollar, modeller, Grad-CAM, bozulma fonksiyonları
├── data/
│   ├── ham-data/            ham görseller (sınıf klasörleri, 1533 görsel)
│   └── islenmis-data/       ön işleme çıktısı (repoda yok, defter çalışınca oluşur)
├── preprocessing/
│   └── on_isleme.ipynb      ön işleme (adım adım açıklamalı)
└── models/
    ├── CNN/                 train.ipynb, test.ipynb, model.pt, sonuc.json, output-graphic/
    ├── ResNet18/            (aynı yapı)
    ├── MobileNetV3-Small/   (aynı yapı)
    └── EfficientNet-B0/     (aynı yapı)
```

## Kurulum

Python 3.12+ ve aşağıdaki paketler gerekir (GPU gerekmez, CPU yeterlidir):

```
pip install torch torchvision scikit-learn matplotlib seaborn pillow numpy ipykernel
```

Defterleri açarken, bu paketlerin kurulu olduğu Python yorumlayıcısını (kernel) seçin.

## Çalıştırma sırası

1. `preprocessing/on_isleme.ipynb`: ham veriyi kontrol eder, 160×160'a küçültür, %70/%15/%15 bölür,
   **yalnızca eğitim kümesine** veri artırma uygular ve `data/islenmis-data/` klasörünü oluşturur.
2. `models/<Model>/train.ipynb`: modeli eğitir, en iyi ağırlıkları `model.pt` olarak kaydeder.
3. `models/<Model>/test.ipynb`: test kümesinde değerlendirir; karışıklık matrisi, Grad-CAM,
   bozulma dayanıklılığı üretir ve `sonuc.json` yazar. Grafikler her modelin `output-graphic/` klasörüne kaydedilir.

Eğitilmiş `model.pt` dosyaları repoda mevcuttur; sadece test defterlerini çalıştırmak için önce
ön işleme defterini çalıştırmanız yeterlidir (eğitim gerekmez).

## Yöntem özeti

- Görsel boyutu 160×160, ImageNet ortalama/std ile normalizasyon.
- Bölme: tabakalı %70/%15/%15, seed = 42; tüm modeller aynı bölmeyi kullanır.
- Veri artırma yalnızca eğitimde: çevirme, ±20° döndürme, kırpma, renk oynatma (veri sızıntısını önlemek için bölmeden sonra).
- Kayıp: sınıf ağırlıklı çapraz entropi (label smoothing 0.05); optimizer AdamW; OneCycleLR.
- Model seçimi: doğrulama doğruluğu en yüksek epoch; test kümesi yalnızca son değerlendirmede kullanılır.
- Ölçütler: doğruluk, makro F1, karışıklık matrisi, parametre sayısı, çıkarım süresi.

## Veri seti

6 sınıflı atık görüntü veri seti (cardboard, glass, metal, paper, plastic, trash), 1533 görsel.
Sınıf adları ve sayıları TrashNet ile uyumludur, ancak orijinal kaynak henüz doğrulanmamıştır (TODO: kaynak/atıf eklenecek).
Veri, önceki çalışmadan alınmıştır: [spolatuzelge/DeepLearning](https://github.com/spolatuzelge/DeepLearning/tree/main/Turkcell-Gelecegi-Yazanlar/301).
