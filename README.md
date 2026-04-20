# Histogram Matching Project / Histogram Eşleştirme Projesi

A Python project that compares classic and improved histogram matching methods on grayscale images.  
Gri tonlamalı görüntüler üzerinde klasik ve geliştirilmiş histogram eşleştirme yöntemlerini karşılaştıran bir Python projesi.

---

## Methods / Yöntemler

- **Classic Match**: Maps source image intensities to match the reference CDF using standard histogram matching.  
  Kaynak görüntünün histogramını referans görüntünün CDF'sine göre standart şekilde eşleştirir.

- **Improved Match**: Applies Gaussian smoothing to the reference histogram to avoid harsh intensity spikes in the output.  
  Referans histogramına Gaussian yumuşatma uygulayarak sert yoğunluk sıçramalarını önler.

---

## Experiments / Deneyler

| Experiment / Deney | Description / Açıklama |
|--------------------|------------------------|
| Experiment 1 | Synthetic (randomly generated) images / Sentetik (rastgele üretilmiş) görüntüler |
| Experiment 2 | Standard test images (cameraman & coins) / Standart test görüntüleri |
| Experiment 3 | Real image with artificially darkened source / Gerçek görüntü (yapay olarak koyultulmuş kaynak) |

Each experiment produces 3 figures: comparison, smoothed histogram, and CDF.  
Her deney için 3 grafik üretilir: karşılaştırma, yumuşatılmış histogram ve CDF.

---

## Installation / Kurulum

```bash
pip install numpy scipy scikit-image opencv-python matplotlib
```

## Usage / Kullanım

```bash
python main.py
```

Results are saved to the `results/` folder. / Sonuçlar `results/` klasörüne kaydedilir.

---

## Project Structure / Proje Yapısı

```
histogram_project/
├── histogram/
│   ├── matching.py   # Matching algorithms / Eşleştirme algoritmaları
│   ├── plotting.py   # Visualization functions / Görselleştirme fonksiyonları
│   └── utils.py
├── experiments.py    # Experiment definitions / Deney tanımları
├── main.py           # Entry point / Giriş noktası
├── images/           # Source images / Kaynak görüntüler
└── results/          # Generated figures / Üretilen grafikler
```
