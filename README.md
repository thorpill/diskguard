# 🛡️ DiskGuard — SMART Verileri ile SSD/HDD Arıza Riskini Erken Tahmin Eden Çoklu Yapay Zeka Sistemi

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://diskguard.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10%2B-1B365D)
![ML](https://img.shields.io/badge/Models-Random%20Forest%20%7C%20Extra%20Trees%20%7C%20CatBoost-0F766E)
![Dataset](https://img.shields.io/badge/Dataset-Backblaze%202026%20Q2%20(31.9M%20Rows)-2563EB)

**T.C. Hoca Ahmet Yesevi Uluslararası Türk-Kazak Üniversitesi (TÜRTEP)** — Bilgisayar Mühendisliği  
**Ders:** TBML-403-01 Proje-I | **Hazırlayan:** Mehmet Yasin YÜKSEL | **Danışman:** Doç. Dr. Mevlüt ERSOY  
**Canlı Web Paneli:** [https://diskguard.streamlit.app/](https://diskguard.streamlit.app/)

---

## Proje Özeti

**DiskGuard**, ATA/SATA ve SAS depolama birimlerinden (HDD/SSD) elde edilen 4 çekirdek SMART sensörünü (**SMART 5, SMART 9, SMART 187, SMART 197**) kullanarak yaklaşan donanım arızalarını veri kaybı yaşanmadan önce tahmin eden, **durumsuz (*stateless*) ve bellek içi (*in-memory*)** çalışan hibrit bir karar destek sistemidir.

* **Yerel Çevrimdışı İstemci (`gercekclient.py` → `DiskGuard.exe`):** PyInstaller `--onefile` ile paketlenir. Birincil olarak gömülü `smartctl.exe`, yedek olarak Windows yerleşik WMI/PowerShell katmanını kullanır. Sıfır ağ trafiğiyle (*air-gapped*) 3 yapay zeka modelini çevrimdışı çalıştırır.
* **Bulut Web Paneli (`app.py`):** Python `abc.ABC` (OOP/SOLID) mimarisiyle geliştirilmiştir. Yerel donanım erişimi olmayan bulut ortamlarında çökmeden `CloudMockCollector` moduna geçer; **4 sekmeli** arayüzüyle canlı konsensüs analizi, etkileşimli *What-If* sensör simülasyonu, algoritma kıyaslama laboratuvarı ve oturum geçmişi/CSV dışa aktarımı sunar.

---

## Backblaze 2026 Q2 Model Performans Karşılaştırması

Tüm modeller, 91 günlük **Backblaze Hard Drive Test Data (2026 Q2)** arşivindeki **31.968.003** günlük kayıttan toplanan **1.501** gerçek arıza (`failure = 1`) ve 9:1 dengeli örnekleme (`12.008` eğitim / `3.002` katmanlı test) üzerinde aynı bölünme ile eğitilmiştir:

| Algoritma / Yapı | Paradigma | Accuracy | Precision | Recall (FDR) | F1-Skoru | ROC-AUC | FPR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** (`smart_rf_model.pkl`) | Bagging Topluluğu | %93,47 | %63,61 | %81,00 | %71,26 | %91,89 | %5,14 |
| **Extra Trees** (`smart_et_model.pkl`) | Rastgeleleştirilmiş Bagging | %93,30 | %63,79 | %76,33 | %69,50 | %90,69 | %4,81 |
| **CatBoost** (`smart_cb_model.cbm`) | Gradient Boosting | %94,10 | %66,67 | **%82,00** | %73,54 | **%93,64** | %4,55 |
| **3 Model Konsensüs (Soft Voting)** | Hibrit Topluluk | **%94,80** | **%71,30** | %80,33 | **%75,55** | %92,84 | **%3,59** |

---

## Depo Yapısı

```text
diskguard/
├── app.py                     # 4 sekmeli Streamlit web paneli (OOP/ABC + MultiModelPredictor)
├── gercekclient.py            # Yerel çevrimdışı Windows istemcisi (smartctl + WMI + E-01/E-03/E-04)
├── train_models.py            # Backblaze ZIP akış okuyucu ve 3 algoritmalı eğitim hattı
├── smart_rf_model.pkl         # Eğitilmiş Random Forest modeli
├── smart_et_model.pkl         # Eğitilmiş Extra Trees modeli
├── smart_cb_model.cbm         # Eğitilmiş CatBoost modeli
├── model_metrics.json         # Gerçek doğrulama metrikleri, hata matrisleri ve öznitelik önemleri
├── requirements.txt           # Python kütüphane bağımlılıkları
├── .streamlit/config.toml     # Kurumsal web arayüz teması
└── .gitignore                 # Büyük .zip arşivleri ve derleme çıktılarını hariç tutar
