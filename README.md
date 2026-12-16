# 🛡️ DiskGuard — SMART Verileri ile SSD/HDD Arıza Riskini Erken Tahmin Eden Çoklu Yapay Zeka Sistemi

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://diskguard.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10%2B-1B365D)
![ML](https://img.shields.io/badge/Models-Random%20Forest%20%7C%20Extra%20Trees%20%7C%20CatBoost-0F766E)
![Dataset](https://img.shields.io/badge/Dataset-Backblaze%206%20Quarters%20(179.96M%20Rows)-2563EB)
![Leakage](https://img.shields.io/badge/Data%20Leakage-0%20Shared%20Disks%20(Group%20CV)-16A34A)

**Hoca Ahmet Yesevi Uluslararası Türk-Kazak Üniversitesi** — Bilgisayar Mühendisliği  
**Ders:** TBML-403-01 Proje-I | **Hazırlayan:** Mehmet Yasin YÜKSEL | **Danışman:** Doç. Dr. Mevlüt ERSOY  
**Canlı Web Paneli:** [https://diskguard.streamlit.app/](https://diskguard.streamlit.app/)

---

## Proje Özeti

**DiskGuard**, ATA/SATA ve SAS depolama birimlerinden (HDD/SSD) elde edilen **5 çekirdek SMART sensörünü** (**SMART 5, SMART 9, SMART 187, SMART 197, SMART 198**) üç farklı topluluk öğrenmesi algoritmasıyla eşzamanlı analiz ederek yaklaşan donanım arızalarını veri kaybı yaşanmadan önce tahmin eden, **durumsuz (*stateless*) ve bellek içi (*in-memory*)** çalışan hibrit bir karar destek sistemidir.

* **Yerel Çevrimdışı İstemci (`gercekclient.py` → `DiskGuard.exe`):** GitHub Actions CI/CD (`.github/workflows/build_exe.yml`) üzerinden PyInstaller `--onefile` ile temiz Windows ortamında derlenir. Birincil olarak gömülü `smartctl.exe`, yedek olarak Windows yerleşik WMI/PowerShell katmanını kullanır. Sıfır ağ trafiğiyle (*air-gapped*) 3 yapay zeka modelini çevrimdışı çalıştırır.
* **Bulut Web Paneli (`app.py`):** Python `abc.ABC` (OOP/SOLID) mimarisiyle geliştirilmiştir. Yerel donanım erişimi olmayan bulut ortamlarında çökmeden `CloudMockCollector` moduna geçer; **5 sekmeli** arayüzüyle canlı hibrit analiz, etkileşimli *What-If* simülatörü, **XAI kök neden katkı grafiği**, **interaktif ROC/PR eğrileri**, **güvenlik korumalı Toplu CSV Filo Analizi (maks. 5 MB / 10.000 disk, null-byte ve OWASP CSV formül enjeksiyonu korumalı)** ve oturum geçmişi/CSV dışa aktarımı sunar.

---

## 1,5 Yıllık Backblaze Veri Seti ve Sızıntısız Performans Sonuçları

Tüm modeller, **6 ardışık çeyrek** (`2025 Q1 – 2026 Q2`, 546 gün, 7,23 GB sıkıştırılmış arşiv) üzerindeki **179.959.674** satırdan toplanan **6.760 benzersiz gerçek arıza** kaydı ile eğitilmiştir.

* **Sıfır Veri Sızıntısı (*Zero Data Leakage*):** Arızalanan disklerin önceki günlere ait `failure = 0` etiketli **1.918** sızıntılı kaydı sağlıklı havuzundan tamamen temizlenmiş; 9:1 dengeli küme (`67.600` kayıt → `54.080` eğitim / `13.520` test) `serial_number` bazlı **`StratifiedGroupKFold`** ile **0 ortak disk** garantisiyle ayrılmıştır.

| Algoritma / Yapı | Paradigma | Acc% | Prec% | Rec% | F1% | ROC-AUC | PR-AUC | FPR% | Brier | 5-Fold AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** (`smart_rf_model.pkl`) | Bagging Topluluğu | %95,55 | %80,06 | **%73,96** | %76,89 | **%89,97** | %78,67 | %2,05 | **0,0385** | %90,05 ± 0,99 |
| **Extra Trees** (`smart_et_model.pkl`) | Rastgeleleştirilmiş Bagging | %94,02 | **%88,73** | %46,01 | %60,59 | %87,83 | %72,53 | **%0,65** | 0,0562 | %87,17 ± 0,66 |
| **CatBoost** (`smart_cb_model.cbm`) | Gradient Boosting | %95,61 | %80,76 | %73,59 | %77,01 | %89,90 | **%78,71** | %1,95 | 0,0386 | **%90,13 ± 1,16** |
| **3 Model Konsensüs (Soft Voting)** | Hibrit Topluluk | **%95,71** | %82,44 | %72,56 | **%77,18** | %89,77 | %78,18 | %1,72 | 0,0396 | %89,74 ± 1,08 |

---

## Depo Yapısı

```text
diskguard/
├── .github/workflows/
│   └── build_exe.yml          # GitHub Actions: smartmontools kurulumu ve DiskGuard.exe CI/CD derlemesi
├── .streamlit/
│   └── config.toml            # Kurumsal açık tema (#0F766E / #F8FAFC)
├── app.py                     # 5 sekmeli Streamlit web paneli (OOP/ABC + XAI + ROC/PR + Toplu Filo)
├── gercekclient.py            # Yerel çevrimdışı Windows istemcisi (5 sensör + smartctl/WMI + E-01/E-03/E-04)
├── train_models.py            # Çoklu ZIP akış okuyucu, sızıntı temizliği, 5-Fold Group CV ve 3 model eğitimi
├── smart_rf_model.pkl         # Eğitilmiş Random Forest modeli (3,4 MB)
├── smart_et_model.pkl         # Eğitilmiş Extra Trees modeli (979 KB)
├── smart_cb_model.cbm         # Eğitilmiş CatBoost modeli (498 KB)
├── model_metrics.json         # 6 çeyrek metrikleri, 5-Fold CV, hata matrisleri ve ROC/PR eğri noktaları
├── requirements.txt           # Python kütüphane bağımlılıkları
└── .gitignore                 # Büyük .zip arşivleri ve yerel derleme çıktılarını hariç tutar
