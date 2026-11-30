import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import time

import joblib
import numpy as np
import pandas as pd
import sklearn  # PyInstaller bağımlılık taraması için korunur
from catboost import CatBoostClassifier

# ======================================================================
# SABİTLER VE 5 SENSÖRLÜ / 3 MODELLİ ŞEMA (app.py İLE %100 EŞİT)
# ======================================================================
PROJECT_TITLE = (
    "DiskGuard — SMART Verileri ile SSD/HDD Arıza Riskini Erken Tahmin Eden "
    "Çoklu Yapay Zeka Sistemi"
)
WEB_URL = "https://diskguard.streamlit.app/"

FEATURE_COLS = [
    "smart_5_reallocated_sectors",
    "smart_9_power_on_hours",
    "smart_187_uncorrectable_errors",
    "smart_197_pending_sectors",
    "smart_198_offline_uncorrectable",
]

MODEL_REGISTRY = [
    {
        "key": "random_forest",
        "name": "Random Forest",
        "paradigm": "Bagging Topluluğu",
        "file": "smart_rf_model.pkl",
        "type": "sklearn",
    },
    {
        "key": "extra_trees",
        "name": "Extra Trees",
        "paradigm": "Rastgeleleştirilmiş Bagging",
        "file": "smart_et_model.pkl",
        "type": "sklearn",
    },
    {
        "key": "catboost",
        "name": "CatBoost",
        "paradigm": "Gradient Boosting",
        "file": "smart_cb_model.cbm",
        "type": "catboost",
    },
]


def dosya_yolunu_bul(goreceli_yol):
    try:
        temel_yol = sys._MEIPASS
    except Exception:
        temel_yol = os.path.abspath(".")
    return os.path.join(temel_yol, goreceli_yol)


def yonetici_mi():
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def tamsayi_ayristir(metin):
    metin = str(metin).strip().split("/")[0]
    temiz = metin.replace(",", "").replace(".", "")
    eslesme = re.search(r"\d+", temiz)
    return int(eslesme.group()) if eslesme else 0


def smartctl_bul():
    gomulu = dosya_yolunu_bul("smartctl.exe")
    if os.path.exists(gomulu):
        return gomulu
    return shutil.which("smartctl")


def modelleri_yukle():
    yuklenenler = {}
    for cfg in MODEL_REGISTRY:
        tam_yol = dosya_yolunu_bul(cfg["file"])
        if not os.path.exists(tam_yol):
            print(f"[UYARI] {cfg['name']} model dosyası bulunamadı: {cfg['file']}")
            continue
        try:
            if cfg["type"] == "catboost":
                mdl = CatBoostClassifier()
                mdl.load_model(tam_yol)
            else:
                mdl = joblib.load(tam_yol)
            yuklenenler[cfg["key"]] = {**cfg, "model": mdl}
            print(f"[BAŞARILI] {cfg['name']:<14} yüklendi ({cfg['file']})")
        except Exception as e:
            print(f"[UYARI] {cfg['name']} yüklenemedi: {e}")
    return yuklenenler


# ======================================================================
# 1. WINDOWS YERLEŞİK WMI / POWERSHELL YEDEK KATMANI (SATA FALLBACK)
# ======================================================================

def wmi_ham_smart_oku():
    ps_cmd = (
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        "$d = Get-CimInstance -Namespace root\\wmi -ClassName MSStorageDriver_FailurePredictData -ErrorAction SilentlyContinue; "
        "if ($d) { $d | ForEach-Object { "
        "[PSCustomObject]@{ InstanceName = [string]$_.InstanceName; VendorSpecific = [int[]]$_.VendorSpecific } "
        "} | ConvertTo-Json -Compress }"
    )
    sonuc = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_cmd],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
    )
    cikti = (sonuc.stdout or "").strip()
    if not cikti:
        return []
    try:
        veri = json.loads(cikti)
        return [veri] if isinstance(veri, dict) else veri
    except Exception:
        return []


def wmi_byte_ayristir(vs):
    ozellikler = {}
    if not vs or len(vs) < 14:
        return ozellikler
    for i in range(2, min(len(vs) - 11, 362), 12):
        attr_id = vs[i]
        if attr_id == 0:
            continue
        raw_val = vs[i + 5] + (vs[i + 6] << 8) + (vs[i + 7] << 16) + (vs[i + 8] << 24)
        ozellikler[attr_id] = raw_val
    return ozellikler


def windows_diskleri_bul():
    ps_cmd = (
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        "Get-PhysicalDisk | ForEach-Object { "
        "$d = $_; $c = $null; "
        "try { $c = $d | Get-StorageReliabilityCounter -ErrorAction SilentlyContinue } catch {} "
        "$poh = 0; $rerr = 0; $werr = 0; "
        "if ($c) { "
        "if ($null -ne $c.PowerOnHours) { $poh = [int]$c.PowerOnHours } "
        "if ($null -ne $c.ReadErrorsUncorrected) { $rerr = [int]$c.ReadErrorsUncorrected } "
        "if ($null -ne $c.WriteErrorsUncorrected) { $werr = [int]$c.WriteErrorsUncorrected } "
        "} "
        "[PSCustomObject]@{ "
        "DeviceId = [string]$d.DeviceId; "
        "FriendlyName = [string]$d.FriendlyName; "
        "BusType = [string]$d.BusType; "
        "MediaType = [string]$d.MediaType; "
        "PowerOnHours = $poh; "
        "ReadErrorsUncorrected = $rerr; "
        "WriteErrorsUncorrected = $werr "
        "} } | ConvertTo-Json -Compress"
    )
    sonuc = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_cmd],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
    )
    cikti = (sonuc.stdout or "").strip()
    if not cikti:
        return []

    try:
        ham = json.loads(cikti)
        kayitlar = [ham] if isinstance(ham, dict) else ham
    except Exception:
        return []

    wmi_listesi = wmi_ham_smart_oku()
    sata_sayaci = 0
    diskler = []

    for k in kayitlar:
        bus = str(k.get("BusType", "")).upper()
        tur = "NVMe" if "NVME" in bus else "SATA/ATA"
        wmi_smart = {}
        if tur != "NVMe" and sata_sayaci < len(wmi_listesi):
            wmi_smart = wmi_byte_ayristir(wmi_listesi[sata_sayaci].get("VendorSpecific", []))
            sata_sayaci += 1

        diskler.append({
            "kaynak": "windows",
            "yol": f"PhysicalDrive{k.get('DeviceId', '?')}",
            "ad": k.get("FriendlyName", "Fiziksel Disk"),
            "tur": tur,
            "media": k.get("MediaType", "Bilinmiyor"),
            "counters": k,
            "wmi_smart": wmi_smart,
        })
    return diskler


# ======================================================================
# 2. SMARTCTL BİRİNCİL KATMANI
# ======================================================================

def smartctl_diskleri_bul(smartctl_yolu):
    diskler = []
    sonuc = subprocess.run([smartctl_yolu, "--scan"], capture_output=True, text=True, check=False)
    cikti = (sonuc.stdout or "").strip()
    for satir in cikti.splitlines():
        satir = satir.strip()
        if not satir or satir.startswith("#"):
            continue
        parcalar = satir.split("#", 1)
        komut = parcalar[0].strip().split()
        yorum = parcalar[1].strip() if len(parcalar) > 1 else ""
        if not komut:
            continue
        yol = komut[0]
        tip_arg = None
        if "-d" in komut:
            idx = komut.index("-d")
            if idx + 1 < len(komut):
                tip_arg = komut[idx + 1]
        tur = "NVMe" if "nvme" in f"{yol} {tip_arg or ''} {yorum}".lower() else "SATA/ATA"
        diskler.append({
            "kaynak": "smartctl",
            "yol": yol,
            "ad": f"{yol} ({tur})",
            "tip_arg": tip_arg,
            "tur": tur,
        })
    return diskler


# ======================================================================
# 3. ANALİZ MOTORU (5 SENSÖR + 3 MODEL KONSENSÜS + E-04 NVMe KORUMASI)
# ======================================================================

def nvme_kapsam_disi_uyarisi(etiket):
    print(f"[{etiket} - BİLGİ E-04] NVMe arayüzlü depolama birimi tespit edildi.")
    print(
        "  • DiskGuard'ın mevcut sürümü (Proje-I) yalnızca ATA/SATA ve SAS SMART\n"
        "    öznitelikleri (ID 5, 9, 187, 197, 198) üzerinde eğitilmiş 3 yapay zeka\n"
        "    modeli (Random Forest, Extra Trees, CatBoost) ile analiz yapmaktadır.\n"
        "  • NVMe SSD'ler farklı firmware sağlık yapısına (Percentage Used, Available\n"
        "    Spare vb.) sahip olduğundan sahte tahmin üretilmemesi için bu disk atlandı.\n"
        "  • Ayrı veri seti ve NVMe yapay zeka modeli Proje-II sürümünde eklenecektir.\n"
        f"  • Etkileşimli simülasyon için web paneli: {WEB_URL}"
    )


def risk_bandi_ve_aksiyon(konsensus_risk, konsensus_karar):
    if konsensus_karar == 1:
        band = "KRİTİK RİSK" if konsensus_risk >= 70.0 else "YÜKSEK RİSK"
        aksiyon = "Kritik veri kaybı riski! Verileri DERHAL yedekleyin ve disk değişimi planlayın."
    elif konsensus_risk >= 30.0:
        band = "DİKKAT / İZLEME"
        aksiyon = "Erken yıpranma belirtisi. Yedeklerinizi doğrulayın ve SMART artışını izleyin."
    else:
        band = "DÜŞÜK RİSK (SAĞLIKLI)"
        aksiyon = "Sensörler güvenli sınırda. Rutin kontrollerle normal kullanıma devam edebilirsiniz."
    return band, aksiyon


def sata_coklu_model_skorla_ve_yazdir(etiket, veriler, modeller):
    print(f"[{etiket}] Tür: SATA/ATA HDD-SSD (5 Sensör • 3 Model Konsensüs: RF + Extra Trees + CatBoost)")
    print(
        f"  • SMART 5   (Reallocated Sectors)   : {veriler['smart_5_reallocated_sectors']}\n"
        f"  • SMART 9   (Power-On Hours)        : {veriler['smart_9_power_on_hours']} saat\n"
        f"  • SMART 187 (Uncorrectable Errors)  : {veriler['smart_187_uncorrectable_errors']}\n"
        f"  • SMART 197 (Pending Sectors)       : {veriler['smart_197_pending_sectors']}\n"
        f"  • SMART 198 (Offline Uncorrectable) : {veriler['smart_198_offline_uncorrectable']}"
    )
    time.sleep(0.35)

    df_anlik = pd.DataFrame([{col: int(veriler.get(col, 0)) for col in FEATURE_COLS}])

    probas = []
    kritik_oy = 0

    print(f"\n[{etiket}] 3 Yapay Zeka Modeli Değerlendirmesi:")
    print(f"  {'Algoritma':<18} {'Paradigma':<28} {'Risk':>8}  {'Karar':<12} {'Süre':>7}")
    print(f"  {'-' * 77}")

    for cfg in MODEL_REGISTRY:
        key = cfg["key"]
        if key not in modeller:
            continue
        mdl = modeller[key]["model"]

        t0 = time.perf_counter()
        risk_olasiligi = float(mdl.predict_proba(df_anlik)[0][1] * 100.0)
        karar = int(risk_olasiligi >= 50.0)
        sure_ms = (time.perf_counter() - t0) * 1000.0

        probas.append(risk_olasiligi)
        kritik_oy += karar
        karar_metni = "KRİTİK RİSK" if karar == 1 else "SAĞLIKLI"
        print(
            f"  {cfg['name']:<18} {cfg['paradigm']:<28} "
            f"%{risk_olasiligi:>6.2f}  {karar_metni:<12} {sure_ms:>5.1f}ms"
        )

    toplam_model = len(probas)
    konsensus_risk = float(np.mean(probas))
    konsensus_karar = int(konsensus_risk >= 50.0)
    band, aksiyon = risk_bandi_ve_aksiyon(konsensus_risk, konsensus_karar)

    print(f"  {'-' * 77}")
    if konsensus_karar == 1:
        print(
            f"[{etiket}] KONSENSÜS SONUÇ: ⚠️ KRİTİK ARIZA BEKLENİYOR! "
            f"(Ortak Risk: %{konsensus_risk:.2f} | Uzlaşma: {kritik_oy}/{toplam_model} Kritik)"
        )
    else:
        print(
            f"[{etiket}] KONSENSÜS SONUÇ: ✅ Donanımsal Olarak SAĞLIKLI. "
            f"(Ortak Risk: %{konsensus_risk:.2f} | Uzlaşma: {toplam_model - kritik_oy}/{toplam_model} Sağlıklı)"
        )
    print(f"[{etiket}] Risk Bandı : {band}")
    print(f"[{etiket}] Öneri      : {aksiyon}")


def diski_analiz_et(disk, smartctl_yolu, modeller):
    etiket = f"{disk['yol']} — {disk['ad']}"
    print(f"\n{'-' * 79}")

    if disk["tur"] == "NVMe":
        nvme_kapsam_disi_uyarisi(etiket)
        return

    print(f"[{etiket}] SMART sensörleri okunuyor...")

    if disk["kaynak"] == "windows":
        c = disk["counters"]
        wmi = disk.get("wmi_smart", {})
        if not wmi and int(c.get("PowerOnHours", 0)) == 0:
            print(
                f"[{etiket} - UYARI] Windows WMI üzerinden ham SMART öznitelikleri alınamadı; "
                "sahte tahmin üretilmedi. Doğrudan okuma için smartctl.exe önerilir."
            )
            return

        veriler = {
            "smart_5_reallocated_sectors": int(wmi.get(5, 0)),
            "smart_9_power_on_hours": int(wmi.get(9, c.get("PowerOnHours", 0))),
            "smart_187_uncorrectable_errors": int(
                wmi.get(187, int(c.get("ReadErrorsUncorrected", 0)) + int(c.get("WriteErrorsUncorrected", 0)))
            ),
            "smart_197_pending_sectors": int(wmi.get(197, 0)),
            "smart_198_offline_uncorrectable": int(wmi.get(198, 0)),
        }
        sata_coklu_model_skorla_ve_yazdir(etiket, veriler, modeller)
        return

    # smartctl.exe birincil akışı
    komut = (
        [smartctl_yolu, "-A", "-d", disk["tip_arg"], disk["yol"]]
        if disk.get("tip_arg")
        else [smartctl_yolu, "-A", disk["yol"]]
    )
    sonuc = subprocess.run(komut, capture_output=True, text=True, check=False)
    cikti = sonuc.stdout or ""
    if not cikti.strip() or "SMART support is: Disabled" in cikti:
        print(f"[{etiket} - HATA E-03] Disk SMART desteklemiyor veya BIOS'ta kapalı.")
        return

    if "Percentage Used:" in cikti or "Critical Warning:" in cikti or "SMART/Health Information (NVMe Log" in cikti:
        nvme_kapsam_disi_uyarisi(etiket)
        return

    veriler = {col: 0 for col in FEATURE_COLS}
    veri_bulundu = False

    for satir in cikti.splitlines():
        s = satir.split()
        if len(s) < 10:
            continue
        if "Reallocated_Sector_Ct" in satir:
            veriler["smart_5_reallocated_sectors"] = tamsayi_ayristir(s[9])
            veri_bulundu = True
        elif "Power_On_Hours" in satir:
            veriler["smart_9_power_on_hours"] = tamsayi_ayristir(s[9])
            veri_bulundu = True
        elif "Reported_Uncorrect" in satir:
            veriler["smart_187_uncorrectable_errors"] = tamsayi_ayristir(s[9])
            veri_bulundu = True
        elif "Current_Pending_Sector" in satir:
            veriler["smart_197_pending_sectors"] = tamsayi_ayristir(s[9])
            veri_bulundu = True
        elif "Offline_Uncorrectable" in satir:
            veriler["smart_198_offline_uncorrectable"] = tamsayi_ayristir(s[9])
            veri_bulundu = True

    if not veri_bulundu:
        print(f"[{etiket} - UYARI] Hedef SMART özellikleri (ID 5 / 9 / 187 / 197 / 198) okunamadı; tahmin üretilmedi.")
        return

    sata_coklu_model_skorla_ve_yazdir(etiket, veriler, modeller)


# ======================================================================
# ANA AKIŞ
# ======================================================================
def main():
    print("=" * 79)
    print(f" {PROJECT_TITLE}")
    print(" Yerel Çevrimdışı İstemci — 5 Sensör • 3 Model Konsensüs (RF + ET + CatBoost)")
    print("=" * 79)

    modeller = modelleri_yukle()
    if not modeller:
        print("\n[HATA] Hiçbir yapay zeka modeli yüklenemedi!")
        input("\nÇıkmak için ENTER tuşuna basın...")
        sys.exit(1)

    print(f"[BİLGİ] Aktif Yapay Zeka Motoru: {len(modeller)}/{len(MODEL_REGISTRY)} model hazır.")

    smartctl_yolu = smartctl_bul()
    if smartctl_yolu:
        print(f"[BAŞARILI] Birincil Donanım Katmanı: smartctl ({smartctl_yolu})\n")
    else:
        print("[BİLGİ] Harici smartctl.exe bulunamadı -> Yedek Windows WMI/PowerShell Katmanı aktif.\n")

    if not yonetici_mi():
        print("[HATA E-01] Donanım erişimi REDDEDİLDİ! Lütfen 'Yönetici Olarak Çalıştırın'.")
        input("\nÇıkmak için ENTER tuşuna basın...")
        sys.exit(1)

    print("[İŞLEM] Sisteme bağlı fiziksel diskler ve arayüz türleri taranıyor...")
    fiziksel_diskler = smartctl_diskleri_bul(smartctl_yolu) if smartctl_yolu else []
    if not fiziksel_diskler:
        if smartctl_yolu:
            print("[BİLGİ] smartctl disk listesi boş döndü -> Yedek Windows WMI/PowerShell katmanına geçiliyor...")
        fiziksel_diskler = windows_diskleri_bul()

    if not fiziksel_diskler:
        print("[UYARI] Sistemde test edilebilecek fiziksel disk bulunamadı.")
    elif len(fiziksel_diskler) == 1:
        tek = fiziksel_diskler[0]
        durum_etiket = "ML Destekli" if tek["tur"] != "NVMe" else "Bu Sürümde Desteklenmiyor"
        print(
            f"[BİLGİ] Tek fiziksel disk tespit edildi: {tek['yol']} — {tek['ad']} "
            f"[{tek['tur']} | {durum_etiket}]"
        )
        diski_analiz_et(tek, smartctl_yolu, modeller)
    else:
        print(f"\n[BİLGİ] Sistemde {len(fiziksel_diskler)} adet fiziksel disk tespit edildi:")
        for i, disk in enumerate(fiziksel_diskler):
            durum_etiket = "ML Destekli" if disk["tur"] != "NVMe" else "Kapsam Dışı / Proje-II"
            print(f"  {i + 1}. {disk['yol']} — {disk['ad']} [{disk['tur']} | {durum_etiket}]")
        print(f"  {len(fiziksel_diskler) + 1}. Tüm desteklenen diskleri sırayla tara")

        secim = input(f"\nSeçiminiz (1-{len(fiziksel_diskler) + 1}): ").strip()
        try:
            secim_idx = int(secim)
            if 1 <= secim_idx <= len(fiziksel_diskler):
                diski_analiz_et(fiziksel_diskler[secim_idx - 1], smartctl_yolu, modeller)
            elif secim_idx == len(fiziksel_diskler) + 1:
                for disk in fiziksel_diskler:
                    diski_analiz_et(disk, smartctl_yolu, modeller)
            else:
                print("[HATA] Geçersiz bir rakam girdiniz.")
        except ValueError:
            print("[HATA] Lütfen sadece rakam giriniz.")

    input("\nİşlem tamamlandı. Çıkmak için ENTER tuşuna basın...")


if __name__ == "__main__":
    main()