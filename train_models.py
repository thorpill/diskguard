import io
import json
import os
import time
import zipfile
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# ==============================================================================
# YAPILANDIRMA
# ==============================================================================
ZIP_PATH = "data_Q2_2026.zip"
RANDOM_STATE = 42
HEALTHY_PER_DAY_CAP = 1200     # Her günden en fazla alınacak sağlıklı örnek (RAM dostu)
HEALTHY_TO_FAIL_RATIO = 9      # Final veri setinde sağlıklı / arızalı oranı (9:1 -> %10 arıza)

BACKBLAZE_COL_MAP = {
    "smart_5_raw": "smart_5_reallocated_sectors",
    "smart_9_raw": "smart_9_power_on_hours",
    "smart_187_raw": "smart_187_uncorrectable_errors",
    "smart_197_raw": "smart_197_pending_sectors",
}
REQUIRED_RAW_COLS = ["failure"] + list(BACKBLAZE_COL_MAP.keys())
FEATURE_COLS = list(BACKBLAZE_COL_MAP.values())


# ==============================================================================
# 1. ZIP ARŞİVİNİ AÇMADAN AKILLI VERİ OKUMA
# ==============================================================================
def load_backblaze_from_zip(zip_path: str):
    if not os.path.exists(zip_path):
        raise FileNotFoundError(
            f"'{zip_path}' bulunamadı. Dosyayı proje klasörüne taşıyıp tekrar çalıştırın."
        )

    rng = np.random.default_rng(RANDOM_STATE)
    failed_frames = []
    healthy_frames = []
    total_rows_scanned = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_files = sorted(
            f for f in zf.namelist()
            if f.lower().endswith(".csv")
            and "__macosx" not in f.lower()
            and not os.path.basename(f).startswith("._")
        )

        if not csv_files:
            raise ValueError("ZIP içinde okunabilir .csv dosyası bulunamadı.")

        print(f"[BİLGİ] Arşivde {len(csv_files)} günlük CSV dosyası tespit edildi.")
        print("[İŞLEM] Veriler ZIP açılmadan akış halinde okunuyor (yaklaşık 1-2 dakika)...")

        for idx, csv_name in enumerate(csv_files, start=1):
            with zf.open(csv_name) as f:
                df_day = pd.read_csv(
                    f,
                    usecols=lambda c: c in REQUIRED_RAW_COLS,
                    low_memory=False,
                )

            total_rows_scanned += len(df_day)

            # Eksik sütun varsa 0 ile tamamla
            for col in REQUIRED_RAW_COLS:
                if col not in df_day.columns:
                    df_day[col] = np.nan

            df_day["failure"] = pd.to_numeric(df_day["failure"], errors="coerce").fillna(0).astype(np.int8)

            # gercekclient.py ile uyum: SMART 5 veya SMART 9'dan en az biri dolu olmalı
            valid_mask = df_day["smart_5_raw"].notna() | df_day["smart_9_raw"].notna()
            df_day = df_day.loc[valid_mask, REQUIRED_RAW_COLS]

            # 1) Tüm gerçek arıza kayıtlarını koru
            day_fail = df_day[df_day["failure"] == 1]
            if not day_fail.empty:
                failed_frames.append(day_fail)

            # 2) Sağlıklı kayıtlardan gün bazlı temsili örnek al
            day_ok = df_day[df_day["failure"] == 0]
            if not day_ok.empty:
                take_n = min(HEALTHY_PER_DAY_CAP, len(day_ok))
                day_ok_sample = day_ok.sample(
                    n=take_n,
                    random_state=int(rng.integers(0, 1_000_000)),
                )
                healthy_frames.append(day_ok_sample)

            if idx % 10 == 0 or idx == len(csv_files):
                fail_so_far = sum(len(x) for x in failed_frames)
                print(
                    f"  -> {idx:02d}/{len(csv_files)} dosya işlendi | "
                    f"Taranan satır: {total_rows_scanned:,} | "
                    f"Toplanan arıza (failure=1): {fail_so_far:,}"
                )

    df_fail = pd.concat(failed_frames, ignore_index=True)
    df_healthy_pool = pd.concat(healthy_frames, ignore_index=True)

    if len(df_fail) < 20:
        raise RuntimeError(f"Yeterli arıza kaydı bulunamadı ({len(df_fail)} satır).")

    target_healthy_n = min(len(df_healthy_pool), len(df_fail) * HEALTHY_TO_FAIL_RATIO)
    df_healthy = df_healthy_pool.sample(n=target_healthy_n, random_state=RANDOM_STATE)

    df_all = pd.concat([df_fail, df_healthy], ignore_index=True)
    df_all = df_all.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)

    # Sütunları DiskGuard şemasına dönüştür ve NaN -> 0 (tamsayı) yap
    df_all = df_all.rename(columns=BACKBLAZE_COL_MAP)
    for col in FEATURE_COLS:
        df_all[col] = (
            pd.to_numeric(df_all[col], errors="coerce")
            .fillna(0)
            .clip(lower=0)
            .astype(np.int64)
        )

    meta = {
        "dataset_source": f"Backblaze Hard Drive Test Data — 2026 Q2 ({os.path.basename(zip_path)})",
        "total_days_processed": len(csv_files),
        "total_rows_scanned": int(total_rows_scanned),
        "failure_count_total": int(len(df_fail)),
        "healthy_count_sampled": int(len(df_healthy)),
        "total_dataset_size": int(len(df_all)),
        "features": FEATURE_COLS,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    return df_all, meta


# ==============================================================================
# 2. METRİK HESAPLAMA YARDIMCISI
# ==============================================================================
def evaluate_predictions(y_true, y_pred, y_proba):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr = (fp / (fp + tn)) * 100.0 if (fp + tn) > 0 else 0.0
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred) * 100.0), 2),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0) * 100.0), 2),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0) * 100.0), 2),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0) * 100.0), 2),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba) * 100.0), 2),
        "fpr": round(float(fpr), 2),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def normalize_importances(raw_values):
    arr = np.array(raw_values, dtype=float)
    total = arr.sum()
    if total <= 0:
        return {col: 25.0 for col in FEATURE_COLS}
    pcts = (arr / total) * 100.0
    return {col: round(float(val), 2) for col, val in zip(FEATURE_COLS, pcts)}


def measure_single_inference_ms(model, sample_df, runs=50):
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model.predict_proba(sample_df)
    elapsed_ms = ((time.perf_counter() - t0) / runs) * 1000.0
    return round(float(elapsed_ms), 2)


# ==============================================================================
# 3. ANA EĞİTİM VE KIYASLAMA HATTI
# ==============================================================================
def main():
    print("=" * 72)
    print(" DiskGuard — 3 Algoritmalı (RF / Extra Trees / CatBoost) Eğitim Hattı")
    print("=" * 72)

    df_all, meta = load_backblaze_from_zip(ZIP_PATH)
    X = df_all[FEATURE_COLS]
    y = df_all["failure"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    meta["train_samples"] = int(len(X_train))
    meta["test_samples"] = int(len(X_test))

    print(
        f"\n[HAZIR] Eğitim seti: {len(X_train):,} | Test seti: {len(X_test):,} "
        f"(Test arıza: {int(y_test.sum()):,}, Test sağlıklı: {int((y_test == 0).sum()):,})\n"
    )

    sample_row = X_test.iloc[[0]]
    results = {"metadata": meta, "models": {}}
    probas_for_ensemble = []

    # ------------------------------------------------------------------
    # MODEL 1: RANDOM FOREST (Bagging)
    # ------------------------------------------------------------------
    print("[1/3] Random Forest eğitiliyor...")
    t0 = time.perf_counter()
    rf_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=14,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)
    rf_train_sec = round(time.perf_counter() - t0, 2)

    rf_pred = rf_model.predict(X_test)
    rf_proba = rf_model.predict_proba(X_test)[:, 1]
    probas_for_ensemble.append(rf_proba)

    joblib.dump(rf_model, "smart_rf_model.pkl", compress=3)
    results["models"]["random_forest"] = {
        "display_name": "Random Forest",
        "paradigm": "Bagging (Karar Ağacı Topluluğu)",
        "model_file": "smart_rf_model.pkl",
        "train_time_sec": rf_train_sec,
        "inference_time_ms": measure_single_inference_ms(rf_model, sample_row),
        "feature_importances": normalize_importances(rf_model.feature_importances_),
        **evaluate_predictions(y_test, rf_pred, rf_proba),
    }

    # ------------------------------------------------------------------
    # MODEL 2: EXTRA TREES (Extremely Randomized Trees)
    # ------------------------------------------------------------------
    print("[2/3] Extra Trees eğitiliyor...")
    t0 = time.perf_counter()
    et_model = ExtraTreesClassifier(
        n_estimators=150,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    et_model.fit(X_train, y_train)
    et_train_sec = round(time.perf_counter() - t0, 2)

    et_pred = et_model.predict(X_test)
    et_proba = et_model.predict_proba(X_test)[:, 1]
    probas_for_ensemble.append(et_proba)

    joblib.dump(et_model, "smart_et_model.pkl", compress=3)
    results["models"]["extra_trees"] = {
        "display_name": "Extra Trees",
        "paradigm": "Rastgeleleştirilmiş Bagging",
        "model_file": "smart_et_model.pkl",
        "train_time_sec": et_train_sec,
        "inference_time_ms": measure_single_inference_ms(et_model, sample_row),
        "feature_importances": normalize_importances(et_model.feature_importances_),
        **evaluate_predictions(y_test, et_pred, et_proba),
    }

    # ------------------------------------------------------------------
    # MODEL 3: CATBOOST (Gradient Boosting)
    # ------------------------------------------------------------------
    print("[3/3] CatBoost eğitiliyor...")
    t0 = time.perf_counter()
    cb_model = CatBoostClassifier(
        iterations=350,
        depth=6,
        learning_rate=0.05,
        auto_class_weights="Balanced",
        eval_metric="AUC",
        random_seed=RANDOM_STATE,
        verbose=False,
    )
    cb_model.fit(X_train, y_train)
    cb_train_sec = round(time.perf_counter() - t0, 2)

    cb_pred = cb_model.predict(X_test).astype(int)
    cb_proba = cb_model.predict_proba(X_test)[:, 1]
    probas_for_ensemble.append(cb_proba)

    cb_model.save_model("smart_cb_model.cbm")
    results["models"]["catboost"] = {
        "display_name": "CatBoost",
        "paradigm": "Gradient Boosting (Simetrik Ağaçlar)",
        "model_file": "smart_cb_model.cbm",
        "train_time_sec": cb_train_sec,
        "inference_time_ms": measure_single_inference_ms(cb_model, sample_row),
        "feature_importances": normalize_importances(cb_model.get_feature_importance()),
        **evaluate_predictions(y_test, cb_pred, cb_proba),
    }

    # ------------------------------------------------------------------
    # ORTAK KONSENSÜS (3 MODEL YUMUŞAK OYLAMA / SOFT VOTING)
    # ------------------------------------------------------------------
    ens_proba = np.mean(probas_for_ensemble, axis=0)
    ens_pred = (ens_proba >= 0.50).astype(int)
    results["ensemble"] = {
        "display_name": "3 Model Konsensüs (Soft Voting)",
        "paradigm": "Hibrit Topluluk (RF + ET + CatBoost)",
        **evaluate_predictions(y_test, ens_pred, ens_proba),
    }

    with open("model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # ÖZET TABLO VE DOSYA BOYUTLARI
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print(f"{'Algoritma':<28} {'Acc%':>7} {'Prec%':>7} {'Rec%':>7} {'F1%':>7} {'AUC%':>7} {'FPR%':>7}")
    print("-" * 78)
    for key in ["random_forest", "extra_trees", "catboost"]:
        m = results["models"][key]
        print(
            f"{m['display_name']:<28} {m['accuracy']:>7.2f} {m['precision']:>7.2f} "
            f"{m['recall']:>7.2f} {m['f1_score']:>7.2f} {m['roc_auc']:>7.2f} {m['fpr']:>7.2f}"
        )
    e = results["ensemble"]
    print("-" * 78)
    print(
        f"{e['display_name']:<28} {e['accuracy']:>7.2f} {e['precision']:>7.2f} "
        f"{e['recall']:>7.2f} {e['f1_score']:>7.2f} {e['roc_auc']:>7.2f} {e['fpr']:>7.2f}"
    )
    print("=" * 78)

    # Hızlı doğrulama (3 örnek senaryo)
    print("\n[DOĞRULAMA] 3 Örnek Senaryoda Model Çıktıları:")
    senaryolar = [
        ("Sağlıklı Disk",      {"smart_5_reallocated_sectors": 0,  "smart_9_power_on_hours": 4200,  "smart_187_uncorrectable_errors": 0, "smart_197_pending_sectors": 0}),
        ("Erken Yıpranma",     {"smart_5_reallocated_sectors": 6,  "smart_9_power_on_hours": 18500, "smart_187_uncorrectable_errors": 1, "smart_197_pending_sectors": 2}),
        ("Kritik Arızalı Disk",{"smart_5_reallocated_sectors": 48, "smart_9_power_on_hours": 32000, "smart_187_uncorrectable_errors": 9, "smart_197_pending_sectors": 16}),
    ]
    for ad, veri in senaryolar:
        df_s = pd.DataFrame([veri])
        p_rf = rf_model.predict_proba(df_s)[0][1] * 100
        p_et = et_model.predict_proba(df_s)[0][1] * 100
        p_cb = cb_model.predict_proba(df_s)[0][1] * 100
        print(f"  • {ad:<20} -> RF: %{p_rf:5.1f} | Extra Trees: %{p_et:5.1f} | CatBoost: %{p_cb:5.1f}")

    print("\n[ÜRETİLEN DOSYALAR]")
    for fname in ["smart_rf_model.pkl", "smart_et_model.pkl", "smart_cb_model.cbm", "model_metrics.json"]:
        kb = os.path.getsize(fname) / 1024.0
        print(f"  ✓ {fname:<24} ({kb:,.1f} KB)")


if __name__ == "__main__":
    main()