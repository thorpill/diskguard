import json
import os
import re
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
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold

# ==============================================================================
# YAPILANDIRMA — 6 ÇEYREK (1,5 YIL) & 5 ÇEKİRDEK SMART SENSÖRÜ
# ==============================================================================
RANDOM_STATE = 42
HEALTHY_PER_DAY_CAP = 350      # 546 gün x 350 ≈ 191K sağlıklı aday (RAM dostu)
HEALTHY_TO_FAIL_RATIO = 9      # Final dengeli dağılım: 9 sağlıklı : 1 arızalı (%10 arıza)
FAIL_CLASS_WEIGHT = 2.5        # Sağlıklı disklerde düşük sahte risk + yüksek F1/Recall dengesi

BACKBLAZE_COL_MAP = {
    "smart_5_raw": "smart_5_reallocated_sectors",
    "smart_9_raw": "smart_9_power_on_hours",
    "smart_187_raw": "smart_187_uncorrectable_errors",
    "smart_197_raw": "smart_197_pending_sectors",
    "smart_198_raw": "smart_198_offline_uncorrectable",
}
SMART_RAW_COLS = list(BACKBLAZE_COL_MAP.keys())
REQUIRED_RAW_COLS = ["serial_number", "failure"] + SMART_RAW_COLS
FEATURE_COLS = list(BACKBLAZE_COL_MAP.values())


# ==============================================================================
# 1. ÇOKLU ZIP KEŞFİ VE KRONOLOJİK SIRALAMA
# ==============================================================================
def discover_backblaze_zips(directory: str = "."):
    candidates = [
        f for f in os.listdir(directory)
        if f.lower().endswith(".zip") and os.path.isfile(os.path.join(directory, f))
    ]

    def sort_key(fname: str):
        m = re.search(r"Q([1-4])[_\- ]*(\d{4})", fname, re.IGNORECASE)
        if m:
            return (int(m.group(2)), int(m.group(1)), fname.lower())
        m2 = re.search(r"(\d{4})[_\- ]*Q([1-4])", fname, re.IGNORECASE)
        if m2:
            return (int(m2.group(1)), int(m2.group(2)), fname.lower())
        return (9999, 9, fname.lower())

    valid_zips = []
    for fname in sorted(candidates, key=sort_key):
        try:
            with zipfile.ZipFile(fname, "r") as zf:
                has_csv = any(
                    n.lower().endswith(".csv")
                    and "__macosx" not in n.lower()
                    and not os.path.basename(n).startswith("._")
                    for n in zf.namelist()
                )
                if has_csv:
                    valid_zips.append(fname)
        except zipfile.BadZipFile:
            print(f"[UYARI] Bozuk ZIP atlandı: {fname}")

    if not valid_zips:
        raise FileNotFoundError(
            "Proje klasöründe okunabilir Backblaze .zip dosyası bulunamadı."
        )
    return valid_zips


# ==============================================================================
# 2. ÇOKLU ZIP AKIŞ OKUYUCU + ETİKET GÜRÜLTÜSÜ TEMİZLİĞİ
# ==============================================================================
def load_all_backblaze_zips(zip_paths: list):
    rng = np.random.default_rng(RANDOM_STATE)
    failed_frames = []
    healthy_frames = []
    failed_serials = set()
    total_rows_scanned = 0
    total_days_processed = 0
    quarter_summaries = []

    print(f"[BİLGİ] Tespit edilen Backblaze arşivleri ({len(zip_paths)} adet):")
    for zp in zip_paths:
        gb = os.path.getsize(zp) / (1024 ** 3)
        print(f"  • {zp} ({gb:.2f} GB)")

    print("\n[İŞLEM] Arşivler diske açılmadan akış halinde okunuyor...")
    t_load_start = time.perf_counter()

    for z_idx, zp in enumerate(zip_paths, start=1):
        q_rows = 0
        q_fails = 0

        with zipfile.ZipFile(zp, "r") as zf:
            csv_files = sorted(
                f for f in zf.namelist()
                if f.lower().endswith(".csv")
                and "__macosx" not in f.lower()
                and not os.path.basename(f).startswith("._")
            )
            print(f"\n[{z_idx}/{len(zip_paths)}] {zp} ({len(csv_files)} gün) işleniyor...")

            for d_idx, csv_name in enumerate(csv_files, start=1):
                with zf.open(csv_name) as f:
                    df_day = pd.read_csv(
                        f,
                        usecols=lambda c: c in REQUIRED_RAW_COLS,
                        dtype={"serial_number": str},
                        low_memory=False,
                    )

                day_len = len(df_day)
                total_rows_scanned += day_len
                q_rows += day_len
                total_days_processed += 1

                for col in REQUIRED_RAW_COLS:
                    if col not in df_day.columns:
                        df_day[col] = np.nan

                df_day = df_day[df_day["serial_number"].notna()].copy()
                df_day["serial_number"] = df_day["serial_number"].str.strip()
                df_day["failure"] = (
                    pd.to_numeric(df_day["failure"], errors="coerce")
                    .fillna(0)
                    .astype(np.int8)
                )

                # SMART 5 veya SMART 9'dan en az biri raporlanmış olmalı
                valid_mask = df_day["smart_5_raw"].notna() | df_day["smart_9_raw"].notna()
                df_day = df_day.loc[valid_mask, REQUIRED_RAW_COLS]

                # Sayısal dönüşüm (RAM optimizasyonu için döngü içinde int64)
                for col in SMART_RAW_COLS:
                    df_day[col] = (
                        pd.to_numeric(df_day[col], errors="coerce")
                        .fillna(0)
                        .clip(lower=0)
                        .astype(np.int64)
                    )

                # 1) Tüm gerçek arızaları topla ve seri numaralarını işaretle
                day_fail = df_day[df_day["failure"] == 1]
                if not day_fail.empty:
                    failed_frames.append(day_fail)
                    failed_serials.update(day_fail["serial_number"].tolist())
                    q_fails += len(day_fail)

                # 2) Sağlıklı kayıtlardan gün bazlı temsili örnek al
                day_ok = df_day[df_day["failure"] == 0]
                if not day_ok.empty:
                    take_n = min(HEALTHY_PER_DAY_CAP, len(day_ok))
                    healthy_frames.append(
                        day_ok.sample(
                            n=take_n,
                            random_state=int(rng.integers(0, 1_000_000)),
                        )
                    )

                if d_idx % 30 == 0 or d_idx == len(csv_files):
                    print(
                        f"    -> {d_idx:02d}/{len(csv_files)} gün | "
                        f"Çeyrek satır: {q_rows:,} | Çeyrek arıza: {q_fails:,}"
                    )

        quarter_summaries.append({
            "file": os.path.basename(zp),
            "days": len(csv_files),
            "rows_scanned": int(q_rows),
            "failures": int(q_fails),
        })

    load_sec = round(time.perf_counter() - t_load_start, 1)
    print(f"\n[BİLGİ] Tüm arşivler {load_sec} saniyede okundu. Temizlik ve gruplama yapılıyor...")

    # Benzersiz arızalı diskler (aynı seri no iki kez failure=1 yazdıysa son kaydı tut)
    df_fail_raw = pd.concat(failed_frames, ignore_index=True)
    raw_failure_events = len(df_fail_raw)
    df_fail = df_fail_raw.drop_duplicates(subset=["serial_number"], keep="last").reset_index(drop=True)

    # Sağlıklı havuzundan ileride arızalanmış tüm disklerin kayıtlarını temizle (Etiket gürültüsü koruması)
    df_healthy_pool = pd.concat(healthy_frames, ignore_index=True)
    before_leak_clean = len(df_healthy_pool)
    df_healthy_pool = df_healthy_pool[~df_healthy_pool["serial_number"].isin(failed_serials)]
    leaked_rows_removed = before_leak_clean - len(df_healthy_pool)

    # Her sağlıklı fiziksel diski en fazla 1 rastgele günle temsil et (disk tekilleştirme)
    df_healthy_pool = df_healthy_pool.sample(frac=1.0, random_state=RANDOM_STATE)
    df_healthy_unique = df_healthy_pool.drop_duplicates(subset=["serial_number"], keep="first")

    target_healthy_n = len(df_fail) * HEALTHY_TO_FAIL_RATIO
    if len(df_healthy_unique) >= target_healthy_n:
        df_healthy = df_healthy_unique.sample(n=target_healthy_n, random_state=RANDOM_STATE)
    else:
        take_n = min(len(df_healthy_pool), target_healthy_n)
        df_healthy = df_healthy_pool.sample(n=take_n, random_state=RANDOM_STATE)

    df_all = pd.concat([df_fail, df_healthy], ignore_index=True)
    df_all = df_all.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)
    df_all = df_all.rename(columns=BACKBLAZE_COL_MAP)

    meta = {
        "dataset_source": f"Backblaze Hard Drive Test Data — {len(zip_paths)} Çeyrek (2025 Q1 – 2026 Q2)",
        "zip_files_processed": [os.path.basename(z) for z in zip_paths],
        "quarter_summaries": quarter_summaries,
        "total_quarters": len(zip_paths),
        "total_days_processed": int(total_days_processed),
        "total_rows_scanned": int(total_rows_scanned),
        "raw_failure_events": int(raw_failure_events),
        "failure_count_total": int(len(df_fail)),
        "healthy_count_sampled": int(len(df_healthy)),
        "leaked_rows_removed": int(leaked_rows_removed),
        "total_dataset_size": int(len(df_all)),
        "features": FEATURE_COLS,
        "split_strategy": "StratifiedGroupKFold (serial_number bazlı — sıfır veri sızıntısı)",
        "fail_class_weight": FAIL_CLASS_WEIGHT,
        "load_time_sec": load_sec,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    return df_all, meta


# ==============================================================================
# 3. MODEL FABRİKALARI VE METRİK HESAPLAYICILAR
# ==============================================================================
def make_rf(seed=RANDOM_STATE):
    return RandomForestClassifier(
        n_estimators=160,
        max_depth=14,
        min_samples_leaf=4,
        class_weight={0: 1.0, 1: FAIL_CLASS_WEIGHT},
        random_state=seed,
        n_jobs=-1,
    )


def make_et(seed=RANDOM_STATE):
    return ExtraTreesClassifier(
        n_estimators=160,
        max_depth=16,
        min_samples_leaf=4,
        class_weight={0: 1.0, 1: FAIL_CLASS_WEIGHT},
        random_state=seed,
        n_jobs=-1,
    )


def make_cb(seed=RANDOM_STATE):
    return CatBoostClassifier(
        iterations=450,
        depth=6,
        learning_rate=0.05,
        class_weights=[1.0, FAIL_CLASS_WEIGHT],
        eval_metric="AUC",
        random_seed=seed,
        allow_writing_files=False,
        verbose=False,
    )


def downsample_curve(x_arr, y_arr, max_points=65):
    n = len(x_arr)
    if n <= max_points:
        idx = np.arange(n)
    else:
        idx = np.unique(np.linspace(0, n - 1, max_points, dtype=int))
    return [round(float(x_arr[i]), 4) for i in idx], [round(float(y_arr[i]), 4) for i in idx]


def evaluate_predictions(y_true, y_pred, y_proba):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr_val = (fp / (fp + tn)) * 100.0 if (fp + tn) > 0 else 0.0

    roc_fpr, roc_tpr, _ = roc_curve(y_true, y_proba)
    pr_prec, pr_rec, _ = precision_recall_curve(y_true, y_proba)

    ds_roc_fpr, ds_roc_tpr = downsample_curve(roc_fpr, roc_tpr)
    ds_pr_rec, ds_pr_prec = downsample_curve(pr_rec[::-1], pr_prec[::-1])

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred) * 100.0), 2),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0) * 100.0), 2),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0) * 100.0), 2),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0) * 100.0), 2),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba) * 100.0), 2),
        "pr_auc": round(float(average_precision_score(y_true, y_proba) * 100.0), 2),
        "brier_score": round(float(brier_score_loss(y_true, y_proba)), 4),
        "fpr": round(float(fpr_val), 2),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "roc_curve": {"fpr": ds_roc_fpr, "tpr": ds_roc_tpr},
        "pr_curve": {"recall": ds_pr_rec, "precision": ds_pr_prec},
    }


def normalize_importances(raw_values):
    arr = np.array(raw_values, dtype=float)
    total = arr.sum()
    if total <= 0:
        return {col: round(100.0 / len(FEATURE_COLS), 2) for col in FEATURE_COLS}
    pcts = (arr / total) * 100.0
    return {col: round(float(val), 2) for col, val in zip(FEATURE_COLS, pcts)}


def measure_single_inference_ms(model, sample_df, runs=50):
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model.predict_proba(sample_df)
    return round(float(((time.perf_counter() - t0) / runs) * 1000.0), 2)


# ==============================================================================
# 4. 5-KATLI STRATIFIED GROUP CROSS-VALIDATION (EĞİTİM SETİ ÜZERİNDE)
# ==============================================================================
def run_5fold_group_cv(X_tr, y_tr, g_tr):
    print("\n[CV] 5-Katlı StratifiedGroupKFold Çapraz Doğrulama çalıştırılıyor...")
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    keys = ["random_forest", "extra_trees", "catboost", "ensemble"]
    buckets = {k: {"acc": [], "rec": [], "f1": [], "auc": [], "fpr": []} for k in keys}

    for fold_i, (tr_idx, val_idx) in enumerate(sgkf.split(X_tr, y_tr, g_tr), start=1):
        Xf_tr, Xf_val = X_tr.iloc[tr_idx], X_tr.iloc[val_idx]
        yf_tr, yf_val = y_tr.iloc[tr_idx], y_tr.iloc[val_idx]

        m_rf = make_rf(RANDOM_STATE + fold_i).fit(Xf_tr, yf_tr)
        m_et = make_et(RANDOM_STATE + fold_i).fit(Xf_tr, yf_tr)
        m_cb = make_cb(RANDOM_STATE + fold_i).fit(Xf_tr, yf_tr)

        p_rf = m_rf.predict_proba(Xf_val)[:, 1]
        p_et = m_et.predict_proba(Xf_val)[:, 1]
        p_cb = m_cb.predict_proba(Xf_val)[:, 1]
        p_en = (p_rf + p_et + p_cb) / 3.0

        for k, proba in [
            ("random_forest", p_rf),
            ("extra_trees", p_et),
            ("catboost", p_cb),
            ("ensemble", p_en),
        ]:
            pred = (proba >= 0.50).astype(int)
            tn, fp, fn, tp = confusion_matrix(yf_val, pred).ravel()
            buckets[k]["acc"].append(accuracy_score(yf_val, pred) * 100.0)
            buckets[k]["rec"].append(recall_score(yf_val, pred, zero_division=0) * 100.0)
            buckets[k]["f1"].append(f1_score(yf_val, pred, zero_division=0) * 100.0)
            buckets[k]["auc"].append(roc_auc_score(yf_val, proba) * 100.0)
            buckets[k]["fpr"].append((fp / (fp + tn)) * 100.0 if (fp + tn) > 0 else 0.0)

        print(
            f"  -> Kat {fold_i}/5 tamamlandı | "
            f"Konsensüs AUC: %{buckets['ensemble']['auc'][-1]:.2f} | "
            f"F1: %{buckets['ensemble']['f1'][-1]:.2f}"
        )

    summary = {}
    for k in keys:
        summary[k] = {
            "accuracy_mean": round(float(np.mean(buckets[k]["acc"])), 2),
            "accuracy_std": round(float(np.std(buckets[k]["acc"])), 2),
            "recall_mean": round(float(np.mean(buckets[k]["rec"])), 2),
            "recall_std": round(float(np.std(buckets[k]["rec"])), 2),
            "f1_mean": round(float(np.mean(buckets[k]["f1"])), 2),
            "f1_std": round(float(np.std(buckets[k]["f1"])), 2),
            "roc_auc_mean": round(float(np.mean(buckets[k]["auc"])), 2),
            "roc_auc_std": round(float(np.std(buckets[k]["auc"])), 2),
            "fpr_mean": round(float(np.mean(buckets[k]["fpr"])), 2),
            "fpr_std": round(float(np.std(buckets[k]["fpr"])), 2),
        }
    return summary


# ==============================================================================
# 5. ANA EĞİTİM VE DOĞRULAMA HATTI
# ==============================================================================
def main():
    print("=" * 82)
    print(" DiskGuard — 1,5 Yıllık Çoklu ZIP & 5 Sensörlü (RF / Extra Trees / CatBoost) Eğitimi")
    print("=" * 82)

    zip_paths = discover_backblaze_zips(".")
    df_all, meta = load_all_backblaze_zips(zip_paths)

    X = df_all[FEATURE_COLS]
    y = df_all["failure"]
    groups = df_all["serial_number"]

    # %80 Eğitim / %20 Test — serial_number bazlı SIFIR veri sızıntısı bölünmesi
    sgkf_holdout = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_idx, test_idx = next(sgkf_holdout.split(X, y, groups))

    X_train, X_test = X.iloc[train_idx].reset_index(drop=True), X.iloc[test_idx].reset_index(drop=True)
    y_train, y_test = y.iloc[train_idx].reset_index(drop=True), y.iloc[test_idx].reset_index(drop=True)
    g_train, g_test = groups.iloc[train_idx].reset_index(drop=True), groups.iloc[test_idx].reset_index(drop=True)

    overlap_cnt = len(set(g_train).intersection(set(g_test)))
    assert overlap_cnt == 0, f"Veri sızıntısı tespit edildi: {overlap_cnt} ortak disk!"

    meta["train_samples"] = int(len(X_train))
    meta["test_samples"] = int(len(X_test))
    meta["train_test_serial_overlap"] = int(overlap_cnt)

    print(
        f"\n[HAZIR] Toplam taranan: {meta['total_rows_scanned']:,} satır ({meta['total_days_processed']} gün)\n"
        f"        Benzersiz arıza: {meta['failure_count_total']:,} | Temizlenen arıza-öncesi sızıntı satırı: {meta['leaked_rows_removed']:,}\n"
        f"        Eğitim: {len(X_train):,} | Test: {len(X_test):,} "
        f"(Test arıza: {int(y_test.sum()):,}, Test sağlıklı: {int((y_test == 0).sum()):,})\n"
        f"        Eğitim/Test ortak disk sayısı (Leakage): {overlap_cnt} ✓"
    )

    # 5-Katlı Çapraz Doğrulama (sadece eğitim setinde)
    cv_results = run_5fold_group_cv(X_train, y_train, g_train)

    sample_row = X_test.iloc[[0]]
    results = {"metadata": meta, "models": {}}
    probas_for_ensemble = []

    # 1) RANDOM FOREST
    print("\n[1/3] Final Random Forest eğitiliyor...")
    t0 = time.perf_counter()
    rf_model = make_rf(RANDOM_STATE).fit(X_train, y_train)
    rf_train_sec = round(time.perf_counter() - t0, 2)
    rf_proba = rf_model.predict_proba(X_test)[:, 1]
    rf_pred = (rf_proba >= 0.50).astype(int)
    probas_for_ensemble.append(rf_proba)
    joblib.dump(rf_model, "smart_rf_model.pkl", compress=3)
    results["models"]["random_forest"] = {
        "display_name": "Random Forest",
        "paradigm": "Bagging (Karar Ağacı Topluluğu)",
        "model_file": "smart_rf_model.pkl",
        "train_time_sec": rf_train_sec,
        "inference_time_ms": measure_single_inference_ms(rf_model, sample_row),
        "feature_importances": normalize_importances(rf_model.feature_importances_),
        "cv_5fold": cv_results["random_forest"],
        **evaluate_predictions(y_test, rf_pred, rf_proba),
    }

    # 2) EXTRA TREES
    print("[2/3] Final Extra Trees eğitiliyor...")
    t0 = time.perf_counter()
    et_model = make_et(RANDOM_STATE).fit(X_train, y_train)
    et_train_sec = round(time.perf_counter() - t0, 2)
    et_proba = et_model.predict_proba(X_test)[:, 1]
    et_pred = (et_proba >= 0.50).astype(int)
    probas_for_ensemble.append(et_proba)
    joblib.dump(et_model, "smart_et_model.pkl", compress=3)
    results["models"]["extra_trees"] = {
        "display_name": "Extra Trees",
        "paradigm": "Rastgeleleştirilmiş Bagging",
        "model_file": "smart_et_model.pkl",
        "train_time_sec": et_train_sec,
        "inference_time_ms": measure_single_inference_ms(et_model, sample_row),
        "feature_importances": normalize_importances(et_model.feature_importances_),
        "cv_5fold": cv_results["extra_trees"],
        **evaluate_predictions(y_test, et_pred, et_proba),
    }

    # 3) CATBOOST
    print("[3/3] Final CatBoost eğitiliyor...")
    t0 = time.perf_counter()
    cb_model = make_cb(RANDOM_STATE).fit(X_train, y_train)
    cb_train_sec = round(time.perf_counter() - t0, 2)
    cb_proba = cb_model.predict_proba(X_test)[:, 1]
    cb_pred = (cb_proba >= 0.50).astype(int)
    probas_for_ensemble.append(cb_proba)
    cb_model.save_model("smart_cb_model.cbm")
    results["models"]["catboost"] = {
        "display_name": "CatBoost",
        "paradigm": "Gradient Boosting (Simetrik Ağaçlar)",
        "model_file": "smart_cb_model.cbm",
        "train_time_sec": cb_train_sec,
        "inference_time_ms": measure_single_inference_ms(cb_model, sample_row),
        "feature_importances": normalize_importances(cb_model.get_feature_importance()),
        "cv_5fold": cv_results["catboost"],
        **evaluate_predictions(y_test, cb_pred, cb_proba),
    }

    # 4) SOFT VOTING KONSENSÜS
    ens_proba = np.mean(probas_for_ensemble, axis=0)
    ens_pred = (ens_proba >= 0.50).astype(int)
    results["ensemble"] = {
        "display_name": "3 Model Konsensüs (Soft Voting)",
        "paradigm": "Hibrit Topluluk (RF + ET + CatBoost)",
        "cv_5fold": cv_results["ensemble"],
        **evaluate_predictions(y_test, ens_pred, ens_proba),
    }

    with open("model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # ÖZET TABLO
    print("\n" + "=" * 96)
    print(
        f"{'Algoritma':<28} {'Acc%':>6} {'Prec%':>6} {'Rec%':>6} {'F1%':>6} "
        f"{'AUC%':>6} {'PR%':>6} {'FPR%':>6} {'Brier':>7} {'5F-AUC':>12}"
    )
    print("-" * 96)
    for key in ["random_forest", "extra_trees", "catboost"]:
        m = results["models"][key]
        cv = m["cv_5fold"]
        print(
            f"{m['display_name']:<28} {m['accuracy']:>6.2f} {m['precision']:>6.2f} "
            f"{m['recall']:>6.2f} {m['f1_score']:>6.2f} {m['roc_auc']:>6.2f} "
            f"{m['pr_auc']:>6.2f} {m['fpr']:>6.2f} {m['brier_score']:>7.4f} "
            f"{cv['roc_auc_mean']:>5.2f}±{cv['roc_auc_std']:<4.2f}"
        )
    e = results["ensemble"]
    ecv = e["cv_5fold"]
    print("-" * 96)
    print(
        f"{e['display_name']:<28} {e['accuracy']:>6.2f} {e['precision']:>6.2f} "
        f"{e['recall']:>6.2f} {e['f1_score']:>6.2f} {e['roc_auc']:>6.2f} "
        f"{e['pr_auc']:>6.2f} {e['fpr']:>6.2f} {e['brier_score']:>7.4f} "
        f"{ecv['roc_auc_mean']:>5.2f}±{ecv['roc_auc_std']:<4.2f}"
    )
    print("=" * 96)

    # 3 ÖRNEK SENARYO DOĞRULAMASI (5 SENSÖR)
    print("\n[DOĞRULAMA] 3 Örnek Senaryoda Model Çıktıları:")
    senaryolar = [
        (
            "Sağlıklı Disk",
            {
                "smart_5_reallocated_sectors": 0,
                "smart_9_power_on_hours": 4200,
                "smart_187_uncorrectable_errors": 0,
                "smart_197_pending_sectors": 0,
                "smart_198_offline_uncorrectable": 0,
            },
        ),
        (
            "Erken Yıpranma",
            {
                "smart_5_reallocated_sectors": 6,
                "smart_9_power_on_hours": 18500,
                "smart_187_uncorrectable_errors": 1,
                "smart_197_pending_sectors": 2,
                "smart_198_offline_uncorrectable": 1,
            },
        ),
        (
            "Kritik Arızalı Disk",
            {
                "smart_5_reallocated_sectors": 48,
                "smart_9_power_on_hours": 32000,
                "smart_187_uncorrectable_errors": 9,
                "smart_197_pending_sectors": 16,
                "smart_198_offline_uncorrectable": 12,
            },
        ),
    ]
    for ad, veri in senaryolar:
        df_s = pd.DataFrame([veri])
        p_rf = rf_model.predict_proba(df_s)[0][1] * 100
        p_et = et_model.predict_proba(df_s)[0][1] * 100
        p_cb = cb_model.predict_proba(df_s)[0][1] * 100
        p_en = (p_rf + p_et + p_cb) / 3.0
        print(
            f"  • {ad:<20} -> RF: %{p_rf:5.1f} | Extra Trees: %{p_et:5.1f} | "
            f"CatBoost: %{p_cb:5.1f} | Konsensüs: %{p_en:5.1f}"
        )

    print("\n[ÜRETİLEN DOSYALAR]")
    for fname in ["smart_rf_model.pkl", "smart_et_model.pkl", "smart_cb_model.cbm", "model_metrics.json"]:
        kb = os.path.getsize(fname) / 1024.0
        print(f"  ✓ {fname:<24} ({kb:,.1f} KB)")


if __name__ == "__main__":
    main()