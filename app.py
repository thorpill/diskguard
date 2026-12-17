import io
import json
import os
import random
import subprocess
import time
from abc import ABC, abstractmethod
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from catboost import CatBoostClassifier

# ==============================================================================
# SABİTLER VE 5 SENSÖRLÜ ŞEMA TANIMLARI
# ==============================================================================
PROJECT_TITLE = (
    "DiskGuard — SMART Verileri ile SSD/HDD Arıza Riskini Erken Tahmin Eden "
    "Çoklu Yapay Zeka Sistemi"
)

FEATURE_COLS = [
    "smart_5_reallocated_sectors",
    "smart_9_power_on_hours",
    "smart_187_uncorrectable_errors",
    "smart_197_pending_sectors",
    "smart_198_offline_uncorrectable",
]

FEATURE_LABELS = {
    "smart_5_reallocated_sectors": ("SMART 5", "Reallocated Sectors", "Bozuk / Taşınan Sektör"),
    "smart_9_power_on_hours": ("SMART 9", "Power-On Hours", "Toplam Çalışma Saati"),
    "smart_187_uncorrectable_errors": ("SMART 187", "Uncorrectable Errors", "Düzeltilemeyen Hata"),
    "smart_197_pending_sectors": ("SMART 197", "Pending Sectors", "Kararsız Bekleyen Sektör"),
    "smart_198_offline_uncorrectable": ("SMART 198", "Offline Uncorrectable", "Çevrimdışı Bozuk Sektör"),
}

HEALTHY_BASELINE = {
    "smart_5_reallocated_sectors": 0,
    "smart_9_power_on_hours": 4000,
    "smart_187_uncorrectable_errors": 0,
    "smart_197_pending_sectors": 0,
    "smart_198_offline_uncorrectable": 0,
}

MODEL_REGISTRY = [
    {
        "key": "random_forest",
        "name": "Random Forest",
        "short": "RF",
        "paradigm": "Bagging Topluluğu",
        "file": "smart_rf_model.pkl",
        "type": "sklearn",
        "color": "#1B365D",
    },
    {
        "key": "extra_trees",
        "name": "Extra Trees",
        "short": "ET",
        "paradigm": "Rastgeleleştirilmiş Bagging",
        "file": "smart_et_model.pkl",
        "type": "sklearn",
        "color": "#2563EB",
    },
    {
        "key": "catboost",
        "name": "CatBoost",
        "short": "CB",
        "paradigm": "Gradient Boosting",
        "file": "smart_cb_model.cbm",
        "type": "catboost",
        "color": "#0F766E",
    },
]

METRICS_FILE = "model_metrics.json"

# Toplu CSV yükleme güvenlik sınırları (DoS / RAM ve CSV Formül Enjeksiyonu koruması)
MAX_CSV_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_FLEET_ROWS = 10_000          # En fazla 10.000 disk


def sanitize_csv_cell(value) -> str:
    """OWASP CSV Formül Enjeksiyonu (Excel/DDE) koruması uygular."""
    s = str(value).strip()
    if s.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + s
    return s


# ==============================================================================
# ÖNBELLEKLİ KAYNAK YÜKLEYİCİLER (STREAMLIT CACHE)
# ==============================================================================
@st.cache_resource(show_spinner=False)
def load_all_models():
    loaded = {}
    errors = {}
    for cfg in MODEL_REGISTRY:
        path = cfg["file"]
        if not os.path.exists(path):
            loaded[cfg["key"]] = None
            errors[cfg["key"]] = "Model dosyası bulunamadı"
            continue
        try:
            if cfg["type"] == "catboost":
                model = CatBoostClassifier()
                model.load_model(path)
                loaded[cfg["key"]] = model
            else:
                loaded[cfg["key"]] = joblib.load(path)
        except Exception as exc:
            loaded[cfg["key"]] = None
            errors[cfg["key"]] = f"{type(exc).__name__}: {exc}"
    return loaded, errors


@st.cache_data(show_spinner=False)
def load_metrics_json():
    if not os.path.exists(METRICS_FILE):
        return None
    try:
        with open(METRICS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


# ==============================================================================
# UML MODÜLLERİ: VERİ TOPLAYICI ARAYÜZ VE SINIFLAR (OOP / ABC)
# ==============================================================================
class IDataCollector(ABC):
    @abstractmethod
    def get_smart_data(self):
        pass


class LocalSmartCollector(IDataCollector):
    def get_smart_data(self):
        try:
            sonuc = subprocess.run(
                ["smartctl", "-A", "sda"],
                capture_output=True,
                text=True,
                check=True,
            )
            veriler = {col: 0 for col in FEATURE_COLS}
            veri_bulundu = False

            for satir in sonuc.stdout.split("\n"):
                parcalar = satir.split()
                if len(parcalar) < 10:
                    continue
                ham_str = parcalar[9].split("/")[0]
                if not ham_str.isdigit():
                    continue
                ham_val = int(ham_str)

                if "Reallocated_Sector_Ct" in satir:
                    veriler["smart_5_reallocated_sectors"] = ham_val
                    veri_bulundu = True
                elif "Power_On_Hours" in satir:
                    veriler["smart_9_power_on_hours"] = ham_val
                    veri_bulundu = True
                elif "Reported_Uncorrect" in satir:
                    veriler["smart_187_uncorrectable_errors"] = ham_val
                    veri_bulundu = True
                elif "Current_Pending_Sector" in satir:
                    veriler["smart_197_pending_sectors"] = ham_val
                    veri_bulundu = True
                elif "Offline_Uncorrectable" in satir:
                    veriler["smart_198_offline_uncorrectable"] = ham_val
                    veri_bulundu = True

            if not veri_bulundu:
                return None, "Hata"
            return veriler, "Gerçek Donanım (Yerel smartctl)"
        except Exception:
            return None, "Hata"


class CloudMockCollector(IDataCollector):
    def get_smart_data(self, profil="Rastgele Gerçekçi"):
        if profil == "Sağlıklı Disk":
            veriler = {
                "smart_5_reallocated_sectors": 0,
                "smart_9_power_on_hours": random.randint(1500, 9500),
                "smart_187_uncorrectable_errors": 0,
                "smart_197_pending_sectors": 0,
                "smart_198_offline_uncorrectable": 0,
            }
        elif profil == "Erken Yıpranma":
            veriler = {
                "smart_5_reallocated_sectors": random.randint(4, 14),
                "smart_9_power_on_hours": random.randint(15000, 26000),
                "smart_187_uncorrectable_errors": random.randint(1, 3),
                "smart_197_pending_sectors": random.randint(1, 4),
                "smart_198_offline_uncorrectable": random.randint(1, 3),
            }
        elif profil == "Kritik Arıza Riski":
            veriler = {
                "smart_5_reallocated_sectors": random.randint(30, 140),
                "smart_9_power_on_hours": random.randint(24000, 48000),
                "smart_187_uncorrectable_errors": random.randint(6, 25),
                "smart_197_pending_sectors": random.randint(10, 40),
                "smart_198_offline_uncorrectable": random.randint(8, 35),
            }
        else:
            secim = random.choices(["ok", "warn", "crit"], weights=[0.45, 0.25, 0.30], k=1)[0]
            if secim == "ok":
                veriler = {
                    "smart_5_reallocated_sectors": 0,
                    "smart_9_power_on_hours": random.randint(1200, 12000),
                    "smart_187_uncorrectable_errors": 0,
                    "smart_197_pending_sectors": 0,
                    "smart_198_offline_uncorrectable": 0,
                }
            elif secim == "warn":
                veriler = {
                    "smart_5_reallocated_sectors": random.randint(3, 12),
                    "smart_9_power_on_hours": random.randint(13000, 25000),
                    "smart_187_uncorrectable_errors": random.randint(1, 2),
                    "smart_197_pending_sectors": random.randint(1, 4),
                    "smart_198_offline_uncorrectable": random.randint(0, 2),
                }
            else:
                veriler = {
                    "smart_5_reallocated_sectors": random.randint(25, 110),
                    "smart_9_power_on_hours": random.randint(20000, 45000),
                    "smart_187_uncorrectable_errors": random.randint(5, 22),
                    "smart_197_pending_sectors": random.randint(8, 32),
                    "smart_198_offline_uncorrectable": random.randint(6, 28),
                }
        return veriler, f"Bulut Simülasyon ({profil})"


# ==============================================================================
# UML MODÜLÜ: ÇOKLU YAPAY ZEKA TAHMİNCİSİ + XAI + TOPLU FİLO ÇIKARIMI
# ==============================================================================
class MultiModelPredictor:
    def __init__(self):
        self.models, self.load_errors = load_all_models()
        self.metrics = load_metrics_json()

    def available_count(self):
        return sum(1 for m in self.models.values() if m is not None)

    def _ensemble_proba_batch(self, df: pd.DataFrame) -> np.ndarray:
        probas = []
        for cfg in MODEL_REGISTRY:
            mdl = self.models.get(cfg["key"])
            if mdl is not None:
                probas.append(mdl.predict_proba(df)[:, 1] * 100.0)
        if not probas:
            return np.zeros(len(df))
        return np.mean(probas, axis=0)

    def predict_all(self, features: dict):
        df = pd.DataFrame([{col: int(features.get(col, 0)) for col in FEATURE_COLS}])
        individual = {}
        probas = []
        critical_votes = 0

        for cfg in MODEL_REGISTRY:
            key = cfg["key"]
            model = self.models.get(key)
            if model is None:
                continue

            t0 = time.perf_counter()
            proba = float(model.predict_proba(df)[0][1] * 100.0)
            pred = int(proba >= 50.0)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            individual[key] = {
                "name": cfg["name"],
                "short": cfg["short"],
                "paradigm": cfg["paradigm"],
                "color": cfg["color"],
                "risk_pct": round(proba, 2),
                "pred": pred,
                "latency_ms": latency_ms,
            }
            probas.append(proba)
            critical_votes += pred

        total_models = len(probas)
        if total_models == 0:
            return {
                "individual": {},
                "ensemble_risk": 0.0,
                "ensemble_pred": 0,
                "critical_votes": 0,
                "total_models": 0,
            }

        ensemble_risk = round(float(np.mean(probas)), 2)
        ensemble_pred = int(ensemble_risk >= 50.0)
        return {
            "individual": individual,
            "ensemble_risk": ensemble_risk,
            "ensemble_pred": ensemble_pred,
            "critical_votes": critical_votes,
            "total_models": total_models,
        }

    def explain_consensus(self, features: dict):
        """
        Hafif 2-noktalı Shapley marjinal katkı yaklaşımı (ek kütüphane gerektirmez).
        Sağlıklı referans vektörüne göre her SMART sensörünün ortak risk skoruna
        olan pozitif/negatif etkisini (puan cinsinden) hesaplar.
        """
        cur = {col: int(features.get(col, 0)) for col in FEATURE_COLS}
        rows = [HEALTHY_BASELINE.copy(), cur.copy()]
        for col in FEATURE_COLS:
            from_base = HEALTHY_BASELINE.copy()
            from_base[col] = cur[col]
            rows.append(from_base)

            on_remove = cur.copy()
            on_remove[col] = HEALTHY_BASELINE[col]
            rows.append(on_remove)

        df_eval = pd.DataFrame(rows, columns=FEATURE_COLS)
        risks = self._ensemble_proba_batch(df_eval)
        base_risk = float(risks[0])
        cur_risk = float(risks[1])

        contributions = {}
        for idx, col in enumerate(FEATURE_COLS):
            r_from_base = float(risks[2 + idx * 2])
            r_on_remove = float(risks[3 + idx * 2])
            delta_add = r_from_base - base_risk
            delta_rem = cur_risk - r_on_remove
            contributions[col] = round(0.5 * (delta_add + delta_rem), 2)

        return {
            "base_risk": round(base_risk, 2),
            "current_risk": round(cur_risk, 2),
            "contributions": contributions,
        }

    def predict_batch_dataframe(self, df_input: pd.DataFrame) -> pd.DataFrame:
        raw_alias_map = {
            "smart_5_raw": "smart_5_reallocated_sectors",
            "smart_9_raw": "smart_9_power_on_hours",
            "smart_187_raw": "smart_187_uncorrectable_errors",
            "smart_197_raw": "smart_197_pending_sectors",
            "smart_198_raw": "smart_198_offline_uncorrectable",
        }
        df_work = df_input.copy()
        for raw_col, target_col in raw_alias_map.items():
            if target_col not in df_work.columns and raw_col in df_work.columns:
                df_work[target_col] = df_work[raw_col]

        for col in FEATURE_COLS:
            if col not in df_work.columns:
                df_work[col] = 0
            df_work[col] = (
                pd.to_numeric(df_work[col], errors="coerce")
                .fillna(0)
                .clip(lower=0)
                .astype(np.int64)
            )

        X_batch = df_work[FEATURE_COLS]
        out = pd.DataFrame()
        if "disk_id" in df_work.columns:
            out["Disk Kimliği"] = df_work["disk_id"].astype(str).map(sanitize_csv_cell)
        elif "serial_number" in df_work.columns:
            out["Disk Kimliği"] = df_work["serial_number"].astype(str).map(sanitize_csv_cell)
        else:
            out["Disk Kimliği"] = [f"DISK-{i + 1:02d}" for i in range(len(df_work))]

        for col in FEATURE_COLS:
            out[FEATURE_LABELS[col][0]] = X_batch[col].values

        probas_list = []
        votes = np.zeros(len(X_batch), dtype=int)
        for cfg in MODEL_REGISTRY:
            mdl = self.models.get(cfg["key"])
            if mdl is None:
                continue
            p = mdl.predict_proba(X_batch)[:, 1] * 100.0
            out[f"{cfg['short']} (%)"] = np.round(p, 2)
            probas_list.append(p)
            votes += (p >= 50.0).astype(int)

        ens_p = np.mean(probas_list, axis=0) if probas_list else np.zeros(len(X_batch))
        n_mod = len(probas_list)
        out["Konsensüs (%)"] = np.round(ens_p, 2)
        out["Uzlaşma"] = [f"{v}/{n_mod} Kritik" for v in votes]
        out["Durum"] = [
            "KRİTİK RİSK" if r >= 70.0 else ("YÜKSEK RİSK" if r >= 50.0 else ("DİKKAT" if r >= 30.0 else "SAĞLIKLI"))
            for r in ens_p
        ]
        return out.sort_values(by="Konsensüs (%)", ascending=False).reset_index(drop=True)


# ==============================================================================
# YARDIMCI GÖRSEL VE STİL FONKSİYONLARI
# ==============================================================================
def inject_custom_css():
    st.markdown(
        """
        <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}

        /* Sol Menü Genişliği (Masaüstü — daraltma butonu ve mobil görünüm korunur) */
        @media (min-width: 768px) {
            section[data-testid="stSidebar"][aria-expanded="true"] {
                min-width: 350px !important;
                width: 350px !important;
                max-width: 440px !important;
            }
            section[data-testid="stSidebar"][aria-expanded="true"] > div:first-child {
                width: 350px !important;
            }
        }

        .block-container {
            padding-top: 3.5rem;
            padding-bottom: 2.2rem;
            max-width: 1320px;
        }
        .hero-banner {
            background: linear-gradient(135deg, #0F172A 0%, #1B365D 55%, #0F766E 100%);
            padding: 1.4rem 1.7rem;
            border-radius: 16px;
            color: #FFFFFF;
            margin-bottom: 1.15rem;
            box-shadow: 0 10px 26px rgba(15, 23, 42, 0.14);
        }
        .hero-title {
            font-size: 1.44rem;
            font-weight: 800;
            line-height: 1.3;
            letter-spacing: -0.015em;
            margin: 0 0 0.42rem 0;
            color: #FFFFFF;
        }
        .hero-sub {
            font-size: 0.93rem;
            color: #CBD5E1;
            margin: 0;
            line-height: 1.45;
        }
        .hero-badges {
            margin-top: 0.8rem;
            display: flex;
            flex-wrap: wrap;
            gap: 0.42rem;
        }
        .hero-badge {
            background: rgba(255, 255, 255, 0.13);
            border: 1px solid rgba(255, 255, 255, 0.22);
            color: #F8FAFC;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
        }
        .sensor-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #1B365D;
            border-radius: 12px;
            padding: 0.85rem 0.9rem;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04);
            height: 160px;
            box-sizing: border-box;
            display: flex;
            flex-direction: column;
        }
        .sensor-id {
            font-size: 0.71rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            color: #64748B;
            line-height: 1.25;
            min-height: 2.5em;
        }
        .sensor-val {
            font-size: 1.45rem;
            font-weight: 800;
            color: #0F172A;
            margin: 0.16rem 0;
            line-height: 1.2;
            white-space: nowrap;
        }
        .sensor-desc {
            font-size: 0.77rem;
            color: #475569;
            margin-bottom: 0.32rem;
            line-height: 1.25;
        }
        .sensor-card .pill {
            margin-top: auto;
            align-self: flex-start;
        }
        .pill {
            display: inline-block;
            padding: 0.15rem 0.52rem;
            border-radius: 999px;
            font-size: 0.71rem;
            font-weight: 700;
        }
        .pill-ok { background: #DCFCE7; color: #166534; }
        .pill-warn { background: #FEF3C7; color: #92400E; }
        .pill-crit { background: #FEE2E2; color: #991B1B; }
        .model-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 5px solid #1B365D;
            border-radius: 12px;
            padding: 0.82rem 1.0rem;
            margin-bottom: 0.65rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        .model-card-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .model-name {
            font-size: 0.97rem;
            font-weight: 700;
            color: #0F172A;
        }
        .model-paradigm {
            font-size: 0.76rem;
            color: #64748B;
        }
        .model-score {
            font-size: 1.32rem;
            font-weight: 800;
        }
        .action-box {
            border-radius: 12px;
            padding: 0.95rem 1.15rem;
            border: 1px solid #E2E8F0;
            margin-top: 0.55rem;
        }
        .action-ok { background: #F0FDF4; border-left: 5px solid #16A34A; }
        .action-warn { background: #FFFBEB; border-left: 5px solid #D97706; }
        .action-crit { background: #FEF2F2; border-left: 5px solid #DC2626; }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.45rem;
            border-bottom: 1px solid #E2E8F0;
            padding-bottom: 0.25rem;
        }
        .stTabs [data-baseweb="tab"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.48rem 0.92rem;
            font-weight: 600;
            color: #334155;
        }
        .stTabs [aria-selected="true"] {
            background-color: #1B365D !important;
            color: #FFFFFF !important;
            border-color: #1B365D !important;
        }
        /* Toplu CSV yükleme alanını standart buton boyutuna eşitle */
        div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] {
            padding: 0 !important;
            min-height: 0 !important;
            border: none !important;
            background: transparent !important;
        }
        div[data-testid="stFileUploaderDropzoneInstructions"] {
            display: none !important;
        }
        section[data-testid="stFileUploaderDropzone"] > span,
        section[data-testid="stFileUploaderDropzone"] > div:has(button),
        section[data-testid="stFileUploaderDropzone"] button {
            width: 100% !important;
        }
        section[data-testid="stFileUploaderDropzone"] button {
            min-height: 2.6rem !important;
            height: 2.6rem !important;
            font-size: 0 !important;
        }
        section[data-testid="stFileUploaderDropzone"] button * {
            display: none !important;
        }
        section[data-testid="stFileUploaderDropzone"] button::after {
            content: "📤 CSV Dosyası Yükle";
            font-size: 0.95rem !important;
            font-weight: 500;
        }
        div[data-testid="stButton"] button,
        div[data-testid="stDownloadButton"] button {
            min-height: 2.6rem !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def risk_level_meta(risk_pct: float):
    if risk_pct >= 70.0:
        return "Kritik Risk", "#DC2626", "pill-crit", "action-crit"
    if risk_pct >= 50.0:
        return "Yüksek Risk", "#EA580C", "pill-crit", "action-crit"
    if risk_pct >= 30.0:
        return "Dikkat / İzleme", "#D97706", "pill-warn", "action-warn"
    return "Düşük Risk (Sağlıklı)", "#16A34A", "pill-ok", "action-ok"


def sensor_status_badge(col: str, val: int):
    if col == "smart_5_reallocated_sectors":
        if val >= 15:
            return "Kritik Seviye", "pill-crit", "#DC2626"
        if val >= 1:
            return "Yıpranma Başladı", "pill-warn", "#D97706"
        return "Normal", "pill-ok", "#16A34A"
    if col == "smart_187_uncorrectable_errors":
        if val >= 4:
            return "Kritik Hata", "pill-crit", "#DC2626"
        if val >= 1:
            return "ECC Uyarısı", "pill-warn", "#D97706"
        return "Normal", "pill-ok", "#16A34A"
    if col in ("smart_197_pending_sectors", "smart_198_offline_uncorrectable"):
        if val >= 5:
            return "Kritik Bozulma", "pill-crit", "#DC2626"
        if val >= 1:
            return "Sektör Uyarısı", "pill-warn", "#D97706"
        return "Normal", "pill-ok", "#16A34A"
    if val >= 30000:
        return "Yüksek Yaşlanma", "pill-warn", "#D97706"
    if val >= 18000:
        return "Orta Kullanım", "pill-warn", "#2563EB"
    return "Normal Ömür", "pill-ok", "#16A34A"


def build_gauge_figure(risk_pct: float, title: str = "Ortak Konsensüs Riski (%)"):
    bar_color = "#DC2626" if risk_pct >= 70 else ("#D97706" if risk_pct >= 30 else "#16A34A")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_pct,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 40, "color": "#0F172A"}},
            title={"text": title, "font": {"size": 15, "color": "#334155"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748B"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#FFFFFF",
                "borderwidth": 1,
                "bordercolor": "#E2E8F0",
                "steps": [
                    {"range": [0, 30], "color": "#DCFCE7"},
                    {"range": [30, 70], "color": "#FEF3C7"},
                    {"range": [70, 100], "color": "#FEE2E2"},
                ],
                "threshold": {
                    "line": {"color": "#991B1B", "width": 4},
                    "thickness": 0.8,
                    "value": 75,
                },
            },
        )
    )
    fig.update_layout(
        height=270,
        margin=dict(l=20, r=20, t=46, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="sans-serif"),
    )
    return fig


def build_model_bar_figure(result: dict):
    names, values, colors = [], [], []
    for cfg in MODEL_REGISTRY:
        item = result["individual"].get(cfg["key"])
        if item:
            names.append(item["name"])
            values.append(item["risk_pct"])
            colors.append(item["color"])
    names.append("Ortak Konsensüs")
    values.append(result["ensemble_risk"])
    colors.append("#DC2626" if result["ensemble_risk"] >= 50 else "#16A34A")

    fig = go.Figure(
        go.Bar(
            x=names,
            y=values,
            marker_color=colors,
            text=[f"%{v:.1f}" for v in values],
            textposition="outside",
            width=0.52,
        )
    )
    fig.add_hline(
        y=50,
        line_dash="dash",
        line_color="#DC2626",
        annotation_text="Karar Eşiği (%50)",
        annotation_position="top right",
    )
    fig.update_layout(
        title="Algoritma Bazlı Anlık Risk Tahmini (%)",
        yaxis=dict(range=[0, 112], title="Arıza Olasılığı (%)"),
        xaxis=dict(title=""),
        height=275,
        margin=dict(l=18, r=18, t=44, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(248,250,252,0.7)",
    )
    return fig


def build_xai_figure(xai_data: dict):
    contribs = xai_data["contributions"]
    ordered = sorted(FEATURE_COLS, key=lambda c: abs(contribs.get(c, 0.0)))
    labels = [f"{FEATURE_LABELS[c][0]} ({FEATURE_LABELS[c][2]})" for c in ordered]
    vals = [contribs.get(c, 0.0) for c in ordered]
    colors = ["#DC2626" if v > 0.5 else ("#16A34A" if v < -0.5 else "#64748B") for v in vals]

    max_abs = max([abs(v) for v in vals] + [8.0])
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.1f} puan" for v in vals],
            textposition="outside",
        )
    )
    fig.add_vline(x=0, line_color="#475569", line_width=1.2)
    fig.update_layout(
        title=f"Açıklanabilir Yapay Zeka (XAI) — Kök Neden Risk Katkısı (Baz: %{xai_data['base_risk']:.1f} → Güncel: %{xai_data['current_risk']:.1f})",
        xaxis=dict(title="Konsensüs Riskine Marjinal Katkı (Puan)", range=[-max_abs * 1.25, max_abs * 1.35]),
        yaxis=dict(title=""),
        height=255,
        margin=dict(l=15, r=35, t=45, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(248,250,252,0.7)",
    )
    return fig


def generate_sample_fleet_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"disk_id": "SRV-DB-01 (SATA-0)", "smart_5_reallocated_sectors": 64, "smart_9_power_on_hours": 38400, "smart_187_uncorrectable_errors": 14, "smart_197_pending_sectors": 22, "smart_198_offline_uncorrectable": 18},
            {"disk_id": "SRV-DB-02 (SATA-1)", "smart_5_reallocated_sectors": 32, "smart_9_power_on_hours": 29100, "smart_187_uncorrectable_errors": 7, "smart_197_pending_sectors": 11, "smart_198_offline_uncorrectable": 9},
            {"disk_id": "NAS-BKP-01 (HDD-A)", "smart_5_reallocated_sectors": 12, "smart_9_power_on_hours": 24500, "smart_187_uncorrectable_errors": 3, "smart_197_pending_sectors": 5, "smart_198_offline_uncorrectable": 4},
            {"disk_id": "NAS-BKP-02 (HDD-B)", "smart_5_reallocated_sectors": 6, "smart_9_power_on_hours": 19200, "smart_187_uncorrectable_errors": 1, "smart_197_pending_sectors": 2, "smart_198_offline_uncorrectable": 1},
            {"disk_id": "SRV-WEB-01 (SSD-0)", "smart_5_reallocated_sectors": 3, "smart_9_power_on_hours": 16800, "smart_187_uncorrectable_errors": 0, "smart_197_pending_sectors": 1, "smart_198_offline_uncorrectable": 0},
            {"disk_id": "SRV-APP-01 (SATA-0)", "smart_5_reallocated_sectors": 0, "smart_9_power_on_hours": 31500, "smart_187_uncorrectable_errors": 1, "smart_197_pending_sectors": 0, "smart_198_offline_uncorrectable": 0},
            {"disk_id": "SRV-APP-02 (SATA-1)", "smart_5_reallocated_sectors": 0, "smart_9_power_on_hours": 21000, "smart_187_uncorrectable_errors": 0, "smart_197_pending_sectors": 0, "smart_198_offline_uncorrectable": 0},
            {"disk_id": "WKS-IT-01 (SATA-0)", "smart_5_reallocated_sectors": 0, "smart_9_power_on_hours": 12400, "smart_187_uncorrectable_errors": 0, "smart_197_pending_sectors": 0, "smart_198_offline_uncorrectable": 0},
            {"disk_id": "WKS-IT-02 (SATA-0)", "smart_5_reallocated_sectors": 0, "smart_9_power_on_hours": 7800, "smart_187_uncorrectable_errors": 0, "smart_197_pending_sectors": 0, "smart_198_offline_uncorrectable": 0},
            {"disk_id": "WKS-DEV-03 (SSD-0)", "smart_5_reallocated_sectors": 0, "smart_9_power_on_hours": 4200, "smart_187_uncorrectable_errors": 0, "smart_197_pending_sectors": 0, "smart_198_offline_uncorrectable": 0},
            {"disk_id": "WKS-LAB-04 (HDD-0)", "smart_5_reallocated_sectors": 18, "smart_9_power_on_hours": 41200, "smart_187_uncorrectable_errors": 5, "smart_197_pending_sectors": 8, "smart_198_offline_uncorrectable": 6},
            {"disk_id": "WKS-LAB-05 (SSD-1)", "smart_5_reallocated_sectors": 0, "smart_9_power_on_hours": 2150, "smart_187_uncorrectable_errors": 0, "smart_197_pending_sectors": 0, "smart_198_offline_uncorrectable": 0},
        ]
    )


# ==============================================================================
# UML MODÜLÜ: KULLANICI ARAYÜZÜ YÖNETİCİSİ (UIController)
# ==============================================================================
class UIController:
    def __init__(self):
        st.set_page_config(
            page_title=PROJECT_TITLE,
            page_icon="🛡️",
            layout="wide",
            initial_sidebar_state="expanded",
        )
        inject_custom_css()
        self.predictor = MultiModelPredictor()
        self._init_session_state()

    def _init_session_state(self):
        defaults = {
            "last_scan": None,
            "scan_history": [],
            "sim_s5": 0,
            "sim_s9": 4200,
            "sim_s187": 0,
            "sim_s197": 0,
            "sim_s198": 0,
            "fleet_df_result": None,
            "fleet_source": None,
            "fleet_upload_error": None,
            "fleet_upload_warning": None,
            "fleet_uploader_key": 0,
            "last_uploaded_file_id": None,
            "confirm_clear_history": False,
        }
        for k, v in defaults.items():
            if k not in st.session_state:
                st.session_state[k] = v

    def _record_history(self, veriler: dict, kaynak: str, result: dict):
        ind = result["individual"]
        row = {
            "Zaman": datetime.now().strftime("%H:%M:%S"),
            "Kaynak": kaynak,
            "SMART 5": int(veriler["smart_5_reallocated_sectors"]),
            "SMART 9": int(veriler["smart_9_power_on_hours"]),
            "SMART 187": int(veriler["smart_187_uncorrectable_errors"]),
            "SMART 197": int(veriler["smart_197_pending_sectors"]),
            "SMART 198": int(veriler["smart_198_offline_uncorrectable"]),
            "RF (%)": ind.get("random_forest", {}).get("risk_pct", None),
            "Extra Trees (%)": ind.get("extra_trees", {}).get("risk_pct", None),
            "CatBoost (%)": ind.get("catboost", {}).get("risk_pct", None),
            "Konsensüs (%)": result["ensemble_risk"],
            "Uzlaşma": f"{result['critical_votes']}/{result['total_models']} Kritik",
            "Karar": "KRİTİK RİSK" if result["ensemble_pred"] == 1 else "SAĞLIKLI",
        }
        st.session_state["scan_history"].insert(0, row)

    def _render_sidebar(self):
        with st.sidebar:
            st.markdown("### 🛡️ DiskGuard Kontrol Merkezi")
            st.caption("TBML-403-01 • 5 Sensör • 3 Model + XAI")

            loaded_n = self.predictor.available_count()
            if loaded_n == 3:
                st.success("Aktif Yapay Zeka Motoru: **3 / 3 Model Hazır**")
            elif loaded_n > 0:
                st.warning(f"Kısmi Model Yüklü: **{loaded_n} / 3 Model**")
            else:
                st.error("Hiçbir model dosyası bulunamadı!")

            for cfg in MODEL_REGISTRY:
                ok = self.predictor.models.get(cfg["key"]) is not None
                ikon = "🟢" if ok else "🔴"
                st.markdown(f"{ikon} **{cfg['name']}** — `{cfg['file']}`")
                if not ok and cfg["key"] in self.predictor.load_errors:
                    st.caption(f"↳ {self.predictor.load_errors[cfg['key']]}")

            st.markdown("---")
            st.markdown("#### 📊 Eğitim Veri Seti Özeti")
            metrics = self.predictor.metrics
            if metrics and "metadata" in metrics:
                meta = metrics["metadata"]
                ens = metrics.get("ensemble", {})
                cb = metrics.get("models", {}).get("catboost", {})
                q_count = meta.get("total_quarters", 1)
                days = meta.get("total_days_processed", 91)
                rows_m = meta.get("total_rows_scanned", 0) / 1_000_000.0
                overlap = meta.get("train_test_serial_overlap", 0)
                st.info(
                    f"**Kaynak:** Backblaze {q_count} Çeyrek ({days} gün)\n\n"
                    f"**Taranan Kayıt:** {rows_m:.2f} Milyon satır\n\n"
                    f"**Benzersiz Arıza:** {meta.get('failure_count_total', 0):,} disk\n\n"
                    f"**Veri Sızıntısı (Leakage):** {overlap} ortak disk ✓"
                )
                c1, c2 = st.columns(2)
                c1.metric("Konsensüs Acc.", f"%{ens.get('accuracy', 0):.2f}")
                c2.metric("Konsensüs FPR", f"%{ens.get('fpr', 0):.2f}")
                c3, c4 = st.columns(2)
                c3.metric("Konsensüs F1", f"%{ens.get('f1_score', 0):.2f}")
                c4.metric("CatBoost Acc.", f"%{cb.get('accuracy', 0):.2f}")
            else:
                st.caption("`model_metrics.json` dosyası yüklenmedi.")

            st.markdown("---")
            st.markdown("#### ⚙️ Mimari İlkeler")
            st.markdown(
                "- **Durumsuz (Stateless):** Kalıcı DB yok\n"
                "- **Sızıntısız Doğrulama:** `StratifiedGroupKFold`\n"
                "- **OOP / ABC:** `IDataCollector` hibrit akış\n"
                "- **Güvenlik:** Salt-okunur, `shell=False` & CSV koruması"
            )

    def _render_hero(self):
        metrics = self.predictor.metrics or {}
        meta = metrics.get("metadata", {})
        rows_m = meta.get("total_rows_scanned", 179_959_674) / 1_000_000.0
        q_cnt = meta.get("total_quarters", 6)
        st.markdown(
            f"""
            <div class="hero-banner">
                <div class="hero-title">🛡️ {PROJECT_TITLE}</div>
                <p class="hero-sub">
                    ATA/SATA depolama birimlerinin 5 çekirdek SMART sensörünü (ID 5, 9, 187, 197, 198) analiz ederek
                    <b>Random Forest</b>, <b>Extra Trees</b> ve <b>CatBoost</b> modellerinin Soft Voting konsensüsü ve
                    XAI kök neden açıklamasıyla erken arıza uyarısı üretir.
                </p>
                <div class="hero-badges">
                    <span class="hero-badge">Backblaze {q_cnt} Çeyrek ({rows_m:.1f}M Kayıt)</span>
                    <span class="hero-badge">5 Çekirdek SMART + XAI Kök Neden</span>
                    <span class="hero-badge">Sıfır Veri Sızıntısı (5-Fold Group CV)</span>
                    <span class="hero-badge">Toplu Filo &amp; Durumsuz Analiz</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    def _render_sensor_cards(self, veriler: dict):
        cols = st.columns(5)
        for col_ui, key in zip(cols, FEATURE_COLS):
            sid, eng_name, tr_desc = FEATURE_LABELS[key]
            val = int(veriler.get(key, 0))
            badge_txt, badge_cls, border_col = sensor_status_badge(key, val)
            formatted_val = f"{val:,}".replace(",", ".")
            if key == "smart_9_power_on_hours":
                formatted_val += " sa"
            col_ui.markdown(
                f"""
                <div class="sensor-card" style="border-top-color:{border_col};">
                    <div class="sensor-id">{sid} • {eng_name}</div>
                    <div class="sensor-val">{formatted_val}</div>
                    <div class="sensor-desc">{tr_desc}</div>
                    <span class="pill {badge_cls}">{badge_txt}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    def _render_prediction_panel(self, veriler: dict, kaynak: str, result: dict):
        self._render_sensor_cards(veriler)
        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

        left_col, right_col = st.columns([1.05, 1.25], gap="large")

        with left_col:
            st.plotly_chart(build_gauge_figure(result["ensemble_risk"]), use_container_width=True)
            lvl_text, lvl_col, _, box_cls = risk_level_meta(result["ensemble_risk"])
            votes = result["critical_votes"]
            total = result["total_models"]

            if result["ensemble_pred"] == 1:
                aksiyon = (
                    "<b>Önerilen Aksiyon:</b> Kritik veri kaybı riski tespit edildi. "
                    "Disk üzerindeki önemli verileri <b>derhal yedekleyin</b> ve değişim planı oluşturun."
                )
                uzlasma_baslik = f"⚠️ {votes}/{total} Model Kritik Arıza Riski Onayladı"
            elif result["ensemble_risk"] >= 30.0:
                aksiyon = (
                    "<b>Önerilen Aksiyon:</b> Erken yıpranma belirtisi gözleniyor. "
                    "Yedekleme planınızı doğrulayın ve SMART 5 / 187 / 197 / 198 artışını yakından izleyin."
                )
                uzlasma_baslik = f"🟡 {total - votes}/{total} Model Sağlıklı (Yakın Takip Önerilir)"
            else:
                aksiyon = (
                    "<b>Önerilen Aksiyon:</b> Sensör değerleri güvenli sınırlar içinde. "
                    "Rutin periyodik kontrollerle normal kullanıma devam edebilirsiniz."
                )
                uzlasma_baslik = f"✅ {total - votes}/{total} Model Diskin Sağlıklı Olduğunu Onayladı"

            st.markdown(
                f"""
                <div class="action-box {box_cls}">
                    <div style="font-size:1.0rem; font-weight:800; color:{lvl_col}; margin-bottom:0.32rem;">
                        {uzlasma_baslik}
                    </div>
                    <div style="font-size:0.87rem; color:#1E293B; line-height:1.45;">
                        <b>Veri Kaynağı:</b> {kaynak} &nbsp;|&nbsp; <b>Risk Bandı:</b> {lvl_text}<br/>
                        {aksiyon}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with right_col:
            st.markdown("#### 🤖 3 Yapay Zeka Modelinin Bireysel Değerlendirmesi")
            for cfg in MODEL_REGISTRY:
                item = result["individual"].get(cfg["key"])
                if not item:
                    continue
                m_risk = item["risk_pct"]
                m_badge = "KRİTİK RİSK" if item["pred"] == 1 else "SAĞLIKLI"
                m_pill = "pill-crit" if item["pred"] == 1 else "pill-ok"
                score_color = "#DC2626" if item["pred"] == 1 else "#0F766E"

                st.markdown(
                    f"""
                    <div class="model-card" style="border-left-color:{item['color']};">
                        <div class="model-card-header">
                            <div>
                                <div class="model-name">{item['name']}</div>
                                <div class="model-paradigm">{item['paradigm']} • Çıkarım: {item['latency_ms']} ms</div>
                            </div>
                            <div style="text-align:right;">
                                <div class="model-score" style="color:{score_color};">%{m_risk:.2f}</div>
                                <span class="pill {m_pill}">{m_badge}</span>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.plotly_chart(build_model_bar_figure(result), use_container_width=True)

        # XAI Kök Neden Katkı Grafiği
        xai_data = self.predictor.explain_consensus(veriler)
        st.plotly_chart(build_xai_figure(xai_data), use_container_width=True)

    # ------------------------------------------------------------------
    # SEKME 1: CANLI HİBRİT ANALİZ
    # ------------------------------------------------------------------
    def _tab_live_analysis(self):
        c_prof, c_btn = st.columns([1.4, 2.0], vertical_alignment="bottom")
        with c_prof:
            bulut_profil = st.selectbox(
                "Bulut Fallback Simülasyon Profili (Yerel smartctl yoksa)",
                ["Rastgele Gerçekçi", "Sağlıklı Disk", "Erken Yıpranma", "Kritik Arıza Riski"],
                help="Yerel donanıma erişilemediğinde CloudMockCollector bu profili kullanır.",
            )
        with c_btn:
            tara_basildi = st.button(
                "🔍 Hibrit Taramayı Başlat (5 Sensör + 3 Model + XAI)",
                type="primary",
                use_container_width=True,
            )

        if tara_basildi:
            with st.spinner("SMART sensörleri okunuyor, 3 yapay zeka modeli ve XAI kök neden analizi çalıştırılıyor..."):
                time.sleep(0.3)
                collector = LocalSmartCollector()
                veri, kaynak = collector.get_smart_data()

                if not veri:
                    mock_collector = CloudMockCollector()
                    veri, kaynak = mock_collector.get_smart_data(profil=bulut_profil)

                result = self.predictor.predict_all(veri)
                st.session_state["last_scan"] = {
                    "veriler": veri,
                    "kaynak": kaynak,
                    "result": result,
                }
                self._record_history(veri, kaynak, result)

        scan = st.session_state.get("last_scan")
        if scan is None:
            st.info(
                "Yukarıdaki **Hibrit Taramayı Başlat** butonuna tıklayarak yerel donanım taramasını "
                "(veya bulut ortamında otomatik simülasyon akışını) 3 yapay zeka modeli ve XAI açıklamasıyla başlatabilirsiniz."
            )
            return

        self._render_prediction_panel(scan["veriler"], scan["kaynak"], scan["result"])

        ind = scan["result"]["individual"]
        export_row = {
            **scan["veriler"],
            "veri_kaynagi": scan["kaynak"],
            "rf_risk_pct": ind.get("random_forest", {}).get("risk_pct"),
            "extra_trees_risk_pct": ind.get("extra_trees", {}).get("risk_pct"),
            "catboost_risk_pct": ind.get("catboost", {}).get("risk_pct"),
            "konsensus_risk_pct": scan["result"]["ensemble_risk"],
            "karar": "KRITIK_RISK" if scan["result"]["ensemble_pred"] == 1 else "SAGLIKLI",
        }
        csv_bytes = pd.DataFrame([export_row]).to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "📄 Bu Analizi CSV Raporu Olarak İndir (rapor.csv)",
            data=csv_bytes,
            file_name="rapor.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # ------------------------------------------------------------------
    # SEKME 2: WHAT-IF SENSÖR SİMÜLATÖRÜ
    # ------------------------------------------------------------------
    def _apply_preset(self, s5, s9, s187, s197, s198):
        st.session_state["sim_s5"] = s5
        st.session_state["sim_s9"] = s9
        st.session_state["sim_s187"] = s187
        st.session_state["sim_s197"] = s197
        st.session_state["sim_s198"] = s198

    def _tab_what_if_simulator(self):
        st.markdown("#### 🎛️ Etkileşimli 5 Sensörlü Simülatör (What-If + XAI Analizi)")
        st.caption(
            "SMART değerlerini anlık değiştirerek Random Forest, Extra Trees ve CatBoost modellerinin "
            "karar sınırlarına tepkisini ve XAI kök neden katkısını canlı gözlemleyebilirsiniz."
        )

        p1, p2, p3 = st.columns(3)
        p1.button(
            "✅ Senaryo 1: Sağlıklı Disk",
            on_click=self._apply_preset,
            args=(0, 4200, 0, 0, 0),
            use_container_width=True,
        )
        p2.button(
            "🟡 Senaryo 2: Erken Yıpranma",
            on_click=self._apply_preset,
            args=(6, 18500, 1, 2, 1),
            use_container_width=True,
        )
        p3.button(
            "🔴 Senaryo 3: Kritik Arızalı Disk",
            on_click=self._apply_preset,
            args=(48, 32000, 9, 16, 12),
            use_container_width=True,
        )

        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
        sc1, sc2 = st.columns(2)
        with sc1:
            s5 = st.slider("SMART 5 — Reallocated Sectors (Taşınan Sektör)", 0, 200, key="sim_s5")
            s187 = st.slider("SMART 187 — Uncorrectable Errors (Düzeltilemeyen Hata)", 0, 50, key="sim_s187")
            s198 = st.slider("SMART 198 — Offline Uncorrectable (Çevrimdışı Bozuk Sektör)", 0, 100, key="sim_s198")
        with sc2:
            s197 = st.slider("SMART 197 — Current Pending Sectors (Kararsız Sektör)", 0, 100, key="sim_s197")
            s9 = st.slider("SMART 9 — Power-On Hours (Çalışma Saati)", 0, 60000, step=250, key="sim_s9")

        sim_veriler = {
            "smart_5_reallocated_sectors": s5,
            "smart_9_power_on_hours": s9,
            "smart_187_uncorrectable_errors": s187,
            "smart_197_pending_sectors": s197,
            "smart_198_offline_uncorrectable": s198,
        }
        sim_result = self.predictor.predict_all(sim_veriler)

        st.markdown("---")
        self._render_prediction_panel(sim_veriler, "Manuel What-If Simülatörü", sim_result)

        if st.button("💾 Bu Simülasyon Senaryosunu Oturum Geçmişine Kaydet", use_container_width=True):
            self._record_history(sim_veriler, "What-If Simülatörü", sim_result)
            st.toast("Senaryo oturum geçmişine eklendi!", icon="✅")

    # ------------------------------------------------------------------
    # SEKME 3: ALGORİTMA KARŞILAŞTIRMA LABORATUVARI
    # ------------------------------------------------------------------
    def _tab_model_comparison(self):
        metrics = self.predictor.metrics
        if not metrics:
            st.warning("`model_metrics.json` dosyası bulunamadı. Önce `python train_models.py` betiğini çalıştırın.")
            return

        meta = metrics.get("metadata", {})
        models_data = metrics.get("models", {})
        ens_data = metrics.get("ensemble", {})

        st.markdown(f"#### 🧪 {meta.get('dataset_source', 'Backblaze')} — Algoritma Kıyaslama Laboratuvarı")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Taranan Toplam Satır",
            f"{meta.get('total_rows_scanned', 0) / 1_000_000.0:.2f} M",
            f"{meta.get('total_days_processed', 0)} Gün ({meta.get('total_quarters', 1)} Çeyrek)",
        )
        k2.metric(
            "Benzersiz Gerçek Arıza",
            f"{meta.get('failure_count_total', 0):,}".replace(",", "."),
            f"{meta.get('leaked_rows_removed', 0):,} sızıntı temizlendi",
        )
        k3.metric(
            "Eğitim / Test Bölünmesi",
            f"{meta.get('train_samples', 0):,} / {meta.get('test_samples', 0):,}",
            f"Leakage: {meta.get('train_test_serial_overlap', 0)} ortak disk",
        )
        k4.metric(
            "En Yüksek Doğruluk",
            f"%{ens_data.get('accuracy', 0):.2f}",
            f"FPR: %{ens_data.get('fpr', 0):.2f} (Konsensüs)",
        )

        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

        # Tam Karşılaştırma Tablosu (5-Fold CV + PR-AUC + Brier dahil)
        table_rows = []
        for cfg in MODEL_REGISTRY:
            m = models_data.get(cfg["key"])
            if not m:
                continue
            cv = m.get("cv_5fold", {})
            cv_str = f"%{cv['roc_auc_mean']:.2f} ± {cv['roc_auc_std']:.2f}" if cv else "-"
            table_rows.append(
                {
                    "Algoritma": m["display_name"],
                    "Paradigma": m["paradigm"],
                    "Accuracy (%)": m["accuracy"],
                    "Precision (%)": m["precision"],
                    "Recall (%)": m["recall"],
                    "F1 (%)": m["f1_score"],
                    "ROC-AUC (%)": m["roc_auc"],
                    "PR-AUC (%)": m.get("pr_auc", "-"),
                    "FPR (%)": m["fpr"],
                    "Brier": m.get("brier_score", "-"),
                    "5-Fold AUC": cv_str,
                    "Çıkarım (ms)": m.get("inference_time_ms", "-"),
                }
            )
        if ens_data:
            ecv = ens_data.get("cv_5fold", {})
            ecv_str = f"%{ecv['roc_auc_mean']:.2f} ± {ecv['roc_auc_std']:.2f}" if ecv else "-"
            table_rows.append(
                {
                    "Algoritma": ens_data["display_name"],
                    "Paradigma": ens_data["paradigm"],
                    "Accuracy (%)": ens_data["accuracy"],
                    "Precision (%)": ens_data["precision"],
                    "Recall (%)": ens_data["recall"],
                    "F1 (%)": ens_data["f1_score"],
                    "ROC-AUC (%)": ens_data["roc_auc"],
                    "PR-AUC (%)": ens_data.get("pr_auc", "-"),
                    "FPR (%)": ens_data["fpr"],
                    "Brier": ens_data.get("brier_score", "-"),
                    "5-Fold AUC": ecv_str,
                    "Çıkarım (ms)": "-",
                }
            )

        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

        # Gruplu Performans Çubuk Grafiği
        metric_keys = [
            ("accuracy", "Accuracy"),
            ("precision", "Precision"),
            ("recall", "Recall (FDR)"),
            ("f1_score", "F1-Skoru"),
            ("roc_auc", "ROC-AUC"),
            ("pr_auc", "PR-AUC"),
        ]
        fig_comp = go.Figure()
        plot_series = [
            ("Random Forest", models_data.get("random_forest"), "#1B365D"),
            ("Extra Trees", models_data.get("extra_trees"), "#2563EB"),
            ("CatBoost", models_data.get("catboost"), "#0F766E"),
            ("3 Model Konsensüs", ens_data, "#D97706"),
        ]
        for label, d, color in plot_series:
            if not d:
                continue
            vals = [d.get(k, 0) for k, _ in metric_keys]
            fig_comp.add_trace(
                go.Bar(
                    name=f"{label} (FPR: %{d.get('fpr', 0):.2f})",
                    x=[lbl for _, lbl in metric_keys],
                    y=vals,
                    marker_color=color,
                    text=[f"{v:.1f}" for v in vals],
                    textposition="outside",
                )
            )
        fig_comp.update_layout(
            barmode="group",
            title=f"4 Model Yapısının Sızıntısız Test Kümesi Performansı (N = {meta.get('test_samples', 0):,})",
            yaxis=dict(range=[40, 108], title="Yüzde (%)"),
            height=355,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            margin=dict(l=20, r=20, t=75, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(248,250,252,0.7)",
        )
        st.plotly_chart(fig_comp, use_container_width=True)

        # İnteraktif ROC ve Precision-Recall Eğrileri
        short_legend = {
            "Random Forest": "RF",
            "Extra Trees": "Extra Trees",
            "CatBoost": "CatBoost",
            "3 Model Konsensüs": "Konsensüs",
        }
        c_roc, c_pr = st.columns(2, gap="large")
        with c_roc:
            fig_roc = go.Figure()
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Rastgele (0.50)",
                    line=dict(color="#94A3B8", dash="dash"),
                )
            )
            for label, d, color in plot_series:
                if d and "roc_curve" in d:
                    rc = d["roc_curve"]
                    s_lbl = short_legend.get(label, label)
                    fig_roc.add_trace(
                        go.Scatter(
                            x=rc["fpr"],
                            y=rc["tpr"],
                            mode="lines",
                            name=f"{s_lbl} (%{d['roc_auc']:.1f})",
                            line=dict(color=color, width=3 if "Konsensüs" in label else 2.2),
                        )
                    )
            fig_roc.update_layout(
                title="ROC Eğrisi (True Positive vs. False Positive Rate)",
                xaxis=dict(title=dict(text="False Positive Rate (FPR)", standoff=10), range=[0, 1]),
                yaxis=dict(title="True Positive Rate (Recall)", range=[0, 1.02]),
                height=420,
                legend=dict(
                    orientation="h",
                    yanchor="top",
                    y=-0.24,
                    xanchor="center",
                    x=0.5,
                    font=dict(size=11),
                ),
                margin=dict(l=20, r=20, t=48, b=115),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(248,250,252,0.7)",
            )
            st.plotly_chart(fig_roc, use_container_width=True)

        with c_pr:
            fig_pr = go.Figure()
            for label, d, color in plot_series:
                if d and "pr_curve" in d:
                    prc = d["pr_curve"]
                    s_lbl = short_legend.get(label, label)
                    fig_pr.add_trace(
                        go.Scatter(
                            x=prc["recall"],
                            y=prc["precision"],
                            mode="lines",
                            name=f"{s_lbl} (AP %{d.get('pr_auc', 0):.1f})",
                            line=dict(color=color, width=3 if "Konsensüs" in label else 2.2),
                        )
                    )
            fig_pr.update_layout(
                title="Precision-Recall Eğrisi (Dengesiz Veri Değerlendirmesi)",
                xaxis=dict(title=dict(text="Recall (Arıza Yakalama Oranı)", standoff=10), range=[0, 1]),
                yaxis=dict(title="Precision (Kesinlik)", range=[0, 1.04]),
                height=420,
                legend=dict(
                    orientation="h",
                    yanchor="top",
                    y=-0.24,
                    xanchor="center",
                    x=0.5,
                    font=dict(size=11),
                ),
                margin=dict(l=20, r=20, t=48, b=115),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(248,250,252,0.7)",
            )
            st.plotly_chart(fig_pr, use_container_width=True)

        # Alt İkili: Hata Matrisi + 5 Öznitelik Önem Dağılımı
        c_cm, c_fi = st.columns(2, gap="large")
        with c_cm:
            secenekler = {
                "3 Model Konsensüs (Soft Voting)": ens_data,
                "CatBoost": models_data.get("catboost"),
                "Random Forest": models_data.get("random_forest"),
                "Extra Trees": models_data.get("extra_trees"),
            }
            secili_ad = st.selectbox("Hata Matrisi Görüntülenecek Model", list(secenekler.keys()))
            secili_veri = secenekler[secili_ad]
            if secili_veri and "confusion_matrix" in secili_veri:
                cm = secili_veri["confusion_matrix"]
                z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
                text_labels = [
                    [f"TN: {cm['tn']:,}", f"FP: {cm['fp']:,}"],
                    [f"FN: {cm['fn']:,}", f"TP: {cm['tp']:,}"],
                ]
                fig_cm = go.Figure(
                    data=go.Heatmap(
                        z=z,
                        x=["Tahmin: Sağlıklı (0)", "Tahmin: Arızalı (1)"],
                        y=["Gerçek: Sağlıklı (0)", "Gerçek: Arızalı (1)"],
                        text=text_labels,
                        texttemplate="%{text}",
                        textfont={"size": 15},
                        colorscale="Blues",
                        showscale=False,
                    )
                )
                fig_cm.update_layout(
                    title=f"{secili_ad} — Hata Matrisi",
                    yaxis=dict(autorange="reversed"),
                    height=330,
                    margin=dict(l=20, r=20, t=45, b=20),
                    paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_cm, use_container_width=True)

        with c_fi:
            st.markdown("<div style='height: 30px;'></div>", unsafe_allow_html=True)
            fig_fi = go.Figure()
            short_feats = [FEATURE_LABELS[col][0] for col in FEATURE_COLS]
            for cfg in MODEL_REGISTRY:
                m = models_data.get(cfg["key"])
                if not m or "feature_importances" not in m:
                    continue
                fi_vals = [m["feature_importances"].get(col, 0) for col in FEATURE_COLS]
                fig_fi.add_trace(
                    go.Bar(
                        name=cfg["name"],
                        x=short_feats,
                        y=fi_vals,
                        marker_color=cfg["color"],
                        text=[f"%{v:.1f}" for v in fi_vals],
                        textposition="outside",
                    )
                )
            fig_fi.update_layout(
                barmode="group",
                title="5 SMART Özniteliğinin Algoritmalara Göre Önem Dağılımı (%)",
                yaxis=dict(range=[0, 65], title="Önem (%)"),
                height=330,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
                margin=dict(l=20, r=20, t=65, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(248,250,252,0.7)",
            )
            st.plotly_chart(fig_fi, use_container_width=True)

        # Çeyrek Bazlı Veri Özeti (Varsa)
        q_sum = meta.get("quarter_summaries", [])
        if q_sum:
            with st.expander(f"📅 Taranan {len(q_sum)} Backblaze Çeyreğinin Detaylı Dağılımı (2025 Q1 – 2026 Q2)"):
                df_q = pd.DataFrame(q_sum).rename(
                    columns={
                        "file": "Arşiv Dosyası",
                        "days": "Gün Sayısı",
                        "rows_scanned": "Taranan Satır",
                        "failures": "Ham Arıza Kaydı",
                    }
                )
                st.dataframe(df_q, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # SEKME 4: TOPLU CSV FİLO ANALİZİ (KURUMSAL BATCH MODU)
    # ------------------------------------------------------------------
    def _tab_fleet_analysis(self):
        st.markdown("#### 🗂️ Toplu CSV Filo Analizi (Kurumsal Sunucu / Veri Merkezi Senaryosu)")
        st.caption(
            f"DiskGuard şablonu veya doğrudan Backblaze `smart_*_raw` formatındaki CSV dosyanızı "
            f"(güvenlik ve bellek koruması gereği maks. 5 MB / {MAX_FLEET_ROWS:,} disk) yükleyerek ya da "
            "tek tıkla hazır 12 disklik örnek filoyu çalıştırarak tüm diskleri 3 model konsensüsüyle risk "
            "sırasına dizebilirsiniz. Veriler diske veya veritabanına yazılmaz, yalnızca bellek içi işlenir."
        )

        sample_df = generate_sample_fleet_df()
        sample_csv = sample_df.to_csv(index=False).encode("utf-8-sig")

        c1, c2, c3 = st.columns(3, vertical_alignment="top")
        with c1:
            if st.button("⚡ Hazır 12 Disklik Örnek Filoyu Analiz Et", type="primary", use_container_width=True):
                st.session_state["fleet_df_result"] = self.predictor.predict_batch_dataframe(sample_df)
                st.session_state["fleet_source"] = "Hazır Kurumsal Filo Örneği (12 Disk)"
                st.session_state["fleet_upload_error"] = None
                st.session_state["fleet_upload_warning"] = None
        with c2:
            st.download_button(
                "📥 Şablon CSV İndir",
                data=sample_csv,
                file_name="diskguard_filo_sablonu.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with c3:
            uploader_key = f"fleet_csv_uploader_{st.session_state['fleet_uploader_key']}"
            uploaded = st.file_uploader(
                "CSV Dosyası Yükle",
                type=None,
                key=uploader_key,
                label_visibility="collapsed",
            )

        if uploaded is not None:
            cur_file_id = getattr(uploaded, "file_id", None) or (uploaded.name, uploaded.size)
            if cur_file_id != st.session_state.get("last_uploaded_file_id"):
                clean_name = sanitize_csv_cell(os.path.basename(str(uploaded.name)))
                raw_bytes = uploaded.getvalue()
                upload_err = None
                upload_warn = None

                if not clean_name.lower().endswith(".csv"):
                    upload_err = "Geçersiz dosya türü. Lütfen yalnızca .csv uzantılı bir dosya yükleyin."
                elif len(raw_bytes) > MAX_CSV_BYTES:
                    upload_err = "Dosya boyutu çok büyük. En fazla 5 MB boyutunda CSV yüklenebilir."
                elif b"\x00" in raw_bytes[:4096]:
                    upload_err = "Geçersiz dosya içeriği. Yalnızca metin tabanlı CSV dosyaları kabul edilir."
                else:
                    try:
                        df_up = pd.read_csv(io.BytesIO(raw_bytes), nrows=MAX_FLEET_ROWS + 1)
                        if df_up.empty:
                            upload_err = "Yüklenen CSV dosyası boş görünüyor."
                        else:
                            if len(df_up) > MAX_FLEET_ROWS:
                                upload_warn = (
                                    f"Güvenlik ve bellek koruması gereği yalnızca ilk {MAX_FLEET_ROWS:,} disk analiz edildi."
                                )
                                df_up = df_up.head(MAX_FLEET_ROWS)

                            valid_cols = set(FEATURE_COLS) | {
                                "smart_5_raw", "smart_9_raw", "smart_187_raw", "smart_197_raw", "smart_198_raw"
                            }
                            if not valid_cols.intersection(df_up.columns):
                                upload_err = "Geçerli SMART sütunları bulunamadı. Lütfen şablon CSV formatını kullanın."
                            else:
                                st.session_state["fleet_df_result"] = self.predictor.predict_batch_dataframe(df_up)
                                st.session_state["fleet_source"] = f"Yüklenen Dosya: {clean_name} ({len(df_up):,} Disk)"
                                st.session_state["last_uploaded_file_id"] = cur_file_id
                                st.session_state["fleet_upload_error"] = None
                                st.session_state["fleet_upload_warning"] = upload_warn
                    except Exception:
                        upload_err = "Dosya okunamadı. Lütfen geçerli bir CSV dosyası yükleyin."

                if upload_err:
                    st.session_state["fleet_upload_error"] = upload_err
                    st.session_state["fleet_upload_warning"] = None
                    st.session_state["last_uploaded_file_id"] = None
                    st.session_state["fleet_uploader_key"] += 1
                    st.rerun()
        else:
            st.session_state["last_uploaded_file_id"] = None

        if st.session_state.get("fleet_upload_error"):
            st.error(st.session_state["fleet_upload_error"])
        if st.session_state.get("fleet_upload_warning"):
            st.warning(st.session_state["fleet_upload_warning"])

        df_res = st.session_state.get("fleet_df_result")
        if df_res is None:
            st.info(
                "Başlamak için **Hazır 12 Disklik Örnek Filoyu Analiz Et** butonuna tıklayın veya "
                "şablon / Backblaze formatında kendi CSV dosyanızı yükleyin."
            )
            return

        st.markdown(f"**Analiz Kaynağı:** {st.session_state.get('fleet_source', '')}")
        tot = len(df_res)
        crit_n = int((df_res["Konsensüs (%)"] >= 50.0).sum())
        warn_n = int(((df_res["Konsensüs (%)"] >= 30.0) & (df_res["Konsensüs (%)"] < 50.0)).sum())
        ok_n = tot - crit_n - warn_n

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Taranan Toplam Disk", f"{tot:,}".replace(",", "."))
        m2.metric("Kritik / Yüksek Riskli", f"{crit_n:,}".replace(",", "."), "Acil Yedekleme" if crit_n else "Temiz", delta_color="inverse" if crit_n else "off")
        m3.metric("Dikkat / İzleme", f"{warn_n:,}".replace(",", "."))
        m4.metric("Sağlıklı Disk", f"{ok_n:,}".replace(",", "."))

        df_chart = df_res.head(20)
        chart_title = (
            f"Filo Disklerinin Ortak Konsensüs Risk Sıralaması — En Riskli İlk 20 / {tot:,} Disk (%)"
            if tot > 20
            else "Filo Disklerinin Ortak Konsensüs Risk Sıralaması (%)"
        )
        bar_colors = [
            "#DC2626" if r >= 70.0 else ("#EA580C" if r >= 50.0 else ("#D97706" if r >= 30.0 else "#16A34A"))
            for r in df_chart["Konsensüs (%)"]
        ]
        fig_fleet = go.Figure(
            go.Bar(
                x=df_chart["Konsensüs (%)"],
                y=df_chart["Disk Kimliği"],
                orientation="h",
                marker_color=bar_colors,
                text=[f"%{r:.1f}" for r in df_chart["Konsensüs (%)"]],
                textposition="outside",
            )
        )
        fig_fleet.add_vline(x=50, line_dash="dash", line_color="#DC2626", annotation_text="Eşik (%50)")
        fig_fleet.update_layout(
            title=chart_title,
            xaxis=dict(range=[0, 112], title="Ortak Risk (%)"),
            yaxis=dict(autorange="reversed"),
            height=max(320, min(620, 34 * len(df_chart) + 80)),
            margin=dict(l=20, r=30, t=45, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(248,250,252,0.7)",
        )
        st.plotly_chart(fig_fleet, use_container_width=True)

        if tot > 20:
            st.caption(f"ℹ️ Grafikte en riskli ilk 20 disk gösterilmektedir. Aşağıdaki tabloda ve indirilen CSV'de tüm {tot:,} disk yer alır.")

        st.dataframe(df_res, use_container_width=True, hide_index=True)

        fleet_csv = df_res.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "📥 Tüm Filo Analiz Sonuçlarını CSV İndir (diskguard_filo_raporu.csv)",
            data=fleet_csv,
            file_name="diskguard_filo_raporu.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # ------------------------------------------------------------------
    # SEKME 5: OTURUM GEÇMİŞİ VE RAPORLAMA (STATELESS SESSION STATE)
    # ------------------------------------------------------------------
    def _tab_session_history(self):
        st.markdown("#### 📋 Oturum Tarama Geçmişi (Bellek İçi — Veritabanı Gerektirmez)")
        history = st.session_state.get("scan_history", [])

        if not history:
            st.info(
                "Bu oturumda henüz kaydedilmiş tarama bulunmuyor. **Canlı Analiz** sekmesinden tarama yapın "
                "veya **What-If Simülatör** sekmesinden senaryo kaydedin."
            )
            return

        df_hist = pd.DataFrame(history)
        st.dataframe(df_hist, use_container_width=True, hide_index=True)

        df_plot = df_hist.iloc[::-1].reset_index(drop=True)
        df_plot["Tarama"] = [f"#{i + 1} ({t})" for i, t in enumerate(df_plot["Zaman"])]
        fig_hist = go.Figure()
        for col_name, color in [
            ("RF (%)", "#1B365D"),
            ("Extra Trees (%)", "#2563EB"),
            ("CatBoost (%)", "#0F766E"),
            ("Konsensüs (%)", "#DC2626"),
        ]:
            if col_name in df_plot.columns:
                fig_hist.add_trace(
                    go.Scatter(
                        x=df_plot["Tarama"],
                        y=df_plot[col_name],
                        mode="lines+markers",
                        name=col_name,
                        line=dict(color=color, width=3 if col_name == "Konsensüs (%)" else 2),
                    )
                )
        fig_hist.add_hline(y=50, line_dash="dash", line_color="#94A3B8")
        fig_hist.update_layout(
            title="Oturum İçi Risk Karşılaştırma Grafiği",
            yaxis=dict(range=[0, 105], title="Risk (%)"),
            height=300,
            margin=dict(l=20, r=20, t=45, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(248,250,252,0.7)",
        )
        st.plotly_chart(fig_hist, use_container_width=True)

        c_dl, c_clr = st.columns([2.2, 1.0])
        with c_dl:
            csv_all = df_hist.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "📥 Tüm Oturum Geçmişini CSV İndir (diskguard_oturum_raporu.csv)",
                data=csv_all,
                file_name="diskguard_oturum_raporu.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with c_clr:
            if not st.session_state["confirm_clear_history"]:
                if st.button("🗑️ Geçmişi Temizle", use_container_width=True):
                    st.session_state["confirm_clear_history"] = True
                    st.rerun()
            else:
                st.warning("Geçmiş silinsin mi?")
                b_yes, b_no = st.columns(2)
                if b_yes.button("Evet, Sil", type="primary", use_container_width=True):
                    st.session_state["scan_history"] = []
                    st.session_state["confirm_clear_history"] = False
                    st.rerun()
                if b_no.button("Vazgeç", use_container_width=True):
                    st.session_state["confirm_clear_history"] = False
                    st.rerun()

    # ------------------------------------------------------------------
    # ANA ÇALIŞTIRMA AKIŞI
    # ------------------------------------------------------------------
    def display_dashboard(self):
        self._render_sidebar()
        self._render_hero()

        t1, t2, t3, t4, t5 = st.tabs(
            [
                "🔍 Canlı Analiz",
                "🎛️ What-If Simülatör",
                "📊 Model Laboratuvarı",
                "🗂️ Toplu Filo Analizi",
                "📋 Oturum Geçmişi",
            ]
        )
        with t1:
            self._tab_live_analysis()
        with t2:
            self._tab_what_if_simulator()
        with t3:
            self._tab_model_comparison()
        with t4:
            self._tab_fleet_analysis()
        with t5:
            self._tab_session_history()


if __name__ == "__main__":
    app = UIController()
    app.display_dashboard()
