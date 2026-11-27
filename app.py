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
# SABİTLER VE ŞEMA TANIMLARI
# ==============================================================================
FEATURE_COLS = [
    "smart_5_reallocated_sectors",
    "smart_9_power_on_hours",
    "smart_187_uncorrectable_errors",
    "smart_197_pending_sectors",
]

FEATURE_LABELS = {
    "smart_5_reallocated_sectors": ("SMART 5", "Reallocated Sectors", "Bozuk / Taşınan Sektör"),
    "smart_9_power_on_hours": ("SMART 9", "Power-On Hours", "Toplam Çalışma Saati"),
    "smart_187_uncorrectable_errors": ("SMART 187", "Uncorrectable Errors", "Düzeltilemeyen Hata"),
    "smart_197_pending_sectors": ("SMART 197", "Pending Sectors", "Kararsız Bekleyen Sektör"),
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


# ==============================================================================
# ÖNBELLEKLİ KAYNAK YÜKLEYİCİLER (STREAMLIT CACHE)
# ==============================================================================
@st.cache_resource(show_spinner=False)
def load_all_models():
    loaded = {}
    for cfg in MODEL_REGISTRY:
        path = cfg["file"]
        if not os.path.exists(path):
            loaded[cfg["key"]] = None
            continue
        try:
            if cfg["type"] == "catboost":
                model = CatBoostClassifier()
                model.load_model(path)
                loaded[cfg["key"]] = model
            else:
                loaded[cfg["key"]] = joblib.load(path)
        except Exception:
            loaded[cfg["key"]] = None
    return loaded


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
                if "Reallocated_Sector_Ct" in satir:
                    veriler["smart_5_reallocated_sectors"] = int(parcalar[9])
                    veri_bulundu = True
                elif "Power_On_Hours" in satir:
                    veriler["smart_9_power_on_hours"] = int(parcalar[9])
                    veri_bulundu = True
                elif "Reported_Uncorrect" in satir:
                    veriler["smart_187_uncorrectable_errors"] = int(parcalar[9])
                elif "Current_Pending_Sector" in satir:
                    veriler["smart_197_pending_sectors"] = int(parcalar[9])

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
            }
        elif profil == "Erken Yıpranma":
            veriler = {
                "smart_5_reallocated_sectors": random.randint(3, 12),
                "smart_9_power_on_hours": random.randint(14000, 26000),
                "smart_187_uncorrectable_errors": random.randint(1, 3),
                "smart_197_pending_sectors": random.randint(1, 5),
            }
        elif profil == "Kritik Arıza Riski":
            veriler = {
                "smart_5_reallocated_sectors": random.randint(25, 120),
                "smart_9_power_on_hours": random.randint(22000, 48000),
                "smart_187_uncorrectable_errors": random.randint(5, 25),
                "smart_197_pending_sectors": random.randint(8, 35),
            }
        else:
            secim = random.choices(["ok", "warn", "crit"], weights=[0.45, 0.25, 0.30], k=1)[0]
            if secim == "ok":
                veriler = {
                    "smart_5_reallocated_sectors": 0,
                    "smart_9_power_on_hours": random.randint(1200, 12000),
                    "smart_187_uncorrectable_errors": 0,
                    "smart_197_pending_sectors": 0,
                }
            elif secim == "warn":
                veriler = {
                    "smart_5_reallocated_sectors": random.randint(2, 10),
                    "smart_9_power_on_hours": random.randint(12000, 25000),
                    "smart_187_uncorrectable_errors": random.randint(0, 2),
                    "smart_197_pending_sectors": random.randint(1, 4),
                }
            else:
                veriler = {
                    "smart_5_reallocated_sectors": random.randint(18, 95),
                    "smart_9_power_on_hours": random.randint(18000, 45000),
                    "smart_187_uncorrectable_errors": random.randint(4, 20),
                    "smart_197_pending_sectors": random.randint(6, 30),
                }
        return veriler, f"Bulut Simülasyon ({profil})"


# ==============================================================================
# UML MODÜLÜ: ÇOKLU YAPAY ZEKA TAHMİNCİSİ (RF + EXTRA TREES + CATBOOST)
# ==============================================================================
class MultiModelPredictor:
    def __init__(self):
        self.models = load_all_models()
        self.metrics = load_metrics_json()

    def available_count(self):
        return sum(1 for m in self.models.values() if m is not None)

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
            padding-top: 1.4rem;
            padding-bottom: 2.2rem;
            max-width: 1260px;
        }
        .hero-banner {
            background: linear-gradient(135deg, #0F172A 0%, #1B365D 55%, #0F766E 100%);
            padding: 1.5rem 1.8rem;
            border-radius: 16px;
            color: #FFFFFF;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 26px rgba(15, 23, 42, 0.14);
        }
        .hero-title {
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 0 0 0.35rem 0;
            color: #FFFFFF;
        }
        .hero-sub {
            font-size: 0.96rem;
            color: #CBD5E1;
            margin: 0;
            line-height: 1.45;
        }
        .hero-badges {
            margin-top: 0.85rem;
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
        }
        .hero-badge {
            background: rgba(255, 255, 255, 0.13);
            border: 1px solid rgba(255, 255, 255, 0.22);
            color: #F8FAFC;
            padding: 0.22rem 0.68rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .sensor-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #1B365D;
            border-radius: 12px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .sensor-id {
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
        }
        .sensor-val {
            font-size: 1.65rem;
            font-weight: 800;
            color: #0F172A;
            margin: 0.18rem 0;
        }
        .sensor-desc {
            font-size: 0.8rem;
            color: #475569;
            margin-bottom: 0.35rem;
        }
        .pill {
            display: inline-block;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            font-size: 0.73rem;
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
            padding: 0.85rem 1.05rem;
            margin-bottom: 0.7rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        .model-card-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.2rem;
        }
        .model-name {
            font-size: 0.98rem;
            font-weight: 700;
            color: #0F172A;
        }
        .model-paradigm {
            font-size: 0.77rem;
            color: #64748B;
            margin-bottom: 0.4rem;
        }
        .model-score {
            font-size: 1.35rem;
            font-weight: 800;
        }
        .action-box {
            border-radius: 12px;
            padding: 1rem 1.2rem;
            border: 1px solid #E2E8F0;
            margin-top: 0.6rem;
        }
        .action-ok { background: #F0FDF4; border-left: 5px solid #16A34A; }
        .action-warn { background: #FFFBEB; border-left: 5px solid #D97706; }
        .action-crit { background: #FEF2F2; border-left: 5px solid #DC2626; }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            border-bottom: 1px solid #E2E8F0;
            padding-bottom: 0.25rem;
        }
        .stTabs [data-baseweb="tab"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.5rem 1.05rem;
            font-weight: 600;
            color: #334155;
        }
        .stTabs [aria-selected="true"] {
            background-color: #1B365D !important;
            color: #FFFFFF !important;
            border-color: #1B365D !important;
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
    if col == "smart_197_pending_sectors":
        if val >= 5:
            return "Kritik Kararsızlık", "pill-crit", "#DC2626"
        if val >= 1:
            return "Bekleyen Sektör", "pill-warn", "#D97706"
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
        height=275,
        margin=dict(l=20, r=20, t=48, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="sans-serif"),
    )
    return fig


def build_model_bar_figure(result: dict):
    names = []
    values = []
    colors = []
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
        height=290,
        margin=dict(l=18, r=18, t=44, b=18),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(248,250,252,0.7)",
    )
    return fig


# ==============================================================================
# UML MODÜLÜ: KULLANICI ARAYÜZÜ YÖNETİCİSİ (UIController)
# ==============================================================================
class UIController:
    def __init__(self):
        st.set_page_config(
            page_title="DiskGuard — Çoklu Yapay Zeka Destekli SMART Verileri ile SSD/HDD Arıza Riskini Erken Tahmin Eden Sistem",
            page_icon="🛡️",
            layout="wide",
            initial_sidebar_state="expanded",
        )
        inject_custom_css()
        self.predictor = MultiModelPredictor()
        self._init_session_state()

    def _init_session_state(self):
        if "last_scan" not in st.session_state:
            st.session_state["last_scan"] = None
        if "scan_history" not in st.session_state:
            st.session_state["scan_history"] = []
        if "sim_s5" not in st.session_state:
            st.session_state["sim_s5"] = 0
        if "sim_s9" not in st.session_state:
            st.session_state["sim_s9"] = 4200
        if "sim_s187" not in st.session_state:
            st.session_state["sim_s187"] = 0
        if "sim_s197" not in st.session_state:
            st.session_state["sim_s197"] = 0
        if "confirm_clear_history" not in st.session_state:
            st.session_state["confirm_clear_history"] = False

    def _record_history(self, veriler: dict, kaynak: str, result: dict):
        ind = result["individual"]
        row = {
            "Zaman": datetime.now().strftime("%H:%M:%S"),
            "Kaynak": kaynak,
            "SMART 5": int(veriler["smart_5_reallocated_sectors"]),
            "SMART 9": int(veriler["smart_9_power_on_hours"]),
            "SMART 187": int(veriler["smart_187_uncorrectable_errors"]),
            "SMART 197": int(veriler["smart_197_pending_sectors"]),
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
            st.caption("TBML-403-01 • Çoklu Model (RF + Extra Trees + CatBoost)")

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

            st.markdown("---")
            st.markdown("#### 📊 Eğitim Veri Seti Özeti")
            metrics = self.predictor.metrics
            if metrics and "metadata" in metrics:
                meta = metrics["metadata"]
                ens = metrics.get("ensemble", {})
                cb = metrics.get("models", {}).get("catboost", {})
                st.info(
                    f"**Kaynak:** Backblaze 2026 Q2 ({meta.get('total_days_processed', 91)} gün)\n\n"
                    f"**Taranan Kayıt:** {meta.get('total_rows_scanned', 0):,}\n\n"
                    f"**Gerçek Arıza:** {meta.get('failure_count_total', 0):,} disk"
                )
                c1, c2 = st.columns(2)
                c1.metric("Konsensüs Acc.", f"%{ens.get('accuracy', 0):.1f}")
                c2.metric("Konsensüs FPR", f"%{ens.get('fpr', 0):.2f}")
                st.metric("En İyi Tekil AUC (CatBoost)", f"%{cb.get('roc_auc', 0):.2f}")
            else:
                st.caption("`model_metrics.json` dosyası yüklenmedi.")

            st.markdown("---")
            st.markdown("#### ⚙️ Mimari İlkeler")
            st.markdown(
                "- **Durumsuz (Stateless):** Kalıcı DB yok\n"
                "- **OOP / ABC:** `IDataCollector` hibrit akış\n"
                "- **Güvenlik:** Salt-okunur & `shell=False`"
            )

    def _render_hero(self):
        st.markdown(
            """
            <div class="hero-banner">
                <div class="hero-title">🛡️ DiskGuard — Çoklu Yapay Destekli Zeka SMART Verileri ile SSD/HDD Arıza Riskini Erken Tahmin Eden Sistem</div>
                <p class="hero-sub">
                    ATA/SATA depolama birimlerinin 4 çekirdek SMART sensörünü analiz ederek yaklaşan donanım arızalarını
                    <b>Random Forest</b>, <b>Extra Trees</b> ve <b>CatBoost</b> algoritmalarının ortak konsensüsü ile önceden tespit eder.
                </p>
                <div class="hero-badges">
                    <span class="hero-badge">Backblaze 2026 Q2 (31,9M Kayıt)</span>
                    <span class="hero-badge">3 Algoritma + Soft Voting Konsensüs</span>
                    <span class="hero-badge">OOP / ABC Hibrit Mimarisi</span>
                    <span class="hero-badge">Durumsuz (Stateless) &amp; Anlık Analiz</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    def _render_sensor_cards(self, veriler: dict):
        cols = st.columns(4)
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
            st.plotly_chart(
                build_gauge_figure(result["ensemble_risk"]),
                use_container_width=True,
            )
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
                    "Yedekleme planınızı doğrulayın ve SMART 5 / 187 / 197 artışını yakından izleyin."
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
                    <div style="font-size:1.02rem; font-weight:800; color:{lvl_col}; margin-bottom:0.35rem;">
                        {uzlasma_baslik}
                    </div>
                    <div style="font-size:0.88rem; color:#1E293B; line-height:1.45;">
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
                "🔍 Hibrit Taramayı Başlat (3 Model Konsensüs Analizi)",
                type="primary",
                use_container_width=True,
            )

        if tara_basildi:
            with st.spinner("Ortam algılanıyor, SMART sensörleri okunuyor ve 3 yapay zeka modeli çalıştırılıyor..."):
                time.sleep(0.35)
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
                "(veya bulut ortamında otomatik simülasyon akışını) 3 yapay zeka modeliyle başlatabilirsiniz."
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
    # SEKME 2: CANLI WHAT-IF SENSÖR SİMÜLATÖRÜ
    # ------------------------------------------------------------------
    def _apply_preset(self, s5, s9, s187, s197):
        st.session_state["sim_s5"] = s5
        st.session_state["sim_s9"] = s9
        st.session_state["sim_s187"] = s187
        st.session_state["sim_s197"] = s197

    def _tab_what_if_simulator(self):
        st.markdown("#### 🎛️ Etkileşimli Sensör Simülatörü (What-If Analizi)")
        st.caption(
            "Sunum sırasında SMART değerlerini anlık değiştirerek Random Forest, Extra Trees ve CatBoost "
            "modellerinin karar sınırlarına verdiği tepkiyi canlı karşılaştırabilirsiniz."
        )

        p1, p2, p3 = st.columns(3)
        p1.button(
            "✅ Senaryo 1: Sağlıklı Disk",
            on_click=self._apply_preset,
            args=(0, 4200, 0, 0),
            use_container_width=True,
        )
        p2.button(
            "🟡 Senaryo 2: Erken Yıpranma",
            on_click=self._apply_preset,
            args=(6, 18500, 1, 2),
            use_container_width=True,
        )
        p3.button(
            "🔴 Senaryo 3: Kritik Arızalı Disk",
            on_click=self._apply_preset,
            args=(48, 32000, 9, 16),
            use_container_width=True,
        )

        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
        sc1, sc2 = st.columns(2)
        with sc1:
            s5 = st.slider("SMART 5 — Reallocated Sectors (Taşınan Sektör)", 0, 200, key="sim_s5")
            s187 = st.slider("SMART 187 — Uncorrectable Errors (Düzeltilemeyen Hata)", 0, 50, key="sim_s187")
        with sc2:
            s197 = st.slider("SMART 197 — Current Pending Sectors (Kararsız Sektör)", 0, 100, key="sim_s197")
            s9 = st.slider("SMART 9 — Power-On Hours (Çalışma Saati)", 0, 60000, step=250, key="sim_s9")

        sim_veriler = {
            "smart_5_reallocated_sectors": s5,
            "smart_9_power_on_hours": s9,
            "smart_187_uncorrectable_errors": s187,
            "smart_197_pending_sectors": s197,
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

        st.markdown("#### 🧪 Backblaze 2026 Q2 Gerçek Veri Seti — Algoritma Kıyaslama Laboratuvarı")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Taranan Toplam Satır", f"{meta.get('total_rows_scanned', 0):,}".replace(",", "."))
        k2.metric("Toplanan Gerçek Arıza", f"{meta.get('failure_count_total', 0):,}".replace(",", "."))
        k3.metric("Eğitim / Test Bölünmesi", f"{meta.get('train_samples', 0):,} / {meta.get('test_samples', 0):,}")
        k4.metric("En Yüksek Doğruluk", f"%{ens_data.get('accuracy', 0):.2f}", "3 Model Konsensüs")

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

        table_rows = []
        for cfg in MODEL_REGISTRY:
            m = models_data.get(cfg["key"])
            if not m:
                continue
            table_rows.append(
                {
                    "Algoritma": m["display_name"],
                    "Paradigma": m["paradigm"],
                    "Accuracy (%)": m["accuracy"],
                    "Precision (%)": m["precision"],
                    "Recall / FDR (%)": m["recall"],
                    "F1-Skoru (%)": m["f1_score"],
                    "ROC-AUC (%)": m["roc_auc"],
                    "FPR (%)": m["fpr"],
                    "Eğitim (sn)": m.get("train_time_sec", "-"),
                    "Çıkarım (ms)": m.get("inference_time_ms", "-"),
                }
            )
        if ens_data:
            table_rows.append(
                {
                    "Algoritma": ens_data["display_name"],
                    "Paradigma": ens_data["paradigm"],
                    "Accuracy (%)": ens_data["accuracy"],
                    "Precision (%)": ens_data["precision"],
                    "Recall / FDR (%)": ens_data["recall"],
                    "F1-Skoru (%)": ens_data["f1_score"],
                    "ROC-AUC (%)": ens_data["roc_auc"],
                    "FPR (%)": ens_data["fpr"],
                    "Eğitim (sn)": "-",
                    "Çıkarım (ms)": "-",
                }
            )

        df_comp = pd.DataFrame(table_rows)
        st.dataframe(df_comp, use_container_width=True, hide_index=True)

        metric_keys = [
            ("accuracy", "Accuracy"),
            ("precision", "Precision"),
            ("recall", "Recall (FDR)"),
            ("f1_score", "F1-Skoru"),
            ("roc_auc", "ROC-AUC"),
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
            title="4 Model Yapısının Test Kümesi Performans Kıyaslaması (N = 3.002)",
            yaxis=dict(range=[55, 106], title="Yüzde (%)"),
            height=360,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            margin=dict(l=20, r=20, t=75, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(248,250,252,0.7)",
        )
        st.plotly_chart(fig_comp, use_container_width=True)

        c_cm, c_fi = st.columns(2, gap="large")

        with c_cm:
            secenekler = {
                "CatBoost": models_data.get("catboost"),
                "Random Forest": models_data.get("random_forest"),
                "Extra Trees": models_data.get("extra_trees"),
                "3 Model Konsensüs (Soft Voting)": ens_data,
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
                title="Algoritmalara Göre SMART Öznitelik Önem Dağılımı (%)",
                yaxis=dict(range=[0, 75], title="Önem (%)"),
                height=330,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
                margin=dict(l=20, r=20, t=65, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(248,250,252,0.7)",
            )
            st.plotly_chart(fig_fi, use_container_width=True)

    # ------------------------------------------------------------------
    # SEKME 4: OTURUM GEÇMİŞİ VE RAPORLAMA (STATELESS SESSION STATE)
    # ------------------------------------------------------------------
    def _tab_session_history(self):
        st.markdown("#### 📋 Oturum Tarama Geçmişi (Bellek İçi — Veritabanı Gerektirmez)")
        history = st.session_state.get("scan_history", [])

        if not history:
            st.info(
                "Bu oturumda henüz kaydedilmiş tarama bulunmuyor. **Canlı Analiz** sekmesinden tarama yapın "
                "veya **What-If Simülatörü** sekmesinden senaryo kaydedin."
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

        t1, t2, t3, t4 = st.tabs(
            [
                "🔍 Canlı Hibrit Analiz",
                "🎛️ What-If Simülatörü",
                "📊 Algoritma Karşılaştırma",
                "📋 Oturum Geçmişi & Rapor",
            ]
        )
        with t1:
            self._tab_live_analysis()
        with t2:
            self._tab_what_if_simulator()
        with t3:
            self._tab_model_comparison()
        with t4:
            self._tab_session_history()


if __name__ == "__main__":
    app = UIController()
    app.display_dashboard()
