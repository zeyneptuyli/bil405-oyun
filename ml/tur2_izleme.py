"""İzleme ve yeniden eğitme (Ders 9): 1. turda eğitilen modeller 2. tur oyuncularında ne kadar başarılı?

1. 1. tur verisiyle eğitilen modeller (oyuna gömülen lojistik regresyon, KNN, doğrusal regresyon)
   2. turun yeni oyuncularında test edilir. A/B grupları ayrı da raporlanır:
     - kapali: oyun 1. turla aynı -> modelin temiz testi
     - acik:   model zorluğu düşürdü -> etiketler müdahaleden etkilenir (bırakacağını tahmin ettiğimiz
               oyuncuyu kolaylaştırınca bırakmazsa, model "yanılmış" görünür)
2. Yeniden eğitme karşılaştırması: 2. tur oyuncuları GroupKFold ile katlara bölünür. Her katta
     A = yalnızca 1. turla eğitilmiş model
     B = 1. tur + diğer katlardaki 2. tur oyuncularıyla yeniden eğitilmiş model
   aynı (görülmemiş) 2. tur oyuncularında karşılaştırılır.
3. Oyuncu tipleri: 1. turun kümeleri sabit tutulur, 2. tur oyuncuları bu kümelere atanır.

Kullanım:
    python ml/tur2_izleme.py data/events_rows.csv

Çıktılar: sonuclar/zeynep/tur2/ ve data/attempts_tur2.csv
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.metrics import RocCurveDisplay, mean_squared_error, r2_score, silhouette_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from modeli_oyuna_aktar import model_kur  # noqa: E402
from on_isleme import deneme_tablosu, olaylari_oku, oyuncu_tablosu  # noqa: E402
from zeynep_modeller import (KUME_OZ, NOMINAL, ORDINAL, REG_SAYISAL, SEED, SINIF_SAYISAL, basla,  # noqa: E402
                             kaydet, metrikler, on_isleyici)

KOK = Path(__file__).resolve().parent.parent
SINIF_OZ = SINIF_SAYISAL + ORDINAL + NOMINAL
REG_OZ = REG_SAYISAL + ORDINAL + NOMINAL


def liste_oku(yol):
    yol = Path(yol)
    if not yol.exists():
        return []
    return [s.strip() for s in yol.read_text(encoding="utf-8").splitlines() if s.strip() and not s.startswith("#")]


def oyundaki_model():
    """Oyuna gömülen modelin kendisi (game/js/model.js): eşik ve katsayılar."""
    metin = (KOK / "game" / "js" / "model.js").read_text(encoding="utf-8")
    return json.loads(re.search(r"=\s*(\{.*\});", metin, re.S).group(1))


class OyundakiModel:
    """model.js'teki parametrelerle olasılık hesaplar (game/js/churn.js ile aynı hesap).

    Böylece 2. turda test edilen model, oyuncuların gerçekten karşılaştığı modelin birebir aynısıdır.
    """

    def __init__(self, js):
        self.js = js

    def fit(self, *_):
        return self

    def predict_proba(self, X):
        sutunlar = []
        for f in self.js["numeric"]:
            v = pd.to_numeric(X[f["name"]], errors="coerce").fillna(f["median"])
            sutunlar.append((v - f["mean"]) / f["scale"])
        for f in self.js["ordinal"]:
            v = X[f["name"]].fillna(f["fill"]).astype(str)
            kod = v.map({c: i for i, c in enumerate(f["categories"])}).fillna(-1)
            sutunlar.append((kod - f["mean"]) / f["scale"])
        for f in self.js["nominal"]:
            v = X[f["name"]].fillna(f["fill"]).astype(str)
            sutunlar += [(v == c).astype(float) for c in f["categories"]]
        z = np.column_stack(sutunlar) @ np.asarray(self.js["coef"]) + self.js["intercept"]
        p = 1 / (1 + np.exp(-z))
        return np.column_stack([1 - p, p])


def knn_ayari(ad):
    """1. turda GridSearchCV'nin seçtiği KNN ayarı (sonuclar/zeynep/izgara_*.csv)."""
    yol = KOK / "sonuclar" / "zeynep" / f"izgara_{ad}.csv"
    if yol.exists():
        t = pd.read_csv(yol)
        s = t[t["secildi"] == "✔"].iloc[0]
        return int(s["n_neighbors"]), str(s["weights"])
    return 5, "uniform"


def knn_kur(olcekle, k, w):
    return Pipeline([("on", on_isleyici(SINIF_SAYISAL, olcekle=olcekle)),
                     ("model", KNeighborsClassifier(n_neighbors=k, weights=w))])


def reg_hazirla(d):
    m = d[d["model_row"] & d["completion_time"].notna()].reset_index(drop=True).copy()
    m["prior_play_time_s"] = m["play_time_so_far_s"] - m["duration_s"]
    m["prior_levels_completed"] = m["levels_completed_so_far"] - 1
    return m


def reg_metrik(ad, y, p):
    mse = mean_squared_error(y, p)
    return {"degerlendirme": ad, "n": len(y), "MSE": mse, "RMSE": np.sqrt(mse),
            "R2": r2_score(y, p) if len(y) > 1 else np.nan}


# ------------------------------------------------------------------ izleme ----

def siniflandirma_izleme(m1, m2, oyundaki, cikti):
    basla("1. İZLEME: 1. turda eğitilen churn modelleri, 2. tur oyuncularında")
    X1, y1 = m1[SINIF_OZ], m1["quit"].astype(int)
    k_o, w_o = knn_ayari("knn_olcekli")
    k_s, w_s = knn_ayari("knn_olceksiz")
    esik = oyundaki.js["threshold"]
    modeller = {
        f"lojistik (oyundaki, eşik {esik:.2f})": (oyundaki, esik),
        f"knn_olcekli (k={k_o})": (knn_kur(True, k_o, w_o), 0.5),
        f"knn_olceksiz (k={k_s})": (knn_kur(False, k_s, w_s), 0.5),
    }
    for model, _ in modeller.values():
        model.fit(X1, y1)

    satirlar = []
    for grup, alt in (("tümü", m2), ("kapali", m2[m2["ab_group"] == "kapali"]), ("acik", m2[m2["ab_group"] == "acik"])):
        if alt.empty:
            continue
        for ad, (model, t) in modeller.items():
            p = model.predict_proba(alt[SINIF_OZ])[:, 1]
            satir = metrikler(ad, alt["quit"].astype(int), (p >= t).astype(int), p)
            satir["grup"] = grup
            satir["oyuncu"] = alt["player_id"].nunique()
            satirlar.append(satir)
    t = pd.DataFrame(satirlar)[["grup", "model", "oyuncu", "n", "quit=1", "accuracy", "precision", "recall", "f1", "roc_auc"]]
    onceki = KOK / "sonuclar" / "zeynep" / "siniflandirma_cv_tum_veri.csv"
    if onceki.exists():
        cv = pd.read_csv(onceki).set_index("model")["roc_auc"]
        print("1. turdaki oyuncuya göre CV ROC-AUC (karşılaştırma için):",
              {k: round(v, 3) for k, v in cv.items() if k != "taban (hep 0)"})
    t.to_csv(cikti / "izleme_siniflandirma.csv", index=False)
    print(t.round(3).to_string(index=False))

    fig, eksen = plt.subplots(figsize=(5.2, 4.6))
    lr = list(modeller.values())[0][0]
    for grup in ("kapali", "acik"):
        alt = m2[m2["ab_group"] == grup]
        if alt["quit"].nunique() == 2:
            RocCurveDisplay.from_predictions(alt["quit"].astype(int), lr.predict_proba(alt[SINIF_OZ])[:, 1],
                                             name=f"{grup} grup", ax=eksen)
    eksen.plot([0, 1], [0, 1], "k--", lw=1)
    eksen.set_title("Oyundaki lojistik regresyon: 2. tur")
    eksen.set_xlabel("Yanlış alarm oranı")
    eksen.set_ylabel("Duyarlılık")
    kaydet(fig, cikti / "izleme_roc.png")
    return t


def siniflandirma_yeniden_egitim(m1, m2, oyundaki, cikti):
    basla("2. YENİDEN EĞİTME: yalnızca 1. tur (A) ve 1. tur + 2. tur (B), görülmemiş 2. tur oyuncularında")
    g2 = m2["player_id"]
    cv = GroupKFold(n_splits=min(5, g2.nunique()))
    esik = oyundaki.js["threshold"]
    p_a = np.zeros(len(m2))
    p_b = np.zeros(len(m2))
    a = oyundaki  # A: oyuna gömülen model (yalnızca 1. tur)
    for tr, te in cv.split(m2, groups=g2):
        p_a[te] = a.predict_proba(m2.iloc[te][SINIF_OZ])[:, 1]
        birlesik = pd.concat([m1, m2.iloc[tr]])
        b = clone(model_kur(1.0)).fit(birlesik[SINIF_OZ], birlesik["quit"].astype(int))
        p_b[te] = b.predict_proba(m2.iloc[te][SINIF_OZ])[:, 1]

    satirlar = []
    for grup, maske in (("tümü", np.ones(len(m2), bool)), ("kapali", (m2["ab_group"] == "kapali").to_numpy()),
                        ("acik", (m2["ab_group"] == "acik").to_numpy())):
        y = m2.loc[maske, "quit"].astype(int)
        for ad, p in (("A: oyundaki (1. tur)", p_a), ("B: 1. + 2. tur", p_b)):
            for etiket, t in ((f"eşik {esik:.2f}", esik), ("eşik 0.50", 0.5)):
                s = metrikler(ad, y, (p[maske] >= t).astype(int), p[maske])
                s.update({"grup": grup, "esik": etiket})
                satirlar.append(s)
    t = pd.DataFrame(satirlar)[["grup", "model", "esik", "n", "quit=1", "precision", "recall", "f1", "roc_auc"]]
    t.to_csv(cikti / "yeniden_egitim_siniflandirma.csv", index=False)
    print(f"{cv.get_n_splits()} kat; her 2. tur oyuncusu bir kez testte. Lojistik regresyon, C=1.")
    print(t.round(3).to_string(index=False))

    ozet = t[(t["esik"] == f"eşik {esik:.2f}")].pivot(index="grup", columns="model", values="roc_auc").reindex(["tümü", "kapali", "acik"])
    fig, eksen = plt.subplots(figsize=(6, 3.8))
    ozet.plot.bar(ax=eksen, rot=0)
    eksen.set_ylim(0, 1)
    eksen.axhline(0.5, color="k", ls="--", lw=1)
    eksen.set_ylabel("ROC-AUC")
    eksen.set_title("Yeniden eğitmenin etkisi (2. tur oyuncuları)")
    kaydet(fig, cikti / "yeniden_egitim_auc.png")


def regresyon_izleme(d1, d2, cikti):
    basla("3. REGRESYON: tamamlama süresi, 1. tur modeli ve yeniden eğitme")
    r1, r2 = reg_hazirla(d1), reg_hazirla(d2)
    print(f"Başarılı deneme: 1. tur {len(r1)}, 2. tur {len(r2)} ({r2['player_id'].nunique()} oyuncu)")
    model = Pipeline([("on", on_isleyici(REG_SAYISAL)), ("model", LinearRegression())]).fit(r1[REG_OZ], r1["completion_time"])
    satirlar = []
    for grup, alt in (("tümü", r2), ("kapali", r2[r2["ab_group"] == "kapali"]), ("acik", r2[r2["ab_group"] == "acik"])):
        if len(alt):
            s = reg_metrik(f"A: 1. tur modeli, {grup}", alt["completion_time"], model.predict(alt[REG_OZ]))
            satirlar.append(s)
    g2 = r2["player_id"]
    cv = GroupKFold(n_splits=min(5, g2.nunique()))
    p_a, p_b = np.zeros(len(r2)), np.zeros(len(r2))
    for tr, te in cv.split(r2, groups=g2):
        p_a[te] = model.predict(r2.iloc[te][REG_OZ])
        birlesik = pd.concat([r1, r2.iloc[tr]])
        b = clone(model).fit(birlesik[REG_OZ], birlesik["completion_time"])
        p_b[te] = b.predict(r2.iloc[te][REG_OZ])
    satirlar.append(reg_metrik("A: yalnızca 1. tur (katlarda)", r2["completion_time"], p_a))
    satirlar.append(reg_metrik("B: 1. + 2. tur (katlarda)", r2["completion_time"], p_b))
    t = pd.DataFrame(satirlar)
    t.to_csv(cikti / "izleme_regresyon.csv", index=False)
    print(t.round(3).to_string(index=False))
    print("Not: açık grupta zorluk düştüğü için süreler kısalabilir; difficulty modelde öznitelik değil.")


def kume_atama(d1, d2, cikti):
    basla("4. OYUNCU TİPLERİ: 2. tur oyuncuları 1. turun kümelerine atanır")
    o1, o2 = oyuncu_tablosu(d1), oyuncu_tablosu(d2)
    hazirla = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]).fit(o1[KUME_OZ])
    X1 = hazirla.transform(o1[KUME_OZ])
    k_sil = range(2, min(8, len(o1) - 1) + 1)
    k = max(k_sil, key=lambda k: silhouette_score(X1, KMeans(k, n_init=10, random_state=SEED).fit_predict(X1)))
    km = KMeans(k, init="k-means++", n_init=10, random_state=SEED).fit(X1)
    o1["kume"] = km.labels_
    o2["kume"] = km.predict(hazirla.transform(o2[KUME_OZ]))
    grup = d2.groupby("player_id")["ab_group"].first()
    o2["ab_group"] = o2["player_id"].map(grup)
    dagilim = pd.concat([o1.assign(tur="1. tur", ab_group="-"), o2.assign(tur="2. tur")]).groupby(
        ["tur", "ab_group", "kume"]).size().unstack(fill_value=0)
    dagilim.to_csv(cikti / "kume_dagilimi.csv")
    print(f"k = {k} (1. tur silüetine göre). Küme başına oyuncu sayısı:")
    print(dagilim.to_string())
    profil = pd.concat([o1, o2]).groupby("kume")[KUME_OZ].mean()
    print("\nKüme ortalamaları (iki tur birlikte):")
    print(profil.round(2).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("events", help="Supabase'den indirilen olay CSV'si (iki tur birlikte)")
    ap.add_argument("--test-listesi", default=str(KOK / "data" / "tur2_test_oyunculari.txt"))
    ap.add_argument("--cikti", default=str(KOK / "sonuclar" / "zeynep" / "tur2"))
    a = ap.parse_args()
    cikti = Path(a.cikti)
    cikti.mkdir(parents=True, exist_ok=True)

    e1 = olaylari_oku(a.events, "tur1", liste_oku(KOK / "data" / "haric_oyuncular.txt"))
    tum2 = olaylari_oku(a.events, "tur2")
    testler = set(liste_oku(a.test_listesi))
    tekrar = set(tum2["player_id"]) & set(e1["player_id"])
    e2 = tum2[~tum2["player_id"].isin(testler | tekrar)]
    print(f"2. tur: {tum2['player_id'].nunique()} oyuncu; çıkarılan: {len(testler & set(tum2['player_id']))} test, "
          f"{len(tekrar - testler)} başka 1. tur oyuncusu -> kalan {e2['player_id'].nunique()}")

    d1, d2 = deneme_tablosu(e1), deneme_tablosu(e2)
    d2.to_csv(KOK / "data" / "attempts_tur2.csv", index=False)
    m1 = d1[d1["model_row"]].reset_index(drop=True)
    m2 = d2[d2["model_row"]].reset_index(drop=True)
    for ad, m in (("1. tur", m1), ("2. tur", m2)):
        gr = m.groupby("ab_group")["player_id"].nunique().to_dict() if m["ab_group"].notna().any() else {}
        print(f"{ad}: {m['player_id'].nunique()} oyuncu, {len(m)} deneme, quit=1: {int(m['quit'].sum())} "
              f"({m['quit'].mean():.1%}) {gr}")

    oyundaki = OyundakiModel(oyundaki_model())
    # Kontrol: model.js, 1. tur verisiyle sklearn'ün aynı ayarlarla eğittiği modele çok yakın olmalı.
    yakin = model_kur(1.0).fit(m1[SINIF_OZ], m1["quit"].astype(int)).predict_proba(m1[SINIF_OZ])[:, 1]
    fark = np.abs(oyundaki.predict_proba(m1[SINIF_OZ])[:, 1] - yakin).max()
    print(f"Oyundaki model, {oyundaki.js['trained']['rows']} denemeyle eğitilmiş; "
          f"şimdiki 1. tur verisiyle yeniden eğitilen modelden en büyük olasılık farkı: {fark:.3f}")
    siniflandirma_izleme(m1, m2, oyundaki, cikti)
    siniflandirma_yeniden_egitim(m1, m2, oyundaki, cikti)
    regresyon_izleme(d1, d2, cikti)
    kume_atama(d1, d2, cikti)
    print(f"\nÇıktılar: {cikti}")


if __name__ == "__main__":
    main()
