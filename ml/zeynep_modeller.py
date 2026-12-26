"""Zeynep'in modelleri.

  A. Sınıflandırma (quit): lojistik regresyon ve KNN
     GridSearchCV + GroupKFold, KNN ölçekli / ölçeksiz karşılaştırması
  B. Regresyon (completion_time): doğrusal regresyon
  C. Kümeleme (oyuncu tipleri): K-Means, dirsek (WCSS) ve silüet

Kullanım (önce ml/on_isleme.py çalıştırılmış olmalı):
    python ml/zeynep_modeller.py
    python ml/zeynep_modeller.py --sadece siniflandirma

Çıktılar: sonuclar/zeynep/ (tablolar CSV, grafikler PNG)

Bölme her zaman oyuncuya göredir: test setindeki oyuncular eğitimde hiç görülmez.
İmputer, encoder ve scaler Pipeline içindedir; yalnızca eğitim katlarına fit edilir.
"""
import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LinearRegression, LogisticRegression  # noqa: E402
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, confusion_matrix,  # noqa: E402
                             f1_score, mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score, silhouette_score)
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit, cross_val_predict  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler  # noqa: E402

KOK = Path(__file__).resolve().parent.parent
SEED = 42

ORDINAL = ["experience"]
DENEYIM_SIRASI = [["hic", "biraz", "cok"]]
NOMINAL = ["device", "prev_outcome"]

# Sınıflandırma: denemenin sonunda bilinen her şey (bkz. README, attempts.csv).
SINIF_SAYISAL = ["level", "attempt_no", "attempt_in_level", "duration_s", "died", "jumps", "jumps_per_s",
                 "powerups", "mean_reaction_ms", "consecutive_deaths", "deaths_in_level_so_far",
                 "deaths_so_far", "levels_completed_so_far", "play_time_so_far_s"]

# Regresyon: hedef denemenin süresi olduğu için süreden türeyen öznitelikler (duration_s, jumps_per_s,
# play_time_so_far_s) çıkarıldı; yerine denemeden ÖNCEKİ toplamlar kullanıldı.
REG_SAYISAL = ["level", "attempt_no", "attempt_in_level", "deaths_in_level_so_far", "deaths_so_far",
               "prior_levels_completed", "prior_play_time_s", "jumps", "powerups", "mean_reaction_ms"]

KUME_OZ = ["death_rate", "mean_attempts_per_level", "mean_speed_px_s", "mean_reaction_ms", "jumps_per_s"]

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*(ill-defined|Only one class|single label|least populated).*")


# ---------------------------------------------------------------- ortak ----

def on_isleyici(sayisal, olcekle=True):
    """Eksik veri doldurma + kodlama (+ isteğe bağlı ölçekleme). Pipeline içinde kullanılır."""
    sayi = [("imputer", SimpleImputer(strategy="median"))]
    sira = [("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OrdinalEncoder(categories=DENEYIM_SIRASI, handle_unknown="use_encoded_value",
                                       unknown_value=-1))]
    if olcekle:
        sayi.append(("scaler", StandardScaler()))
        sira.append(("scaler", StandardScaler()))
    return ColumnTransformer([
        ("sayisal", Pipeline(sayi), sayisal),
        ("ordinal", Pipeline(sira), ORDINAL),
        ("nominal", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                              ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), NOMINAL),
    ])


def oyuncuya_gore_bol(X, y, gruplar):
    """%80 eğitim / %20 test, oyuncuya göre (GroupShuffleSplit, sabit random_state)."""
    return next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, gruplar))


def grup_cv(gruplar):
    return GroupKFold(n_splits=min(5, gruplar.nunique()))


def kaydet(fig, yol):
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def basla(baslik):
    print(f"\n{'=' * 70}\n{baslik}\n{'=' * 70}")


# ------------------------------------------------------- A. sınıflandırma ----

def kat_ortalamasi(cv_results, metrik):
    """Katların ortalaması, tanımsız (NaN) katlar hariç.

    Oyunu bitiren bir oyuncu test katına düşerse o katta quit=1 hiç olmaz ve ROC-AUC tanımsızdır;
    GridSearchCV'nin kendi ortalaması o zaman tümden NaN olur.
    """
    katlar = [k for k in cv_results if k.startswith("split") and k.endswith(f"_test_{metrik}")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.vstack([np.asarray(cv_results[k], dtype=float) for k in katlar]), axis=0)


def en_iyi_index(cv_results):
    """GridSearchCV refit: önce ROC-AUC, tanımsızsa F1, o da yoksa duyarlılık (tanımlı katların ortalaması)."""
    for metrik in ("roc_auc", "f1", "recall"):
        s = kat_ortalamasi(cv_results, metrik)
        if np.isfinite(s).any():
            return int(np.nanargmax(s))
    return 0


def izgara_ara(ad, pipe, izgara, X, y, gruplar, cikti):
    cv = grup_cv(gruplar)
    arama = GridSearchCV(pipe, izgara, cv=cv, scoring={"roc_auc": "roc_auc", "f1": "f1", "recall": "recall",
                                                       "accuracy": "accuracy"},
                         refit=en_iyi_index, error_score=np.nan, n_jobs=1)
    arama.fit(X, y, groups=gruplar)
    tablo = pd.DataFrame(arama.cv_results_["params"])
    tablo.columns = [c.split("__")[-1] for c in tablo.columns]
    for m in ("roc_auc", "f1", "recall", "accuracy"):
        tablo[f"cv_{m}"] = kat_ortalamasi(arama.cv_results_, m)
        tablo[f"cv_{m}_std"] = arama.cv_results_[f"std_test_{m}"]
    tablo["secildi"] = ""
    tablo.loc[arama.best_index_, "secildi"] = "✔"
    tablo.to_csv(cikti / f"izgara_{ad}.csv", index=False)
    print(f"\n{ad}: {cv.get_n_splits()} katlı GroupKFold ile hiperparametre arama")
    print(tablo.drop(columns=[c for c in tablo.columns if c.endswith("_std")]).round(3).to_string(index=False))
    return arama


def metrikler(ad, y, tahmin, olasilik):
    iki_sinif = pd.Series(y).nunique() == 2
    return {"model": ad, "n": len(y), "quit=1": int(np.sum(y)),
            "accuracy": accuracy_score(y, tahmin),
            "precision": precision_score(y, tahmin, zero_division=0),
            "recall": recall_score(y, tahmin, zero_division=0),
            "f1": f1_score(y, tahmin, zero_division=0),
            "roc_auc": roc_auc_score(y, olasilik) if iki_sinif else np.nan}


def siniflandirma(d, cikti):
    basla("A. SINIFLANDIRMA: oyuncu bu denemeden sonra bırakır mı? (quit)")
    m = d[d["model_row"]].reset_index(drop=True)
    X, y, g = m[SINIF_SAYISAL + ORDINAL + NOMINAL], m["quit"].astype(int), m["player_id"]
    print(f"Satır: {len(m)} | Oyuncu: {g.nunique()} | quit=1: {y.sum()} ({y.mean():.1%})")
    if g.nunique() < 3 or y.sum() < 2:
        print("Yeterli veri yok (en az 3 oyuncu ve 2 quit=1 gerekir). Atlanıyor.")
        return

    tr, te = oyuncuya_gore_bol(X, y, g)
    Xtr, Xte, ytr, yte, gtr = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te], g.iloc[tr]
    print(f"Eğitim: {len(tr)} satır, {gtr.nunique()} oyuncu, quit=1: {ytr.sum()} | "
          f"Test: {len(te)} satır, {g.iloc[te].nunique()} oyuncu (eğitimde hiç görülmedi), quit=1: {yte.sum()}")
    if ytr.nunique() < 2:
        print("Eğitim setinde yalnızca tek sınıf var; model eğitilemez. Daha fazla veri gerekli.")
        return

    # KNN'de k, en küçük eğitim katından büyük olamaz.
    en_kucuk_kat = min(len(a) for a, _ in grup_cv(gtr).split(Xtr, ytr, gtr))
    k_adaylari = [k for k in (1, 3, 5, 7, 9, 15, 25) if k <= en_kucuk_kat] or [1]

    modeller = {
        "lojistik": izgara_ara("lojistik", Pipeline([
            ("on", on_isleyici(SINIF_SAYISAL)),
            ("model", LogisticRegression(class_weight="balanced", max_iter=5000))]),
            {"model__C": [0.01, 0.1, 1, 10, 100]}, Xtr, ytr, gtr, cikti),
        "knn_olcekli": izgara_ara("knn_olcekli", Pipeline([
            ("on", on_isleyici(SINIF_SAYISAL, olcekle=True)),
            ("model", KNeighborsClassifier())]),
            {"model__n_neighbors": k_adaylari, "model__weights": ["uniform", "distance"]}, Xtr, ytr, gtr, cikti),
        "knn_olceksiz": izgara_ara("knn_olceksiz", Pipeline([
            ("on", on_isleyici(SINIF_SAYISAL, olcekle=False)),
            ("model", KNeighborsClassifier())]),
            {"model__n_neighbors": k_adaylari, "model__weights": ["uniform", "distance"]}, Xtr, ytr, gtr, cikti),
    }

    # Accuracy'nin neden yanıltıcı olduğunu göstermek için: her zaman "bırakmaz" diyen model.
    taban = Pipeline([("on", on_isleyici(SINIF_SAYISAL)), ("model", DummyClassifier(strategy="most_frequent"))])
    taban.fit(Xtr, ytr)

    # --- Test seti: hiç görülmemiş oyuncular ---
    satirlar = [metrikler("taban (hep 0)", yte, taban.predict(Xte), taban.predict_proba(Xte)[:, 1])]
    for ad, arama in modeller.items():
        model = arama.best_estimator_
        satirlar.append(metrikler(ad, yte, model.predict(Xte), model.predict_proba(Xte)[:, 1]))
    test = pd.DataFrame(satirlar)
    test.to_csv(cikti / "siniflandirma_test.csv", index=False)
    print("\nTEST SETİ (yeni oyuncular):")
    print(test.round(3).to_string(index=False))
    if yte.nunique() < 2:
        print("Not: test setinde tek sınıf var, ROC-AUC tanımsız. Veri arttıkça düzelir.")

    # --- Ek değerlendirme: seçilen ayarlarla tüm veride oyuncuya göre çapraz doğrulama ---
    satirlar = []
    for ad, arama in [("taban (hep 0)", None)] + list(modeller.items()):
        model = clone(taban if arama is None else arama.best_estimator_)
        try:
            p = cross_val_predict(model, X, y, groups=g, cv=grup_cv(g), method="predict_proba")[:, 1]
            satirlar.append(metrikler(ad, y, (p >= 0.5).astype(int), p))
        except ValueError as hata:
            print(f"  {ad}: çapraz doğrulama yapılamadı ({hata})")
    if satirlar:
        cvt = pd.DataFrame(satirlar)
        cvt.to_csv(cikti / "siniflandirma_cv_tum_veri.csv", index=False)
        print(f"\nOYUNCUYA GÖRE ÇAPRAZ DOĞRULAMA, tüm veri ({grup_cv(g).get_n_splits()} kat; her oyuncu bir kez testte):")
        print(cvt.round(3).to_string(index=False))

    # --- Karmaşıklık matrisleri ---
    fig, eksenler = plt.subplots(1, 3, figsize=(12, 3.8))
    for eksen, (ad, arama) in zip(eksenler, modeller.items()):
        cm = confusion_matrix(yte, arama.best_estimator_.predict(Xte), labels=[0, 1])
        ConfusionMatrixDisplay(cm, display_labels=["devam", "bıraktı"]).plot(ax=eksen, colorbar=False)
        eksen.set_title(ad)
        eksen.set_xlabel("Tahmin")
        eksen.set_ylabel("Gerçek")
    fig.suptitle("Karmaşıklık matrisleri (test seti: yeni oyuncular)")
    kaydet(fig, cikti / "karmasiklik_matrisleri.png")

    # --- ROC eğrileri ---
    if yte.nunique() == 2:
        fig, eksen = plt.subplots(figsize=(5, 4.5))
        for ad, arama in modeller.items():
            RocCurveDisplay.from_estimator(arama.best_estimator_, Xte, yte, name=ad, ax=eksen)
        eksen.plot([0, 1], [0, 1], "k--", lw=1)
        eksen.set_title("ROC eğrisi (test seti)")
        kaydet(fig, cikti / "roc_egrileri.png")

    # --- Ölçekleme etkisi: KNN ---
    olcek = test[test["model"].str.startswith("knn")][["model", "accuracy", "recall", "f1", "roc_auc"]]
    fig, eksen = plt.subplots(figsize=(6, 3.8))
    olcek.set_index("model").plot.bar(ax=eksen, rot=0)
    eksen.set_ylim(0, 1.05)
    eksen.set_title("KNN: ölçekli ve ölçeksiz (test seti)")
    kaydet(fig, cikti / "knn_olcekleme.png")

    # --- Lojistik regresyon katsayıları (yorum ve oyuna gömme için) ---
    lr = modeller["lojistik"].best_estimator_
    isimler = lr.named_steps["on"].get_feature_names_out()
    katsayi = pd.DataFrame({"oznitelik": isimler, "katsayi": lr.named_steps["model"].coef_[0]})
    katsayi = katsayi.reindex(katsayi["katsayi"].abs().sort_values(ascending=False).index)
    katsayi.to_csv(cikti / "lojistik_katsayilar.csv", index=False)
    print("\nLojistik regresyon katsayıları (ölçekli; + bırakma olasılığını artırır):")
    print(katsayi.round(3).head(10).to_string(index=False))


# ------------------------------------------------------------ B. regresyon ----

def regresyon(d, cikti):
    basla("B. REGRESYON: bölüm tamamlama süresi (completion_time)")
    m = d[d["model_row"] & d["completion_time"].notna()].reset_index(drop=True).copy()
    m["prior_play_time_s"] = m["play_time_so_far_s"] - m["duration_s"]
    m["prior_levels_completed"] = m["levels_completed_so_far"] - 1
    X, y, g = m[REG_SAYISAL + ORDINAL + NOMINAL], m["completion_time"], m["player_id"]
    print(f"Başarılı deneme: {len(m)} | Oyuncu: {g.nunique()}")
    if g.nunique() < 3 or len(m) < 8:
        print("Yeterli veri yok (en az 3 oyuncu ve 8 başarılı deneme gerekir). Atlanıyor.")
        return

    tr, te = oyuncuya_gore_bol(X, y, g)
    model = Pipeline([("on", on_isleyici(REG_SAYISAL)), ("model", LinearRegression())])
    model.fit(X.iloc[tr], y.iloc[tr])

    satirlar = []
    for ad, idx in (("eğitim", tr), ("test (yeni oyuncular)", te)):
        tahmin = model.predict(X.iloc[idx])
        mse = mean_squared_error(y.iloc[idx], tahmin)
        satirlar.append({"set": ad, "n": len(idx), "MSE": mse, "RMSE": np.sqrt(mse),
                         "R2": r2_score(y.iloc[idx], tahmin) if len(idx) > 1 else np.nan})
    p = cross_val_predict(clone(model), X, y, groups=g, cv=grup_cv(g))
    mse = mean_squared_error(y, p)
    satirlar.append({"set": f"oyuncuya göre CV ({grup_cv(g).get_n_splits()} kat)", "n": len(y), "MSE": mse,
                     "RMSE": np.sqrt(mse), "R2": r2_score(y, p)})
    sonuc = pd.DataFrame(satirlar)
    sonuc.to_csv(cikti / "regresyon_dogrusal.csv", index=False)
    print(sonuc.round(3).to_string(index=False))
    print("Not: Nur'un rassal orman regresyonuyla karşılaştırmak için aynı öznitelikler ve aynı bölme kullanılmalı.")

    fig, eksen = plt.subplots(figsize=(5, 4.5))
    eksen.scatter(y, p, alpha=0.7)
    sinir = [min(y.min(), p.min()), max(y.max(), p.max())]
    eksen.plot(sinir, sinir, "k--", lw=1)
    eksen.set_xlabel("Gerçek süre (sn)")
    eksen.set_ylabel("Tahmin (sn)")
    eksen.set_title("Doğrusal regresyon (oyuncuya göre CV)")
    kaydet(fig, cikti / "regresyon_tahmin_gercek.png")

    isimler = model.named_steps["on"].get_feature_names_out()
    katsayi = pd.DataFrame({"oznitelik": isimler, "katsayi_sn": model.named_steps["model"].coef_})
    katsayi = katsayi.reindex(katsayi["katsayi_sn"].abs().sort_values(ascending=False).index)
    katsayi.to_csv(cikti / "regresyon_katsayilar.csv", index=False)
    print("\nKatsayılar (ölçekli; 1 standart sapma artışın süreye etkisi, sn):")
    print(katsayi.round(2).head(8).to_string(index=False))


# ------------------------------------------------------------ C. kümeleme ----

def kumeleme(o, cikti):
    basla("C. KÜMELEME: oyuncu tipleri (K-Means, k-means++)")
    n = len(o)
    print(f"Oyuncu: {n}")
    if n < 4:
        print("Yeterli veri yok (silüet için en az 4 oyuncu gerekir). Atlanıyor.")
        return
    X = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]).fit_transform(o[KUME_OZ])

    k_wcss = list(range(1, min(8, n) + 1))
    wcss = [KMeans(k, init="k-means++", n_init=10, random_state=SEED).fit(X).inertia_ for k in k_wcss]
    k_sil = list(range(2, min(8, n - 1) + 1))
    silu = [silhouette_score(X, KMeans(k, init="k-means++", n_init=10, random_state=SEED).fit_predict(X))
            for k in k_sil]
    secim = pd.DataFrame({"k": k_wcss, "WCSS": wcss}).merge(pd.DataFrame({"k": k_sil, "silüet": silu}), how="left")
    secim.to_csv(cikti / "kume_k_secimi.csv", index=False)
    print(secim.round(3).to_string(index=False))

    fig, (e1, e2) = plt.subplots(1, 2, figsize=(10, 3.8))
    e1.plot(k_wcss, wcss, "o-")
    e1.set_xticks(k_wcss)
    e1.set_xlabel("k")
    e1.set_ylabel("WCSS")
    e1.set_title("Dirsek yöntemi")
    e2.plot(k_sil, silu, "o-", color="tab:orange")
    e2.set_xticks(k_sil)
    e2.set_xlabel("k")
    e2.set_ylabel("Silüet skoru")
    e2.set_title("Silüet")
    kaydet(fig, cikti / "kume_dirsek_siluet.png")

    k = k_sil[int(np.argmax(silu))]
    etiket = KMeans(k, init="k-means++", n_init=10, random_state=SEED).fit_predict(X)
    o = o.assign(kume=etiket)
    profil = o.groupby("kume")[KUME_OZ + ["max_level", "finished_game"]].mean()
    profil.insert(0, "oyuncu", o.groupby("kume").size())
    profil.to_csv(cikti / "kume_profilleri.csv")
    o[["player_id", "kume"]].to_csv(cikti / "oyuncu_kumeleri.csv", index=False)
    print(f"\nSilüete göre k = {k}. Küme profilleri (ortalamalar):")
    print(profil.round(2).to_string())
    print("Kümelere isim verirken (ör. 'acele eden', 'temkinli', 'zorlanan') bu profillere bakın.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--veri", default=str(KOK / "data"), help="attempts.csv ve players.csv klasörü")
    ap.add_argument("--cikti", default=str(KOK / "sonuclar" / "zeynep"))
    ap.add_argument("--sadece", choices=["siniflandirma", "regresyon", "kumeleme"])
    a = ap.parse_args()

    veri, cikti = Path(a.veri), Path(a.cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(veri / "attempts.csv")
    o = pd.read_csv(veri / "players.csv")

    if a.sadece in (None, "siniflandirma"):
        siniflandirma(d, cikti)
    if a.sadece in (None, "regresyon"):
        regresyon(d, cikti)
    if a.sadece in (None, "kumeleme"):
        kumeleme(o, cikti)
    print(f"\nÇıktılar: {cikti}")


if __name__ == "__main__":
    main()
