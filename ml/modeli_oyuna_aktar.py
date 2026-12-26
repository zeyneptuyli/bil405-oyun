"""Churn modelini (lojistik regresyon) oyuna aktarır.

1. Karar eşiğini ROC eğrisinden seçer: oyuncuya göre çapraz doğrulamanın (GroupKFold) tahminleri
   üzerinde, duyarlılığı en az --hedef-duyarlilik olan en yüksek eşik. Gerekçe: bırakacak oyuncuyu
   kaçırmak, gereksiz yere biraz kolaylaştırmaktan daha maliyetli.
2. Modeli tüm veriyle eğitir (dağıtım modeli) ve ön işleme adımlarının parametreleriyle birlikte
   game/js/model.js dosyasına yazar. Oyun sigmoid(w·x + b) hesaplar.

Kullanım:
    python ml/modeli_oyuna_aktar.py              # C=1, hedef duyarlılık 0.8
    python ml/modeli_oyuna_aktar.py --C 10 --hedef-duyarlilik 0.7
"""
import argparse
import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import precision_score, recall_score, roc_auc_score, roc_curve  # noqa: E402
from sklearn.model_selection import cross_val_predict  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from zeynep_modeller import NOMINAL, ORDINAL, SINIF_SAYISAL, grup_cv, on_isleyici  # noqa: E402

KOK = Path(__file__).resolve().parent.parent


def model_kur(C):
    return Pipeline([("on", on_isleyici(SINIF_SAYISAL)),
                     ("model", LogisticRegression(C=C, class_weight="balanced", max_iter=5000))])


def esik_sec(y, p, hedef):
    """Duyarlılığı en az `hedef` olan en yüksek eşik (yoksa Youden J'yi en büyükleyen eşik)."""
    fpr, tpr, esikler = roc_curve(y, p)
    tablo = pd.DataFrame({"esik": esikler, "duyarlilik": tpr, "yanlis_alarm_orani": fpr})
    tablo = tablo[np.isfinite(tablo["esik"])]
    tablo["kesinlik"] = [precision_score(y, p >= t, zero_division=0) for t in tablo["esik"]]
    uygun = tablo[tablo["duyarlilik"] >= hedef]
    if len(uygun):
        secim = uygun.sort_values("esik", ascending=False).iloc[0]
        neden = f"duyarlılığı en az {hedef:.0%} olan en yüksek eşik"
    else:
        secim = tablo.loc[(tablo["duyarlilik"] - tablo["yanlis_alarm_orani"]).idxmax()]
        neden = "Youden J (duyarlılık - yanlış alarm oranı) en büyük"
    return float(secim["esik"]), neden, tablo, fpr, tpr


def disa_aktar(pipe, esik, ozet):
    """Ön işleme parametrelerini ve katsayıları JS'in kullanacağı sade bir yapıya çevirir."""
    on = pipe.named_steps["on"]
    sayi, sira, ad = on.named_transformers_["sayisal"], on.named_transformers_["ordinal"], on.named_transformers_["nominal"]
    lr = pipe.named_steps["model"]
    return {
        "threshold": esik,
        "intercept": float(lr.intercept_[0]),
        "numeric": [{"name": n, "median": float(m), "mean": float(mu), "scale": float(s)}
                    for n, m, mu, s in zip(SINIF_SAYISAL, sayi.named_steps["imputer"].statistics_,
                                           sayi.named_steps["scaler"].mean_, sayi.named_steps["scaler"].scale_)],
        "ordinal": [{"name": ORDINAL[0], "categories": list(sira.named_steps["encoder"].categories_[0]),
                     "fill": str(sira.named_steps["imputer"].statistics_[0]),
                     "mean": float(sira.named_steps["scaler"].mean_[0]),
                     "scale": float(sira.named_steps["scaler"].scale_[0])}],
        "nominal": [{"name": n, "categories": [str(c) for c in cats], "fill": str(f)}
                    for n, cats, f in zip(NOMINAL, ad.named_steps["encoder"].categories_,
                                          ad.named_steps["imputer"].statistics_)],
        "coef": [float(c) for c in lr.coef_[0]],
        "feature_names": list(on.get_feature_names_out()),
        "trained": ozet,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--C", type=float, default=1.0, help="Düzenlileştirme (varsayılan 1; C=100 katsayıları şişiriyor)")
    ap.add_argument("--hedef-duyarlilik", type=float, default=0.8)
    ap.add_argument("--veri", default=str(KOK / "data" / "attempts.csv"))
    ap.add_argument("--cikti", default=str(KOK / "sonuclar" / "zeynep"))
    ap.add_argument("--js", default=str(KOK / "game" / "js" / "model.js"))
    a = ap.parse_args()

    cikti = Path(a.cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(a.veri)
    m = d[d["model_row"]].reset_index(drop=True)
    X, y, g = m[SINIF_SAYISAL + ORDINAL + NOMINAL], m["quit"].astype(int), m["player_id"]
    if y.nunique() < 2 or g.nunique() < 3:
        raise SystemExit("Yeterli veri yok: en az 3 oyuncu ve iki sınıf gerekir.")

    # 1) Eşik: yeni oyunculara benzeyen tahminler (her oyuncu bir kez testte)
    p = cross_val_predict(model_kur(a.C), X, y, groups=g, cv=grup_cv(g), method="predict_proba")[:, 1]
    esik, neden, tablo, fpr, tpr = esik_sec(y, p, a.hedef_duyarlilik)
    auc = roc_auc_score(y, p)
    tablo.round(4).to_csv(cikti / "esik_tablosu.csv", index=False)
    duy, kes = recall_score(y, p >= esik), precision_score(y, p >= esik, zero_division=0)
    duy05, kes05 = recall_score(y, p >= 0.5), precision_score(y, p >= 0.5, zero_division=0)
    print(f"Oyuncuya göre CV ROC-AUC: {auc:.3f}  (C={a.C}, {grup_cv(g).get_n_splits()} kat)")
    print(f"Seçilen eşik: {esik:.3f}  ({neden})")
    print(f"  bu eşikte  -> duyarlılık {duy:.2f}, kesinlik {kes:.2f}, "
          f"müdahale edilen deneme oranı {(p >= esik).mean():.1%}")
    print(f"  0.5 eşikte -> duyarlılık {duy05:.2f}, kesinlik {kes05:.2f}, "
          f"müdahale edilen deneme oranı {(p >= 0.5).mean():.1%}")

    fig, eksen = plt.subplots(figsize=(5, 4.5))
    eksen.plot(fpr, tpr, label=f"Lojistik regresyon (AUC={auc:.2f})")
    eksen.plot([0, 1], [0, 1], "k--", lw=1)
    i = int(np.argmin(np.abs(tablo["esik"].to_numpy() - esik)))
    eksen.scatter(tablo["yanlis_alarm_orani"].iloc[i], tablo["duyarlilik"].iloc[i], color="red", zorder=3,
                  label=f"seçilen eşik = {esik:.2f}")
    eksen.set_xlabel("Yanlış alarm oranı (FPR)")
    eksen.set_ylabel("Duyarlılık (TPR)")
    eksen.set_title("Karar eşiği seçimi (oyuncuya göre CV)")
    eksen.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(cikti / "esik_secimi_roc.png", dpi=150)
    plt.close(fig)

    # 2) Dağıtım modeli: tüm veriyle
    pipe = model_kur(a.C).fit(X, y)
    ozet = {"date": date.today().isoformat(), "rows": int(len(m)), "players": int(g.nunique()),
            "quits": int(y.sum()), "C": a.C, "cv_roc_auc": round(float(auc), 3),
            "threshold_rule": neden, "recall_at_threshold": round(float(duy), 3)}
    model = disa_aktar(pipe, esik, ozet)
    Path(a.js).write_text(
        "// OTOMATİK ÜRETİLDİ: ml/modeli_oyuna_aktar.py. Elle değiştirme; script'i yeniden çalıştır.\n"
        f"window.CHURN_MODEL = {json.dumps(model, ensure_ascii=False, indent=2)};\n", encoding="utf-8")

    # JS tarafını sınamak için örnek girdiler ve Python'un olasılıkları
    ornek = X.head(40).astype(object).where(X.head(40).notna(), None).to_dict(orient="records")
    test = [{"x": r, "p": float(q)} for r, q in zip(ornek, pipe.predict_proba(X.head(40))[:, 1])]
    (cikti / "model_test_vektorleri.json").write_text(json.dumps(test, ensure_ascii=False), encoding="utf-8")
    print(f"Yazıldı: {a.js}")


if __name__ == "__main__":
    main()
