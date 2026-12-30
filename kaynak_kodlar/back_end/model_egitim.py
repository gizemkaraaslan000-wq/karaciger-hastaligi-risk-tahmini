import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import json
import warnings
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, auc, confusion_matrix,
                             f1_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from statsmodels.stats.contingency_tables import mcnemar
from tensorflow import keras

# yeni sklearn surumlerinde SVC probability uyarisi
warnings.filterwarnings("ignore", message=".*probability.*", category=FutureWarning)
# shap ozet grafiginin numpy rng uyarisi
warnings.filterwarnings("ignore", message=".*NumPy global RNG.*", category=FutureWarning)

RANDOM_STATE = 42
EPOCHS_HOLDOUT = 120
EPOCHS_CV = 100
BATCH_SIZE = 32
SECILECEK_OZELLIK = 6

KLASOR = Path(__file__).resolve().parent
VERI_YOLU = KLASOR / "indian_liver_patient.csv"
GRAFIK_KLASORU = KLASOR / "grafikler"
FRONT_KLASORU = KLASOR.parent / "front_end"
FRONT_KLASORU.mkdir(exist_ok=True)

OZELLIKLER = ["Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin",
              "Alkaline_Phosphotase", "Alamine_Aminotransferase",
              "Aspartate_Aminotransferase", "Total_Protiens", "Albumin",
              "Albumin_and_Globulin_Ratio"]

YSA_ADI = "YSA"
MODEL_SIRASI = [YSA_ADI, "Lojistik Regresyon", "SVM", "KNN", "Karar Ağacı",
                "Rastgele Orman", "Gradient Boosting"]

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)


def veri_hazirla():
    df = pd.read_csv(VERI_YOLU)
    df.columns = df.columns.str.strip()

    # eksik verileri doldurma
    medyan = df["Albumin_and_Globulin_Ratio"].median()
    df["Albumin_and_Globulin_Ratio"] = df["Albumin_and_Globulin_Ratio"].fillna(medyan)

    df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})
    # 1 -> hasta, 2 -> hasta degil
    df["Dataset"] = df["Dataset"].map({1: 1, 2: 0})

    X = df[OZELLIKLER].astype(float)
    y = df["Dataset"].astype(int)
    return X, y


def hold_out_bol(X, y):
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)


def klasik_modeller():
    return {
        "Lojistik Regresyon": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "SVM": SVC(probability=True, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Karar Ağacı": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Rastgele Orman": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def olcekleyici():
    # cikti dataframe olsun, sutun isimleri korunsun
    return StandardScaler().set_output(transform="pandas")


def ysa_olustur(girdi_sayisi):
    keras.backend.clear_session()
    keras.utils.set_random_seed(RANDOM_STATE)
    model = keras.Sequential([
        keras.Input(shape=(girdi_sayisi,)),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model


def ysa_egit(X_egitim, y_egitim, X_dogrulama, y_dogrulama, epoch_sayisi):
    X_egitim = X_egitim.to_numpy(dtype="float32")
    X_dogrulama = X_dogrulama.to_numpy(dtype="float32")

    model = ysa_olustur(X_egitim.shape[1])
    gecmis = model.fit(X_egitim, y_egitim, validation_data=(X_dogrulama, y_dogrulama),
                       epochs=epoch_sayisi, batch_size=BATCH_SIZE, verbose=0)
    olasilik = model(X_dogrulama, training=False).numpy().ravel()
    tahmin = (olasilik >= 0.5).astype(int)
    return tahmin, olasilik, gecmis.history


def metrik_hesapla(y_gercek, y_tahmin):
    tn, fp, fn, tp = confusion_matrix(y_gercek, y_tahmin, labels=[0, 1]).ravel()
    dogruluk = (tp + tn) / (tp + tn + fp + fn)
    duyarlilik = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    ozgulluk = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = f1_score(y_gercek, y_tahmin, zero_division=0)
    return {"Doğruluk": dogruluk, "Duyarlılık": duyarlilik,
            "Özgüllük": ozgulluk, "F1-Skoru": f1}


def ysa_grafigi(gecmisler, baslik, dosya_yolu):
    epoch_sayisi = len(gecmisler[0]["loss"])
    epochlar = np.arange(1, epoch_sayisi + 1)
    fig, eksenler = plt.subplots(1, 2, figsize=(14, 5))

    for ax, anahtar, etiket in [(eksenler[0], "accuracy", "Doğruluk"),
                                (eksenler[1], "loss", "Kayıp")]:
        egitim = np.array([g[anahtar] for g in gecmisler])
        dogrulama = np.array([g["val_" + anahtar] for g in gecmisler])

        ax.plot(epochlar, egitim.mean(axis=0), label="Eğitim")
        ax.plot(epochlar, dogrulama.mean(axis=0), label="Doğrulama")
        # cv icin katlar arasi standart sapma
        if len(gecmisler) > 1:
            ax.fill_between(epochlar, egitim.mean(axis=0) - egitim.std(axis=0),
                            egitim.mean(axis=0) + egitim.std(axis=0), alpha=0.2)
            ax.fill_between(epochlar, dogrulama.mean(axis=0) - dogrulama.std(axis=0),
                            dogrulama.mean(axis=0) + dogrulama.std(axis=0), alpha=0.2)

        ax.set_title(f"{etiket} - Epoch ({epoch_sayisi} epoch)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(etiket)
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle(baslik)
    fig.tight_layout()
    fig.savefig(dosya_yolu, dpi=300, bbox_inches="tight")
    plt.close(fig)


def karisiklik_matrisleri(y_gercek, tahminler, baslik, dosya_yolu):
    fig, eksenler = plt.subplots(2, 4, figsize=(20, 9))
    eksenler = eksenler.ravel()

    for ax, ad in zip(eksenler, MODEL_SIRASI):
        cm = confusion_matrix(y_gercek, tahminler[ad], labels=[0, 1])
        ConfusionMatrixDisplay(cm, display_labels=["Hasta Değil", "Hasta"]).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(ad)
        ax.set_xlabel("Tahmin Edilen")
        ax.set_ylabel("Gerçek")

    eksenler[-1].axis("off")
    fig.suptitle(baslik, fontsize=14)
    fig.tight_layout()
    fig.savefig(dosya_yolu, dpi=300, bbox_inches="tight")
    plt.close(fig)


def roc_grafigi(y_gercek, olasiliklar, baslik, dosya_yolu):
    fig, ax = plt.subplots(figsize=(9, 8))
    for ad in MODEL_SIRASI:
        fpr, tpr, _ = roc_curve(y_gercek, olasiliklar[ad])
        ax.plot(fpr, tpr, lw=1.8, label=f"{ad} (AUC = {auc(fpr, tpr):.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Rastgele Tahmin")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Yanlış Pozitif Oranı (1 - Özgüllük)")
    ax.set_ylabel("Doğru Pozitif Oranı (Duyarlılık)")
    ax.set_title(baslik)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(dosya_yolu, dpi=300, bbox_inches="tight")
    plt.close(fig)


def ozellik_sec(X, y):
    # secim sadece hold-out egitim setine fit ediliyor
    X_egitim, _, y_egitim, _ = hold_out_bol(X, y)
    secici = SelectKBest(f_classif, k=SECILECEK_OZELLIK)
    secici.fit(X_egitim, y_egitim)

    tablo = pd.DataFrame({"Özellik": X.columns, "F-Skoru": secici.scores_,
                          "p-değeri": secici.pvalues_})
    tablo["Seçildi"] = secici.get_support()
    tablo = tablo.sort_values("F-Skoru", ascending=False).reset_index(drop=True)

    secilenler = tablo[tablo["Seçildi"]].drop(columns="Seçildi").round(4)
    # orijinal sutun sirasi korunuyor
    secilen_liste = [o for o in X.columns if o in set(secilenler["Özellik"])]
    return secilen_liste, secilenler


def hold_out(X, y, klasor, etiket):
    X_egitim, X_test, y_egitim, y_test = hold_out_bol(X, y)

    # olcekleme sadece egitim verisine fit ediliyor
    scaler = olcekleyici()
    X_egitim_s = scaler.fit_transform(X_egitim)
    X_test_s = scaler.transform(X_test)
    y_egitim = y_egitim.to_numpy()
    y_test = y_test.to_numpy()

    tahminler, olasiliklar, modeller = {}, {}, {}

    tahmin, olasilik, gecmis = ysa_egit(X_egitim_s, y_egitim, X_test_s, y_test, EPOCHS_HOLDOUT)
    tahminler[YSA_ADI], olasiliklar[YSA_ADI] = tahmin, olasilik
    ysa_grafigi([gecmis], f"YSA Eğitim ve Kayıp Grafikleri - Hold-Out %80/%20 ({etiket})",
                klasor / "ysa_holdout.png")

    for ad, model in klasik_modeller().items():
        model.fit(X_egitim_s, y_egitim)
        tahminler[ad] = model.predict(X_test_s)
        olasiliklar[ad] = model.predict_proba(X_test_s)[:, 1]
        modeller[ad] = model

    satirlar = []
    for ad in MODEL_SIRASI:
        satirlar.append({"Model": ad, **metrik_hesapla(y_test, tahminler[ad])})
    tablo = pd.DataFrame(satirlar).round(4)

    karisiklik_matrisleri(y_test, tahminler, f"Karışıklık Matrisleri - Hold-Out Test Seti ({etiket})",
                          klasor / "karisiklik_matrisi_holdout.png")
    roc_grafigi(y_test, olasiliklar, f"ROC Eğrileri - Hold-Out Test Seti ({etiket})",
                klasor / "roc_holdout.png")

    # shap ve lime icin hold-out parcalari da donuyor
    bolum = {"X_egitim": X_egitim, "X_test": X_test, "X_egitim_s": X_egitim_s,
             "X_test_s": X_test_s, "y_test": y_test, "scaler": scaler, "modeller": modeller}
    return tablo, tahminler, bolum


def capraz_dogrulama(X, y, klasor, etiket):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    y_np = y.to_numpy()

    # her ornek icin dogrulama katindaki tahmin
    tum_tahminler = {ad: np.zeros(len(y_np), dtype=int) for ad in MODEL_SIRASI}
    tum_olasiliklar = {ad: np.zeros(len(y_np)) for ad in MODEL_SIRASI}
    kat_sonuclari = {ad: [] for ad in MODEL_SIRASI}
    ysa_gecmisleri = []

    for kat, (egitim_idx, dogrulama_idx) in enumerate(skf.split(X, y_np), start=1):
        print(f"Kat {kat}/5 eğitiliyor...")
        scaler = olcekleyici()
        X_egitim = scaler.fit_transform(X.iloc[egitim_idx])
        X_dogrulama = scaler.transform(X.iloc[dogrulama_idx])
        y_egitim, y_dogrulama = y_np[egitim_idx], y_np[dogrulama_idx]

        tahmin, olasilik, gecmis = ysa_egit(X_egitim, y_egitim, X_dogrulama, y_dogrulama, EPOCHS_CV)
        ysa_gecmisleri.append(gecmis)
        tum_tahminler[YSA_ADI][dogrulama_idx] = tahmin
        tum_olasiliklar[YSA_ADI][dogrulama_idx] = olasilik
        kat_sonuclari[YSA_ADI].append(metrik_hesapla(y_dogrulama, tahmin))

        for ad, model in klasik_modeller().items():
            model.fit(X_egitim, y_egitim)
            tahmin = model.predict(X_dogrulama)
            tum_tahminler[ad][dogrulama_idx] = tahmin
            tum_olasiliklar[ad][dogrulama_idx] = model.predict_proba(X_dogrulama)[:, 1]
            kat_sonuclari[ad].append(metrik_hesapla(y_dogrulama, tahmin))

    # katlarin ortalamasi ve standart sapmasi
    satirlar = []
    for ad in MODEL_SIRASI:
        kat_df = pd.DataFrame(kat_sonuclari[ad])
        satir = {"Model": ad}
        for metrik in kat_df.columns:
            satir[metrik] = kat_df[metrik].mean()
            satir[metrik + " (Std)"] = kat_df[metrik].std()
        satir["Dengeli Doğruluk"] = (satir["Duyarlılık"] + satir["Özgüllük"]) / 2
        satirlar.append(satir)
    tablo = pd.DataFrame(satirlar).round(4)

    ysa_grafigi(ysa_gecmisleri, f"YSA Eğitim ve Kayıp Grafikleri - 5-Kat CV, ortalama ± std ({etiket})",
                klasor / "ysa_5fold_cv.png")
    karisiklik_matrisleri(y_np, tum_tahminler,
                          f"Karışıklık Matrisleri - 5-Kat CV, 5 katın toplamı ({etiket})",
                          klasor / "karisiklik_matrisi_5fold_cv.png")
    roc_grafigi(y_np, tum_olasiliklar, f"ROC Eğrileri - 5-Kat CV ({etiket})",
                klasor / "roc_5fold_cv.png")

    return tablo


def mcnemar_testi(holdout_tablo, y_test, tahminler, klasor):
    sirali = holdout_tablo.sort_values("F1-Skoru", ascending=False, kind="stable")
    model1, model2 = sirali["Model"].iloc[0], sirali["Model"].iloc[1]

    dogru1 = tahminler[model1] == y_test
    dogru2 = tahminler[model2] == y_test
    a = int(np.sum(dogru1 & dogru2))
    b = int(np.sum(dogru1 & ~dogru2))
    c = int(np.sum(~dogru1 & dogru2))
    d = int(np.sum(~dogru1 & ~dogru2))

    # mcnemar testi, uyusmayan ornek sayisi azsa kesin binom testi
    tablo = [[a, b], [c, d]]
    if b + c < 25:
        yontem = "Kesin (binom) McNemar testi"
        sonuc_test = mcnemar(tablo, exact=True)
    else:
        yontem = "Süreklilik düzeltmeli ki-kare McNemar testi"
        sonuc_test = mcnemar(tablo, exact=False, correction=True)
    istatistik = float(sonuc_test.statistic)
    p_degeri = float(sonuc_test.pvalue)

    if p_degeri < 0.05:
        yorum = "p < 0.05: İki model arasındaki fark istatistiksel olarak anlamlıdır (H0 reddedilir)."
    else:
        yorum = "p >= 0.05: İki model arasındaki fark istatistiksel olarak anlamlı değildir (H0 reddedilemez)."

    kontenjans = pd.DataFrame(tablo,
                              index=[f"{model1} Doğru", f"{model1} Yanlış"],
                              columns=[f"{model2} Doğru", f"{model2} Yanlış"])

    print("\nMcNemar Testi (Hold-Out test seti)")
    print(f"1. model: {model1} (F1 = {sirali['F1-Skoru'].iloc[0]:.4f})")
    print(f"2. model: {model2} (F1 = {sirali['F1-Skoru'].iloc[1]:.4f})")
    print("\nKontenjans tablosu:")
    print(kontenjans)
    print(f"\nYöntem: {yontem}")
    print(f"Test istatistiği: {istatistik:.4f}")
    print(f"p-değeri: {p_degeri:.4f}")
    print(yorum)

    sonuc = pd.DataFrame([
        ["1. Model", model1],
        ["2. Model", model2],
        ["1. Model F1-Skoru", round(sirali["F1-Skoru"].iloc[0], 4)],
        ["2. Model F1-Skoru", round(sirali["F1-Skoru"].iloc[1], 4)],
        ["İkisi de doğru (a)", a],
        [f"Sadece {model1} doğru (b)", b],
        [f"Sadece {model2} doğru (c)", c],
        ["İkisi de yanlış (d)", d],
        ["Yöntem", yontem],
        ["Test istatistiği", round(istatistik, 4)],
        ["p-değeri", round(p_degeri, 4)],
        ["Anlamlılık düzeyi", 0.05],
        ["Yorum", yorum],
    ], columns=["Bilgi", "Değer"])
    sonuc.to_csv(klasor / "mcnemar_sonuc.csv", index=False, encoding="utf-8-sig")

def mcnemar_testi_5fold(isim1, tahmin1, isim2, tahmin2, y_gercek, klasor):
    # 5-Kat CV (Out-of-Fold) tahminleri için McNemar testi
    dogru1 = (np.array(tahmin1) == np.array(y_gercek))
    dogru2 = (np.array(tahmin2) == np.array(y_gercek))

    a = int(np.sum(dogru1 & dogru2))      # ikisi de doğru
    b = int(np.sum(dogru1 & ~dogru2))     # 1. doğru, 2. yanlış
    c = int(np.sum(~dogru1 & dogru2))     # 1. yanlış, 2. doğru
    d = int(np.sum(~dogru1 & ~dogru2))    # ikisi de yanlış

    tablo_2x2 = [[a, b], [c, d]]
    sonuc = mcnemar(tablo_2x2, exact=True if (b + c) < 25 else False, correction=True)

    df_sonuc = pd.DataFrame([{
        "Yöntem": "5-Kat CV (Out-of-Fold)",
        "Model 1": isim1,
        "Model 2": isim2,
        "İkisi Doğru (a)": a,
        "Sadece M1 Doğru (b)": b,
        "Sadece M2 Doğru (c)": c,
        "İkisi Yanlış (d)": d,
        "İstatistik": round(float(sonuc.statistic), 4),
        "p-değeri": round(float(sonuc.pvalue), 4),
        "Anlamlı Fark (p<0.05)": "Evet" if sonuc.pvalue < 0.05 else "Hayır"
    }])

    print(f"\nMcNemar Testi (5-Kat CV): {isim1} vs {isim2}")
    print(df_sonuc.to_string(index=False))
    df_sonuc.to_csv(klasor / "mcnemar_5fold_sonuc.csv", index=False, encoding="utf-8-sig")


def en_iyi_dengeli_model(cv_tablo):
    # ysa haric, cv dengeli dogruluguna gore
    adaylar = cv_tablo[cv_tablo["Model"] != YSA_ADI]
    sirali = adaylar.sort_values("Dengeli Doğruluk", ascending=False, kind="stable")
    return sirali["Model"].iloc[0], float(sirali["Dengeli Doğruluk"].iloc[0])


def cv_skoru(model_adi, X, y):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    y_np = y.to_numpy()
    f1_listesi, dogruluk_listesi = [], []

    for egitim_idx, dogrulama_idx in skf.split(X, y_np):
        scaler = olcekleyici()
        X_egitim = scaler.fit_transform(X.iloc[egitim_idx])
        X_dogrulama = scaler.transform(X.iloc[dogrulama_idx])
        model = clone(klasik_modeller()[model_adi])
        model.fit(X_egitim, y_np[egitim_idx])
        sonuc = metrik_hesapla(y_np[dogrulama_idx], model.predict(X_dogrulama))
        f1_listesi.append(sonuc["F1-Skoru"])
        dogruluk_listesi.append(sonuc["Doğruluk"])

    return np.mean(f1_listesi), np.mean(dogruluk_listesi)

def ablasyon(model_adi, X, y, klasor, etiket):

    # tek ozellik cikarma, 5-kat cv ile
    ref_f1, ref_dogruluk = cv_skoru(model_adi, X, y)
    satirlar = [{"Çıkarılan Özellik": "Yok (tüm özellikler)", "F1-Skoru": ref_f1,
                 "Doğruluk": ref_dogruluk, "F1 Farkı": 0.0, "Doğruluk Farkı": 0.0}]

    for ozellik in X.columns:
        f1, dogruluk = cv_skoru(model_adi, X.drop(columns=ozellik), y)
        satirlar.append({"Çıkarılan Özellik": ozellik, "F1-Skoru": f1, "Doğruluk": dogruluk,
                         "F1 Farkı": f1 - ref_f1, "Doğruluk Farkı": dogruluk - ref_dogruluk})

    tablo = pd.DataFrame(satirlar).round(4)
    print(f"\nAblasyon Çalışması ({model_adi}, 5-Kat CV)")
    print(tablo.to_string(index=False))
    tablo.to_csv(klasor / "ablasyon_sonuc.csv", index=False, encoding="utf-8-sig")

    grafik = tablo.iloc[1:].sort_values("F1 Farkı")
    konum = np.arange(len(grafik))
    fig, ax = plt.subplots(figsize=(10, 0.6 * len(grafik) + 2))
    ax.barh(konum - 0.2, grafik["F1 Farkı"], height=0.4, label="F1 Farkı")
    ax.barh(konum + 0.2, grafik["Doğruluk Farkı"], height=0.4, label="Doğruluk Farkı")
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks(konum)
    ax.set_yticklabels(grafik["Çıkarılan Özellik"])
    ax.set_xlabel("Performans değişimi (özellik çıkarıldıktan sonra - referans)")
    ax.set_title(f"Ablasyon Çalışması - {model_adi} ({etiket})\n"
                 f"Referans F1 = {ref_f1:.4f}, Doğruluk = {ref_dogruluk:.4f}")
    ax.grid(axis="x", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(klasor / "ablasyon_grafigi.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

def ablasyon_holdout(model_adi, X_train, X_test, y_train, y_test, klasor, etiket):
    # tek ozellik cikarma, hold-out (%80/%20) ile
    ref_f1, ref_dogruluk = holdout_skoru(model_adi, X_train, X_test, y_train, y_test)
    satirlar = [{"Çıkarılan Özellik": "Yok (tüm özellikler)", "F1-Skoru": ref_f1,
                 "Doğruluk": ref_dogruluk, "F1 Farkı": 0.0, "Doğruluk Farkı": 0.0}]

    for ozellik in X_train.columns:
        f1, dogruluk = holdout_skoru(
            model_adi,
            X_train.drop(columns=ozellik),
            X_test.drop(columns=ozellik),
            y_train,
            y_test
        )
        satirlar.append({
            "Çıkarılan Özellik": ozellik,
            "F1-Skoru": f1,
            "Doğruluk": dogruluk,
            "F1 Farkı": f1 - ref_f1,
            "Doğruluk Farkı": dogruluk - ref_dogruluk
        })

    tablo = pd.DataFrame(satirlar).round(4)
    print(f"\nAblasyon Çalışması ({model_adi}, Hold-Out)")
    print(tablo.to_string(index=False))
    tablo.to_csv(klasor / "ablasyon_holdout_sonuc.csv", index=False, encoding="utf-8-sig")

    grafik = tablo.iloc[1:].sort_values("F1 Farkı")
    konum = np.arange(len(grafik))
    fig, ax = plt.subplots(figsize=(10, 0.6 * len(grafik) + 2))
    ax.barh(konum - 0.2, grafik["F1 Farkı"], height=0.4, label="F1 Farkı")
    ax.barh(konum + 0.2, grafik["Doğruluk Farkı"], height=0.4, label="Doğruluk Farkı")
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks(konum)
    ax.set_yticklabels(grafik["Çıkarılan Özellik"])
    ax.set_xlabel("Performans değişimi (özellik çıkarıldıktan sonra - referans)")
    ax.set_title(f"Ablasyon Çalışması (Hold-Out) - {model_adi} ({etiket})\n"
                 f"Referans F1 = {ref_f1:.4f}, Doğruluk = {ref_dogruluk:.4f}")
    ax.grid(axis="x", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(klasor / "ablasyon_holdout_grafigi.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

def shap_ve_lime_5fold(model_sablon, model_adi, X, y, klasor, etiket):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    ozellik_adlari = list(X.columns)

    tum_shap_degerleri = []
    tum_X_test = []
    lime_kaydedildi = False

    for fold_no, (tr_idx, te_idx) in enumerate(skf.split(X, y), start=1):
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr = y.iloc[tr_idx]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        # Her fold için modeli sıfırdan klonlayıp eğit
        model = clone(model_sablon)
        model.fit(X_tr_s, y_tr)

        # --- SHAP (Out-of-Fold) ---
        arka_plan = shap.sample(X_tr_s, min(50, len(X_tr_s)), random_state=RANDOM_STATE)
        explainer = shap.KernelExplainer(lambda d: model.predict_proba(d)[:, 1], arka_plan)
        sv = explainer.shap_values(X_te_s, nsamples=100)
        if isinstance(sv, list):
            sv = sv[1]

        tum_shap_degerleri.append(sv)
        tum_X_test.append(X_te_s)

        # --- LIME (ilk fold'un ilk test hastası için örnek) ---
        if not lime_kaydedildi:
            lime_exp = LimeTabularExplainer(
                training_data=X_tr_s,
                feature_names=ozellik_adlari,
                class_names=["Sağlıklı", "Hasta"],
                mode="classification",
                random_state=RANDOM_STATE
            )
            aciklama = lime_exp.explain_instance(
                X_te_s[0],
                model.predict_proba,
                num_features=len(ozellik_adlari)
            )
            fig_lime = aciklama.as_pyplot_figure()
            fig_lime.suptitle(f"LIME (5-Fold CV, Fold {fold_no}) - {model_adi} ({etiket})")
            fig_lime.tight_layout()
            fig_lime.savefig(klasor / "lime_ornek_hasta_5fold.png", dpi=300, bbox_inches="tight")
            plt.close(fig_lime)
            lime_kaydedildi = True

    # 5 fold SHAP değerlerini birleştir
    birlesik_shap = np.vstack(tum_shap_degerleri)
    birlesik_X = np.vstack(tum_X_test)

    # Ortalama mutlak SHAP önem tablosu (CSV)
    onem = np.mean(np.abs(birlesik_shap), axis=0)
    df_onem = pd.DataFrame({
        "Özellik": ozellik_adlari,
        "Ortalama |SHAP|": onem
    }).sort_values("Ortalama |SHAP|", ascending=False).round(4)
    df_onem.to_csv(klasor / "shap_onem_5fold.csv", index=False, encoding="utf-8-sig")

    # SHAP özet grafiği (PNG)
    plt.figure()
    shap.summary_plot(birlesik_shap, birlesik_X, feature_names=ozellik_adlari, show=False)
    plt.title(f"SHAP Özeti (5-Fold CV) - {model_adi} ({etiket})")
    plt.tight_layout()
    plt.savefig(klasor / "shap_ozet_5fold.png", dpi=300, bbox_inches="tight")
    plt.close()


def shap_degerleri(model, X_egitim_s, X_test_s):
    sutunlar = list(X_test_s.columns)

    if isinstance(model, LogisticRegression):
        aciklayici = shap.LinearExplainer(model, X_egitim_s)
        degerler = aciklayici.shap_values(X_test_s)
    elif isinstance(model, (RandomForestClassifier, DecisionTreeClassifier,
                            GradientBoostingClassifier)):
        aciklayici = shap.TreeExplainer(model)
        degerler = aciklayici.shap_values(X_test_s)
    else:
        # svm ve knn icin model bagimsiz kernel yontemi
        def tahmin_fonk(x):
            return model.predict_proba(pd.DataFrame(x, columns=sutunlar))[:, 1]
        arka_plan = shap.kmeans(X_egitim_s.to_numpy(), 10)
        aciklayici = shap.KernelExplainer(tahmin_fonk, arka_plan)
        degerler = aciklayici.shap_values(X_test_s.to_numpy(), nsamples=200, silent=True)

    # ikili siniflandirmada hasta sinifi (1) aliniyor
    if isinstance(degerler, list):
        degerler = degerler[1]
    degerler = np.asarray(degerler)
    if degerler.ndim == 3:
        degerler = degerler[:, :, 1]
    return degerler


def shap_analizi(model_adi, bolum, klasor, etiket):
    model = bolum["modeller"][model_adi]
    X_test_s = bolum["X_test_s"]
    degerler = shap_degerleri(model, bolum["X_egitim_s"], X_test_s)

    plt.figure()
    shap.summary_plot(degerler, X_test_s, show=False)
    plt.title(f"SHAP Özet Grafiği - {model_adi} ({etiket})")
    plt.xlabel("SHAP değeri (hasta sınıfı çıktısına etkisi)")
    plt.tight_layout()
    plt.savefig(klasor / "shap_ozet.png", dpi=300, bbox_inches="tight")
    plt.close("all")

    onem = pd.DataFrame({"Özellik": X_test_s.columns,
                         "Ortalama |SHAP|": np.abs(degerler).mean(axis=0)})
    onem = onem.sort_values("Ortalama |SHAP|", ascending=False).round(4)
    print(f"\nSHAP Özellik Önemleri ({model_adi})")
    print(onem.to_string(index=False))
    onem.to_csv(klasor / "shap_onem.csv", index=False, encoding="utf-8-sig")


def lime_analizi(model_adi, bolum, klasor, etiket):
    model = bolum["modeller"][model_adi]
    scaler = bolum["scaler"]
    X_egitim = bolum["X_egitim"]
    X_test = bolum["X_test"]
    sutunlar = list(X_egitim.columns)

    # lime orijinal birimlerle calissin diye olcekleme tahmin fonksiyonunun icinde
    def tahmin_fonk(x):
        return model.predict_proba(scaler.transform(pd.DataFrame(x, columns=sutunlar)))

    kategorik = [sutunlar.index("Gender")] if "Gender" in sutunlar else []
    aciklayici = LimeTabularExplainer(X_egitim.to_numpy(), feature_names=sutunlar,
                                      class_names=["Hasta Değil", "Hasta"],
                                      categorical_features=kategorik,
                                      categorical_names={i: ["Kadın", "Erkek"] for i in kategorik},
                                      mode="classification", random_state=RANDOM_STATE)

    # test setindeki ilk hasta kaydi ornek olarak seciliyor
    hasta_indisleri = np.where(bolum["y_test"] == 1)[0]
    sira = int(hasta_indisleri[0]) if len(hasta_indisleri) > 0 else 0
    ornek = X_test.iloc[sira].to_numpy()

    aciklama = aciklayici.explain_instance(ornek, tahmin_fonk, num_features=len(sutunlar),
                                           labels=(1,))
    hasta_olasiligi = tahmin_fonk(ornek.reshape(1, -1))[0, 1]

    fig = aciklama.as_pyplot_figure(label=1)
    fig.set_size_inches(10, 0.5 * len(sutunlar) + 2)
    plt.title(f"LIME Yerel Açıklama - {model_adi} ({etiket})\n"
              f"Test kaydı #{sira}, gerçek sınıf: Hasta, modelin hasta olasılığı: %{hasta_olasiligi * 100:.1f}")
    plt.xlabel("Hasta sınıfına katkı")
    fig.tight_layout()
    fig.savefig(klasor / "lime_ornek_hasta.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\nLIME açıklaması (test kaydı #{sira}):")
    for kosul, agirlik in aciklama.as_list(label=1):
        print(f"  {kosul}: {agirlik:+.4f}")


def deney_calistir(X, y, klasor, etiket):
    klasor.mkdir(parents=True, exist_ok=True)
    print(f"\n{etiket} - özellikler: {list(X.columns)}")

    print("\nHold-Out (%80 eğitim / %20 test) başlıyor...")
    holdout_tablo, tahminler, bolum = hold_out(X, y, klasor, etiket)
    print("\nHold-Out Performans Tablosu")
    print(holdout_tablo.to_string(index=False))
    holdout_tablo.to_csv(klasor / "performans_holdout.csv", index=False, encoding="utf-8-sig")

    print("\n5-Kat Çapraz Doğrulama başlıyor...")
    cv_tablo = capraz_dogrulama(X, y, klasor, etiket)
    print("\n5-Kat Çapraz Doğrulama Performans Tablosu (katların ortalaması)")
    print(cv_tablo.to_string(index=False))
    cv_tablo.to_csv(klasor / "performans_5fold_cv.csv", index=False, encoding="utf-8-sig")

    mcnemar_testi(holdout_tablo, bolum["y_test"], tahminler, klasor)

    model_adi, dengeli = en_iyi_dengeli_model(cv_tablo)
    print(f"\nEn iyi dengeli model (5-Kat CV dengeli doğruluk): {model_adi} ({dengeli:.4f})")

    ablasyon(model_adi, X, y, klasor, etiket)
    shap_analizi(model_adi, bolum, klasor, etiket)
    lime_analizi(model_adi, bolum, klasor, etiket)

    return {"asama": klasor.name, "model_adi": model_adi, "dengeli_dogruluk": dengeli,
            "ozellikler": list(X.columns)}


def arayuz_dosyalarini_kaydet(X, y, sonuc):
    ozellikler = sonuc["ozellikler"]
    X_secili = X[ozellikler]

    scaler = olcekleyici()
    X_s = scaler.fit_transform(X_secili)
    model = clone(klasik_modeller()[sonuc["model_adi"]])
    model.fit(X_s, y.to_numpy())

    # arayuzde anlik shap ve lime hesabi icin egitim verisi ozeti
    arka_plan = X_s.sample(n=min(100, len(X_s)), random_state=RANDOM_STATE)
    egitim_ozeti = {
        "ozellikler": ozellikler,
        "egitim_verisi": X_secili.to_numpy(),
        "arka_plan_olcekli": arka_plan.to_numpy(),
        "ortalama": X_secili.mean().to_dict(),
        "std": X_secili.std().to_dict(),
        "min": X_secili.min().to_dict(),
        "max": X_secili.max().to_dict(),
        "kategorik_indisler": [ozellikler.index("Gender")] if "Gender" in ozellikler else [],
        "sinif_adlari": ["Hasta Değil", "Hasta"],
    }

    ozellik_bilgisi = {
        "asama": sonuc["asama"],
        "model_adi": sonuc["model_adi"],
        "model_sinifi": type(model).__name__,
        "dengeli_dogruluk_cv": round(sonuc["dengeli_dogruluk"], 4),
        "ozellikler": ozellikler,
    }

    joblib.dump(model, FRONT_KLASORU / "best_model.pkl")
    joblib.dump(scaler, FRONT_KLASORU / "scaler.pkl")
    joblib.dump(egitim_ozeti, FRONT_KLASORU / "egitim_ozeti.pkl")
    with open(FRONT_KLASORU / "ozellik_bilgisi.json", "w", encoding="utf-8") as f:
        json.dump(ozellik_bilgisi, f, ensure_ascii=False, indent=2)

    print(f"\nArayüz için kaydedilen model: {sonuc['model_adi']} ({sonuc['asama']}, "
          f"{len(ozellikler)} özellik, dengeli doğruluk = {sonuc['dengeli_dogruluk']:.4f})")
    print(f"Dosyalar kaydedildi: {FRONT_KLASORU}")

from sklearn.ensemble import VotingClassifier, StackingClassifier

def topluluk_modelleri_calistir(X, y, klasor, etiket):
    # Birleştirilecek temel modeller (örnek: en güçlü 3 klasik model)
    voting_soft = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ("svm", SVC(probability=True, random_state=RANDOM_STATE)),
            ("knn", KNeighborsClassifier(n_neighbors=5))
        ],
        voting="soft"
    )

    stacking_model = StackingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ("svm", SVC(probability=True, random_state=RANDOM_STATE)),
            ("rf", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE))
        ],
        final_estimator=LogisticRegression(max_iter=1000),
        cv=5
    )

    modeller = {
        "Voting (Soft)": voting_soft,
        "Stacking": stacking_model
    }

    sonuclar = []

    # --- 1) HOLD-OUT (%80 / %20) ---
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    for ad, mdl in modeller.items():
        m_ho = clone(mdl)
        m_ho.fit(X_tr_s, y_tr)
        tahmin = m_ho.predict(X_te_s)
        sonuclar.append({
            "Yöntem": "Hold-Out",
            "Model": ad,
            "Doğruluk": round(accuracy_score(y_te, tahmin), 4),
            "F1-Skoru": round(f1_score(y_te, tahmin), 4)
        })

    # --- 2) 5-KAT ÇAPRAZ DOĞRULAMA (5-Fold CV) ---
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for ad, mdl in modeller.items():
        acc_list, f1_list = [], []
        for tr_i, te_i in skf.split(X, y):
            sc = StandardScaler()
            X_tr_f = sc.fit_transform(X.iloc[tr_i])
            X_te_f = sc.transform(X.iloc[te_i])
            m_cv = clone(mdl)
            m_cv.fit(X_tr_f, y.iloc[tr_i])
            t = m_cv.predict(X_te_f)
            acc_list.append(accuracy_score(y.iloc[te_i], t))
            f1_list.append(f1_score(y.iloc[te_i], t))

        sonuclar.append({
            "Yöntem": "5-Fold CV",
            "Model": ad,
            "Doğruluk": round(float(np.mean(acc_list)), 4),
            "F1-Skoru": round(float(np.mean(f1_list)), 4)
        })

    df_sonuc = pd.DataFrame(sonuclar)
    print(f"\nTopluluk Öğrenmesi Sonuçları ({etiket})")
    print(df_sonuc.to_string(index=False))
    df_sonuc.to_csv(klasor / "topluluk_ogrenmesi_sonuc.csv", index=False, encoding="utf-8-sig")

    

def main():
    X, y = veri_hazirla()
    print(f"Veri boyutu: {X.shape}")
    print(f"Sınıf dağılımı -> Hasta: {int((y == 1).sum())}, Hasta Değil: {int((y == 0).sum())}")

    print("\nAŞAMA 1: Tüm özellikler")
    sonuc1 = deney_calistir(X, y, GRAFIK_KLASORU / "1_tum_ozellikler", "Tüm Özellikler")


    print("\nAŞAMA 2: Seçilmiş özellikler")
    secilen_liste, secilen_tablo = ozellik_sec(X, y)
    klasor2 = GRAFIK_KLASORU / "2_secilmis_ozellikler"
    topluluk_modelleri_calistir(X[secilen_liste], y, klasor2, "6 Öznitelik")

    shap_ve_lime_5fold(KNeighborsClassifier(), "KNN", X[secilen_liste], y, klasor2, "6 Öznitelik")

    klasor2.mkdir(parents=True, exist_ok=True)
    print(f"\nSelectKBest (f_classif, k={SECILECEK_OZELLIK}) ile seçilen özellikler:")
    print(secilen_tablo.to_string(index=False))
    secilen_tablo.to_csv(klasor2 / "secilen_ozellikler.csv", index=False, encoding="utf-8-sig")
    sonuc2 = deney_calistir(X[secilen_liste], y, klasor2, "Seçilmiş Özellikler")

    klasor1 = GRAFIK_KLASORU / "1_tum_ozellikler"
    topluluk_modelleri_calistir(X, y, klasor1, "Tüm Özellikler")
    shap_ve_lime_5fold(GradientBoostingClassifier(random_state=RANDOM_STATE), "Gradient Boosting", X, y, klasor1, "Tüm Özellikler")


    topluluk_modelleri_calistir(X[secilen_liste], y, klasor2, "6 Öznitelik")


    

    # iki asamadan cv dengeli dogrulugu yuksek olan arayuze kaydediliyor
    print("\nAşama karşılaştırması (en iyi dengeli modeller):")
    for s in [sonuc1, sonuc2]:
        print(f"  {s['asama']}: {s['model_adi']} - dengeli doğruluk = {s['dengeli_dogruluk']:.4f}")
    en_iyi = sonuc1 if sonuc1["dengeli_dogruluk"] >= sonuc2["dengeli_dogruluk"] else sonuc2
    arayuz_dosyalarini_kaydet(X, y, en_iyi)

    print(f"\nTüm grafikler ve tablolar kaydedildi: {GRAFIK_KLASORU}")


if __name__ == "__main__":
    main()