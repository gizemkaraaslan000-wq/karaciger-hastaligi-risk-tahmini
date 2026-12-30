import json
import os
import threading
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import joblib
import numpy as np
import pandas as pd
import requests
import shap
from fpdf import FPDF
from fpdf.enums import XPos, YPos
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

KLASOR = Path(__file__).resolve().parent
GEMINI_URL = ("https://generativelanguage.googleapis.com/v1beta/models/"
              "gemini-2.5-flash:generateContent")

# ozellik: (turkce ad, birim, alt sinir, ust sinir)
ALAN_BILGISI = {
    "Age": ("Yaş", "yıl", None, None),
    "Gender": ("Cinsiyet", "", None, None),
    "Total_Bilirubin": ("Toplam Bilirubin", "mg/dL", 0.1, 1.2),
    "Direct_Bilirubin": ("Direkt Bilirubin", "mg/dL", 0.0, 0.3),
    "Alkaline_Phosphotase": ("Alkalen Fosfataz (ALP)", "IU/L", 44, 147),
    "Alamine_Aminotransferase": ("Alanin Aminotransferaz (ALT)", "IU/L", 7, 56),
    "Aspartate_Aminotransferase": ("Aspartat Aminotransferaz (AST)", "IU/L", 10, 40),
    "Total_Protiens": ("Toplam Protein", "g/dL", 6.0, 8.3),
    "Albumin": ("Albümin", "g/dL", 3.4, 5.4),
    "Albumin_and_Globulin_Ratio": ("Albümin / Globulin Oranı", "", 1.0, 2.5),
}

NORMAL_PROFIL = {"Age": 35, "Gender": "Erkek", "Total_Bilirubin": 0.7, "Direct_Bilirubin": 0.2,
                 "Alkaline_Phosphotase": 110, "Alamine_Aminotransferase": 25,
                 "Aspartate_Aminotransferase": 24, "Total_Protiens": 7.0, "Albumin": 4.2,
                 "Albumin_and_Globulin_Ratio": 1.5}

RISKLI_PROFIL = {"Age": 55, "Gender": "Erkek", "Total_Bilirubin": 7.8, "Direct_Bilirubin": 4.2,
                 "Alkaline_Phosphotase": 480, "Alamine_Aminotransferase": 190,
                 "Aspartate_Aminotransferase": 260, "Total_Protiens": 6.0, "Albumin": 2.6,
                 "Albumin_and_Globulin_Ratio": 0.7}

# pdf icin turkce karakter destekli fontlar (normal, kalin)
FONT_ADAYLARI = [
    (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\arialbd.ttf"),
    (r"C:\Windows\Fonts\calibri.ttf", r"C:\Windows\Fonts\calibrib.ttf"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
     "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("/Library/Fonts/Arial.ttf", "/Library/Fonts/Arial Bold.ttf"),
]

ARKA_PLAN = "#f3f5f9"
KART = "#ffffff"
KENARLIK = "#e5e7eb"
YAZI = "#1f2937"
SOLUK_YAZI = "#6b7280"
MAVI = "#2563eb"
KOYU_MAVI = "#1d4ed8"
KIRMIZI = "#dc2626"
YESIL = "#16a34a"
YAZI_TIPI = "Segoe UI"


def referans_durumu(ozellik, deger):
    _, _, alt_sinir, ust_sinir = ALAN_BILGISI[ozellik]
    if alt_sinir is None:
        return "-"
    if deger > ust_sinir:
        return "Yüksek"
    if deger < alt_sinir:
        return "Düşük"
    return "Normal"


def referans_metni(ozellik):
    _, birim, alt_sinir, ust_sinir = ALAN_BILGISI[ozellik]
    if alt_sinir is None:
        return birim
    return f"{birim}   Ref: {alt_sinir} - {ust_sinir}".strip()


def deger_yazisi(ozellik, deger):
    if ozellik == "Gender":
        return "Erkek" if deger == 1 else "Kadın"
    if float(deger).is_integer():
        return str(int(deger))
    return f"{deger:g}"


def markdown_temizle(metin):
    # gemini bazen markdown isaretleri kullanabiliyor
    satirlar = []
    for satir in metin.replace("**", "").replace("__", "").splitlines():
        satir = satir.lstrip("#").strip() if satir.lstrip().startswith("#") else satir.rstrip()
        if satir.lstrip().startswith("* "):
            satir = satir.replace("* ", "- ", 1)
        satirlar.append(satir)
    return "\n".join(satirlar).strip()


class KaracigerUygulamasi:
    def __init__(self, pencere):
        self.pencere = pencere
        self.son_analiz = None
        self.girdiler = {}

        self.dosyalari_yukle()
        self.aciklayici = self.aciklayici_olustur()

        pencere.title("Karaciğer Risk Değerlendirme Sistemi")
        pencere.geometry("1320x860")
        pencere.minsize(1180, 780)
        pencere.configure(bg=ARKA_PLAN)

        self.stilleri_ayarla()
        self.ust_bolum()
        govde = tk.Frame(pencere, bg=ARKA_PLAN)
        govde.pack(fill="both", expand=True, padx=20, pady=(0, 16))
        govde.columnconfigure(0, weight=0)
        govde.columnconfigure(1, weight=1)
        govde.rowconfigure(0, weight=1)

        self.form_bolumu(govde)
        self.sonuc_bolumu(govde)

    def dosyalari_yukle(self):
        try:
            self.model = joblib.load(KLASOR / "best_model.pkl")
            self.scaler = joblib.load(KLASOR / "scaler.pkl")
            self.egitim_ozeti = joblib.load(KLASOR / "egitim_ozeti.pkl")
            with open(KLASOR / "ozellik_bilgisi.json", encoding="utf-8") as f:
                self.bilgi = json.load(f)
        except FileNotFoundError as hata:
            messagebox.showerror("Dosya bulunamadı",
                                 f"{hata.filename} bulunamadı.\n"
                                 "Önce back_end/model_egitim.py dosyasını çalıştırın.")
            raise SystemExit(1)
        self.ozellikler = self.bilgi["ozellikler"]

    def aciklayici_olustur(self):
        arka_plan = pd.DataFrame(self.egitim_ozeti["arka_plan_olcekli"], columns=self.ozellikler)
        if isinstance(self.model, LogisticRegression):
            return shap.LinearExplainer(self.model, arka_plan)
        if isinstance(self.model, (RandomForestClassifier, GradientBoostingClassifier,
                                   DecisionTreeClassifier)):
            return shap.TreeExplainer(self.model)

        # svm ve knn icin kernel yontemi
        def tahmin_fonk(x):
            return self.model.predict_proba(pd.DataFrame(x, columns=self.ozellikler))[:, 1]
        return shap.KernelExplainer(tahmin_fonk, shap.kmeans(arka_plan.to_numpy(), 10))

    def shap_hesapla(self, girdi_olcekli):
        if isinstance(self.aciklayici, shap.KernelExplainer):
            degerler = self.aciklayici.shap_values(girdi_olcekli.to_numpy(), nsamples=200,
                                                   silent=True)
        else:
            degerler = self.aciklayici.shap_values(girdi_olcekli)

        # hasta sinifinin (1) katkilari
        if isinstance(degerler, list):
            degerler = degerler[1]
        degerler = np.asarray(degerler)
        if degerler.ndim == 3:
            degerler = degerler[:, :, 1]
        return degerler[0]

    def stilleri_ayarla(self):
        stil = ttk.Style()
        stil.theme_use("clam")
        stil.configure(".", font=(YAZI_TIPI, 10), background=KART, foreground=YAZI)
        stil.configure("TEntry", fieldbackground="#f9fafb", bordercolor="#d1d5db",
                       lightcolor="#d1d5db", padding=5)
        stil.configure("TCombobox", fieldbackground="#f9fafb", bordercolor="#d1d5db", padding=4)
        stil.map("TCombobox", fieldbackground=[("readonly", "#f9fafb")])

        stil.configure("Birincil.TButton", background=MAVI, foreground="white",
                       font=(YAZI_TIPI, 10, "bold"), bordercolor=MAVI, padding=(14, 8))
        stil.map("Birincil.TButton", background=[("active", KOYU_MAVI), ("disabled", "#93c5fd")])
        stil.configure("Ikincil.TButton", background=KART, foreground=YAZI,
                       bordercolor="#d1d5db", padding=(12, 7))
        stil.map("Ikincil.TButton", background=[("active", "#eff6ff")],
                 bordercolor=[("active", MAVI)])

        stil.configure("Treeview", background=KART, fieldbackground=KART, rowheight=26,
                       bordercolor=KENARLIK)
        stil.configure("Treeview.Heading", background="#f3f4f6", foreground=YAZI,
                       font=(YAZI_TIPI, 9, "bold"), relief="flat")
        stil.map("Treeview", background=[("selected", "#dbeafe")],
                 foreground=[("selected", YAZI)])

    def kart_olustur(self, ebeveyn):
        return tk.Frame(ebeveyn, bg=KART, highlightbackground=KENARLIK, highlightthickness=1)

    def ust_bolum(self):
        ust = tk.Frame(self.pencere, bg=ARKA_PLAN)
        ust.pack(fill="x", padx=20, pady=(16, 12))
        tk.Label(ust, text="Karaciğer Risk Değerlendirme Sistemi", bg=ARKA_PLAN, fg=YAZI,
                 font=(YAZI_TIPI, 18, "bold")).pack(anchor="w")
        alt_yazi = (f"Model: {self.bilgi['model_adi']} ({self.bilgi['model_sinifi']})   |   "
                    f"Özellik sayısı: {len(self.ozellikler)}   |   "
                    f"5-Kat CV dengeli doğruluk: {self.bilgi['dengeli_dogruluk_cv']:.4f}")
        tk.Label(ust, text=alt_yazi, bg=ARKA_PLAN, fg=SOLUK_YAZI,
                 font=(YAZI_TIPI, 10)).pack(anchor="w", pady=(2, 0))

    def form_bolumu(self, govde):
        kart = self.kart_olustur(govde)
        kart.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        ic = tk.Frame(kart, bg=KART)
        ic.pack(fill="both", expand=True, padx=18, pady=16)

        tk.Label(ic, text="Hasta Laboratuvar Değerleri", bg=KART, fg=YAZI,
                 font=(YAZI_TIPI, 12, "bold")).grid(row=0, column=0, columnspan=2, sticky="w")
        tk.Label(ic, text="Değerleri girin veya örnek profil yükleyin.", bg=KART, fg=SOLUK_YAZI,
                 font=(YAZI_TIPI, 9)).grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, 10))

        satir = 2
        for ozellik in self.ozellikler:
            ad = ALAN_BILGISI[ozellik][0]
            tk.Label(ic, text=ad, bg=KART, fg=YAZI, font=(YAZI_TIPI, 10)).grid(
                row=satir, column=0, sticky="w", pady=(6, 0))

            if ozellik == "Gender":
                alan = ttk.Combobox(ic, values=["Erkek", "Kadın"], state="readonly", width=16)
                alan.set("Erkek")
            else:
                alan = ttk.Entry(ic, width=18)
            alan.grid(row=satir, column=1, sticky="e", pady=(6, 0), padx=(12, 0))
            self.girdiler[ozellik] = alan

            tk.Label(ic, text=referans_metni(ozellik), bg=KART, fg=SOLUK_YAZI,
                     font=(YAZI_TIPI, 8)).grid(row=satir + 1, column=0, columnspan=2, sticky="w")
            satir += 2

        butonlar = tk.Frame(ic, bg=KART)
        butonlar.grid(row=satir, column=0, columnspan=2, sticky="ew", pady=(16, 8))
        butonlar.columnconfigure(0, weight=1)
        butonlar.columnconfigure(1, weight=1)
        ttk.Button(butonlar, text="Normal Profil Doldur", style="Ikincil.TButton",
                   command=lambda: self.profil_doldur(NORMAL_PROFIL)).grid(
            row=0, column=0, sticky="ew", padx=(0, 4))
        ttk.Button(butonlar, text="Riskli Profil Doldur", style="Ikincil.TButton",
                   command=lambda: self.profil_doldur(RISKLI_PROFIL)).grid(
            row=0, column=1, sticky="ew", padx=(4, 0))

        ttk.Button(ic, text="Analizi Başlat", style="Birincil.TButton",
                   command=self.analiz_et).grid(row=satir + 1, column=0, columnspan=2, sticky="ew")

    def sonuc_bolumu(self, govde):
        sag = tk.Frame(govde, bg=ARKA_PLAN)
        sag.grid(row=0, column=1, sticky="nsew")
        sag.columnconfigure(0, weight=1)
        sag.rowconfigure(2, weight=1)

        # sonuc karti
        self.sonuc_karti = self.kart_olustur(sag)
        self.sonuc_karti.grid(row=0, column=0, sticky="ew")
        self.sonuc_seridi = tk.Frame(self.sonuc_karti, bg=KENARLIK, width=7)
        self.sonuc_seridi.pack(side="left", fill="y")
        sonuc_ic = tk.Frame(self.sonuc_karti, bg=KART)
        sonuc_ic.pack(side="left", fill="both", expand=True, padx=16, pady=12)
        self.sonuc_yazisi = tk.Label(sonuc_ic, text="Henüz analiz yapılmadı.", bg=KART,
                                     fg=SOLUK_YAZI, font=(YAZI_TIPI, 15, "bold"))
        self.sonuc_yazisi.pack(anchor="w")
        self.olasilik_yazisi = tk.Label(sonuc_ic, text="Değerleri girip Analizi Başlat'a basın.",
                                        bg=KART, fg=SOLUK_YAZI, font=(YAZI_TIPI, 10))
        self.olasilik_yazisi.pack(anchor="w", pady=(4, 0))

        # nedensellik tablosu
        shap_karti = self.kart_olustur(sag)
        shap_karti.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        shap_ic = tk.Frame(shap_karti, bg=KART)
        shap_ic.pack(fill="both", expand=True, padx=16, pady=12)
        tk.Label(shap_ic, text="Nedensellik Analizi (SHAP)", bg=KART, fg=YAZI,
                 font=(YAZI_TIPI, 12, "bold")).pack(anchor="w")
        tk.Label(shap_ic, text="Pozitif SHAP değeri modeli hasta kararına, negatif değer "
                 "sağlıklı kararına iter. Etkisi en büyük olandan sıralanmıştır.",
                 bg=KART, fg=SOLUK_YAZI, font=(YAZI_TIPI, 9)).pack(anchor="w", pady=(0, 8))

        sutunlar = ("parametre", "deger", "durum", "etki", "yon")
        self.shap_tablosu = ttk.Treeview(shap_ic, columns=sutunlar, show="headings",
                                         height=min(len(self.ozellikler), 10))
        basliklar = {"parametre": ("Parametre", 250), "deger": ("Değer", 90),
                     "durum": ("Referans", 90), "etki": ("SHAP Etkisi", 100),
                     "yon": ("Etki Yönü", 220)}
        for sutun, (baslik, genislik) in basliklar.items():
            self.shap_tablosu.heading(sutun, text=baslik, anchor="w")
            self.shap_tablosu.column(sutun, width=genislik, anchor="w")
        self.shap_tablosu.tag_configure("artirici", foreground="#b91c1c")
        self.shap_tablosu.tag_configure("azaltici", foreground="#15803d")
        self.shap_tablosu.pack(fill="x")

        # ai raporu
        rapor_karti = self.kart_olustur(sag)
        rapor_karti.grid(row=2, column=0, sticky="nsew", pady=(12, 0))
        rapor_ic = tk.Frame(rapor_karti, bg=KART)
        rapor_ic.pack(fill="both", expand=True, padx=16, pady=12)
        rapor_ic.columnconfigure(1, weight=1)
        rapor_ic.rowconfigure(2, weight=1)

        tk.Label(rapor_ic, text="AI Klinik Raporu", bg=KART, fg=YAZI,
                 font=(YAZI_TIPI, 12, "bold")).grid(row=0, column=0, columnspan=4, sticky="w")

        tk.Label(rapor_ic, text="Gemini API Anahtarı", bg=KART, fg=YAZI).grid(
            row=1, column=0, sticky="w", pady=8)
        self.api_anahtari = ttk.Entry(rapor_ic, show="*")
        self.api_anahtari.insert(0, os.environ.get("GEMINI_API_KEY", ""))
        self.api_anahtari.grid(row=1, column=1, sticky="ew", padx=(10, 10), pady=8)
        self.rapor_butonu = ttk.Button(rapor_ic, text="AI Raporu Oluştur",
                                       style="Birincil.TButton", command=self.rapor_olustur)
        self.rapor_butonu.grid(row=1, column=2, padx=(0, 8))
        ttk.Button(rapor_ic, text="Raporu PDF Olarak Kaydet", style="Ikincil.TButton",
                   command=self.pdf_kaydet).grid(row=1, column=3)

        metin_cercevesi = tk.Frame(rapor_ic, bg=KART, highlightbackground="#d1d5db",
                                   highlightthickness=1)
        metin_cercevesi.grid(row=2, column=0, columnspan=4, sticky="nsew")
        self.rapor_alani = tk.Text(metin_cercevesi, wrap="word", font=(YAZI_TIPI, 10),
                                   bg="#f9fafb", fg=YAZI, relief="flat", padx=10, pady=8,
                                   height=10)
        kaydirma = ttk.Scrollbar(metin_cercevesi, orient="vertical",
                                 command=self.rapor_alani.yview)
        self.rapor_alani.configure(yscrollcommand=kaydirma.set)
        kaydirma.pack(side="right", fill="y")
        self.rapor_alani.pack(side="left", fill="both", expand=True)

        self.durum_yazisi = tk.Label(rapor_ic, text="", bg=KART, fg=SOLUK_YAZI,
                                     font=(YAZI_TIPI, 9))
        self.durum_yazisi.grid(row=3, column=0, columnspan=4, sticky="w", pady=(6, 0))

    def profil_doldur(self, profil):
        for ozellik, alan in self.girdiler.items():
            if ozellik == "Gender":
                alan.set(profil[ozellik])
            else:
                alan.delete(0, tk.END)
                alan.insert(0, str(profil[ozellik]))

    def girdileri_oku(self):
        degerler = {}
        for ozellik, alan in self.girdiler.items():
            if ozellik == "Gender":
                degerler[ozellik] = 1.0 if alan.get() == "Erkek" else 0.0
                continue
            metin = alan.get().strip().replace(",", ".")
            try:
                deger = float(metin)
            except ValueError:
                raise ValueError(f"{ALAN_BILGISI[ozellik][0]} için geçerli bir sayı girin.")
            if deger < 0:
                raise ValueError(f"{ALAN_BILGISI[ozellik][0]} negatif olamaz.")
            degerler[ozellik] = deger
        return degerler

    def analiz_et(self):
        try:
            degerler = self.girdileri_oku()
        except ValueError as hata:
            messagebox.showwarning("Eksik veya hatalı değer", str(hata))
            return

        # sutun sirasi egitimdeki ile ayni olmali
        girdi = pd.DataFrame([[degerler[o] for o in self.ozellikler]], columns=self.ozellikler,
                             dtype=float)
        girdi_olcekli = self.scaler.transform(girdi)
        tahmin = int(self.model.predict(girdi_olcekli)[0])
        olasiliklar = self.model.predict_proba(girdi_olcekli)[0]
        hasta_olasiligi = olasiliklar[list(self.model.classes_).index(1)] * 100
        saglikli_olasiligi = 100 - hasta_olasiligi

        shap_degerleri = self.shap_hesapla(girdi_olcekli)
        etkiler = []
        for ozellik, etki in zip(self.ozellikler, shap_degerleri):
            etkiler.append({
                "ozellik": ozellik,
                "ad": ALAN_BILGISI[ozellik][0],
                "deger": degerler[ozellik],
                "durum": referans_durumu(ozellik, degerler[ozellik]),
                "etki": float(etki),
                "yon": "Riski artırıyor (hasta yönünde)" if etki > 0
                       else "Riski azaltıyor (sağlıklı yönünde)",
            })
        etkiler.sort(key=lambda e: abs(e["etki"]), reverse=True)

        if tahmin == 1:
            sonuc = f"Sonuç: %{hasta_olasiligi:.1f} olasılıkla Karaciğer Hastası"
            renk = KIRMIZI
        else:
            sonuc = f"Sonuç: %{saglikli_olasiligi:.1f} olasılıkla Hasta Değil"
            renk = YESIL

        self.son_analiz = {"degerler": degerler, "tahmin": tahmin, "sonuc": sonuc,
                           "hasta_olasiligi": hasta_olasiligi,
                           "saglikli_olasiligi": saglikli_olasiligi, "etkiler": etkiler,
                           "zaman": datetime.now()}

        self.sonuc_seridi.configure(bg=renk)
        self.sonuc_yazisi.configure(text=sonuc, fg=renk)
        self.olasilik_yazisi.configure(
            text=f"Hasta sınıfı olasılığı: %{hasta_olasiligi:.1f}     "
                 f"Sağlıklı sınıfı olasılığı: %{saglikli_olasiligi:.1f}", fg=YAZI)

        self.shap_tablosu.delete(*self.shap_tablosu.get_children())
        for e in etkiler:
            etiket = "artirici" if e["etki"] > 0 else "azaltici"
            birim = ALAN_BILGISI[e["ozellik"]][1]
            deger = deger_yazisi(e["ozellik"], e["deger"])
            if birim and e["ozellik"] != "Age":
                deger = f"{deger} {birim}"
            self.shap_tablosu.insert("", tk.END, tags=(etiket,), values=(
                e["ad"], deger, e["durum"], f"{e['etki']:+.4f}", e["yon"]))

        self.rapor_alani.delete("1.0", tk.END)
        self.durum_yazisi.configure(text="Analiz tamamlandı. Rapor için AI Raporu Oluştur'a basın.")

    def analiz_ozeti(self):
        a = self.son_analiz
        satirlar = [f"Model: {self.bilgi['model_adi']}",
                    f"Model kararı: {'Karaciğer Hastası' if a['tahmin'] == 1 else 'Hasta Değil'}",
                    f"Hasta sınıfı olasılığı: %{a['hasta_olasiligi']:.1f}",
                    f"Sağlıklı sınıfı olasılığı: %{a['saglikli_olasiligi']:.1f}",
                    "",
                    "Hasta değerleri ve SHAP etkileri (etkisi büyükten küçüğe):"]
        for e in a["etkiler"]:
            _, birim, alt_sinir, ust_sinir = ALAN_BILGISI[e["ozellik"]]
            referans = f"referans {alt_sinir}-{ust_sinir} {birim}, {e['durum']}" \
                if alt_sinir is not None else "referans yok"
            satirlar.append(f"- {e['ad']}: {deger_yazisi(e['ozellik'], e['deger'])} {birim} "
                            f"({referans}); SHAP = {e['etki']:+.4f}, {e['yon']}")
        return "\n".join(satirlar)

    def gemini_istegi(self, anahtar):
        istem = (
            "Sen bir hastane bilgi sisteminde çalışan klinik karar destek asistanısın. "
            "Aşağıda Indian Liver Patient Dataset ile eğitilmiş bir makine öğrenmesi modelinin "
            "bir hasta için verdiği karar ve SHAP nedensellik analizi var. Bu bilgilere dayanarak "
            "Türkçe bir klinik yorumlama raporu yaz.\n\n"
            "Rapor şu başlıkları içersin: 1. Genel Değerlendirme, 2. Modelin Kararını Etkileyen "
            "Faktörler, 3. Referans Dışı Laboratuvar Bulguları, 4. Önerilen İleri Değerlendirmeler, "
            "5. Sınırlılıklar. Düz metin yaz, markdown işaretleri (*, #) kullanma. Bunun bir tanı "
            "olmadığını, hekim değerlendirmesinin esas olduğunu belirt.\n\n"
            + self.analiz_ozeti()
        )
        govde = {"contents": [{"parts": [{"text": istem}]}],
                 "generationConfig": {"temperature": 0.4}}
        cevap = requests.post(GEMINI_URL, json=govde, timeout=90,
                              headers={"x-goog-api-key": anahtar,
                                       "Content-Type": "application/json"})
        if cevap.status_code != 200:
            try:
                mesaj = cevap.json()["error"]["message"]
            except (ValueError, KeyError):
                mesaj = cevap.text[:200]
            raise RuntimeError(f"HTTP {cevap.status_code}: {mesaj}")

        parcalar = cevap.json()["candidates"][0]["content"]["parts"]
        metin = "".join(p.get("text", "") for p in parcalar)
        if not metin.strip():
            raise RuntimeError("Gemini boş yanıt döndürdü.")
        return markdown_temizle(metin)

    def yerel_rapor(self):
        a = self.son_analiz
        hasta = a["tahmin"] == 1
        olasilik = a["hasta_olasiligi"] if hasta else a["saglikli_olasiligi"]
        if olasilik >= 80:
            guven = "yüksek"
        elif olasilik >= 60:
            guven = "orta"
        else:
            guven = "sınırda (karar eşiğine yakın)"

        satirlar = ["1. Genel Değerlendirme"]
        satirlar.append(
            f"Model ({self.bilgi['model_adi']}) hastayı %{olasilik:.1f} olasılıkla "
            f"{'karaciğer hastası' if hasta else 'hasta değil'} olarak sınıflandırmıştır. "
            f"Modelin bu karardaki güven düzeyi {guven} olarak değerlendirilmektedir.")

        satirlar += ["", "2. Modelin Kararını Etkileyen Faktörler"]
        for e in a["etkiler"][:5]:
            satirlar.append(f"- {e['ad']} ({deger_yazisi(e['ozellik'], e['deger'])} "
                            f"{ALAN_BILGISI[e['ozellik']][1]}): SHAP {e['etki']:+.4f}, "
                            f"{e['yon'].lower()}.")

        yorumlar = {
            "Total_Bilirubin": "Bilirubin yüksekliği sarılık, hemoliz veya safra akımı "
                               "bozukluğu ile ilişkili olabilir.",
            "Direct_Bilirubin": "Direkt bilirubin artışı kolestaz veya hepatoselüler "
                                "atılım bozukluğunu düşündürebilir.",
            "Alkaline_Phosphotase": "ALP yüksekliği kolestatik süreçler veya kemik kaynaklı "
                                    "nedenlerle görülebilir.",
            "Alamine_Aminotransferase": "ALT yüksekliği hepatosit hasarının duyarlı bir "
                                        "göstergesidir.",
            "Aspartate_Aminotransferase": "AST yüksekliği karaciğer hücre hasarına işaret "
                                          "edebilir; kas kaynaklı da olabilir.",
            "Total_Protiens": "Toplam protein değişikliği sentez fonksiyonu veya beslenme "
                              "durumu ile ilişkili olabilir.",
            "Albumin": "Albümin düşüklüğü karaciğerin sentez kapasitesinde azalmayı "
                       "veya beslenme yetersizliğini düşündürebilir.",
            "Albumin_and_Globulin_Ratio": "A/G oranındaki düşüş kronik karaciğer hastalığı "
                                          "veya inflamasyonla ilişkili olabilir.",
        }
        satirlar += ["", "3. Referans Dışı Laboratuvar Bulguları"]
        disarida = [e for e in a["etkiler"] if e["durum"] in ("Yüksek", "Düşük")]
        if disarida:
            for e in disarida:
                satirlar.append(f"- {e['ad']}: {deger_yazisi(e['ozellik'], e['deger'])} "
                                f"{ALAN_BILGISI[e['ozellik']][1]} ({e['durum'].lower()}). "
                                f"{yorumlar.get(e['ozellik'], '')}")
        else:
            satirlar.append("- Girilen tüm laboratuvar değerleri referans aralığındadır.")

        degerler = a["degerler"]
        if degerler.get("Alamine_Aminotransferase", 0) > 0 and "Aspartate_Aminotransferase" in degerler:
            oran = degerler["Aspartate_Aminotransferase"] / degerler["Alamine_Aminotransferase"]
            satirlar.append(f"- AST/ALT oranı: {oran:.2f}"
                            + (" (2'nin üzerinde; alkole bağlı karaciğer hasarı açısından "
                               "değerlendirilebilir)." if oran > 2 else "."))

        satirlar += ["", "4. Önerilen İleri Değerlendirmeler"]
        if hasta or disarida:
            satirlar += [
                "- Sonuçların bir gastroenteroloji veya hepatoloji uzmanı tarafından "
                "değerlendirilmesi önerilir.",
                "- Karaciğer fonksiyon testlerinin belirli aralıklarla tekrarlanması faydalı olabilir.",
                "- Gerekli görülürse abdominal ultrasonografi ve viral hepatit serolojisi "
                "istenebilir.",
            ]
        else:
            satirlar += ["- Belirgin risk bulgusu yoktur; rutin kontroller önerilir."]

        satirlar += ["", "5. Sınırlılıklar",
                     "Bu değerlendirme 583 kayıtlık Indian Liver Patient Dataset ile eğitilmiş bir "
                     "makine öğrenmesi modeline dayanır ve kural tabanlı olarak üretilmiştir. "
                     "Tanı yerine geçmez; kesin karar için hekim değerlendirmesi esastır."]
        return "\n".join(satirlar)

    def rapor_olustur(self):
        if self.son_analiz is None:
            messagebox.showinfo("Analiz yok", "Önce Analizi Başlat butonuna basın.")
            return

        anahtar = self.api_anahtari.get().strip() or os.environ.get("GEMINI_API_KEY", "").strip()
        if not anahtar:
            self.raporu_yaz(self.yerel_rapor(),
                            "API anahtarı girilmediği için yerel kural tabanlı rapor üretildi.")
            return

        self.rapor_butonu.configure(state="disabled")
        self.durum_yazisi.configure(text="Gemini'den rapor bekleniyor...")

        # arayuz donmasin diye istek ayri thread'de
        def calistir():
            try:
                metin = self.gemini_istegi(anahtar)
                durum = "Rapor Gemini (gemini-2.5-flash) ile oluşturuldu."
            except Exception as hata:
                metin = self.yerel_rapor()
                durum = f"Gemini'ye ulaşılamadı ({hata}). Yerel kural tabanlı rapor gösteriliyor."
            self.pencere.after(0, lambda: self.raporu_yaz(metin, durum))

        threading.Thread(target=calistir, daemon=True).start()

    def raporu_yaz(self, metin, durum):
        self.rapor_alani.delete("1.0", tk.END)
        self.rapor_alani.insert("1.0", metin)
        self.durum_yazisi.configure(text=durum)
        self.rapor_butonu.configure(state="normal")

    def pdf_kaydet(self):
        if self.son_analiz is None:
            messagebox.showinfo("Analiz yok", "Önce Analizi Başlat butonuna basın.")
            return

        dosya = filedialog.asksaveasfilename(
            title="Raporu kaydet", defaultextension=".pdf", filetypes=[("PDF dosyası", "*.pdf")],
            initialfile=f"karaciger_raporu_{datetime.now():%Y%m%d_%H%M}.pdf")
        if not dosya:
            return
        try:
            pdf_olustur(dosya, self.son_analiz, self.bilgi,
                        self.rapor_alani.get("1.0", tk.END).strip())
        except Exception as hata:
            messagebox.showerror("PDF oluşturulamadı", str(hata))
            return
        self.durum_yazisi.configure(text=f"PDF kaydedildi: {dosya}")
        messagebox.showinfo("PDF kaydedildi", f"Rapor kaydedildi:\n{dosya}")


class RaporPDF(FPDF):
    def footer(self):
        self.set_y(-12)
        self.set_font("Yazi", "", 8)
        self.set_text_color(107, 114, 128)
        self.cell(0, 8, f"Sayfa {self.page_no()}", align="C")


def pdf_olustur(dosya, analiz, bilgi, rapor_metni):
    font = next(((n, k) for n, k in FONT_ADAYLARI if os.path.exists(n)), None)
    if font is None:
        raise RuntimeError("Türkçe karakter destekli font bulunamadı (arial.ttf veya calibri.ttf).")
    normal_font, kalin_font = font
    if not os.path.exists(kalin_font):
        kalin_font = normal_font

    pdf = RaporPDF()
    pdf.add_font("Yazi", "", normal_font)
    pdf.add_font("Yazi", "B", kalin_font)
    pdf.set_auto_page_break(True, margin=18)
    pdf.add_page()

    def satir_yaz(metin, boyut=10, kalin=False, renk=(31, 41, 55), yukseklik=6):
        pdf.set_font("Yazi", "B" if kalin else "", boyut)
        pdf.set_text_color(*renk)
        pdf.multi_cell(0, yukseklik, metin, align="L", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    satir_yaz("Karaciğer Risk Değerlendirme Raporu", 16, True, yukseklik=9)
    satir_yaz(f"Tarih: {analiz['zaman']:%d.%m.%Y %H:%M}   |   Model: {bilgi['model_adi']}   |   "
              f"5-Kat CV dengeli doğruluk: {bilgi['dengeli_dogruluk_cv']:.4f}", 9,
              renk=(107, 114, 128))
    pdf.ln(4)

    renk = (220, 38, 38) if analiz["tahmin"] == 1 else (22, 163, 74)
    satir_yaz(analiz["sonuc"], 13, True, renk=renk, yukseklik=8)
    satir_yaz(f"Hasta sınıfı olasılığı: %{analiz['hasta_olasiligi']:.1f}   |   "
              f"Sağlıklı sınıfı olasılığı: %{analiz['saglikli_olasiligi']:.1f}", 10)
    pdf.ln(4)

    # deger ve shap tablosu
    satir_yaz("Hasta Değerleri ve Nedensellik Analizi (SHAP)", 12, True, yukseklik=8)
    genislikler = [62, 30, 38, 22, 38]
    basliklar = ["Parametre", "Değer", "Referans Aralığı", "Durum", "SHAP Etkisi"]
    pdf.set_font("Yazi", "B", 9)
    pdf.set_fill_color(243, 244, 246)
    pdf.set_text_color(31, 41, 55)
    for genislik, baslik in zip(genislikler, basliklar):
        pdf.cell(genislik, 7, baslik, border=1, fill=True)
    pdf.ln()

    pdf.set_font("Yazi", "", 9)
    for e in analiz["etkiler"]:
        _, birim, alt_sinir, ust_sinir = ALAN_BILGISI[e["ozellik"]]
        referans = f"{alt_sinir} - {ust_sinir} {birim}".strip() if alt_sinir is not None else "-"
        deger = deger_yazisi(e["ozellik"], e["deger"])
        hucreler = [e["ad"], f"{deger} {birim}".strip() if e["ozellik"] != "Age" else deger,
                    referans, e["durum"], f"{e['etki']:+.4f}"]
        for i, (genislik, hucre) in enumerate(zip(genislikler, hucreler)):
            if i == 4 and e["etki"] > 0:
                pdf.set_text_color(185, 28, 28)
            elif i == 4:
                pdf.set_text_color(21, 128, 61)
            pdf.cell(genislik, 7, hucre, border=1)
            pdf.set_text_color(31, 41, 55)
        pdf.ln()
    pdf.ln(2)
    satir_yaz("Pozitif SHAP değeri riski artıran, negatif değer riski azaltan etkiyi gösterir.",
              8, renk=(107, 114, 128), yukseklik=5)
    pdf.ln(4)

    satir_yaz("AI Klinik Raporu", 12, True, yukseklik=8)
    satir_yaz(rapor_metni if rapor_metni else "Rapor oluşturulmadı.", 10)
    pdf.ln(4)
    satir_yaz("Bu rapor makine öğrenmesi tabanlı bir karar destek çıktısıdır ve tanı yerine geçmez.",
              8, renk=(107, 114, 128), yukseklik=5)

    pdf.output(dosya)


if __name__ == "__main__":
    try:
        # windows'ta bulanik gorunumu onlemek icin
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    ana_pencere = tk.Tk()
    KaracigerUygulamasi(ana_pencere)
    ana_pencere.mainloop()