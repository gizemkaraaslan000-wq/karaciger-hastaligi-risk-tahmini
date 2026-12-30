# Makine Öğrenmesi ile Karaciğer Hastalığı Risk Tahmini ve Masaüstü Uygulaması

Bu proje, **Indian Liver Patient Dataset (ILPD)** veri kümesini kullanarak rutin kan tahlili değerlerinden karaciğer hastalığı riskini tahmin eden bir makine öğrenmesi sistemi ve kullanıcı dostu bir masaüstü uygulaması sunar.

Modelin yalnızca tahmin üretmesi değil, kararlarını hangi laboratuvar değerlerine dayandırdığını şeffaf biçimde göstermesi amacıyla **SHAP** ve **LIME** açıklanabilir yapay zeka (XAI) yöntemleri de projeye entegre edilmiştir.

---

## Özellikler

- **İki Aşamalı Deney Tasarımı:**
  - **Aşama 1:** Tüm 10 öznitelik ile model eğitimi ve değerlendirmesi.
  - **Aşama 2:** Veri sızıntısını önlemek için yalnızca eğitim seti üzerinde `SelectKBest (f_classif, k=6)` ile seçilen 6 öznitelikle eğitim.
- **Karşılaştırılan Modeller:** YSA (TensorFlow/Keras), Lojistik Regresyon, SVM, KNN, Karar Ağacı, Rastgele Orman, Gradient Boosting ve Topluluk Öğrenmesi (Voting Soft & Stacking).
- **Değerlendirme ve İstatistiksel Doğrulama:** Hold-Out (%80/%20), 5-Kat Çapraz Doğrulama (5-Fold CV), Dengeli Doğruluk, McNemar testi ve Ablasyon çalışması.
- **Açıklanabilirlik (XAI):** Küresel ve yerel düzeyde SHAP ve LIME analizleri ve grafikleri.
- **Masaüstü Uygulaması (Tkinter):**
  - Normal ve riskli profil doldurma seçenekleri.
  - Canlı risk olasılığı ve SHAP katkı tablosu.
  - İsteğe bağlı Gemini API destekli klinik yorum üretimi.
  - Sonuçların PDF raporu (`fpdf2`) olarak dışa aktarılması.

---

## Proje Yapısı

- `kaynak_kodlar/back_end/model_egitim.py` : Model eğitimi, XAI ve grafik üretimi
- `kaynak_kodlar/back_end/indian_liver_patient.csv` : ILPD veri kümesi
- `kaynak_kodlar/back_end/grafikler/1_tum_ozellikler/` : 10 öznitelik deney çıktıları (PNG & CSV)
- `kaynak_kodlar/back_end/grafikler/2_secilmis_ozellikler/` : 6 öznitelik deney çıktıları (PNG & CSV)
- `kaynak_kodlar/front_end/app.py` : Tkinter masaüstü uygulaması
- `kaynak_kodlar/front_end/best_model.pkl` : Seçilen en iyi model (KNN)
- `kaynak_kodlar/front_end/scaler.pkl` : StandardScaler nesnesi
- `kaynak_kodlar/front_end/ozellik_bilgisi.json` : Seçilen 6 öznitelik ve referans aralıkları
- `kaynak_kodlar/front_end/egitim_ozeti.pkl` : Eğitim özeti bilgileri
- `requirements.txt` : Gerekli Python kütüphaneleri

---

## Kurulum ve Çalıştırma

1. Depoyu klonlayın:
   `git clone https://github.com/gizemkaraaslan000-wq/karaciger-hastaligi-risk-tahmini.git`
   `cd karaciger-hastaligi-risk-tahmini`

2. Gerekli kütüphaneleri yükleyin:
   `pip install -r requirements.txt`

3. Model eğitimini ve analizleri çalıştırın (isteğe bağlı):
   `cd kaynak_kodlar/back_end`
   `py model_egitim.py`

4. Masaüstü uygulamasını başlatın:
   `cd ../front_end`
   `py app.py`

---

## Özet Sonuçlar

Sınıf dengesizliği (416 hasta, 167 hasta değil) nedeniyle model seçiminde **Dengeli Doğruluk** ölçütü esas alınmıştır.

| Aşama | En İyi Model | 5-Kat CV Dengeli Doğruluk | Not |
| :--- | :--- | :---: | :--- |
| **Aşama 1 (10 Öznitelik)** | Gradient Boosting | 0,5869 | En yüksek klasik CV dengeli doğruluk |
| **Aşama 2 (6 Öznitelik)** | **KNN** | **0,6293** | Masaüstü uygulamasına aktarılan model |

*(Seçilen 6 öznitelik: `Direct_Bilirubin`, `Total_Bilirubin`, `Aspartate_Aminotransferase`, `Alkaline_Phosphotase`, `Alamine_Aminotransferase`, `Age`)*

---

## Kullanılan Teknolojiler

- **Python**, **Scikit-learn**, **TensorFlow/Keras**
- **Pandas**, **NumPy**, **Statsmodels**, **Matplotlib**
- **SHAP**, **LIME**
- **Tkinter**, **FPDF2**, **Requests**

---

## Hazırlayan

- **Gizem KARAASLAN**
- Kastamonu Üniversitesi, Mühendislik ve Mimarlık Fakültesi, Bilgisayar Mühendisliği Bölümü
