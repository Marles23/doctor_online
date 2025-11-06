from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load model
model = joblib.load("model_penyakit_svm.pkl")
vectorizer = joblib.load("vectorizer_penyakit.pkl")

# Data penyakit contoh
penyakit_data = [
    {"nama": "Maag", "gejala": "Sakit perut, mual, muntah, perih di lambung", "obat": "Antasida, Omeprazole"},
    {"nama": "Demam Berdarah", "gejala": "Demam tinggi, bintik merah, nyeri sendi", "obat": "Parasetamol, cairan elektrolit"},
    {"nama": "Flu", "gejala": "Hidung tersumbat, batuk, pilek, demam ringan", "obat": "Paracetamol, antihistamin"},
    {"nama": "Covid-19", "gejala": "Batuk, demam, hilang penciuman, sesak napas", "obat": "Vitamin C, istirahat, konsultasi dokter"},
    {"nama": "Tifus", "gejala": "Demam tinggi, nyeri kepala, lemas, mual", "obat": "Antibiotik ciprofloxacin, cairan, istirahat"},
    {"nama": "Hipertensi", "gejala": "Sakit kepala, pusing, tengkuk tegang", "obat": "Captopril, Amlodipine"},
    {"nama": "Diabetes Mellitus", "gejala": "Sering haus, sering buang air kecil, berat badan turun", "obat": "Metformin, Insulin"},
    {"nama": "Asma", "gejala": "Sesak napas, batuk malam hari, napas berbunyi (mengi)", "obat": "Inhaler salbutamol, corticosteroid"},
    {"nama": "Bronkitis", "gejala": "Batuk berdahak, dada terasa berat, sesak", "obat": "Mukolitik, bronkodilator"},
    {"nama": "Tuberkulosis (TBC)", "gejala": "Batuk lama, berkeringat malam, penurunan berat badan", "obat": "Rifampicin, Isoniazid"},
    {"nama": "Migren", "gejala": "Sakit kepala sebelah, mual, peka terhadap cahaya", "obat": "Analgesik, triptan, istirahat"},
    {"nama": "Anemia", "gejala": "Lemas, pucat, cepat lelah, pusing", "obat": "Tablet zat besi, suplemen vitamin B12"},
    {"nama": "Cacar Air", "gejala": "Demam, muncul bintik berisi cairan, gatal", "obat": "Acyclovir, antihistamin"},
    {"nama": "Malaria", "gejala": "Demam berulang, menggigil, keringat banyak", "obat": "Klorokuin, Artemisinin"},
    {"nama": "Infeksi Saluran Kemih", "gejala": "Nyeri saat buang air kecil, sering buang air kecil", "obat": "Antibiotik ciprofloxacin, minum air banyak"},
    {"nama": "Sakit Gigi", "gejala": "Nyeri berdenyut di gigi, bengkak gusi", "obat": "Ibuprofen, paracetamol, antibiotik bila perlu"},
    {"nama": "Diare", "gejala": "Buang air besar cair, perut mulas, dehidrasi", "obat": "Oralit, Loperamide"},
    {"nama": "Alergi", "gejala": "Gatal, ruam merah, bersin, hidung gatal", "obat": "Antihistamin, kortikosteroid ringan"},
    {"nama": "Stroke", "gejala": "Mati rasa separuh badan, bicara pelo, pusing hebat", "obat": "Antiplatelet, fisioterapi"},
    {"nama": "Kanker", "gejala": "Penurunan berat badan drastis, nyeri kronis, lemas", "obat": "Kemoterapi, radioterapi"},
]

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/predict", methods=["POST"])
def predict():
    gejala_input = request.form.get("gejala")
    hasil = None
    if gejala_input:
        gejala_tfidf = vectorizer.transform([gejala_input])
        hasil = model.predict(gejala_tfidf)[0]
    return render_template("home.html", hasil=hasil, gejala=gejala_input)

@app.route("/daftar")
def daftar_penyakit():
    return render_template("daftar_penyakit.html", data=penyakit_data)

@app.route("/profil")
def profil():
    return render_template("profil.html")

if __name__ == "__main__":
    app.run(debug=True)
