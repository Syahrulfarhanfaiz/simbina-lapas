# Sistem Prediksi Program Pembinaan Narapidana

## Model Machine Learning

Aplikasi ini menggunakan 4 model Random Forest terpisah berdasarkan jenis pembinaan:

| Jenis Pembinaan | Model File | Columns File |
|-----------------|------------|--------------|
| Kepribadian | model_rf_kepribadian.joblib | columns_kepribadian.joblib |
| Kemandirian | model_rf_kemandirian.joblib | columns_kemandirian.joblib |
| Rehabilitasi Narkotika | model_rf_narkotika.joblib | columns_narkotika.joblib |
| Sosial dan Integrasi | model_rf_sosial.joblib | columns_sosial.joblib |

Semua file model sudah tersedia di folder `model/`.

Aplikasi web berbasis Flask untuk memprediksi program pembinaan narapidana menggunakan algoritma Machine Learning Random Forest.

## 📋 Persyaratan

- Python 3.8+
- XAMPP (Apache + MySQL)
- pip (Python package manager)

## 🚀 Instalasi

### 1. Download dan Ekstrak
Ekstrak folder `flask-lapas-template` ke direktori yang diinginkan.

### 2. Setup Database (XAMPP)

1. Jalankan XAMPP Control Panel
2. Start **Apache** dan **MySQL**
3. Buka **phpMyAdmin** di browser: `http://localhost/phpmyadmin`
4. Klik tab **SQL** atau **Import**
5. Copy-paste isi file `database.sql` dan jalankan

### 3. Install Dependencies Python

Buka terminal/command prompt di folder project:

```bash
# Windows
cd path\to\flask-lapas-template
pip install -r requirements.txt

# Mac/Linux
cd path/to/flask-lapas-template
pip install -r requirements.txt
```

### 4. Copy File Model

**PENTING:** Salin file model machine learning Anda ke folder `model/`:
- `model_rf_lapas.joblib` → salin ke `model/model_rf_lapas.joblib`
- `feature_columns.json` → sudah disediakan, sesuaikan jika berbeda

### 5. Jalankan Aplikasi

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Aplikasi akan berjalan di: `http://localhost:5000`

## 📁 Struktur Folder

```
flask-lapas-template/
├── app.py                 # File utama aplikasi Flask
├── requirements.txt       # Dependencies Python
├── database.sql          # Script SQL untuk setup database
├── README.md             # Dokumentasi
├── model/
│   ├── model_rf_lapas.joblib    # Model ML (copy dari file Anda)
│   └── feature_columns.json     # Kolom fitur untuk encoding
└── templates/
    ├── base.html              # Template dasar
    ├── index.html             # Dashboard
    ├── error.html             # Halaman error
    ├── narapidana/
    │   ├── list.html          # Daftar narapidana
    │   └── form.html          # Form tambah/edit
    ├── prediksi/
    │   └── index.html         # Halaman prediksi
    └── laporan/
        ├── index.html         # Daftar laporan
        └── cetak.html         # Halaman cetak

```

## 🔧 Konfigurasi Database

Jika konfigurasi MySQL Anda berbeda, edit file `app.py`:

```python
app.config['MYSQL_HOST'] = 'localhost'
app.config['MYSQL_USER'] = 'root'
app.config['MYSQL_PASSWORD'] = ''  # Password MySQL Anda
app.config['MYSQL_DB'] = 'db_lapas'
```

## 📌 Fitur Aplikasi

1. **Dashboard** - Statistik narapidana dan prediksi
2. **Data Narapidana** - CRUD data narapidana
3. **Prediksi** - Prediksi program pembinaan dengan ML
4. **Laporan** - Lihat dan cetak hasil prediksi

## 🔍 Troubleshooting

### Error: ModuleNotFoundError
```bash
pip install flask flask-mysqldb joblib numpy scikit-learn
```

### Error: MySQL Connection
- Pastikan MySQL di XAMPP sudah running
- Cek username/password MySQL
- Pastikan database `db_lapas` sudah dibuat

### Error: Model tidak ditemukan
- Pastikan file `model_rf_lapas.joblib` ada di folder `model/`
- Cek path file di `app.py`

## 📞 Catatan

- Aplikasi ini untuk keperluan akademik/skripsi
- Model ML harus sesuai dengan feature_columns yang disediakan
- Backup database secara berkala

---
Dibuat untuk Skripsi - Sistem Pendukung Keputusan Pembinaan Narapidana
