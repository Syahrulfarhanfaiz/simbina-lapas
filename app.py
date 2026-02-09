"""
SIMBINA - Sistem Informasi Machine Learning Pembinaan Narapidana
Lapas Kelas II B Tanjungbalai
Flask + MySQL + Random Forest (Training & Prediksi dalam aplikasi)
"""

from flask import Flask, render_template, request, redirect, url_for, flash, session, Response
from flask_mysqldb import MySQL
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from functools import wraps
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import joblib
import os
import io
from datetime import datetime
import math

app = Flask(__name__)
app.secret_key = 'simbina_lapas_tanjungbalai_secret_key_2024'

# Konfigurasi MySQL - Sesuaikan dengan XAMPP Anda
app.config['MYSQL_HOST'] = 'localhost'
app.config['MYSQL_USER'] = 'root'
app.config['MYSQL_PASSWORD'] = ''  # Kosong untuk XAMPP default
app.config['MYSQL_DB'] = 'db_simbina'
app.config['MYSQL_CURSORCLASS'] = 'DictCursor'

# Konfigurasi Upload
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls'}

# Pagination
PER_PAGE = 10

# Pastikan folder ada
for folder in ['uploads', 'model']:
    if not os.path.exists(folder):
        os.makedirs(folder)

mysql = MySQL(app)


# ==================== HELPER FUNCTIONS ====================

def allowed_file(filename):
    """Cek apakah file diperbolehkan"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def get_model_path():
    return 'model/rf_model_simbina.joblib'


def get_encoders_path():
    return 'model/encoders_simbina.joblib'


def train_model():
    """Melatih model Random Forest menggunakan data training dari database."""
    try:
        cur = mysql.connection.cursor()
        cur.execute("SELECT * FROM data_training")
        data = cur.fetchall()
        cur.close()
        
        if len(data) < 5:
            return None, "Data training minimal 5 record untuk melatih model"
        
        df = pd.DataFrame(data)
        
        feature_cols = ['usia', 'jenis_kelamin', 'pendidikan', 'jenis_tindak_pidana', 
                       'lama_hukuman_bulan', 'pelanggaran_dalam_lapas']
        target_col = 'program_pembinaan'
        
        encoders = {}
        df_encoded = df.copy()
        
        categorical_cols = ['jenis_kelamin', 'pendidikan', 'jenis_tindak_pidana']
        for col in categorical_cols:
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        
        le_target = LabelEncoder()
        df_encoded[target_col] = le_target.fit_transform(df[target_col].astype(str))
        encoders['target'] = le_target
        
        X = df_encoded[feature_cols].values
        y = df_encoded[target_col].values
        
        if len(data) >= 10:
            try:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42, stratify=y
                )
            except ValueError:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42
                )
        else:
            X_train, X_test, y_train, y_test = X, X, y, y
        
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=42
        )
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred) * 100
        
        joblib.dump(model, get_model_path())
        joblib.dump(encoders, get_encoders_path())
        
        cur = mysql.connection.cursor()
        cur.execute("UPDATE model_info SET is_active = FALSE")
        cur.execute("""
            INSERT INTO model_info (nama_model, akurasi, jumlah_data_training, is_active)
            VALUES (%s, %s, %s, TRUE)
        """, ('Random Forest', accuracy, len(data)))
        mysql.connection.commit()
        cur.close()
        
        return accuracy, None
        
    except Exception as e:
        return None, str(e)


def load_model():
    """Load model dan encoders yang sudah dilatih"""
    model_path = get_model_path()
    encoders_path = get_encoders_path()
    
    if os.path.exists(model_path) and os.path.exists(encoders_path):
        model = joblib.load(model_path)
        encoders = joblib.load(encoders_path)
        return model, encoders
    return None, None


def predict_single(data, model, encoders):
    """Prediksi untuk satu data"""
    try:
        input_data = {
            'usia': int(data['usia']),
            'jenis_kelamin': encoders['jenis_kelamin'].transform([str(data['jenis_kelamin'])])[0],
            'pendidikan': encoders['pendidikan'].transform([str(data['pendidikan'])])[0],
            'jenis_tindak_pidana': encoders['jenis_tindak_pidana'].transform([str(data['jenis_tindak_pidana'])])[0],
            'lama_hukuman_bulan': int(data['lama_hukuman_bulan']),
            'pelanggaran_dalam_lapas': int(data['pelanggaran_dalam_lapas'])
        }
        
        X = np.array([[
            input_data['usia'],
            input_data['jenis_kelamin'],
            input_data['pendidikan'],
            input_data['jenis_tindak_pidana'],
            input_data['lama_hukuman_bulan'],
            input_data['pelanggaran_dalam_lapas']
        ]])
        
        pred = model.predict(X)
        result = encoders['target'].inverse_transform(pred)[0]
        
        return result
    except Exception as e:
        print(f"Prediction error: {e}")
        return None


# ==================== DECORATORS ====================

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Silakan login terlebih dahulu!', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function


def role_required(*roles):
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if 'user_id' not in session:
                flash('Silakan login terlebih dahulu!', 'warning')
                return redirect(url_for('login'))
            if session.get('role') not in roles:
                flash('Anda tidak memiliki akses ke halaman ini!', 'danger')
                return redirect(url_for('dashboard'))
            return f(*args, **kwargs)
        return decorated_function
    return decorator


# ==================== AUTH ROUTES ====================

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        username = request.form.get('username', '').strip()[:50]
        password = request.form.get('password', '')[:100]
        
        if not username or not password:
            flash('Username dan password harus diisi!', 'danger')
            return render_template('auth/login.html')
        
        cur = mysql.connection.cursor()
        cur.execute("SELECT * FROM users WHERE username = %s", (username,))
        user = cur.fetchone()
        cur.close()
        
        if user and check_password_hash(user['password'], password):
            session['user_id'] = user['id']
            session['username'] = user['username']
            session['nama_lengkap'] = user['nama_lengkap']
            session['role'] = user['role']
            
            flash(f'Selamat datang, {user["nama_lengkap"]}!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Username atau password salah!', 'danger')
    
    return render_template('auth/login.html')


@app.route('/logout')
def logout():
    session.clear()
    flash('Anda telah keluar dari sistem.', 'info')
    return redirect(url_for('login'))


# ==================== DASHBOARD ====================

@app.route('/')
@app.route('/dashboard')
@login_required
def dashboard():
    cur = mysql.connection.cursor()
    
    cur.execute("SELECT COUNT(*) as total FROM data_training")
    total_training = cur.fetchone()['total']
    
    cur.execute("SELECT COUNT(*) as total FROM data_testing")
    total_testing = cur.fetchone()['total']
    
    cur.execute("SELECT COUNT(*) as total FROM hasil_prediksi")
    total_prediksi = cur.fetchone()['total']
    
    cur.execute("SELECT * FROM model_info WHERE is_active = TRUE ORDER BY waktu_training DESC LIMIT 1")
    model_info = cur.fetchone()
    
    cur.execute("""
        SELECT program_pembinaan, COUNT(*) as jumlah 
        FROM data_training 
        GROUP BY program_pembinaan
        ORDER BY jumlah DESC
    """)
    stats_program_training = cur.fetchall()
    
    cur.execute("""
        SELECT jenis_tindak_pidana, COUNT(*) as jumlah 
        FROM data_training 
        GROUP BY jenis_tindak_pidana
    """)
    stats_pidana = cur.fetchall()
    
    cur.execute("""
        SELECT program_pembinaan, COUNT(*) as jumlah 
        FROM hasil_prediksi 
        GROUP BY program_pembinaan
        ORDER BY jumlah DESC
        LIMIT 10
    """)
    stats_prediksi = cur.fetchall()
    
    cur.close()
    
    return render_template('dashboard.html',
                         total_training=total_training,
                         total_testing=total_testing,
                         total_prediksi=total_prediksi,
                         model_info=model_info,
                         stats_program_training=stats_program_training,
                         stats_pidana=stats_pidana,
                         stats_prediksi=stats_prediksi)


# ==================== DATA TRAINING ====================

@app.route('/data_training')
@login_required
@role_required('petugas')
def data_training():
    cur = mysql.connection.cursor()
    
    search = request.args.get('search', '').strip()[:100]
    jenis_pidana = request.args.get('jenis_pidana', '')
    program = request.args.get('program', '')
    tanggal_mulai = request.args.get('tanggal_mulai', '')
    tanggal_akhir = request.args.get('tanggal_akhir', '')
    page = request.args.get('page', 1, type=int)
    
    # Count total
    count_query = "SELECT COUNT(*) as total FROM data_training WHERE 1=1"
    count_params = []
    
    if search:
        count_query += " AND (CAST(usia AS CHAR) LIKE %s OR program_pembinaan LIKE %s)"
        count_params.extend([f'%{search}%', f'%{search}%'])
    if jenis_pidana:
        count_query += " AND jenis_tindak_pidana = %s"
        count_params.append(jenis_pidana)
    if program:
        count_query += " AND program_pembinaan LIKE %s"
        count_params.append(f'%{program}%')
    if tanggal_mulai:
        count_query += " AND DATE(created_at) >= %s"
        count_params.append(tanggal_mulai)
    if tanggal_akhir:
        count_query += " AND DATE(created_at) <= %s"
        count_params.append(tanggal_akhir)
    
    cur.execute(count_query, count_params)
    total_data = cur.fetchone()['total']
    total_pages = math.ceil(total_data / PER_PAGE) if total_data > 0 else 1
    page = max(1, min(page, total_pages))
    offset = (page - 1) * PER_PAGE
    
    # Get data with pagination
    query = "SELECT * FROM data_training WHERE 1=1"
    params = []
    
    if search:
        query += " AND (CAST(usia AS CHAR) LIKE %s OR program_pembinaan LIKE %s)"
        params.extend([f'%{search}%', f'%{search}%'])
    if jenis_pidana:
        query += " AND jenis_tindak_pidana = %s"
        params.append(jenis_pidana)
    if program:
        query += " AND program_pembinaan LIKE %s"
        params.append(f'%{program}%')
    if tanggal_mulai:
        query += " AND DATE(created_at) >= %s"
        params.append(tanggal_mulai)
    if tanggal_akhir:
        query += " AND DATE(created_at) <= %s"
        params.append(tanggal_akhir)
    
    query += f" ORDER BY created_at DESC LIMIT {PER_PAGE} OFFSET {offset}"
    cur.execute(query, params)
    data = cur.fetchall()
    
    cur.execute("SELECT DISTINCT program_pembinaan FROM data_training ORDER BY program_pembinaan")
    programs = cur.fetchall()
    
    cur.execute("SELECT * FROM model_info WHERE is_active = TRUE LIMIT 1")
    model_info = cur.fetchone()
    
    cur.close()
    
    return render_template('data_training/list.html', 
                         data=data,
                         search=search,
                         jenis_pidana=jenis_pidana,
                         program=program,
                         programs=programs,
                         model_info=model_info,
                         page=page,
                         total_pages=total_pages,
                         total_data=total_data,
                         offset=offset,
                         tanggal_mulai=tanggal_mulai,
                         tanggal_akhir=tanggal_akhir)


@app.route('/data-training/tambah', methods=['GET', 'POST'])
@login_required
@role_required('petugas')
def tambah_training():
    if request.method == 'POST':
        try:
            usia = int(request.form['usia'])
            jenis_kelamin = request.form['jenis_kelamin']
            pendidikan = request.form['pendidikan']
            jenis_tindak_pidana = request.form['jenis_tindak_pidana']
            lama_hukuman_bulan = int(request.form['lama_hukuman_bulan'])
            pelanggaran_dalam_lapas = int(request.form['pelanggaran_dalam_lapas'])
            program_pembinaan = request.form['program_pembinaan'].strip()[:100]
            
            if not program_pembinaan:
                flash('Program pembinaan harus diisi!', 'danger')
                return render_template('data_training/form.html', mode='tambah')
            
            cur = mysql.connection.cursor()
            cur.execute("""
                INSERT INTO data_training 
                (usia, jenis_kelamin, pendidikan, jenis_tindak_pidana, 
                 lama_hukuman_bulan, pelanggaran_dalam_lapas, program_pembinaan) 
                VALUES (%s, %s, %s, %s, %s, %s, %s)
            """, (usia, jenis_kelamin, pendidikan, jenis_tindak_pidana,
                  lama_hukuman_bulan, pelanggaran_dalam_lapas, program_pembinaan))
            mysql.connection.commit()
            cur.close()
            
            flash('Data training berhasil ditambahkan!', 'success')
            return redirect(url_for('data_training'))
        except Exception as e:
            flash(f'Error: {str(e)}', 'danger')
    
    return render_template('data_training/form.html', mode='tambah')


@app.route('/data-training/edit/<int:id>', methods=['GET', 'POST'])
@login_required
@role_required('petugas')
def edit_training(id):
    cur = mysql.connection.cursor()
    
    if request.method == 'POST':
        try:
            usia = int(request.form['usia'])
            jenis_kelamin = request.form['jenis_kelamin']
            pendidikan = request.form['pendidikan']
            jenis_tindak_pidana = request.form['jenis_tindak_pidana']
            lama_hukuman_bulan = int(request.form['lama_hukuman_bulan'])
            pelanggaran_dalam_lapas = int(request.form['pelanggaran_dalam_lapas'])
            program_pembinaan = request.form['program_pembinaan'].strip()[:100]
            
            cur.execute("""
                UPDATE data_training SET 
                usia=%s, jenis_kelamin=%s, pendidikan=%s, jenis_tindak_pidana=%s,
                lama_hukuman_bulan=%s, pelanggaran_dalam_lapas=%s, program_pembinaan=%s
                WHERE id=%s
            """, (usia, jenis_kelamin, pendidikan, jenis_tindak_pidana,
                  lama_hukuman_bulan, pelanggaran_dalam_lapas, program_pembinaan, id))
            mysql.connection.commit()
            cur.close()
            
            flash('Data training berhasil diperbarui!', 'success')
            return redirect(url_for('data_training'))
        except Exception as e:
            flash(f'Error: {str(e)}', 'danger')
    
    cur.execute("SELECT * FROM data_training WHERE id = %s", (id,))
    data = cur.fetchone()
    cur.close()
    
    if not data:
        flash('Data tidak ditemukan!', 'danger')
        return redirect(url_for('data_training'))
    
    return render_template('data_training/form.html', mode='edit', data=data)


@app.route('/data-training/hapus/<int:id>')
@login_required
@role_required('petugas')
def hapus_training(id):
    cur = mysql.connection.cursor()
    cur.execute("DELETE FROM data_training WHERE id = %s", (id,))
    mysql.connection.commit()
    cur.close()
    
    flash('Data training berhasil dihapus!', 'success')
    return redirect(url_for('data_training'))


@app.route('/data-training/hapus-semua', methods=['POST'])
@login_required
@role_required('petugas')
def hapus_semua_training():
    """Hapus semua data training"""
    cur = mysql.connection.cursor()
    cur.execute("DELETE FROM data_training")
    cur.execute("UPDATE model_info SET is_active = FALSE")  # Nonaktifkan model
    mysql.connection.commit()
    cur.close()
    
    # Hapus file model jika ada
    import os
    model_path = get_model_path()
    encoders_path = get_encoders_path()
    if os.path.exists(model_path):
        os.remove(model_path)
    if os.path.exists(encoders_path):
        os.remove(encoders_path)
    
    flash('Semua data training berhasil dihapus! Model perlu dilatih ulang.', 'success')
    return redirect(url_for('data_training'))


@app.route('/data-training/upload', methods=['GET', 'POST'])
@login_required
@role_required('petugas')
def upload_training():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('Tidak ada file yang dipilih!', 'danger')
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            flash('Tidak ada file yang dipilih!', 'danger')
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            try:
                if filename.endswith('.csv'):
                    df = pd.read_csv(filepath)
                else:
                    df = pd.read_excel(filepath)
                
                required_cols = ['usia', 'jenis_kelamin', 'pendidikan', 
                               'jenis_tindak_pidana', 'lama_hukuman_bulan', 
                               'pelanggaran_dalam_lapas', 'program_pembinaan']
                
                missing_cols = [col for col in required_cols if col not in df.columns]
                if missing_cols:
                    flash(f'Kolom tidak ditemukan: {", ".join(missing_cols)}', 'danger')
                    os.remove(filepath)
                    return redirect(request.url)
                
                cur = mysql.connection.cursor()
                count = 0
                for _, row in df.iterrows():
                    cur.execute("""
                        INSERT INTO data_training 
                        (usia, jenis_kelamin, pendidikan, jenis_tindak_pidana, 
                         lama_hukuman_bulan, pelanggaran_dalam_lapas, program_pembinaan) 
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """, (int(row['usia']), str(row['jenis_kelamin']), str(row['pendidikan']),
                          str(row['jenis_tindak_pidana']), int(row['lama_hukuman_bulan']),
                          int(row['pelanggaran_dalam_lapas']), str(row['program_pembinaan'])))
                    count += 1
                
                mysql.connection.commit()
                cur.close()
                os.remove(filepath)
                
                flash(f'Berhasil mengimpor {count} data training!', 'success')
                return redirect(url_for('data_training'))
                
            except Exception as e:
                flash(f'Error saat memproses file: {str(e)}', 'danger')
                if os.path.exists(filepath):
                    os.remove(filepath)
                return redirect(request.url)
        else:
            flash('Format file tidak didukung! Gunakan CSV atau Excel.', 'danger')
            return redirect(request.url)
    
    return render_template('data_training/upload.html')


@app.route('/data-training/train-model', methods=['POST'])
@login_required
@role_required('petugas')
def train_model_route():
    accuracy, error = train_model()
    
    if error:
        flash(f'Gagal melatih model: {error}', 'danger')
    else:
        flash(f'Model berhasil dilatih! Akurasi: {accuracy:.2f}%', 'success')
    
    return redirect(url_for('data_training'))


# ==================== DATA TESTING ====================

@app.route('/data-testing')
@login_required
@role_required('petugas')
def data_testing():
    cur = mysql.connection.cursor()
    
    search = request.args.get('search', '').strip()[:100]
    jenis_pidana = request.args.get('jenis_pidana', '')
    tanggal_mulai = request.args.get('tanggal_mulai', '')
    tanggal_akhir = request.args.get('tanggal_akhir', '')
    page = request.args.get('page', 1, type=int)
    
    # Count total
    count_query = "SELECT COUNT(*) as total FROM data_testing WHERE 1=1"
    count_params = []
    
    if search:
        count_query += " AND (kode_data LIKE %s OR CAST(usia AS CHAR) LIKE %s)"
        count_params.extend([f'%{search}%', f'%{search}%'])
    if jenis_pidana:
        count_query += " AND jenis_tindak_pidana = %s"
        count_params.append(jenis_pidana)
    if tanggal_mulai:
        count_query += " AND DATE(created_at) >= %s"
        count_params.append(tanggal_mulai)
    if tanggal_akhir:
        count_query += " AND DATE(created_at) <= %s"
        count_params.append(tanggal_akhir)
    
    cur.execute(count_query, count_params)
    total_data = cur.fetchone()['total']
    total_pages = math.ceil(total_data / PER_PAGE) if total_data > 0 else 1
    page = max(1, min(page, total_pages))
    offset = (page - 1) * PER_PAGE
    
    # Get data with pagination
    query = """
        SELECT dt.*, 
               CASE WHEN hp.id IS NOT NULL THEN 1 ELSE 0 END as sudah_prediksi
        FROM data_testing dt
        LEFT JOIN hasil_prediksi hp ON dt.id = hp.id_testing
        WHERE 1=1
    """
    params = []
    
    if search:
        query += " AND (dt.kode_data LIKE %s OR CAST(dt.usia AS CHAR) LIKE %s)"
        params.extend([f'%{search}%', f'%{search}%'])
    if jenis_pidana:
        query += " AND dt.jenis_tindak_pidana = %s"
        params.append(jenis_pidana)
    if tanggal_mulai:
        query += " AND DATE(dt.created_at) >= %s"
        params.append(tanggal_mulai)
    if tanggal_akhir:
        query += " AND DATE(dt.created_at) <= %s"
        params.append(tanggal_akhir)
    
    query += f" ORDER BY dt.created_at DESC LIMIT {PER_PAGE} OFFSET {offset}"
    cur.execute(query, params)
    data = cur.fetchall()
    
    # Stats
    cur.execute("SELECT COUNT(*) as total FROM data_testing")
    total_all = cur.fetchone()['total']
    
    cur.execute("""
        SELECT COUNT(DISTINCT dt.id) as total 
        FROM data_testing dt 
        JOIN hasil_prediksi hp ON dt.id = hp.id_testing
    """)
    sudah_prediksi = cur.fetchone()['total']
    belum_prediksi = total_all - sudah_prediksi
    
    cur.close()
    
    return render_template('data_testing/list.html',
                         data=data,
                         search=search,
                         jenis_pidana=jenis_pidana,
                         page=page,
                         total_pages=total_pages,
                         total_data=total_data,
                         offset=offset,
                         sudah_prediksi=sudah_prediksi,
                         belum_prediksi=belum_prediksi,
                         tanggal_mulai=tanggal_mulai,
                         tanggal_akhir=tanggal_akhir)


@app.route('/data-testing/tambah', methods=['GET', 'POST'])
@login_required
@role_required('petugas')
def tambah_testing():
    if request.method == 'POST':
        try:
            kode_data = request.form['kode_data'].strip()[:20]
            usia = int(request.form['usia'])
            jenis_kelamin = request.form['jenis_kelamin']
            pendidikan = request.form['pendidikan']
            jenis_tindak_pidana = request.form['jenis_tindak_pidana']
            lama_hukuman_bulan = int(request.form['lama_hukuman_bulan'])
            pelanggaran_dalam_lapas = int(request.form['pelanggaran_dalam_lapas'])
            
            if not kode_data:
                flash('Kode data harus diisi!', 'danger')
                return render_template('data_testing/form.html', mode='tambah')
            
            cur = mysql.connection.cursor()
            cur.execute("SELECT id FROM data_testing WHERE kode_data = %s", (kode_data,))
            if cur.fetchone():
                flash('Kode data sudah ada!', 'danger')
                cur.close()
                return render_template('data_testing/form.html', mode='tambah')
            
            cur.execute("""
                INSERT INTO data_testing 
                (kode_data, usia, jenis_kelamin, pendidikan, jenis_tindak_pidana, 
                 lama_hukuman_bulan, pelanggaran_dalam_lapas) 
                VALUES (%s, %s, %s, %s, %s, %s, %s)
            """, (kode_data, usia, jenis_kelamin, pendidikan, jenis_tindak_pidana,
                  lama_hukuman_bulan, pelanggaran_dalam_lapas))
            mysql.connection.commit()
            cur.close()
            
            flash('Data testing berhasil ditambahkan!', 'success')
            return redirect(url_for('data_testing'))
        except Exception as e:
            flash(f'Error: {str(e)}', 'danger')
    
    return render_template('data_testing/form.html', mode='tambah')


@app.route('/data-testing/edit/<int:id>', methods=['GET', 'POST'])
@login_required
@role_required('petugas')
def edit_testing(id):
    cur = mysql.connection.cursor()
    
    if request.method == 'POST':
        try:
            kode_data = request.form['kode_data'].strip()[:20]
            usia = int(request.form['usia'])
            jenis_kelamin = request.form['jenis_kelamin']
            pendidikan = request.form['pendidikan']
            jenis_tindak_pidana = request.form['jenis_tindak_pidana']
            lama_hukuman_bulan = int(request.form['lama_hukuman_bulan'])
            pelanggaran_dalam_lapas = int(request.form['pelanggaran_dalam_lapas'])
            
            cur.execute("SELECT id FROM data_testing WHERE kode_data = %s AND id != %s", (kode_data, id))
            if cur.fetchone():
                flash('Kode data sudah ada!', 'danger')
                return redirect(url_for('edit_testing', id=id))
            
            cur.execute("""
                UPDATE data_testing SET 
                kode_data=%s, usia=%s, jenis_kelamin=%s, pendidikan=%s,
                jenis_tindak_pidana=%s, lama_hukuman_bulan=%s, pelanggaran_dalam_lapas=%s
                WHERE id=%s
            """, (kode_data, usia, jenis_kelamin, pendidikan, jenis_tindak_pidana,
                  lama_hukuman_bulan, pelanggaran_dalam_lapas, id))
            mysql.connection.commit()
            cur.close()
            
            flash('Data testing berhasil diperbarui!', 'success')
            return redirect(url_for('data_testing'))
        except Exception as e:
            flash(f'Error: {str(e)}', 'danger')
    
    cur.execute("SELECT * FROM data_testing WHERE id = %s", (id,))
    data = cur.fetchone()
    cur.close()
    
    if not data:
        flash('Data tidak ditemukan!', 'danger')
        return redirect(url_for('data_testing'))
    
    return render_template('data_testing/form.html', mode='edit', data=data)


@app.route('/data-testing/hapus/<int:id>')
@login_required
@role_required('petugas')
def hapus_testing(id):
    cur = mysql.connection.cursor()
    cur.execute("DELETE FROM data_testing WHERE id = %s", (id,))
    mysql.connection.commit()
    cur.close()
    
    flash('Data testing berhasil dihapus!', 'success')
    return redirect(url_for('data_testing'))


@app.route('/data-testing/upload', methods=['GET', 'POST'])
@login_required
@role_required('petugas')
def upload_testing():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('Tidak ada file yang dipilih!', 'danger')
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            flash('Tidak ada file yang dipilih!', 'danger')
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            try:
                if filename.endswith('.csv'):
                    df = pd.read_csv(filepath)
                else:
                    df = pd.read_excel(filepath)
                
                required_cols = ['kode_data', 'usia', 'jenis_kelamin', 'pendidikan', 
                               'jenis_tindak_pidana', 'lama_hukuman_bulan', 
                               'pelanggaran_dalam_lapas']
                
                missing_cols = [col for col in required_cols if col not in df.columns]
                if missing_cols:
                    flash(f'Kolom tidak ditemukan: {", ".join(missing_cols)}', 'danger')
                    os.remove(filepath)
                    return redirect(request.url)
                
                cur = mysql.connection.cursor()
                count = 0
                skipped = 0
                for _, row in df.iterrows():
                    kode = str(row['kode_data']).strip()[:20]
                    cur.execute("SELECT id FROM data_testing WHERE kode_data = %s", (kode,))
                    if cur.fetchone():
                        skipped += 1
                        continue
                    
                    cur.execute("""
                        INSERT INTO data_testing 
                        (kode_data, usia, jenis_kelamin, pendidikan, jenis_tindak_pidana, 
                         lama_hukuman_bulan, pelanggaran_dalam_lapas) 
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """, (kode, int(row['usia']), str(row['jenis_kelamin']),
                          str(row['pendidikan']), str(row['jenis_tindak_pidana']),
                          int(row['lama_hukuman_bulan']), int(row['pelanggaran_dalam_lapas'])))
                    count += 1
                
                mysql.connection.commit()
                cur.close()
                os.remove(filepath)
                
                msg = f'Berhasil mengimpor {count} data testing!'
                if skipped > 0:
                    msg += f' ({skipped} data dilewati karena kode sudah ada)'
                flash(msg, 'success')
                return redirect(url_for('data_testing'))
                
            except Exception as e:
                flash(f'Error saat memproses file: {str(e)}', 'danger')
                if os.path.exists(filepath):
                    os.remove(filepath)
                return redirect(request.url)
        else:
            flash('Format file tidak didukung! Gunakan CSV atau Excel.', 'danger')
            return redirect(request.url)
    
    return render_template('data_testing/upload.html')


# ==================== PREDIKSI ====================

@app.route('/prediksi')
@login_required
@role_required('petugas')
def prediksi():
    cur = mysql.connection.cursor()
    
    cur.execute("""
        SELECT dt.* FROM data_testing dt
        LEFT JOIN hasil_prediksi hp ON dt.id = hp.id_testing
        WHERE hp.id IS NULL
        ORDER BY dt.created_at DESC
    """)
    data_belum_prediksi = cur.fetchall()
    
    cur.execute("SELECT * FROM model_info WHERE is_active = TRUE LIMIT 1")
    model_info = cur.fetchone()
    
    cur.close()
    
    return render_template('prediksi/index.html',
                         data_belum_prediksi=data_belum_prediksi,
                         model_info=model_info)


@app.route('/prediksi/proses', methods=['POST'])
@login_required
@role_required('petugas')
def proses_prediksi():
    selected_ids = request.form.getlist('selected_data')
    
    if not selected_ids:
        flash('Pilih minimal satu data untuk diprediksi!', 'warning')
        return redirect(url_for('prediksi'))
    
    model, encoders = load_model()
    if model is None:
        flash('Model belum dilatih! Silakan latih model terlebih dahulu.', 'danger')
        return redirect(url_for('prediksi'))
    
    cur = mysql.connection.cursor()
    cur.execute("SELECT akurasi FROM model_info WHERE is_active = TRUE LIMIT 1")
    model_info = cur.fetchone()
    akurasi = model_info['akurasi'] if model_info else 0
    
    results = []
    for id_testing in selected_ids:
        cur.execute("SELECT * FROM data_testing WHERE id = %s", (id_testing,))
        data = cur.fetchone()
        
        if data:
            prediction = predict_single(data, model, encoders)
            if prediction:
                cur.execute("""
                    INSERT INTO hasil_prediksi (id_testing, program_pembinaan, akurasi_model)
                    VALUES (%s, %s, %s)
                """, (id_testing, prediction, akurasi))
                results.append({
                    'kode': data['kode_data'],
                    'prediksi': prediction
                })
    
    mysql.connection.commit()
    cur.close()
    
    if results:
        flash(f'Berhasil memprediksi {len(results)} data!', 'success')
    else:
        flash('Gagal melakukan prediksi!', 'danger')
    
    return redirect(url_for('hasil_prediksi_page'))


@app.route('/prediksi/hasil')
@login_required
@role_required('petugas')
def hasil_prediksi_page():
    cur = mysql.connection.cursor()
    
    cur.execute("""
        SELECT hp.*, dt.kode_data, dt.usia, dt.jenis_kelamin, dt.pendidikan,
               dt.jenis_tindak_pidana, dt.lama_hukuman_bulan, dt.pelanggaran_dalam_lapas
        FROM hasil_prediksi hp
        JOIN data_testing dt ON hp.id_testing = dt.id
        ORDER BY hp.waktu_prediksi DESC
        LIMIT 20
    """)
    hasil = cur.fetchall()
    
    cur.execute("""
        SELECT program_pembinaan, COUNT(*) as jumlah
        FROM hasil_prediksi
        GROUP BY program_pembinaan
        ORDER BY jumlah DESC
    """)
    stats = cur.fetchall()
    
    cur.close()
    
    return render_template('prediksi/hasil.html', hasil=hasil, stats=stats)


# ==================== LAPORAN ====================

@app.route('/laporan')
@login_required
def laporan():
    cur = mysql.connection.cursor()
    
    search = request.args.get('search', '').strip()[:100]
    program = request.args.get('program', '')
    jenis_pidana = request.args.get('jenis_pidana', '')
    page = request.args.get('page', 1, type=int)
    
    # Count total
    count_query = """
        SELECT COUNT(*) as total
        FROM hasil_prediksi hp
        JOIN data_testing dt ON hp.id_testing = dt.id
        WHERE 1=1
    """
    count_params = []
    
    if search:
        count_query += " AND (dt.kode_data LIKE %s OR hp.program_pembinaan LIKE %s)"
        count_params.extend([f'%{search}%', f'%{search}%'])
    if program:
        count_query += " AND hp.program_pembinaan LIKE %s"
        count_params.append(f'%{program}%')
    if jenis_pidana:
        count_query += " AND dt.jenis_tindak_pidana = %s"
        count_params.append(jenis_pidana)
    
    cur.execute(count_query, count_params)
    total_data = cur.fetchone()['total']
    total_pages = math.ceil(total_data / PER_PAGE) if total_data > 0 else 1
    page = max(1, min(page, total_pages))
    offset = (page - 1) * PER_PAGE
    
    # Get data
    query = """
        SELECT hp.*, dt.kode_data, dt.usia, dt.jenis_kelamin, dt.pendidikan,
               dt.jenis_tindak_pidana, dt.lama_hukuman_bulan, dt.pelanggaran_dalam_lapas
        FROM hasil_prediksi hp
        JOIN data_testing dt ON hp.id_testing = dt.id
        WHERE 1=1
    """
    params = []
    
    if search:
        query += " AND (dt.kode_data LIKE %s OR hp.program_pembinaan LIKE %s)"
        params.extend([f'%{search}%', f'%{search}%'])
    if program:
        query += " AND hp.program_pembinaan LIKE %s"
        params.append(f'%{program}%')
    if jenis_pidana:
        query += " AND dt.jenis_tindak_pidana = %s"
        params.append(jenis_pidana)
    
    query += f" ORDER BY hp.waktu_prediksi DESC LIMIT {PER_PAGE} OFFSET {offset}"
    cur.execute(query, params)
    data = cur.fetchall()
    
    cur.execute("SELECT DISTINCT program_pembinaan FROM hasil_prediksi ORDER BY program_pembinaan")
    programs = cur.fetchall()
    
    cur.close()
    
    return render_template('laporan/index.html',
                         data=data,
                         search=search,
                         program=program,
                         jenis_pidana=jenis_pidana,
                         programs=programs,
                         page=page,
                         total_pages=total_pages,
                         total_data=total_data,
                         offset=offset)


@app.route('/laporan/hapus/<int:id>')
@login_required
@role_required('petugas')
def hapus_laporan(id):
    cur = mysql.connection.cursor()
    cur.execute("DELETE FROM hasil_prediksi WHERE id = %s", (id,))
    mysql.connection.commit()
    cur.close()
    
    flash('Laporan berhasil dihapus!', 'success')
    return redirect(url_for('laporan'))


@app.route('/laporan/cetak')
@login_required
def cetak_laporan():
    cur = mysql.connection.cursor()
    cur.execute("""
        SELECT hp.*, dt.kode_data, dt.usia, dt.jenis_kelamin, dt.pendidikan,
               dt.jenis_tindak_pidana, dt.lama_hukuman_bulan, dt.pelanggaran_dalam_lapas
        FROM hasil_prediksi hp
        JOIN data_testing dt ON hp.id_testing = dt.id
        ORDER BY hp.waktu_prediksi DESC
    """)
    data = cur.fetchall()
    cur.close()
    
    tanggal_cetak = datetime.now().strftime('%d %B %Y')
    
    return render_template('laporan/cetak.html', data=data, tanggal_cetak=tanggal_cetak)


@app.route('/laporan/export/<format>')
@login_required
def export_laporan(format):
    cur = mysql.connection.cursor()
    cur.execute("""
        SELECT hp.waktu_prediksi, dt.kode_data, dt.usia, dt.jenis_kelamin, dt.pendidikan,
               dt.jenis_tindak_pidana, dt.lama_hukuman_bulan, dt.pelanggaran_dalam_lapas,
               hp.program_pembinaan, hp.akurasi_model
        FROM hasil_prediksi hp
        JOIN data_testing dt ON hp.id_testing = dt.id
        ORDER BY hp.waktu_prediksi DESC
    """)
    data = cur.fetchall()
    cur.close()
    
    df = pd.DataFrame(data)
    df.columns = ['Waktu Prediksi', 'Kode Data', 'Usia', 'Jenis Kelamin', 'Pendidikan',
                  'Jenis Tindak Pidana', 'Lama Hukuman (bulan)', 'Pelanggaran Dalam Lapas',
                  'Program Pembinaan', 'Akurasi Model (%)']
    
    if format == 'csv':
        output = io.StringIO()
        df.to_csv(output, index=False)
        output.seek(0)
        
        return Response(
            output.getvalue(),
            mimetype='text/csv',
            headers={'Content-Disposition': 'attachment;filename=laporan_prediksi.csv'}
        )
    
    elif format == 'excel':
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name='Hasil Prediksi')
        output.seek(0)
        
        return Response(
            output.getvalue(),
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            headers={'Content-Disposition': 'attachment;filename=laporan_prediksi.xlsx'}
        )
    



# ==================== KELOLA AKUN ====================

@app.route('/kelola_akun', methods=['GET', 'POST'])
@login_required
def kelola_akun():
    cur = mysql.connection.cursor()
    
    if request.method == 'POST':
        nama_lengkap = request.form.get('nama_lengkap', '').strip()[:100]
        username = request.form.get('username', '').strip()[:50]
        password_lama = request.form.get('password_lama', '')
        password_baru = request.form.get('password_baru', '')
        
        # Get current user
        cur.execute("SELECT * FROM users WHERE id = %s", (session['user_id'],))
        user = cur.fetchone()
        
        if not user:
            flash('User tidak ditemukan!', 'danger')
            return redirect(url_for('kelola_akun'))
        
        # Update nama dan username
        if nama_lengkap and username:
            # Cek username unik
            cur.execute("SELECT id FROM users WHERE username = %s AND id != %s", 
                       (username, session['user_id']))
            if cur.fetchone():
                flash('Username sudah digunakan!', 'danger')
                return redirect(url_for('kelola_akun'))
            
            cur.execute("UPDATE users SET nama_lengkap = %s, username = %s WHERE id = %s",
                       (nama_lengkap, username, session['user_id']))
            session['nama_lengkap'] = nama_lengkap
            session['username'] = username
        
        # Update password jika diisi
        if password_lama and password_baru:
            if not check_password_hash(user['password'], password_lama):
                flash('Password lama salah!', 'danger')
                return redirect(url_for('kelola_akun'))
            
            if len(password_baru) < 6:
                flash('Password baru minimal 6 karakter!', 'danger')
                return redirect(url_for('kelola_akun'))
            
            hashed = generate_password_hash(password_baru)
            cur.execute("UPDATE users SET password = %s WHERE id = %s",
                       (hashed, session['user_id']))
        
        mysql.connection.commit()
        flash('Profil berhasil diperbarui!', 'success')
    
    cur.execute("SELECT * FROM users WHERE id = %s", (session['user_id'],))
    user = cur.fetchone()
    cur.close()
    
    return render_template('kelola_akun/profil.html', user=user)


# ==================== ERROR HANDLERS ====================

@app.errorhandler(404)
def not_found(e):
    return render_template('error.html', error='Halaman tidak ditemukan'), 404


@app.errorhandler(500)
def server_error(e):
    return render_template('error.html', error='Terjadi kesalahan server'), 500


# ==================== RUN APP ====================

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
