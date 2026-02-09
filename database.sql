-- =====================================================
-- DATABASE SETUP UNTUK SIMBINA LAPAS KELAS II B TANJUNGBALAI
-- Sistem Informasi Machine Learning Pembinaan Narapidana
-- Jalankan script ini di phpMyAdmin (XAMPP)
-- =====================================================

-- Buat database
CREATE DATABASE IF NOT EXISTS db_simbina;
USE db_simbina;

-- =====================================================
-- TABEL USERS (UNTUK LOGIN)
-- Password default untuk semua akun: simbina2024
-- =====================================================
DROP TABLE IF EXISTS users;
CREATE TABLE users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(50) NOT NULL UNIQUE,
    password VARCHAR(255) NOT NULL,
    nama_lengkap VARCHAR(100) NOT NULL,
    role ENUM('petugas', 'kalapas') NOT NULL DEFAULT 'petugas',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- =====================================================
-- TABEL DATA TRAINING
-- Data untuk melatih model Random Forest
-- =====================================================
DROP TABLE IF EXISTS hasil_prediksi;
DROP TABLE IF EXISTS data_testing;
DROP TABLE IF EXISTS data_training;
DROP TABLE IF EXISTS model_info;

CREATE TABLE data_training (
    id INT AUTO_INCREMENT PRIMARY KEY,
    usia INT NOT NULL,
    jenis_kelamin ENUM('L', 'P') NOT NULL,
    pendidikan ENUM('SD', 'SMP', 'SMA', 'D3', 'S1') NOT NULL,
    jenis_tindak_pidana ENUM('Kekerasan', 'Narkotika', 'Pencurian', 'Penggelapan', 'Penipuan') NOT NULL,
    lama_hukuman_bulan INT NOT NULL,
    pelanggaran_dalam_lapas INT DEFAULT 0,
    program_pembinaan VARCHAR(100) NOT NULL COMMENT 'Target/Label untuk training',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- =====================================================
-- TABEL DATA TESTING
-- Data yang akan diprediksi oleh sistem
-- =====================================================
CREATE TABLE data_testing (
    id INT AUTO_INCREMENT PRIMARY KEY,
    kode_data VARCHAR(20) NOT NULL UNIQUE,
    usia INT NOT NULL,
    jenis_kelamin ENUM('L', 'P') NOT NULL,
    pendidikan ENUM('SD', 'SMP', 'SMA', 'D3', 'S1') NOT NULL,
    jenis_tindak_pidana ENUM('Kekerasan', 'Narkotika', 'Pencurian', 'Penggelapan', 'Penipuan') NOT NULL,
    lama_hukuman_bulan INT NOT NULL,
    pelanggaran_dalam_lapas INT DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- =====================================================
-- TABEL HASIL PREDIKSI
-- Menyimpan hasil prediksi yang telah dilakukan
-- =====================================================
CREATE TABLE hasil_prediksi (
    id INT AUTO_INCREMENT PRIMARY KEY,
    id_testing INT NOT NULL,
    program_pembinaan VARCHAR(100) NOT NULL,
    akurasi_model DECIMAL(5,2) NOT NULL COMMENT 'Akurasi model saat prediksi dilakukan',
    waktu_prediksi TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (id_testing) REFERENCES data_testing(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- =====================================================
-- TABEL MODEL INFO
-- Menyimpan informasi tentang model yang sudah dilatih
-- =====================================================
CREATE TABLE model_info (
    id INT AUTO_INCREMENT PRIMARY KEY,
    nama_model VARCHAR(100) NOT NULL,
    akurasi DECIMAL(5,2) NOT NULL,
    jumlah_data_training INT NOT NULL,
    waktu_training TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    is_active BOOLEAN DEFAULT TRUE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- =====================================================
-- INSERT DEFAULT USERS (3 Akun: 2 Petugas + 1 Kalapas)
-- Password: simbina2024
-- Hash: pbkdf2:sha256:600000$simbina$...
-- =====================================================
INSERT INTO users (username, password, nama_lengkap, role) VALUES
('petugas1', 'scrypt:32768:8:1$bxeWIRQDBCRuUNqV$754263bf8bc41b04daf8c15be22e0a501d29a5b33c1b32c77b2918ad96645e84ac5f98741350d8e4696bfc692203d356f646965e4400f54b296a67e20f0485ca', 'Petugas Satu', 'petugas'),
('petugas2', 'scrypt:32768:8:1$bxeWIRQDBCRuUNqV$754263bf8bc41b04daf8c15be22e0a501d29a5b33c1b32c77b2918ad96645e84ac5f98741350d8e4696bfc692203d356f646965e4400f54b296a67e20f0485ca', 'Petugas Dua', 'petugas'),
('kalapas', 'scrypt:32768:8:1$bxeWIRQDBCRuUNqV$754263bf8bc41b04daf8c15be22e0a501d29a5b33c1b32c77b2918ad96645e84ac5f98741350d8e4696bfc692203d356f646965e4400f54b296a67e20f0485ca', 'Kepala Lapas', 'kalapas');

-- =====================================================
-- INSERT SAMPLE DATA TRAINING (OPSIONAL)
-- =====================================================
INSERT INTO data_training (usia, jenis_kelamin, pendidikan, jenis_tindak_pidana, lama_hukuman_bulan, pelanggaran_dalam_lapas, program_pembinaan) VALUES
(25, 'L', 'SMA', 'Pencurian', 24, 0, 'Keterampilan Menjahit'),
(30, 'L', 'SMP', 'Narkotika', 48, 1, 'Rehabilitasi Narkoba'),
(35, 'L', 'SD', 'Kekerasan', 60, 2, 'Konseling Perilaku'),
(28, 'P', 'S1', 'Penipuan', 18, 0, 'Keterampilan Komputer'),
(40, 'L', 'SMA', 'Penggelapan', 36, 0, 'Pembinaan Keagamaan'),
(22, 'L', 'SMP', 'Pencurian', 12, 0, 'Keterampilan Pertanian'),
(45, 'L', 'SD', 'Kekerasan', 84, 3, 'Konseling Intensif'),
(27, 'P', 'D3', 'Narkotika', 24, 0, 'Rehabilitasi Narkoba'),
(33, 'L', 'SMA', 'Penipuan', 30, 1, 'Keterampilan Komputer'),
(38, 'L', 'SMP', 'Penggelapan', 42, 0, 'Pembinaan Keagamaan'),
(29, 'L', 'S1', 'Pencurian', 18, 0, 'Keterampilan Menjahit'),
(50, 'L', 'SD', 'Narkotika', 72, 2, 'Rehabilitasi Narkoba'),
(24, 'P', 'SMA', 'Kekerasan', 36, 1, 'Konseling Perilaku'),
(31, 'L', 'D3', 'Penipuan', 24, 0, 'Keterampilan Komputer'),
(42, 'L', 'SMP', 'Penggelapan', 48, 0, 'Pembinaan Keagamaan');

-- =====================================================
-- INSERT SAMPLE DATA TESTING (OPSIONAL)
-- =====================================================
INSERT INTO data_testing (kode_data, usia, jenis_kelamin, pendidikan, jenis_tindak_pidana, lama_hukuman_bulan, pelanggaran_dalam_lapas) VALUES
('DT001', 26, 'L', 'SMA', 'Pencurian', 18, 0),
('DT002', 32, 'L', 'SMP', 'Narkotika', 36, 1),
('DT003', 28, 'P', 'S1', 'Penipuan', 24, 0);

-- =====================================================
-- Selesai! Database siap digunakan.
-- Default Login (3 akun):
-- Petugas: petugas1, petugas2 / simbina2024
-- Kalapas: kalapas / simbina2024
-- =====================================================
