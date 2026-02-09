"""
Script untuk generate password hash untuk database
Jalankan: python setup_password.py
"""

from werkzeug.security import generate_password_hash

# Password default
password = 'simbina2024'

# Generate hash
hashed = generate_password_hash(password)

print("=" * 60)
print("SIMBINA - Password Hash Generator")
print("=" * 60)
print(f"\nPassword: {password}")
print(f"\nHash: {hashed}")
print("\n" + "=" * 60)
print("\nGunakan hash di atas untuk UPDATE database:")
print("""
UPDATE users SET password = '{}' WHERE username IN ('petugas1', 'petugas2', 'kalapas');
""".format(hashed))
print("=" * 60)
