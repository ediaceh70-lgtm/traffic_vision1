# TrafficVision — Streamlit

Aplikasi klasifikasi gambar pelanggaran lalu lintas menggunakan model CNN Transfer Learning MobileNetV2.

## Empat kelas
1. Terobos lampu merah
2. Tidak memakai helm
3. Tidak memakai plat
4. Tidak memakai spion

## PENTING: letakkan model
Sebelum deploy, masukkan file model hasil training ke:

`models/model_cnn_pelanggaran_lalu_lintas.keras`

Nama file harus persis sama. File model tidak disertakan dalam paket ini karena file `.keras` asli berada di komputer/Google Drive pemilik project dan tidak tersedia sebagai lampiran di percakapan ini.

## Jalankan lokal
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy ke Streamlit Community Cloud
1. Upload seluruh isi folder ini ke repository GitHub.
2. Pastikan folder `models` berisi `model_cnn_pelanggaran_lalu_lintas.keras`.
3. Buka https://share.streamlit.io/
4. Pilih repository, branch `main`, dan Main file path `streamlit_app.py`.
5. Deploy.

## Preprocessing
Notebook training menyatakan input model adalah RGB 224x224 dalam rentang 0–255. Normalisasi MobileNetV2 berada di dalam model (`Rescaling(1/127.5, offset=-1)`). Karena itu aplikasi tidak melakukan normalisasi tambahan.

## Catatan
Skor keluaran adalah keyakinan prediksi model, bukan jaminan akurasi. Hasil perlu diperiksa manusia.
