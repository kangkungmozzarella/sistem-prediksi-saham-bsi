from flask import Flask, redirect, request, render_template, url_for, session, flash, jsonify, send_from_directory
import numpy as np
import pandas as pd
import json
import pickle
import os
from functools import wraps
from datetime import datetime
import warnings
import torch
import yfinance as yf

# Mengabaikan warning agar output lebih bersih
warnings.filterwarnings('ignore')

# =============================================
# INISIALISASI FLASK
# =============================================
app = Flask(__name__)
app.secret_key = "bris-lstm-prophet-secret-key-2025"  # Untuk session management


# =============================================
# DECORATOR UNTUK LOGIN
# =============================================
def login_required(f):
    """Decorator untuk memastikan user sudah login sebelum mengakses halaman tertentu"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'username' not in session:
            flash('Silakan login untuk mengakses halaman ini', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function


# =============================================
# HELPER FUNCTIONS - LOAD DATA DARI NOTEBOOK
# =============================================

def load_dataset_info():
    """Load informasi dataset dari hasil notebook"""
    try:
        with open('flask_components/data/dataset_info.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def load_splitting_info():
    """Load informasi pembagian data train/test"""
    try:
        with open('flask_components/data/splitting_info.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def load_lstm_evaluation():
    """Load hasil evaluasi model LSTM"""
    try:
        with open('flask_components/results/lstm_evaluation.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def load_prophet_evaluation():
    """Load hasil evaluasi model Prophet"""
    try:
        with open('flask_components/results/prophet_evaluation.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def load_comparison_results():
    """Load hasil perbandingan LSTM vs Prophet"""
    try:
        with open('flask_components/results/comparison_results.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def load_future_predictions_info():
    """Load informasi prediksi masa depan"""
    try:
        with open('flask_components/results/future_predictions_info.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def load_lstm_training_info():
    """Load informasi proses training LSTM"""
    try:
        with open('flask_components/results/lstm_training_info.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def check_data_availability():
    """Cek ketersediaan semua file hasil dari notebook"""
    required_files = {
        'dataset_info'       : 'flask_components/data/dataset_info.json',
        'splitting_info'     : 'flask_components/data/splitting_info.json',
        'lstm_evaluation'    : 'flask_components/results/lstm_evaluation.json',
        'prophet_evaluation' : 'flask_components/results/prophet_evaluation.json',
        'comparison_results' : 'flask_components/results/comparison_results.json',
        'future_predictions' : 'flask_components/results/future_predictions_info.json',
        'lstm_training'      : 'flask_components/results/lstm_training_info.json',
        'lstm_model'         : 'flask_components/models/lstm_checkpoint.pth',
        'prophet_model'      : 'flask_components/models/prophet_model.pkl',
        'scaler'             : 'flask_components/models/scaler.pkl',
    }

    status = {}
    available_count = 0
    for key, path in required_files.items():
        exists = os.path.exists(path)
        status[key] = exists
        if exists:
            available_count += 1

    return {
        'files'       : status,
        'available'   : available_count,
        'total'       : len(required_files),
        'is_complete' : available_count == len(required_files),
        'percentage'  : round(available_count / len(required_files) * 100)
    }


def load_lstm_model_class():
    """Mendefinisikan arsitektur LSTM (harus sama persis dengan notebook)"""
    import torch.nn as nn

    class LSTMModel(nn.Module):
        def __init__(self, input_size=1, hidden1=64, hidden2=64,
                     dropout1=0.2, dropout2=0.2):
            super(LSTMModel, self).__init__()
            self.lstm1   = nn.LSTM(input_size, hidden1, batch_first=True)
            self.drop1   = nn.Dropout(dropout1)
            self.lstm2   = nn.LSTM(hidden1, hidden2, batch_first=True)
            self.drop2   = nn.Dropout(dropout2)
            self.fc1     = nn.Linear(hidden2, 25)
            self.relu    = nn.ReLU()
            self.fc2     = nn.Linear(25, 1)

        def forward(self, x):
            out, _ = self.lstm1(x)
            out    = self.drop1(out)
            out, _ = self.lstm2(out)
            out    = self.drop2(out[:, -1, :])
            out    = self.relu(self.fc1(out))
            out    = self.fc2(out)
            return out

    return LSTMModel


# =============================================
# ROUTES (HALAMAN)
# =============================================

@app.route('/')
def homepage():
    """Halaman depan publik"""
    return render_template('index.html')


@app.route('/admin/login', methods=['GET', 'POST'])
def login():
    """Halaman login admin"""
    if 'username' in session:
        return redirect(url_for('dashboard'))

    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        if username == 'admin' and password == 'admin123':
            session['username'] = username
            flash(f'Selamat datang, {username}!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Username atau Password salah.', 'danger')

    return render_template('admin/login.html')


@app.route('/logout')
def logout():
    """Logout user"""
    session.clear()
    flash('Anda telah logout.', 'info')
    return redirect(url_for('homepage'))


@app.route('/dashboard')
@login_required
def dashboard():
    """Halaman utama dashboard dengan semua ringkasan hasil"""
    try:
        dataset_info    = load_dataset_info()
        splitting_info  = load_splitting_info()
        lstm_eval       = load_lstm_evaluation()
        prophet_eval    = load_prophet_evaluation()
        comparison      = load_comparison_results()
        future_info     = load_future_predictions_info()
        training_info   = load_lstm_training_info()
        data_status     = check_data_availability()

        # Fallback jika data belum ada (notebook belum dijalankan)
        if dataset_info is None:
            dataset_info = {'total_rows': '-', 'period_start': '-', 'period_end': '-', 'close_stats': {'min': '-', 'max': '-', 'mean': '-', 'std': '-'}}
        # ... (fallback lainnya)

        return render_template('dashboard/index.html',
                             dataset_info=dataset_info,
                             splitting_info=splitting_info,
                             lstm_eval=lstm_eval,
                             prophet_eval=prophet_eval,
                             comparison=comparison,
                             future_info=future_info,
                             training_info=training_info,
                             data_status=data_status)

    except Exception as e:
        flash(f'Error loading dashboard: {str(e)}', 'danger')
        return render_template('dashboard/index.html', data_status=check_data_availability())


@app.route('/tentang')
def tentang():
    """Halaman tentang penelitian"""
    return render_template('tentang/index.html')


@app.route('/dataset')
@login_required
def dataset():
    """Halaman untuk melihat dataset historis"""
    try:
        df = pd.read_csv('flask_components/data/dataset_cleaned.csv')
        df['Date'] = pd.to_datetime(df['Date'])
        datasets = df.to_dict('records')
    except:
        datasets = None

    return render_template('dataset/index.html',
                         datasets=datasets,
                         dataset_info=load_dataset_info(),
                         splitting_info=load_splitting_info())


@app.route('/hasil-analisis')
@login_required
def hasil_analisis():
    """Halaman hasil analisis dan evaluasi model"""
    def load_csv_comparison(filename):
        """Helper untuk load file CSV hasil perbandingan"""
        try:
            df = pd.read_csv(f'flask_components/results/{filename}')
            return df.to_dict('records')
        except:
            return None

    return render_template('hasil-analisis/index.html',
        dataset_info       = load_dataset_info(),
        splitting_info     = load_splitting_info(),
        lstm_eval          = load_lstm_evaluation(),
        prophet_eval       = load_prophet_evaluation(),
        comparison         = load_comparison_results(),
        future_info        = load_future_predictions_info(),
        training_info      = load_lstm_training_info(),
        data_status        = check_data_availability(),
        lstm_comparison    = load_csv_comparison('lstm_comparison_testing.csv'),
        prophet_comparison = load_csv_comparison('prophet_comparison_testing.csv'),
        future_predictions = load_csv_comparison('future_predictions_365.csv')
    )


@app.route('/prediksi-masa-depan', methods=['GET', 'POST'])
@login_required
def prediksi_masa_depan():
    """Halaman utama untuk melakukan prediksi masa depan"""
    result = None
    error_msg = None
    hari_input = 7          # default 7 hari ke depan
    start_date = None

    # Load pipeline yang sudah disimpan dari notebook
    try:
        with open('flask_components/models/complete_pipeline.pkl', 'rb') as f:
            pipeline = pickle.load(f)
        data_ready = True
    except:
        pipeline = None
        data_ready = False

    if request.method == 'POST':
        try:
            hari_input = int(request.form.get('jumlah_hari', 7))
            hari_input = max(1, min(hari_input, 730))  # batas 1 - 730 hari

            if not data_ready:
                error_msg = 'Model belum tersedia. Jalankan notebook train.ipynb terlebih dahulu.'
            else:
                # Ambil komponen yang dibutuhkan
                scaler        = pipeline['scaler']
                prophet_model = pipeline['prophet_model']
                last_sequence = np.array(pipeline['data_info']['last_sequence'])
                last_date     = pd.to_datetime(pipeline['data_info']['last_date'])
                lstm_params   = pipeline['lstm_params']

                # Generate tanggal prediksi (hari kerja bursa)
                future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=hari_input)
                start_date = future_dates[0].date()

                # ==================== PREDIKSI LSTM ====================
                LSTMModel = load_lstm_model_class()
                model = LSTMModel(
                    hidden1=lstm_params.get('hidden1', 64),
                    hidden2=lstm_params.get('hidden2', 64),
                    dropout1=lstm_params.get('dropout1', 0.2),
                    dropout2=lstm_params.get('dropout2', 0.2)
                )

                checkpoint = torch.load('flask_components/models/lstm_checkpoint.pth', map_location='cpu')
                model.load_state_dict(checkpoint['model_state_dict'])
                model.eval()

                # Iterative prediction
                last_seq_scaled = scaler.transform(last_sequence.reshape(-1, 1))
                current_seq = torch.FloatTensor(last_seq_scaled).unsqueeze(0)

                lstm_preds = []
                with torch.no_grad():
                    for _ in range(hari_input):
                        pred = model(current_seq).item()
                        lstm_preds.append(pred)
                        next_input = torch.FloatTensor([[[pred]]])
                        current_seq = torch.cat([current_seq[:, 1:, :], next_input], dim=1)

                lstm_preds = scaler.inverse_transform(np.array(lstm_preds).reshape(-1, 1)).flatten()

                # ==================== PREDIKSI PROPHET ====================
                future_df = pd.DataFrame({'ds': future_dates})
                forecast_prophet = prophet_model.predict(future_df)
                prophet_preds = forecast_prophet['yhat'].values
                prophet_lower = forecast_prophet['yhat_lower'].values
                prophet_upper = forecast_prophet['yhat_upper'].values

                # Fetch data aktual Yahoo Finance untuk rentang prediksi
                actual_map = {}
                try:
                    yf_start = future_dates[0].strftime('%Y-%m-%d')
                    yf_end   = (future_dates[-1] + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
                    yf_data  = yf.download('BRIS.JK', start=yf_start, end=yf_end, progress=False, auto_adjust=True)
                    if not yf_data.empty:
                        for idx_dt, row_yf in yf_data.iterrows():
                            key = pd.Timestamp(idx_dt).strftime('%Y-%m-%d')
                            close_val = row_yf['Close']
                            if hasattr(close_val, 'item'):
                                close_val = close_val.item()
                            actual_map[key] = float(close_val)
                except Exception:
                    pass

                # Susun hasil untuk ditampilkan di tabel
                rows = []
                for i, (dt, lp, pp, pl, pu) in enumerate(zip(future_dates, lstm_preds, prophet_preds, prophet_lower, prophet_upper)):
                    actual_val = actual_map.get(dt.strftime('%Y-%m-%d'))
                    rows.append({
                        'no': i + 1,
                        'tanggal': dt.strftime('%d %b %Y'),
                        'lstm': float(lp),
                        'prophet': float(pp),
                        'prophet_lower': float(pl),
                        'prophet_upper': float(pu),
                        'selisih': float(lp - pp),
                        'aktual': actual_val
                    })

                actual_count = sum(1 for r in rows if r['aktual'] is not None)
                result = {
                    'rows': rows,
                    'total': len(rows),
                    'lstm_last': float(lstm_preds[-1]),
                    'lstm_min': float(lstm_preds.min()),
                    'lstm_max': float(lstm_preds.max()),
                    'prop_last': float(prophet_preds[-1]),
                    'prop_min': float(prophet_preds.min()),
                    'prop_max': float(prophet_preds.max()),
                    'last_date': str(last_date.date()),
                    'end_date': str(future_dates[-1].date()),
                    'actual_count': actual_count,
                }

        except Exception as e:
            error_msg = f'Error saat prediksi: {str(e)}'
            print(f"Prediction Error Detail: {str(e)}")

    return render_template('prediksi/index.html',
        result=result,
        error_msg=error_msg,
        hari_input=hari_input,
        data_ready=data_ready,
        start_date=start_date,
        last_date=pipeline['data_info']['last_date'] if pipeline else None
    )


@app.route('/visualizations/<path:filename>')
@login_required
def serve_visualization(filename):
    """Serve file visualisasi Plotly/HTML"""
    viz_dir = os.path.join(os.getcwd(), 'flask_components', 'visualizations')
    return send_from_directory(viz_dir, filename)


# =============================================
# JALANKAN APLIKASI
# =============================================
if __name__ == '__main__':
    print("=" * 65)
    print("   Prediksi Saham BRIS — LSTM vs Prophet")
    print("   Peneliti : IRA KHAIRA (220170071)")
    print("=" * 65)

    status = check_data_availability()
    print(f"📁 Data notebook: {status['available']}/{status['total']} file tersedia")

    if not status['is_complete']:
        missing = [k for k, v in status['files'].items() if not v]
        print(f"⚠️  File yang belum ada: {missing}")
        print("   → Jalankan notebook train.ipynb terlebih dahulu!")

    print("\n🚀 Starting Flask di http://127.0.0.1:5000\n")
    app.run(debug=True, host='0.0.0.0', port=5000)