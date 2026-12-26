import numpy as np

def generate_major_third_batch(num_obs=30, seq_len=150):
    """
    Generates a synthetic Major Third dyad (f1 = 261.63 Hz, f2 = 329.63 Hz)
    with heavy additive Gaussian noise and short-duration high-amplitude transient jumps
    mimicking impulsive mechanical fault impacts.
    """
    t = np.linspace(0, 0.05, seq_len)
    f1, f2 = 261.63, 329.63  # C4 and E4 notes
    A1, A2 = 0.5, 0.5        # Balanced harmonic components
    base_chord = A1 * np.sin(2 * np.pi * f1 * t) + A2 * np.sin(2 * np.pi * f2 * t)
    
    X = np.zeros((num_obs, seq_len, 1))
    Y = np.zeros((num_obs, seq_len, 2))
    
    for i in range(num_obs):
        # Heavy zero-mean Gaussian background noise (SNR ~ 0 dB)
        noise = np.random.randn(seq_len) * 0.10
        sig = base_chord + noise
        
        # Inject transient impulsive fault step
        start_idx = np.random.randint(40, seq_len - 30)
        dur = np.random.randint(6, 10)
        sig[start_idx : start_idx + dur] += 1.6
        
        X[i, :, 0] = sig
        fault_mask = sig > 1.15
        Y[i, fault_mask, 1] = 1.0
        Y[i, :, 0] = 1.0 - Y[i, :, 1]
        
    return X, Y

def generate_real_ecg_batch(num_obs=30, seq_len=150):
    """
    Generates a synthetic ECG waveform using localized exponential Gaussian peaks
    for P, Q, R, S, T waves with additive high-frequency noise and ground truth
    annotations for the QRS complex.
    """
    X = np.zeros((num_obs, seq_len, 1))
    Y = np.zeros((num_obs, seq_len, 2))
    t = np.linspace(0, 1, seq_len)
    
    for i in range(num_obs):
        # Isoelectric baseline noise
        sig = np.random.randn(seq_len) * 0.02
        t_shift = np.random.uniform(-0.015, 0.015)
        ts = t + t_shift
        
        # Morphological P-Q-R-S-T waveform components (Table I in paper)
        sig += 0.08 * np.exp(-((ts - 0.15) / 0.04)**2)    # P wave
        sig -= 0.05 * np.exp(-((ts - 0.23) / 0.015)**2)   # Q wave
        sig += 1.20 * np.exp(-((ts - 0.25) / 0.012)**2)   # R peak
        sig -= 0.25 * np.exp(-((ts - 0.27) / 0.015)**2)   # S wave
        sig += 0.20 * np.exp(-((ts - 0.45) / 0.07)**2)    # T wave
        
        X[i, :, 0] = sig
        # Precise QRS complex annotation (from Q onset to S end)
        qrs_mask = (ts >= 0.215) & (ts <= 0.285)
        Y[i, qrs_mask, 1] = 1.0
        Y[i, :, 0] = 1.0 - Y[i, :, 1]
        
    return X, Y

def generate_simulated_bearing_dataset(seq_len=150, num_obs=40):
    """
    Generates simulated bearing vibration signals.
    CWRU bearing data features harmonic rotating shaft vibration superimposed with periodic
    impulsive impacts caused by bearing defects (Inner Race IR, Outer Race OR, Ball B faults).
    """
    fs = 12000  # 12 kHz sampling frequency (CWRU 12k DE dataset standard)
    duration = 6.0
    t_full = np.linspace(0, duration, int(fs * duration))
    
    # 1. Harmonic background vibration (shaft rotation f_r = 30 Hz + gear mesh f_g = 120 Hz)
    f_shaft = 30.0
    f_gear = 120.0
    base_vibration = 0.4 * np.sin(2 * np.pi * f_shaft * t_full) + 0.2 * np.sin(2 * np.pi * f_gear * t_full)
    
    # 2. Add zero-mean Gaussian measurement noise
    noise = np.random.randn(len(t_full)) * 0.12
    sig_raw = base_vibration + noise
    
    # 3. Inject periodic bearing defect impacts (BPFI = 160 Hz)
    impact_period = int(fs / 160.0)  # ~ 75 samples between impacts
    impact_locations = np.arange(100, len(sig_raw) - 100, impact_period)
    
    for loc in impact_locations:
        decay = np.exp(-np.linspace(0, 3.5, 10))
        impact_wave = 1.7 * decay * np.sin(2 * np.pi * 3000 * np.linspace(0, 0.001, 10))
        sig_raw[loc : loc + 10] += impact_wave
        
    X_list = []
    Y_list = []
    
    num_seqs = min(num_obs, len(sig_raw) // seq_len)
    for i in range(num_seqs):
        sub_sig = sig_raw[i*seq_len : (i+1)*seq_len]
        
        norm_sig = (sub_sig - np.mean(sub_sig)) / (np.std(sub_sig) + 1e-8)
        fault_mask = np.abs(norm_sig) > 1.2
        
        y_seq = np.zeros((seq_len, 2))
        y_seq[fault_mask, 1] = 1.0
        y_seq[~fault_mask, 0] = 1.0
        
        X_list.append(norm_sig.reshape(seq_len, 1))
        Y_list.append(y_seq)
        
    X = np.array(X_list)
    Y = np.array(Y_list)
    return X, Y
