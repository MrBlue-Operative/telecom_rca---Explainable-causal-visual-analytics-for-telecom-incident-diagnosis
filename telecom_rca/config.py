KPIS = ["rx_power", "osnr", "log_ber", "laser_bias"]
K = len(KPIS)
W = 30            # window length (1-minute steps)
BASE = 8          # baseline steps at the start of each window (pre-onset by construction)
ONSET_THR = 3.0   # smoothed |z| threshold for onset
FAULTS = ["fiber_attenuation", "edfa_noise", "connector_loss", "laser_drift", "gain_flap"]
