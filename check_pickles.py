import pickle, numpy as np

pickles = [
    '/root/ocean_ddpm/data.pickle',
    '/root/DiffusionSummer2026/Datasets/data_divfree_chrono.pickle',
    '/root/Repaint_vs_DPS/data.pickle',
    '/root/stjohn_ddpm/data_timecond.pickle',
]

for p in pickles:
    try:
        raw = pickle.load(open(p, 'rb'))
        arr = raw[0] if not isinstance(raw, dict) else list(raw.values())[0]
        ocean_mask = ~np.isnan(arr[:,:,0,0])
        vals = arr[ocean_mask,:,:].flatten()
        vals = vals[~np.isnan(vals)].astype(np.float64)
        print(p, 'mean=' + str(round(vals.mean(),6)), 'std=' + str(round(vals.std(),6)))
    except Exception as e:
        print(p, 'ERROR:', e)
