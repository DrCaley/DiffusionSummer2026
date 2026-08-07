import pickle, numpy as np, sys
path = r'C:\Users\Josep\Documents\GitHub\DiffusionSummer2026\data.pickle'
with open(path,'rb') as f:
    data = pickle.load(f)
print('type', type(data))
if isinstance(data, np.ndarray):
    print('shape', data.shape, 'dtype', data.dtype)
    print('nan?', np.isnan(data).any(), 'inf?', np.isinf(data).any())
    mn,mx = float(np.nanmin(data)), float(np.nanmax(data))
    print('min', mn, 'max', mx)
elif isinstance(data, list):
    print('len', len(data))
    for i,v in enumerate(data):
        try:
            a = np.asarray(v)
            print(f'  [{i}] shape={a.shape} dtype={a.dtype} nan={np.isnan(a).any()} inf={np.isinf(a).any()} min={float(np.nanmin(a)):.4f} max={float(np.nanmax(a)):.4f}')
        except Exception as e:
            print(f'  [{i}] {type(v)} -> {e}')
elif isinstance(data, dict):
    print('keys', list(data.keys()))
    for k,v in data.items():
        try:
            a = np.asarray(v)
            print(f'  {k}: shape={a.shape} dtype={a.dtype} nan={np.isnan(a).any()}')
        except Exception as e:
            print(f'  {k}: {type(v)} -> {e}')
sys.stdout.flush()
