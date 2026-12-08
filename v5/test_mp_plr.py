import time
import numpy as np
from concurrent.futures import ProcessPoolExecutor

def _worker(args):
    import torch
    import torch.nn as nn
    from rtdl_num_embeddings import PeriodicEmbeddings
    torch.set_num_threads(2)
    sd, Xq_tr, Xc_tr, y_tr, Xq_va, Xc_va, y_va = args
    torch.manual_seed(sd)
    n_num, n_cat = Xq_tr.shape[1], Xc_tr.shape[1]
    emb = PeriodicEmbeddings(n_num, d_embedding=12, n_frequencies=32, frequency_init_scale=0.05, lite=False)
    head = nn.Sequential(nn.Linear(n_num*12 + n_cat, 256), nn.SiLU(), nn.Dropout(0.35), nn.Linear(256, 1))
    model = nn.Module(); model.emb = emb; model.head = head
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=2e-2)
    epochs = 18
    N = len(Xq_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, epochs=epochs, steps_per_epoch=(N+511)//512)
    loss_fn = nn.BCEWithLogitsLoss()
    xn_t, xc_t, y_t = torch.from_numpy(Xq_tr), torch.from_numpy(Xc_tr), torch.from_numpy(y_tr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N)
        for i in range(0, N, 512):
            idx = perm[i:i+512]
            opt.zero_grad()
            z = model.head(torch.cat([model.emb(xn_t[idx]).flatten(1), xc_t[idx]], dim=1)).squeeze(-1)
            loss_fn(z, y_t[idx]).backward(); opt.step(); sched.step()
    return sd

if __name__ == "__main__":
    t0 = time.time()
    Xq = np.random.randn(32000, 35).astype(np.float32)
    Xc = np.random.randn(32000, 19).astype(np.float32)
    y = np.random.randint(0, 2, 32000).astype(np.float32)
    Xqv = np.random.randn(8000, 35).astype(np.float32)
    Xcv = np.random.randn(8000, 19).astype(np.float32)
    yv = np.random.randint(0, 2, 8000).astype(np.float32)
    with ProcessPoolExecutor(max_workers=5) as ex:
        res = list(ex.map(_worker, [(s, Xq, Xc, y, Xqv, Xcv, yv) for s in range(10)]))
    print(f"10 seeds across 5 workers finished in {time.time()-t0:.1f}s -> {res}", flush=True)
