"""FAISS on the same 1M vectors, users and queries. Building each user's bitmap is NOT timed, which favours FAISS."""
import faiss, json, numpy as np, struct, time, resource
D = 384; base = np.memmap("data/wiki/base.vec", "f4", "r", 16, (1_000_000, D)); Q = np.memmap("data/wiki/queries.vec", "f4", "r", 16, (1000, D))
raw = open("data/wiki/world.bin", "rb").read(); o = 0; W = []
while o < len(raw):
    s, q, n = struct.unpack_from("<dII", raw, o); o += 16; W.append((s, q, np.frombuffer(raw, "<u4", n, o))); o += 4 * n
X = np.ascontiguousarray(base); rows = []
def truth(q, ids): s = X[ids] @ Q[q]; return np.sort(s)[::-1][:10]
T = [truth(q, i) if len(i) else np.array([]) for _, q, i in W]
def run(name, search):
    for s in sorted({w[0] for w in W}):
        lat, rec, short = [], [], 0
        for k, (t, q, ids) in enumerate(W):
            if t != s or not len(T[k]): continue
            bm = np.zeros(125000, "u1"); np.bitwise_or.at(bm, ids >> 3, (1 << (ids & 7)).astype("u1")); sel = faiss.IDSelectorBitmap(1_000_000, faiss.swig_ptr(bm))
            a = time.perf_counter(); I = search(Q[q:q + 1], sel); lat.append((time.perf_counter() - a) * 1e3); I = I[0][I[0] >= 0]
            assert np.isin(I, ids).all(); rec.append((X[I] @ Q[q] >= T[k][-1] - 1e-6).sum() / len(T[k])); short += len(I) < len(T[k])
        r = dict(system=name, target=s, selectivity=float(np.mean([len(w[2]) for w in W if w[0] == s]) / 1e6), recall=float(np.mean(rec)), short=short / len(rec), p50_ms=float(np.median(lat)), p99_ms=float(np.percentile(lat, 99)))
        rows.append(r); print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
info = {}
for name, mk in [("faiss HNSW float32", lambda: faiss.IndexHNSWFlat(D, 16, faiss.METRIC_INNER_PRODUCT)), ("faiss HNSW int8", lambda: faiss.IndexHNSWSQ(D, faiss.ScalarQuantizer.QT_8bit, 16, faiss.METRIC_INNER_PRODUCT))]:
    ix = mk(); ix.hnsw.efConstruction = 120; faiss.omp_set_num_threads(14); t = time.time(); ix.train(X[:100000]); ix.add(X); b = time.time() - t; n = len(faiss.serialize_index(ix)) / 1e6; info[name] = dict(build_s=b, index_mb=n); print(name, info[name], flush=True)
    faiss.omp_set_num_threads(1)
    for ef in (100, 1000): run(f"{name} ef{ef}", lambda q, s: ix.search(q, 10, params=faiss.SearchParametersHNSW(sel=s, efSearch=ef))[1])
    del ix
fl = faiss.IndexFlatIP(D); fl.add(X); faiss.omp_set_num_threads(1); run("faiss flat float32", lambda q, s: fl.search(q, 10, params=faiss.SearchParameters(sel=s))[1])
json.dump(dict(info=info, rows=rows), open("results/faiss.json", "w"), indent=1)
