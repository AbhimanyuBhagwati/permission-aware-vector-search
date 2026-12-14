from lib import *
import math
P = Paper("3-vector-search"); S, X, C, F = P.load("sweep_1m.json"), P.load("stress.json"), P.load("cross.json"), P.load("faiss.json"); R = S["rows"]
def get(plan, ef, rho=0.0): return sorted((r for r in R if r["plan"] == plan and r["ef"] == ef and r["rho"] == rho), key=lambda r: r["selectivity"])
def near(L, s): return min(L, key=lambda r: abs(math.log(r["selectivity"] / s)))
def fa(n): return sorted((r for r in F["rows"] if r["system"] == n), key=lambda r: r["selectivity"])
def logx(ax): ax.set_xscale("log"); ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1], ["0.01%", "0.1%", "1%", "10%", "100%"]); ax.set_xlabel("Share of documents the user may read")
# --- recall and latency
fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.75)); L = [("Scan", 0, "Scan", ORANGE), ("InFilter", 100, "Filtered walk", AQUA), ("TwoHop", 100, "Two-hop walk", MAGENTA), ("PostFilter", 100, "Post-filter", "#8d96a3"), ("Auto", 100, "Planner (ours)", BLUE)]
for p, ef, n, c in L:
    r = get(p, ef); x = [q["selectivity"] for q in r]; w = 2.6 if p == "Auto" else 1.5; a.plot(x, [q["recall"] for q in r], color=c, lw=w, label=n); b.plot(x, [q["p50_ms"] for q in r], color=c, lw=w)
logx(a); logx(b); a.set_ylim(-.02, 1.03); a.set_title("Recall@10"); b.set_yscale("log"); b.set_yticks([.01, .1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"]); b.set_title("Median latency (ms)"); fig.legend(loc="lower center", ncol=5, bbox_to_anchor=(.5, -.09)); fig.tight_layout(w_pad=2.5); P.save(fig, "sweep")
# --- crossover law
fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.6)); ns = sorted({r["n"] for r in C})
for ef, c in ((50, AQUA), (100, BLUE), (200, ORANGE)):
    q = [r for r in C if r["ef"] == ef]; a.plot(ns, [100 * math.sqrt(12 * ef / n) for n in ns], color=c, lw=1.2, alpha=.7); a.plot(ns, [100 * r["crossover"] for r in q], "o", color=c, ms=5.5, mec="white"); a.text(ns[-1] * 1.08, 100 * math.sqrt(12 * ef / ns[-1]), f"ef = {ef}", va="center", color=MUTED, fontsize=8)
    b.plot(ns, [r["worst_ms"] for r in q], "-o", color=c, ms=5, mec="white"); b.text(ns[-1] * 1.08, q[-1]["worst_ms"], f"ef = {ef}", va="center", color=MUTED, fontsize=8)
for z in (a, b): z.set_xscale("log"); z.set_yscale("log"); z.minorticks_off(); z.set_xticks(ns, ["125K", "250K", "500K", "1M"]); z.set_xlim(1.1e5, 1.6e6); z.set_xlabel("Documents")
a.set_yticks([2, 5, 10, 15], ["2%", "5%", "10%", "15%"]); a.set_title("Crossover: dots measured, lines $\\sqrt{12\\,\\mathit{ef}/n}$"); b.set_yticks([.5, 1, 2, 4], ["0.5", "1", "2", "4"]); b.set_title("Median latency at the crossover (ms)"); fig.tight_layout(w_pad=2.5); P.save(fig, "crossover")
# --- against faiss
fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.75))
for r, n, c, w in [(get("Auto", 100), "Planner (ours), ef 100", BLUE, 2.6), (fa("faiss HNSW int8 ef100"), "FAISS HNSW int8, ef 100", ORANGE, 1.5), (fa("faiss HNSW int8 ef1000"), "FAISS HNSW int8, ef 1000", AQUA, 1.5), (fa("faiss flat float32"), "FAISS flat", "#8d96a3", 1.5)]:
    x = [q["selectivity"] for q in r]; a.plot(x, [q["recall"] for q in r], color=c, lw=w, label=n); b.plot(x, [q["p50_ms"] for q in r], color=c, lw=w)
logx(a); logx(b); a.set_ylim(-.02, 1.03); a.set_title("Recall@10"); b.set_yscale("log"); b.set_yticks([.01, .1, 1, 10], ["0.01", "0.1", "1", "10"]); b.set_title("Median latency (ms)"); fig.legend(loc="lower center", ncol=4, bbox_to_anchor=(.5, -.09)); fig.tight_layout(w_pad=2.5); P.save(fig, "faiss")
# --- tables
rows = []
for s in (.0001, .001, .01, .05, .08, .19, .36, 1):
    c = [near(get("PostFilter", 100), s), near(get("PostFilter", 1000), s), near(get("TwoHop", 100), s), near(get("Auto", 100), s), near(fa("faiss HNSW int8 ef1000"), s)]; rows.append(f"{100 * c[3]['selectivity']:.2g}\\%" + "".join(f" & {q['recall']:.3f} & " + (f"{q['p50_ms']:.2f}" if q['p50_ms'] >= .01 else "$<$0.01") for q in c))
P.table("main", rows, "r" + "rr" * 5, "& \\multicolumn{2}{c}{Post-filter 100} & \\multicolumn{2}{c}{Post-filter 1000} & \\multicolumn{2}{c}{Two-hop 100} & \\multicolumn{2}{c}{Planner 100} & \\multicolumn{2}{c}{FAISS int8 1000}\\\\ Readable" + " & recall & ms" * 5)
rows = []
for s in (.001, .01, .05, .08, .19): c = [near(get(p, e, .7), s) for p, e in (("PostFilter", 100), ("TwoHop", 100), ("Auto", 100))]; rows.append(f"{100 * c[2]['selectivity']:.2g}\\%" + "".join(f" & {q['recall']:.3f} & {q['p50_ms']:.2f} & {q['p99_ms']:.2f}" for q in c))
P.table("corr", rows, "r" + "rrr" * 3, "& \\multicolumn{3}{c}{Post-filter 100} & \\multicolumn{3}{c}{Two-hop 100} & \\multicolumn{3}{c}{Planner 100}\\\\ Readable" + " & recall & p50 & p99" * 3)
# --- numbers
au, pf = get("Auto", 100), get("PostFilter", 100); cs = [r["c"] for r in C]; f3 = lambda v: f"{v:.3f}"; f2 = lambda v: f"{v:.2f}"; i = F["info"]["faiss HNSW int8"]; x1 = next(r for r in C if r["n"] == 10**6 and r["ef"] == 100)
P.num(buildS=f"{S['build_s']:.0f}", intMB=f"{S['int8_bytes'] / 1e6:.0f}", bitMB=f"{S['binary_bytes'] / 1e6:.0f}", graphMB=f"{S['graph_bytes'] / 1e6:.0f}", totalMB=f"{(S['int8_bytes'] + S['binary_bytes'] + S['graph_bytes']) / 1e6 + 20:.0f}", leaksSweep=sum(r["leaks"] for r in R),
    pfOne=f3(near(pf, .01)["recall"]), pfOnePc=f"{100 * near(pf, .01)['recall']:.0f}%", auOne=f3(near(au, .01)["recall"]), auOneMs=f2(near(au, .01)["p50_ms"]), pfTenth=f3(near(pf, .001)["recall"]), auTenth=f3(near(au, .001)["recall"]), auTenthMs=f2(near(au, .001)["p50_ms"]), pfEight=f3(near(pf, .08)["recall"]), auEight=f3(near(au, .08)["recall"]),
    auMin=f3(min(r["recall"] for r in au)), auMax=f3(max(r["recall"] for r in au)), auSlow=f"{max(r['p50_ms'] for r in au):.1f}", scanMax=f3(max(r["recall"] for r in get("Scan", 0))), pfAll=f3(pf[-1]["recall"]), shortOne=f"{100 * near(pf, .01)['short']:.0f}%",
    cMin=f"{min(cs):.1f}", cMax=f"{max(cs):.1f}", crossM=f"{100 * x1['crossover']:.1f}%", predM=f"{100 * math.sqrt(1200 / 1e6):.1f}%", slopeMin=f2(min(r["slope"] for r in C)), slopeMax=f2(max(r["slope"] for r in C)), worstM=f"{x1['worst_ms']:.1f}", worstS=f"{next(r for r in C if r['n'] == 125000 and r['ef'] == 100)['worst_ms']:.1f}", projHundred=f"{x1['worst_ms'] * 10:.0f}",
    searches=f"{X['searches']:,}", checked=f"{X['results_checked']:,}", revs=f"{X['revocations']:,}", stale=X["stale_results"], leaks=X["leaks"], qps=f"{X['qps']:,.0f}", stFifty=f"{X['p50_ms']:.1f}", stNN=f"{X['p99_ms']:.1f}", stNNN=f"{X['p999_ms']:.1f}", rss=f"{X['peak_rss_mb']:,.0f}",
    fBuild=f"{i['build_s']:.0f}", fMB=f"{i['index_mb']:.0f}", ffMB=f"{F['info']['faiss HNSW float32']['index_mb']:,.0f}", fTenth=f3(near(fa("faiss HNSW int8 ef1000"), .001)["recall"]), fTenthMs=f"{near(fa('faiss HNSW int8 ef1000'), .001)['p50_ms']:.1f}", fOne=f3(near(fa("faiss HNSW int8 ef1000"), .01)["recall"]), fNine=f3(near(fa("faiss HNSW int8 ef1000"), .19)["recall"]), fNineMs=f"{near(fa('faiss HNSW int8 ef1000'), .19)['p50_ms']:.1f}", auNine=f3(near(au, .19)["recall"]), auNineMs=f2(near(au, .19)["p50_ms"]), thTenth=f3(near(get("TwoHop", 100), .001)["recall"]), thOne=f3(near(get("TwoHop", 100), .01)["recall"]), thCorr=f3(near(get("TwoHop", 100, .7), .01)["recall"]), wCorrNN=f"{near(get('InFilter', 100, .7), .01)['p99_ms']:.0f}", bsOne=f2(near(get("BinaryScan", 400), .05)["p50_ms"]), scOne=f2(near(get("Scan", 0), .05)["p50_ms"]), bsRec=f3(near(get("BinaryScan", 400), .05)["recall"]), scRec=f3(near(get("Scan", 0), .05)["recall"]))
P.done()
