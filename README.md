# Permission-aware vector search

**Search a million documents and return only what the person asking may read, without losing good results for people with little access.** One Rust crate, no database.

[![Read the list, or walk the map: they cross at 3.6% access](films/poster.jpg)](films/3a-search-with-permissions.mp4)

Most systems search first and remove forbidden results afterwards. If you may read 1% of the documents, almost all of the best ten are removed, and nobody tells you.

## Results

One million Wikipedia passages, 10 results per search. "Found" is the share of the correct ten that came back.

| The user may read | Search, then filter: found | This index: found | This index: median time |
|---|---|---|---|
| 0.1% | 1% | **99%** | 0.06 ms |
| 1% | 9% | **99%** | 0.69 ms |
| 8% | 75% | **98%** | 1.3 ms |
| 99% | 95% | 95% | 0.16 ms |

- **No leaks:** 100,000 users searched for one minute while 29,254 permissions were taken away. None of the 3.8 million returned results was forbidden.
- **Small:** 586 MB for the index and all permissions, built in 13 seconds.
- **Not magic:** above about 5% access, FAISS with a wide search finds as much.

![Recall and latency of five strategies against the share of readable documents](paper/figs/sweep.png)

## How it works

```mermaid
flowchart LR
  U[User] --> D[128-byte set of groups, copied once per search]
  D --> C{Count readable documents}
  C -- "fewer than sqrt(12 x ef x n)" --> S[Scan the user's own documents]
  C -- more --> W[Walk the graph, check every node]
  S --> A[can_read: one function, deny wins]
  W --> A
  A --> R[Top 10]
```

- Vectors are 8-bit integers plus a 1-bit sketch. The graph is HNSW with M = 16.
- All users share one index. Permissions take about 20 bytes per document.
- Taking away a right applies to every search that starts afterwards.

| File | Contents |
|---|---|
| [`index.rs`](crates/aclsearch/src/index.rs) | Graph, scan, and the planner that picks one |
| [`acl.rs`](crates/aclsearch/src/acl.rs) | Who may read what |
| [`world.rs`](crates/aclsearch/src/world.rs) | The made-up company used in the tests |
| [`simd.rs`](crates/ragcore/src/simd.rs) | Fast comparison of 8-bit vectors |

## Quick start

You need [Rust](https://rustup.rs) 1.88 or newer, Python 3, about 5 GB of disk space and 4 GB of memory. `setup.sh` downloads 3 GB of ready-made Wikipedia vectors. Tested on an Apple Silicon Mac; there is a plain fallback for other processors, which I have not tested.

```bash
./setup.sh
```
```bash
cargo build --release
```
```bash
target/release/aclsearch --n 100000 sweep
```

That runs every strategy on 100,000 documents. Leave out `--n 100000` for the full million.

<details><summary><b>All experiments</b></summary>

```bash
target/release/aclsearch cross --out results/cross.json
```
```bash
target/release/aclsearch stress --out results/stress.json
```
```bash
target/release/aclsearch export && envs/py/bin/python experiments/faiss_baseline.py
```

`cross` measures the number 12 in the formula on your machine. Run it before you trust it on other hardware.
</details>

## Good to know

- The vectors are real, the permissions are made up.
- The index is built once. Adding and deleting documents is not implemented.
- This is a research prototype, not a product.

## Learn more

- **Paper:** [paper/paper.pdf](paper/paper.pdf)
- **Short films** (2 to 3 minutes): [the idea](films/3a-search-with-permissions.mp4), [how it was built](films/3b-how-the-search-was-built.mp4)
- **Lessons:** [10. HNSW: searching a graph](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/10-hnsw-searching-a-graph.mp4) · [11. Permissions and the planner](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/11-permissions-and-the-planner.mp4) · [23. Building the graph](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/23-building-the-graph.mp4) · [24. Searching with permissions](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/24-searching-with-permissions.mp4) · [33. The walk that NumPy can't help](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/33-the-walk-numpy-cant-help.mp4)

## The whole series

| Repository | What it is |
|---|---|
| [table-aware-chunker](https://github.com/AbhimanyuBhagwati/table-aware-chunker) | Cut documents without separating a number from its meaning |
| [insurance-clause-search](https://github.com/AbhimanyuBhagwati/insurance-clause-search) | Find the right clause from everyday words |
| [permission-aware-vector-search](https://github.com/AbhimanyuBhagwati/permission-aware-vector-search) | Search a million documents, return only what the user may read |
| [resume-ranker-audit](https://github.com/AbhimanyuBhagwati/resume-ranker-audit) | Does a ranker judge fit, or only recognize resumes? |
| [rag-release-gate](https://github.com/AbhimanyuBhagwati/rag-release-gate) | Stop chatbot updates that make answers worse |
| [rust-next-to-python](https://github.com/AbhimanyuBhagwati/rust-next-to-python) | The same programs in both languages, measured |
| [rag-in-rust-course](https://github.com/AbhimanyuBhagwati/rag-in-rust-course) | 46 videos and a handbook that explain all of it |

## About this project

Built by Abhimanyu Bhagwati with an AI coding agent (Claude Code). The paper is not peer reviewed. All timings are from one laptop, an Apple M3 Max with 36 GB; yours will differ.

Code: [MIT](LICENSE). The vectors come from a [public dataset](https://huggingface.co/datasets/maloyan/wikipedia-22-12-en-embeddings-all-MiniLM-L6-v2) made from Wikipedia and are downloaded by the setup script.
