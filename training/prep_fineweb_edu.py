import hashlib, json, os, subprocess, sys, time

ROOT = os.environ.get("DATA_ROOT", "data/fineweb_edu_10bt")
RAW = f"{ROOT}/raw"
OUT = f"{ROOT}/nemo"
TOK = os.environ.get("TOKENIZER_JSON", "data/tokenizer.json")
URL = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/{:03d}_00000.parquet"
SIZES = [2152819114, 2152222432, 2151796315, 2152437524, 2152338550, 2152189947, 2152689867, 2150686637,
         2151274846, 2151913277, 2152798864, 2152323681, 2152069689, 540632672]
VAL_SHARD, VAL_DOCS = 13, 5000
BATCH = 2000

def download():
    os.makedirs(RAW, exist_ok=True)
    for i, size in enumerate(SIZES):
        dst = f"{RAW}/{i:03d}_00000.parquet"
        if os.path.exists(dst) and os.path.getsize(dst) == size:
            print(f"have {dst}", flush=True); continue
        part = dst + ".part"
        t0 = time.time()
        subprocess.run(["curl", "-sSL", "--retry", "5", "--retry-delay", "5", "-C", "-", "-o", part, URL.format(i)], check=True)
        got = os.path.getsize(part)
        if got != size:
            raise SystemExit(f"size mismatch {part}: {got} != {size}")
        os.rename(part, dst)
        print(f"got {dst} {got} bytes in {time.time() - t0:.0f}s", flush=True)

def tokenize_shard(i):
    import numpy as np
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOK)
    assert tok.get_vocab_size() == 131072 and tok.token_to_id("<s>") == 1
    os.makedirs(OUT, exist_ok=True)
    src = f"{RAW}/{i:03d}_00000.parquet"
    names = [f"train_{i:03d}"] + (["val"] if i == VAL_SHARD else [])
    if all(os.path.exists(f"{OUT}/{n}.json") for n in names):
        print(f"done already shard {i}", flush=True); return
    pf = pq.ParquetFile(src)
    fh = {n: open(f"{OUT}/{n}.bin.part", "wb") for n in names}
    ntok = {n: 0 for n in names}; ndoc = {n: 0 for n in names}
    seen = 0; t0 = time.time()
    for batch in pf.iter_batches(batch_size=BATCH, columns=["text"]):
        texts = batch.column(0).to_pylist()
        encs = tok.encode_batch(texts, add_special_tokens=True)
        for enc in encs:
            name = "val" if (i == VAL_SHARD and seen < VAL_DOCS) else f"train_{i:03d}"
            ids = enc.ids
            if len(ids) > 0:
                fh[name].write(np.asarray(ids, dtype=np.uint32).tobytes())
                ntok[name] += len(ids); ndoc[name] += 1
            seen += 1
        if seen % (BATCH * 50) == 0:
            print(f"shard {i}: {seen} docs, {sum(ntok.values())/1e6:.1f}M tok, {time.time()-t0:.0f}s", flush=True)
    for n in names:
        fh[n].close()
        os.rename(f"{OUT}/{n}.bin.part", f"{OUT}/{n}.bin")
        h = hashlib.md5()
        with open(f"{OUT}/{n}.bin", "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        meta = {"source": src, "tokenizer": TOK, "dtype": "uint32", "tokens": ntok[n], "docs": ndoc[n],
                "bytes": os.path.getsize(f"{OUT}/{n}.bin"), "md5": h.hexdigest(), "bos": 1, "eod_appended": False,
                "val_rule": f"first {VAL_DOCS} docs of shard {VAL_SHARD}", "seconds": round(time.time() - t0)}
        json.dump(meta, open(f"{OUT}/{n}.json", "w"), indent=1)
        print(f"wrote {n}: {meta}", flush=True)

def check():
    tot = 0
    for n in sorted(os.listdir(OUT)):
        if n.endswith(".json"):
            m = json.load(open(f"{OUT}/{n}"))
            ok = os.path.getsize(f"{OUT}/{n[:-5]}.bin") == m["bytes"] == 4 * m["tokens"]
            print(n, m["tokens"], m["docs"], ok); tot += m["tokens"] if n.startswith("train") else 0
    print("train tokens", tot)

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Usage: prep_fineweb_edu.py download | tokenize 0,1,...,13 | check\nEnvironment: DATA_ROOT, TOKENIZER_JSON")
        raise SystemExit(0)
    cmd = sys.argv[1]
    if cmd == "download":
        download()
    elif cmd == "tokenize":
        for i in [int(x) for x in sys.argv[2].split(",")]:
            tokenize_shard(i)
    elif cmd == "check":
        check()
