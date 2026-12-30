#!/usr/bin/env python3
"""Download a model for this machine from the Hugging Face Hub: the files its manifest (moved-store.json) lists for one
profile, and nothing else.

  python3 python/fetch.py MODEL [DIR] [--profile mac] [--experts ID] [--ngram ID] [--list]

MODEL    inkling, 180b, qwen4 or deepseek, or a weight repo id (owner/name)
DIR      where the files go (default: model)
--list   print the files and their total size, download nothing
--experts ID, --ngram ID
         read a variant the manifest declares instead of the folder's own files, for this profile (docs/FORMAT.md 2.1 and
         5; python/convert/variants.py): e.g. --experts c3 (store_c3/, expert codes of an importance-weighted quantiser)
         or --ngram aff4 (ngram4/, 4-bit n-gram rows). The variant's files are fetched in place of store/ or ngram/, and
         the selection is written into DIR/moved-store.json (profiles.<profile>.experts.variant / .ngram), so the engine
         reads them under that profile

Needs huggingface_hub (pip install huggingface_hub). A download that stops can be run again: files already there are
kept.
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "convert"))
import variants  # noqa: E402  (python/convert/variants.py: the standard library only)

REPOS = {
    "deepseek": "jalenluorion/DeepSeek-V4.1-Flash-prefetchable-store",
    "inkling": "jalenluorion/Inkling-2-Mini-prefetchable-store",
    "180b": "jalenluorion/Qwen3.8-Flash-Next-prefetchable-store",
    "qwen4": "jalenluorion/Qwen4-35B-A3B-prefetchable-store",
}


def main():
    ap = argparse.ArgumentParser(prog="python/fetch.py", description=__doc__.split("\n")[0])
    ap.add_argument("model", help="inkling | 180b | qwen4 | deepseek, or a weight repo id (owner/name)")
    ap.add_argument("dir", nargs="?", default="model", help="where the files go (default: model)")
    ap.add_argument("--profile", default="mac", help="the manifest profile whose files to fetch (default: mac)")
    ap.add_argument("--list", action="store_true", help="print the files and their total size, download nothing")
    ap.add_argument("--experts", default=None, help="an experts variant the manifest declares (experts.variants), e.g. c3")
    ap.add_argument("--ngram", default=None, help="an n-gram variant the manifest declares (extras.ngram.variants), e.g. aff4")
    a = ap.parse_args()
    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except ImportError:
        sys.exit("python/fetch.py needs huggingface_hub: pip install huggingface_hub")
    repo = REPOS.get(a.model.lower(), a.model)
    if "/" not in repo:
        sys.exit(f"unknown model '{a.model}': use one of {', '.join(REPOS)} or a weight repo id (owner/name)")
    manifest = json.load(open(hf_hub_download(repo, "moved-store.json", local_dir=None if a.list else a.dir)))
    profiles = manifest.get("profiles") or {}
    if a.profile not in profiles:
        sys.exit(f"{repo} has no profile '{a.profile}' (it has: {', '.join(profiles) or 'none'})")
    for kind, vid, have in (("experts", a.experts, (manifest.get("experts") or {}).get("variants") or {}),
                            ("ngram", a.ngram, ((manifest.get("extras") or {}).get("ngram") or {}).get("variants") or {})):
        if vid and vid not in have:
            sys.exit(f"{repo}'s manifest declares no {kind} variant '{vid}' (it has: {', '.join(have) or 'none'}); a folder that holds the "
                     f"files can declare it with python/convert/variants.py")
    if a.experts or a.ngram:  # the profile reads the variants: their files in its list, the selection in the local manifest
        variants.select(manifest, a.profile, experts=a.experts, ngram=a.ngram)
    parts = profiles[a.profile].get("parts") or []
    known = [p["bytes"] for p in parts if p.get("bytes") is not None]
    total = sum(known)
    unknown = len(parts) - len(known)
    print(f"Repository: {repo}\nFamily: {manifest.get('family', 'unspecified')}\nProfile: {a.profile}")
    print(f"Files: {len(parts)}; {'known size' if unknown else 'total size'}: {total / 1e9:.2f} GB ({total / 2**30:.2f} GiB)"
          + (f"; {unknown} file sizes not published" if unknown else ""))
    if a.list:
        print("Available profiles: " + ", ".join(profiles))
        profile = profiles[a.profile]
        print(f"Default mode: {profile.get('mode', 'engine default')}; resident: {profile.get('resident', 'engine default')}")
        for mode in ("exact", "fast"):
            spec = dict((manifest.get("modes") or {}).get(mode) or {})
            spec.update((profile.get("modes") or {}).get(mode) or {})
            print(f"  {mode}: {spec.get('engine', 'engine default')}")
        for p in parts:
            size = f"{p['bytes'] / 1e9:9.3f} GB" if p.get("bytes") is not None else "  unknown GB"
            print(f"  {size}  {p['path']}")
        print("No model weights downloaded (the manifest may be cached from the Hub).")
        return
    patterns = []
    for p in parts:
        dst = os.path.join(a.dir, p["path"])
        if p.get("chunks") and not (os.path.exists(dst) and (p.get("bytes") is None or os.path.getsize(dst) == p["bytes"])):
            patterns.extend(p["chunks"])
        else:
            patterns.append(p["path"])
    snapshot_download(repo, local_dir=a.dir, allow_patterns=patterns + ["moved-store.json"])
    for p in parts:
        chunks = p.get("chunks")
        if not chunks:
            continue
        dst = os.path.join(a.dir, p["path"])
        if os.path.exists(dst) and (p.get("bytes") is None or os.path.getsize(dst) == p["bytes"]):
            continue
        cpaths = [os.path.join(a.dir, c) for c in chunks]
        if not all(os.path.exists(cp) for cp in cpaths):
            continue
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        tmp = dst + ".tmp"
        with open(tmp, "wb") as out_f:
            for cp in cpaths:
                with open(cp, "rb") as in_f:
                    while True:
                        buf = in_f.read(16 * 1024 * 1024)
                        if not buf:
                            break
                        out_f.write(buf)
        os.replace(tmp, dst)
        for cp in cpaths:
            os.remove(cp)
    short = [p["path"] for p in parts if not os.path.exists(os.path.join(a.dir, p["path"])) or (p.get("bytes") is not None and os.path.getsize(os.path.join(a.dir, p["path"])) != p["bytes"])]
    if short:
        sys.exit("incomplete: " + ", ".join(short[:8]) + (" ..." if len(short) > 8 else "") + "\nrun the same command again")
    if a.experts or a.ngram:
        json.dump(manifest, open(os.path.join(a.dir, "moved-store.json"), "w"), indent=1)
        print(f"{a.dir}/moved-store.json: profile {a.profile} reads " + ", ".join(
            x for x in (a.experts and f"experts variant {a.experts}", a.ngram and f"n-gram variant {a.ngram}") if x))
    print(f"done: {a.dir}\n  build/dmeng --model {a.dir} --chat --prompt \"Write a haiku about rivers.\" --n 200")


if __name__ == "__main__":
    main()
