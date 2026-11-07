import glob, os, sys
ok = bad = 0
err = None
for f in sorted(glob.glob(os.path.expanduser("~/kforge-mlxtrainer/ref-view/*/*/entry.json")))[:40]:
    try:
        open(f, "rb").read(); ok += 1
    except OSError as e:
        bad += 1; err = err or f"{e.errno} {e.strerror} {f[-80:]}"
print(f"{sys.argv[1]} ok={ok} bad={bad} {err or ''}", flush=True)
