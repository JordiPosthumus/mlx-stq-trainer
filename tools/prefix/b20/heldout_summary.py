"""One line per heldout-step-*.json (PLAN_B20 s14.2): D_diff and D on all 40 tasks and on the 32 non-idiom tasks
(t, p), train dose, style. Step 112 is the judged read; 168/224 are 'beyond the judged step'."""
import glob, json, sys
for f in sorted(g for g in glob.glob(sys.argv[1] + "/heldout-step-*.json") if g.count(".") == 1):  # skip *.classsplit.json (2026-11-06)
    r = json.load(open(f)); tr, ho, dd = r["train"], r["heldout"], r["ddiff"]; sp = r.get("idiom_split", {})
    def blk(name, k):
        x = sp.get(name, {}).get(k, {})
        return f"{x.get('mean', float('nan')):+.4f} t {x.get('t', float('nan')):.2f} p {x.get('p_signflip', float('nan')):.3f}" if x else "n/a"
    step = int(f.split("-")[-1].split(".")[0])
    tag = " JUDGED" if step == 112 else (" beyond-judged" if step > 112 else "")
    print(f"step {step}{tag}: D_diff40 {blk('all', 'D_diff')} | D_diff32 {blk('non_idiom_32', 'D_diff')} | D40 {blk('all', 'D')} | "
          f"D32 {blk('non_idiom_32', 'D')} | f+ {dd['f_plus_diff']:.3f} | train D_diff {tr['train_D_diff']:+.4f} zone {tr.get('dose_zone')} "
          f"nll_drop {tr.get('masked_nll_drop')} | dP_prose {r['style']['dP_prose']:+.4f} dP_code {r['style']['dP_code']:+.4f}")
