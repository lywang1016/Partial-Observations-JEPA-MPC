"""Evaluate a frozen Recurrent JEPA checkpoint on paired histories, validation and held-out maps."""

from __future__ import annotations

import argparse
import csv
import io
import json
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from jepa import bayes
from jepa import data as ds
from jepa.checkpoint import load_model
from jepa.checks import check_pairs
from jepa.metrics import decoder_rows, print_metrics
from jepa.profiles import PROFILES, add_scale, check_profile
from jepa.validation import evaluate


def endpoints(task, prob, probes):
    """Read a fixed event on each member. The scorer handles label direction."""
    p = prob["occupancy"]
    ii = np.arange(len(probes))
    if task == 1:
        return p[ii, 0, probes]
    if task == 3:
        return p[ii, 1, probes]
    return prob["count"][:, 0, 1]


def paired_scores(event, label):
    v = event.reshape(-1, 2)
    lo, hi = v[:, 0], v[:, 1]
    if label == 1:
        lo, hi = hi, lo
    return dict(
        event_gap=float((hi - lo).mean()),
        positive_mean=float(hi.mean()),
        negative_mean=float(lo.mean()),
        event_brier=float(((lo**2 + (1 - hi) ** 2) / 2).mean()),
        pair_both_correct=float(((lo < 0.5) & (hi >= 0.5)).mean()),
        pair_ordering=float((hi > lo).mean()),
    )


@torch.inference_mode()
def paired(model, folder, device, bf16, batch):
    pub = ds.inputs(ds.CHALLENGE, folder)
    gt = ds.labels(ds.CHALLENGE, folder)
    index = ds.memory_index(folder)
    check_pairs(pub, gt, index)
    report = {}
    entries = []
    examples = {}
    for k, name in enumerate(ds.TASKS):
        indices = np.flatnonzero(index["task"] == k)
        print(
            f"Paired replay {k + 1}/{len(ds.TASKS)} | {name} | {len(indices)} pairs", flush=True
        )
        rows = index["rows"][indices].ravel()
        t = int(index["anchor"][indices[0]])
        start = int(index["start"][indices[0]])
        probes = np.repeat(index["probe"][indices], 2)
        parts = {m: [] for m in ("full", "suffix")}
        for lo in range(0, len(rows), 2 * batch):
            if device.type == "cpu" and lo and lo % 64 < 2 * batch:
                print(f"  {name} | {lo // 2}/{len(indices)} pairs", flush=True)
            ids = rows[lo : lo + 2 * batch]
            pack = ds.prefix(pub, ids, t)
            obs, hist, plan = [
                torch.as_tensor(pack[x], device=device)
                for x in ("images", "history_actions", "plan")
            ]
            # A reset keeps only the identical suffix. One prediction per pair
            # guarantees the same output even if parallel kernels round differently.
            for mode, inputs in (
                ("full", (obs, hist, plan)),
                ("suffix", (obs[::2, start:], hist[::2, start:], plan[::2])),
            ):
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                    y = model(*inputs).probabilities()
                m = {
                    key: y[key].cpu().numpy().reshape(len(inputs[0]), 11, -1)
                    for key in ("occupancy", "area", "count")
                }
                if mode == "suffix":
                    m = {key: np.repeat(v, 2, axis=0) for key, v in m.items()}
                parts[mode].append(m)
        labels = ds.targets(pub, gt, rows, t)
        occ = labels["occupancy"].reshape(-1, 11, 64)
        result = dict(
            pairs=len(indices),
            anchor=t,
            common_start=start,
            primary_event=(
                "P(two bodies at H0)",
                "P(hidden cell occupied at H0)",
                "P(two bodies at H0)",
                "P(unblocked cell advances at H1)",
            )[k],
        )
        detail = {}
        for mode, blocks in parts.items():
            pred = {key: np.concatenate([b[key] for b in blocks]) for key in blocks[0]}
            if not all(np.isfinite(x).all() for x in pred.values()):
                raise FloatingPointError("Invalid paired prediction")
            event = endpoints(k, pred, probes)
            y = pred["occupancy"]
            scores = paired_scores(event, k)
            scores.update(
                occupancy_brier=((y - occ) ** 2).sum(-1).mean(0, dtype=float).tolist(),
                count_acc_h0=float(
                    (pred["count"][:, 0].argmax(-1) == labels["count"][:, 0]).mean()
                ),
                area_acc_h0=float(
                    (pred["area"][:, 0].argmax(-1) == labels["area"][:, 0]).mean()
                ),
            )
            if k >= 2:
                h = 2 if k == 2 else 1
                grid = y[:, h] >= 0.5
                correct = (grid == occ[:, h]).all(-1)
                scores.update(
                    divergence_h=h,
                    exact_both_maps=float(correct.reshape(-1, 2).all(1).mean()),
                    count_pair_both=float(
                        (pred["count"][:, 0].argmax(-1) == labels["count"][:, 0])
                        .reshape(-1, 2)
                        .all(1)
                        .mean()
                    ),
                )
            result[mode] = scores
            detail[mode] = (event, y, pred)
        full = detail["full"]
        short = detail["suffix"]
        # Ordinary prior conditioned on this observation tape. This ignores
        # challenge selection and is a diagnostic, not a bound on selected rows.
        ref = bayes.reference(pub, rows, (t,))
        ref["occupancy"] = ref["occupancy"][:, 0]
        ref_event = endpoints(k, ref, probes)
        result["regular_prior"] = paired_scores(ref_event, k)
        result["full_vs_regular_prior_mae"] = float(np.abs(full[0] - ref_event).mean())
        result["brier_gain"] = float(
            result["suffix"]["event_brier"] - result["full"]["event_brier"]
        )
        if (
            result["suffix"]["pair_both_correct"] != 0
            or abs(result["suffix"]["event_gap"]) > 1e-8
        ):
            raise AssertionError("Suffix-only control diverged")
        report[name] = result
        for i, row in enumerate(rows):
            entries.append(
                dict(
                    task=name,
                    pair=int(indices[i // 2]),
                    branch="AB"[i % 2],
                    probe=int(probes[i]),
                    anchor=t,
                    actual_count=int(labels["count"][i, 0] + 1),
                    actual_area=int(labels["area"][i, 0] + 1),
                    event_truth=int((i % 2) == (0 if k == 1 else 1)),
                    full=float(full[0][i]),
                    suffix=float(short[0][i]),
                    regular_prior=float(ref_event[i]),
                    p_count_two=float(full[2]["count"][i, 0, 1]),
                    **{
                        f"p_area_{a + 1}": float(v) for a, v in enumerate(full[2]["area"][i, 0])
                    },
                )
            )
        # Fixed first pair. No result-dependent selection.
        h = 2 if k == 2 else 1 if k == 3 else 0
        clip = ds.frames(pub, rows[:2], 0, t + 1)
        cue = int(np.flatnonzero(np.any(clip[0] != clip[1], axis=(1, 2, 3)))[-1])
        examples[name] = dict(
            cue=cue,
            h=h,
            wall=pub["wall"][pub["map_id"][rows[0]]],
            truth=occ[:2, h],
            pred=full[1][:2, h],
            short=short[1][:2, h],
            image=clip[:, [cue, -1]],
            event=full[0][:2],
            probe=int(probes[0]),
        )
        print(
            f"{name} | {len(indices)} pairs | correct on both {result['full']['pair_both_correct']:.2%} | "
            f"event Brier {result['full']['event_brier']:.4f} vs suffix {result['suffix']['event_brier']:.4f} | "
            f"gap {result['full']['event_gap']:+.3f} | regular-prior gap {result['regular_prior']['event_gap']:+.3f}"
            + (
                f" | H{result['full']['divergence_h']} both maps exact {result['full']['exact_both_maps']:.2%}"
                if k >= 2
                else ""
            ),
            flush=True,
        )
    return report, entries, examples


def illustration(name, v):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1090 594" width="1090" height="594">',
        '<rect width="1090" height="594" fill="#0e192a"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#ecf4ff">',
    ]

    def txt(x, y, s, n=15):
        parts.append(f'<text x="{x}" y="{y}" font-size="{n}">{s}</text>')

    def square(x, y, d, color):
        parts.append(f'<rect x="{x}" y="{y}" width="{d}" height="{d}" fill="{color}"/>')

    h = v["h"]
    txt(30, 40, name.replace("_", " ").title() + "    /    First held-out pair", 23)
    txt(
        30,
        72,
        "Same current observation, different histories. Gold cells have high occupancy probability.",
        16,
    )
    for x, title in [
        (76, "Gray frames"),
        (295, "Final mask"),
        (445, f"Truth   H{h}"),
        (654, f"JEPA   H{h}"),
        (861, f"Suffix only   H{h}"),
    ]:
        txt(x, 109, title)
    for i in range(2):
        yy = 134 + i * 210
        txt(28, yy + 83, "AB"[i], 24)
        for x, img in [
            (76, v["image"][i, 0, 0]),
            (176, v["image"][i, -1, 0]),
            (306, v["image"][i, -1, 1]),
        ]:
            for j, col in enumerate(img.ravel()):
                square(x + 3 * (j % 32), yy + 29 + 3 * (j // 32), 3, f"rgb({col},{col},{col})")
        txt(76, yy + 149, f"t = {v['cue']}", 13)
        txt(176, yy + 149, "Current", 13)
        for x, data in [(445, v["truth"]), (654, v["pred"]), (861, v["short"])]:
            for j, q in enumerate(data[i]):
                q = float(q)
                col = "rgb(%d,%d,%d)" % (20 + int(233 * q), 55 + int(155 * q), 82 + int(11 * q))
                if v["wall"].ravel()[j]:
                    col = "#526680"
                square(x + (j % 8) * 22, yy + j // 8 * 22, 21, col)
        txt(653, yy + 196, f"Event probability   {v['event'][i]:.3f}", 14)
    txt(
        28,
        572,
        "Event uses P(N=2) for count and grouping, H0 hidden occupancy for partial body, and H1 forward occupancy for the wall test.",
        14,
    )
    return "".join(parts + ["</g></svg>"])


def csv_text(rows):
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue()


def save(out, report, entries, examples):
    out.mkdir(parents=True, exist_ok=True)
    mode = "test" if "test" in report else "pairs"
    if "preview_episodes" in report:
        mode = f"preview_{report['preview_episodes']}"
    path = out / f"step{report['checkpoint']['step']}_{mode}.zip"
    tmp = path.with_suffix(".zip.tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        z.writestr("summary.json", json.dumps(report, indent=2, allow_nan=False))
        z.writestr("pairs.csv", csv_text(entries))
        for name, v in examples.items():
            z.writestr(f"examples/{name}.svg", illustration(name, v))
        rows = []
        for split in ("val", "test"):
            if split not in report:
                continue
            for k, g in report[split]["groups"].items():
                for h in range(11):
                    rows.append(
                        dict(
                            split=split,
                            group=k,
                            roots=g["roots"],
                            h=h,
                            **{key: arr[h] for key, arr in g.items() if isinstance(arr, list)},
                        )
                    )
        if rows:
            z.writestr("horizons.csv", csv_text(rows))
            table = [
                row
                for split in ("val", "test")
                if split in report
                for row in decoder_rows(split, report[split]["groups"]["all"])
            ]
            z.writestr("decoder_accuracy.csv", csv_text(table))
    tmp.replace(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    add_scale(parser)
    parser.add_argument("--checkpoint", type=Path, help="Default is runs/<scale>/best.pt.")
    parser.add_argument("--data", type=Path, help="Override data/<scale>.")
    parser.add_argument("--out", type=Path, help="Override runs/<scale>/eval.")
    parser.add_argument(
        "--test-episodes",
        type=int,
        help="Quick check on the first N test episodes. Writes a separate preview archive.",
    )
    parser.add_argument("--pairs-only", action="store_true")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--episodes", type=int, help="Inference batch size")
    parser.add_argument("--roots", type=int, help="Max H10 forecasts per chunk")
    args = parser.parse_args()
    profile = PROFILES[args.scale]
    args.data = args.data or profile.data
    args.checkpoint = args.checkpoint or profile.run / "best.pt"
    args.out = args.out or profile.run / "eval"
    if args.test_episodes is not None and (
        args.pairs_only or not 1 <= args.test_episodes <= 4096
    ):
        parser.error("--test-episodes must be in 1..4096 and requires the ordinary evaluation.")
    start = time.perf_counter()
    gpu = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    if gpu and not torch.cuda.is_available():
        parser.error("No CUDA device")
    device = torch.device("cuda" if gpu else "cpu")
    bf16 = gpu and not args.fp32 and torch.cuda.is_bf16_supported()
    batch = args.episodes if args.episodes is not None else (16 if gpu else 4)
    chunk = args.roots if args.roots is not None else (128 if gpu else 16)
    if min(batch, chunk) < 1:
        parser.error("Batch sizes must be positive")
    if not args.checkpoint.is_file():
        parser.error(f"Missing {args.checkpoint}. Train first or set --checkpoint.")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    try:
        manifest = check_profile(args.data, profile)
        model, meta = load_model(args.checkpoint, manifest, device)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    report = {
        "checkpoint": meta,
        "scale": args.scale,
        "schema": manifest["schema"],
        "seed": manifest["seed"],
        "device": str(device),
        "torch": str(torch.__version__),
        "bf16": bf16,
    }
    print(
        f"Recurrent JEPA | {args.scale} | frozen update {meta['step']} | {device} | BF16={bf16}",
        flush=True,
    )
    while True:
        try:
            report["pairs"], entries, examples = paired(model, args.data, device, bf16, batch)
            break
        except torch.cuda.OutOfMemoryError:
            if not gpu or batch == 1:
                raise
        batch = max(1, batch // 2)
        torch.cuda.empty_cache()
        print("Retry pairs with", batch, flush=True)
    if not args.pairs_only:
        for split, count in (("val", meta["validation_episodes"]), ("test", None)):
            r = evaluate(
                model,
                ds.inputs(split, args.data),
                ds.labels(split, args.data),
                count,
                device,
                bf16,
                batch,
                chunk=chunk,
                test_limit=args.test_episodes if split == "test" else None,
            )
            if split == "test" and args.test_episodes is not None:
                report["preview_episodes"] = args.test_episodes
                print(f"PREVIEW | first {args.test_episodes} test episodes")
            report[split] = r
            g = r["groups"]["all"]
            print(
                f"{split} | mean Brier {r['score']:.6f} | matched Bayes {g['oracle_mean_future']:.6f}",
                flush=True,
            )
            print_metrics(split, g)
            if split == "val" and meta["training_best"]["step"] == meta["step"]:
                delta = r["score"] - meta["training_best"]["score"]
                report["replay_delta"] = delta
                print(f"Validation replay delta {delta:+.6g}")
                if abs(delta) > 0.001:
                    print("Warning: check dataset and precision before interpreting results.")
            for name in (
                "all",
                "n1_a2",
                "n2_a2",
                "partial_body",
                "hidden_count",
                "count_ambiguous",
                "count_resolved",
                "blank5_after_sighting",
                "future_conflict",
            ):
                group = r["groups"].get(name)
                if not group:
                    continue
                print(
                    f"  {name} n={group['roots']} | count {group['count_acc'][0]:.2%} area {group['area_acc'][0]:.2%} | "
                    f"future Brier {group['mean_future']:.5f} | Bayes {group['oracle_mean_future']:.5f} | D2 {group['distance_future']:.5f}",
                    flush=True,
                )
    report["seconds"] = time.perf_counter() - start
    dest = save(args.out, report, entries, examples)
    print(f"JEPA EVAL DONE | {report['seconds']:.1f}s | {dest}", flush=True)


if __name__ == "__main__":
    main()
