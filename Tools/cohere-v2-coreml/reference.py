"""PyTorch reference for the Cohere ASR v2 Core ML port (runs in the venv with the Transformers tree).

reference.py export --model 2b|nano --out <dir>
    Writes the checkpoint's state dict (Transformers names, as stored), configs, tokenizer and the word timestamp
    head's CTC vocabulary to <dir>. `modules.py` builds the Core ML pieces from it.

reference.py clips --out clips.jsonl
    The parity clip list: Cohere's own parity clips (2 per language, 14 languages), the FLEURS clips behind the long
    files, and every planned 35 s window of the long files.

reference.py dump --model 2b|nano --clips clips.jsonl --out <dir> [--device cpu] [--all-layers N] [--only set]
    For every clip: features, encoder outputs, timing head logits, greedy tokens with every step's logits, text and
    word times, fp32. <dir>/<clip id>.npz plus one line per clip in <dir>/summary.jsonl.

reference.py quick --data <quick set audio folder> --out quick.jsonl
    The speech quick set (FluidSpeechTraining/Tools/speech-quick-set) as parity clips, whole files, English.

reference.py long --model 2b|nano --ref <dump dir> --out <dir>
    Long files the way the Swift manager does them, from the dump's planned windows: merge by word times, then two
    rounds of retry windows decoded in fp32 PyTorch. <dir>/<file id>.json (windows, retries, merged).
"""
import argparse
import glob
import json
import os
import pathlib
import shutil
import time

import numpy as np
import soundfile as sf
import torch

MODELS = {"2b": "CohereLabs/cohere-transcribe-2.0", "nano": "CohereLabs/cohere-transcribe-2.0-nano"}
NO_SPACE = {"ja", "zh"}
HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
LONG = REPO / "Datasets" / "cohere-v2-longaudio"
FLEURS_LANG = {"cmn_hans_cn": "zh", "ja_jp": "ja", "en_us": "en", "de_de": "de", "fr_fr": "fr"}


def snapshot(model_id):
    pattern = os.path.expanduser(f"~/.cache/huggingface/hub/models--{model_id.replace('/', '--')}/snapshots/*/")
    return pathlib.Path(sorted(glob.glob(pattern))[-1])


def no_deferred_stop():
    from transformers.generation import utils as generation_utils

    generation_utils.DeferredStopCheck.is_supported = staticmethod(lambda *a, **k: False)


def load(model_key, device="cpu", dtype=torch.float32):
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    no_deferred_stop()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model_id = MODELS[model_key]
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype).to(device).eval()
    return processor, model


def export(args):
    from safetensors.torch import save_file

    processor, model = load(args.model, dtype=torch.bfloat16)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(out / "model.safetensors"))
    snap = snapshot(MODELS[args.model])
    for name in ("config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "chat_template.jinja", "generation_config.json"):
        shutil.copyfile(snap / name, out / name)
    vocab = processor._get_word_timestamp_vocab()
    pieces = [None] * len(vocab)
    for piece, index in vocab.items():
        pieces[index] = piece
    (out / "ctc_vocab.json").write_text(json.dumps(pieces, ensure_ascii=False))
    filters = processor.feature_extractor.mel_filters.numpy().astype("<f4")
    assert filters.shape == (processor.feature_extractor.feature_size, processor.feature_extractor.n_fft // 2 + 1)
    filters.tofile(out / "mel_filters.bin")
    print(f"exported {args.model}: {len(state)} tensors, CTC vocabulary {len(pieces)} + blank", flush=True)


def plan_windows(samples, sample_rate=16000, max_window_s=35.0, overlap_s=5.0, search_s=2.0, frame=1600):
    def quietest(lo, hi):
        if hi - lo < frame:
            return (lo + hi) // 2
        energies = np.add.reduceat((samples[lo:hi].astype(np.float64) ** 2), np.arange(0, hi - lo, frame))
        whole = (hi - lo) // frame
        return lo + int(np.argmin(energies[:whole])) * frame + frame // 2

    n = len(samples)
    width, overlap, search = round(max_window_s * sample_rate), round(overlap_s * sample_rate), round(search_s * sample_rate)
    if n <= width:
        return [(0, n)]
    windows, start = [], 0
    while start + width < n:
        end = quietest(start + width - search, start + width)
        windows.append((start, end))
        start = quietest(end - overlap, end - overlap + search)
    windows.append((start, n))
    return windows


def read_pcm(path):
    pcm, rate = sf.read(path, dtype="int16")
    assert rate == 16000, path
    return pcm.astype(np.float32) / np.float32(32768.0)


def clips(args):
    rows = []
    snap = snapshot(MODELS["2b"])
    samples = json.loads((snap / "parity" / "samples.json").read_text())["samples"]
    for s in samples:
        audio = str(snap / "parity" / s["audio"])
        n = len(read_pcm(audio))
        rows.append({"id": f"hf-{s['sample_id']}", "set": "hf-parity", "language": s["language"], "audio": audio,
                     "start_sample": 0, "end_sample": n, "reference": s["reference"]})
    for meta_path in sorted((LONG / "files").glob("*.json")):
        meta = json.loads(meta_path.read_text())
        audio = str(meta_path.with_suffix(".wav"))
        for c in meta.get("clips", []):
            if c["end_sample"] - c["start_sample"] > 35 * 16000:
                continue
            rows.append({"id": f"fleurs-{meta['id']}-{c['index']:02d}", "set": f"fleurs-{meta['language']}",
                         "language": meta["language"], "audio": audio, "start_sample": c["start_sample"],
                         "end_sample": c["end_sample"], "reference": c["raw"]})
        samples_ = read_pcm(audio)
        for k, (a, b) in enumerate(plan_windows(samples_)):
            rows.append({"id": f"window-{meta['id']}-{k:02d}", "set": f"windows-{meta['language']}",
                         "language": meta["language"], "audio": audio, "start_sample": a, "end_sample": b,
                         "reference": None})
    with open(args.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(rows)} clips", flush=True)


def quick_clips(args):
    data = pathlib.Path(args.data)
    with open(args.out, "w") as f:
        for line in open(data / "manifest.jsonl"):
            m = json.loads(line)
            audio = str(data / m["path"])
            frames = sf.info(audio).frames
            f.write(json.dumps({"id": f"quick-{m['set']}-{m['id']}", "set": f"quick-{m['set']}", "language": "en",
                                "audio": audio, "start_sample": 0, "end_sample": frames, "reference": m["text"],
                                "seconds": m["duration"]}, ensure_ascii=False) + "\n")


def utf8_missing(pieces):
    need = 0
    for piece in pieces:
        if not (piece.startswith("<0x") and piece.endswith(">") and len(piece) == 6):
            need = 0
            continue
        byte = int(piece[3:5], 16)
        if need and 0x80 <= byte < 0xC0:
            need -= 1
        elif byte >= 0xF0:
            need = 3
        elif byte >= 0xE0:
            need = 2
        elif byte >= 0xC0:
            need = 1
        else:
            need = 0
    return need


def window_words(processor, text, lang, timed_chunks):
    """The merge's words (LongAudioMerge.md section 2): a timed unit plus the untimed text after it, byte pieces
    joined into whole characters."""
    vocab = processor._get_word_timestamp_vocab()
    tokens = processor.tokenizer.tokenize(text)
    groups = []
    for piece in tokens:
        if lang in NO_SPACE or not groups or piece.startswith("▁"):
            groups.append([piece])
        else:
            groups[-1].append(piece)
    labelled, _ = processor._map_to_ctc_labels(text, lang, vocab)
    assert len(labelled) == len(groups), (len(labelled), len(groups))
    timed = iter(timed_chunks)
    units = []
    for pieces, (_, labels) in zip(groups, labelled):
        span = None
        if labels and timed_chunks:
            span = next(timed)["timestamp"]
        if units and utf8_missing(units[-1]["pieces"]):
            unit = units[-1]
            unit["pieces"] += pieces
            if span:
                unit["span"] = (min(unit["span"][0], span[0]), max(unit["span"][1], span[1])) if unit["span"] else span
        else:
            units.append({"pieces": list(pieces), "span": span})
    if not timed_chunks:
        return []
    words, pending = [], []
    for k, unit in enumerate(units):
        surface = processor.tokenizer.convert_tokens_to_string(unit["pieces"]).strip()
        space = unit["pieces"][0].startswith("▁") and k > 0
        if not surface:
            continue
        if unit["span"]:
            start, end = unit["span"]
            word = {"text": surface, "start": round(start, 2), "end": round(end, 2), "space": space}
            for p_text, p_space in reversed(pending):
                word["text"] = p_text + (" " if word["space"] else "") + word["text"]
                word["space"] = p_space
            pending = []
            words.append(word)
        elif words:
            words[-1]["text"] += (" " if space else "") + surface
        else:
            pending.append((surface, space))
    return words


def dump_batched(args, processor, model, rows, summary, done):
    """Light dump in batches (padded, longest first, like the board's decoding): tokens, text and word times."""
    eos, pad = model.generation_config.eos_token_id, model.generation_config.pad_token_id
    todo = [r for r in rows if r["id"] not in done and r["end_sample"] - r["start_sample"] <= 35 * 16000]
    todo.sort(key=lambda r: r["start_sample"] - r["end_sample"])
    for first in range(0, len(todo), args.batch):
        batch = todo[first : first + args.batch]
        t0 = time.time()
        audios = [read_pcm(r["audio"])[r["start_sample"] : r["end_sample"]] for r in batch]
        langs = [r["language"] for r in batch]
        inputs = processor.apply_transcription_request(audios, language=langs).to(args.device)
        assert all(chunk is None or chunk == 0 for _, chunk in inputs["audio_chunk_index"])
        prompt = inputs["decoder_input_ids"].shape[-1]
        with torch.inference_mode():
            gen = model.generate(**inputs, return_word_timestamp_logits=True, return_dict_in_generate=True,
                                 max_new_tokens=args.max_new_tokens)
        texts = processor.decode(gen.sequences, skip_special_tokens=True)
        mask = inputs["attention_mask"].cpu()
        ctc = gen.word_timestamp_logits.cpu()
        boundary = gen.word_boundary_logits.cpu()
        timed = processor.align_word_timestamps(texts, ctc, mask, language=langs, word_boundary_logits=boundary)
        ctc_timed = processor.align_word_timestamps(texts, ctc, mask, language=langs, timestamp_mode="ctc")
        for i, row in enumerate(batch):
            seq = gen.sequences[i, prompt:].tolist()
            capped = eos not in seq
            tokens = [t for t in (seq if capped else seq[: seq.index(eos)]) if t != pad]
            record = {"id": row["id"], "set": row["set"], "language": langs[i], "seconds": len(audios[i]) / 16000,
                      "prompt": inputs["decoder_input_ids"][i].tolist(), "tokens": tokens, "capped": capped,
                      "text": texts[i], "reference": row.get("reference"),
                      "alignment_error": timed[i]["alignment_error"],
                      "word_times": [[c["text"], *c["timestamp"]] for c in timed[i]["chunks"]],
                      "ctc_word_times": [[c["text"], *c["timestamp"]] for c in ctc_timed[i]["chunks"]],
                      "words": window_words(processor, texts[i], langs[i], timed[i]["chunks"]), "batch": len(batch)}
            summary.write(json.dumps(record, ensure_ascii=False) + "\n")
        summary.flush()
        print(f"batch {first // args.batch}: {len(batch)} clips {time.time() - t0:.1f}s", flush=True)


def dump(args):
    processor, model = load(args.model, device=args.device)
    eos = model.generation_config.eos_token_id
    pad = model.generation_config.pad_token_id
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    summary_path = out / "summary.jsonl"
    if summary_path.exists():
        done = {json.loads(line)["id"] for line in summary_path.read_text().splitlines() if line.strip()}
    rows = [json.loads(line) for line in open(args.clips)]
    if args.only:
        rows = [r for r in rows if any(r["set"].startswith(o) or r["id"] == o for o in args.only)]
    if args.limit:
        rows = rows[: args.limit]
    audio_cache = {}
    if args.batch > 1:
        assert args.light, "batched dumps are light"
        with open(summary_path, "a") as summary:
            dump_batched(args, processor, model, rows, summary, done)
        return
    with open(summary_path, "a") as summary:
        for row in rows:
            if row["id"] in done:
                continue
            t0 = time.time()
            if row["audio"] not in audio_cache:
                audio_cache = {row["audio"]: read_pcm(row["audio"])}
            audio = audio_cache[row["audio"]][row["start_sample"] : row["end_sample"]]
            lang = row["language"]
            if len(audio) > 35 * 16000:
                print(f"{row['id']}: longer than one window, skipped (the port windows it)", flush=True)
                continue
            inputs = processor.apply_transcription_request(audio, language=lang).to(args.device)
            assert len(inputs["audio_chunk_index"]) == 1, row["id"]
            features = inputs["input_features"]
            mask = inputs["attention_mask"]
            prompt = inputs["decoder_input_ids"][0].tolist()
            with torch.inference_mode():
                gen = model.generate(**inputs, return_word_timestamp_logits=True, output_logits=not args.light,
                                     return_dict_in_generate=True, max_new_tokens=args.max_new_tokens)
            seq = gen.sequences[0, len(prompt):].tolist()
            capped = eos not in seq
            tokens = seq[: seq.index(eos)] if not capped else seq
            tokens = [t for t in tokens if t != pad]
            text = processor.decode(gen.sequences, skip_special_tokens=True)[0]
            mask = mask.cpu()
            timed = processor.align_word_timestamps(text, gen.word_timestamp_logits.cpu(), mask, language=lang,
                                                    word_boundary_logits=gen.word_boundary_logits.cpu())
            ctc_timed = processor.align_word_timestamps(text, gen.word_timestamp_logits.cpu(), mask, language=lang,
                                                        timestamp_mode="ctc")
            if not args.light:
                with torch.inference_mode():
                    enc = model.model.encoder(features, attention_mask=inputs["attention_mask"],
                                              output_hidden_states=True)
                    ctc = model._word_timestamp_logits(enc.hidden_states)
                    boundary = model._word_boundary_logits(enc, features, inputs["attention_mask"])
                assert torch.equal(gen.word_timestamp_logits, ctc), "generate's encoder pass differs from the dump's"
                valid = int(mask[0].sum())
                frames = -(-valid // processor.subsampling_factor)
                arrays = {
                    "features": features[0].float().cpu().numpy(),
                    "valid_mel_frames": np.array(valid),
                    "encoder_hidden": enc.last_hidden_state[0, :frames].float().cpu().numpy(),
                    "ctc_logits": ctc[0, :frames].float().cpu().numpy(),
                    "boundary_logits": boundary[0, :valid].float().cpu().numpy(),
                    "prompt": np.array(prompt, dtype=np.int32),
                    "tokens": np.array(seq, dtype=np.int32),
                    "step_logits": torch.cat([s.float().cpu() for s in gen.logits], dim=0).numpy(),
                }
                taps = {model.config.word_timestamp_layer, model.config.word_boundary_layer}
                layers = range(len(enc.hidden_states) - 1) if args.all_layers and len(done) < args.all_layers else taps
                for layer in layers:
                    arrays[f"block_{layer}"] = enc.hidden_states[layer + 1][0, :frames].float().cpu().numpy()
                np.savez(out / f"{row['id']}.npz", **arrays)
            words = window_words(processor, text, lang, timed["chunks"])
            record = {"id": row["id"], "set": row["set"], "language": lang, "seconds": len(audio) / 16000,
                      "prompt": prompt, "tokens": tokens, "capped": capped, "text": text,
                      "reference": row.get("reference"), "alignment_error": timed["alignment_error"],
                      "word_times": [[c["text"], *c["timestamp"]] for c in timed["chunks"]],
                      "ctc_word_times": [[c["text"], *c["timestamp"]] for c in ctc_timed["chunks"]],
                      "words": words, "elapsed": round(time.time() - t0, 2)}
            summary.write(json.dumps(record, ensure_ascii=False) + "\n")
            summary.flush()
            done.add(row["id"])
            print(f"{row['id']}: {len(tokens)} tokens {record['elapsed']}s", flush=True)


def transcribe_window(processor, model, audio, lang, start_sample, eos, pad):
    inputs = processor.apply_transcription_request(audio, language=lang)
    prompt = inputs["decoder_input_ids"].shape[-1]
    with torch.inference_mode():
        gen = model.generate(**inputs, return_word_timestamp_logits=True, return_dict_in_generate=True,
                             max_new_tokens=506)
    seq = gen.sequences[0, prompt:].tolist()
    capped = eos not in seq
    tokens = [t for t in (seq if capped else seq[: seq.index(eos)]) if t != pad]
    text = processor.decode(gen.sequences, skip_special_tokens=True)[0]
    timed = processor.align_word_timestamps(text, gen.word_timestamp_logits, inputs["attention_mask"], language=lang,
                                            word_boundary_logits=gen.word_boundary_logits)
    offset = start_sample / 16000
    words = window_words(processor, text, lang, timed["chunks"])
    for w in words:
        w["start"] = round(w["start"] + offset, 2)
        w["end"] = round(w["end"] + offset, 2)
    return {"start_sample": start_sample, "end_sample": start_sample + len(audio), "start": offset,
            "end": (start_sample + len(audio)) / 16000, "text": text, "tokens": tokens, "capped": capped,
            "alignment_error": timed["alignment_error"], "words": words}


def long(args):
    import sys as _sys

    _sys.path.insert(0, str(LONG))
    from merge_twin import gaps as twin_gaps, merge as twin_merge

    processor, model = load(args.model)
    eos, pad = model.generation_config.eos_token_id, model.generation_config.pad_token_id
    ref_dir = pathlib.Path(args.ref)
    rows = [json.loads(line) for line in open(ref_dir / "summary.jsonl")]
    clips = {json.loads(line)["id"]: json.loads(line) for line in open(args.clips)}
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    by_file = {}
    for row in rows:
        if row["id"].startswith("window-"):
            by_file.setdefault(row["id"][len("window-"):].rsplit("-", 1)[0], []).append(row)
    frame = processor.subsampling_factor * processor.feature_extractor.hop_length / 16000
    for fid, window_rows in sorted(by_file.items()):
        window_rows.sort(key=lambda r: r["id"])
        clip0 = clips[window_rows[0]["id"]]
        audio = read_pcm(clip0["audio"])
        lang = clip0["language"]
        windows, speech = [], []
        for row in window_rows:
            clip = clips[row["id"]]
            offset = clip["start_sample"] / 16000
            words = [dict(w, start=round(w["start"] + offset, 2), end=round(w["end"] + offset, 2)) for w in row["words"]]
            windows.append({"start_sample": clip["start_sample"], "end_sample": clip["end_sample"], "start": offset,
                            "end": clip["end_sample"] / 16000, "text": row["text"], "tokens": row["tokens"],
                            "capped": row["capped"], "alignment_error": row["alignment_error"], "words": words})
            ctc = np.load(ref_dir / f"{row['id']}.npz")["ctc_logits"]
            blank = ctc.shape[-1] - 1
            speech.append([offset + (j + 0.5) * frame for j, label in enumerate(ctc.argmax(-1)) if label != blank])
        retries, tried, checks = [], set(), []
        for round_number in (1, 2):
            merged = twin_merge(windows, retries)
            for gap in [g for g in twin_gaps(merged, windows) if (g["start"], g["end"]) not in tried]:
                tried.add((gap["start"], gap["end"]))
                frames = sum(gap["start"] + 0.24 <= t <= gap["end"] - 0.24 for t in speech[gap["window"]])
                checks.append(dict(gap, round=round_number, speech_frames=frames, retried=frames >= 4))
                if frames < 4:
                    continue
                a, b = gap["start"], gap["end"]
                if b - a > 35.0:
                    mid = (a + b) / 2
                    a, b = mid - 17.5, mid + 17.5
                sa, sb = max(0, round(a * 16000)), min(len(audio), round(b * 16000))
                retry = transcribe_window(processor, model, audio[sa:sb], lang, sa, eos, pad)
                retry["round"] = round_number
                retries.append(retry)
            retries.sort(key=lambda r: r["start"])
        merged = twin_merge(windows, retries)
        result = {"id": fid, "language": lang, "windows": windows, "retries": retries, "gap_checks": checks,
                  "merged": merged}
        (out / f"{fid}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
        print(f"{fid}: {len(windows)} windows, {len(retries)} retries", flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("export")
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--out", required=True)
    p = sub.add_parser("clips")
    p.add_argument("--out", required=True)
    p = sub.add_parser("dump")
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--clips", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--all-layers", type=int, default=0, help="keep every block's output for the first N clips")
    p.add_argument("--only", nargs="*")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=506)
    p.add_argument("--light", action="store_true", help="summary only, no per-clip arrays")
    p.add_argument("--batch", type=int, default=1, help="clips per generate call (light dumps only)")
    p = sub.add_parser("quick")
    p.add_argument("--data", required=True, help="the quick set's audio folder (manifest.jsonl)")
    p.add_argument("--out", required=True)
    p = sub.add_parser("long")
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--ref", required=True)
    p.add_argument("--clips", required=True)
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    {"export": export, "clips": clips, "dump": dump, "long": long, "quick": quick_clips}[args.command](args)


if __name__ == "__main__":
    main()
