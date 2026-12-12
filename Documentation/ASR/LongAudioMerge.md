# Long audio: windows and the time-based merge

How FluidAudio turns a recording longer than one model pass into one transcript with word times. Written so that any
runtime (Swift in FluidAudio, C++ in FluidDecode, JavaScript in the iPhone keyboard) can reimplement it from this file
alone and check itself against the shared cases file.

- Swift: `Sources/FluidAudio/ASR/LongAudio/` (`LongAudioWindowPlanner`, `TimedWordMerge`).
- Shared cases: `Tests/FluidAudioTests/ASR/LongAudio/cases.jsonl` (format at the end).
- First model: Cohere ASR v2 (word boundary head, 10 ms word times). Nothing below is specific to it except the
  decoder table.

The idea: the model gives every word a start and end time. Windows overlap. Each word is kept from the window where it
sits furthest from an edge, decided by times alone. No text is matched, so it works the same in every language and
script, including Japanese and Chinese, which have no spaces.

## 1. Window plan

Inputs: mono samples at 16 kHz (`float`, as decoded; 16-bit PCM is `value / 32768`). Parameters:

| Name | Default | Meaning |
|---|---|---|
| `maxWindowSeconds` | 35 | longest window the model takes in one pass (Cohere: the feature extractor's `max_audio_clip_s`) |
| `overlapSeconds` | 5 | nominal overlap |
| `quietSearchSeconds` | 2 | how far an edge may move to reach a quieter moment |
| `energyFrameSamples` | 1600 | 100 ms energy frames |

Seconds become samples as `round(seconds * 16000)`: `W` (width), `O` (overlap), `S` (search).

```
plan(x):
  n = len(x)
  if n == 0: return []
  if n <= W: return [(0, n)]
  windows = []; start = 0
  while start + W < n:
    end = quietest(x, start + W - S, start + W)
    windows.append((start, end))
    start = quietest(x, end - O, end - O + S)
  windows.append((start, n))
  return windows

quietest(x, lo, hi):                       # middle of the quietest whole frame in [lo, hi)
  F = energyFrameSamples
  if hi - lo < F: return (lo + hi) // 2    # integer division
  best = +infinity; at = lo; f = lo
  while f + F <= hi:
    e = sum of double(x[i]) * double(x[i]) for i in f ..< f + F, added in order, in 64-bit float
    if e < best: best = e; at = f         # strict: the earliest of equal frames wins
    f += F
  return at + F // 2
```

- Every window is at most 35 s; neighbours overlap by 3 to 5 s; each edge sits in the quietest 100 ms near it.
- Platforms must produce identical plans from identical samples: sum in 64-bit floats, in sample order, strict `<`.

### Decoder room

The decoder must never run out of positions in a window (FluidInference/FluidAudio#1013: a 108-position cache dropped a
third of a dense call without an error).

- `maxNewTokens = ceil(maxWindowSeconds * peakTokensPerSecond * 1.5)`; cache length = prompt tokens + `maxNewTokens`,
  never below 256.
- `peakTokensPerSecond`: the densest window measured for the language. Measured with Cohere ASR v2 2B (6-token prompt)
  on 35 s windows, 2026-12-02:

| Language | Peak tokens/s measured | Source |
|---|---|---|
| zh | 5.78 | FLEURS joined |
| fr | 5.48 | FLEURS joined |
| en | 4.67 | Earnings-22 call 4482968 (22 min) |
| de | 4.59 | FLEURS joined; dense two-speaker call in #1013: 6.1 (v1 tokenizer) |
| ja | 4.21 | FLEURS joined |
| others | not measured | use 6.5 |

- With 6.5 tokens/s for every language: 6 + ceil(35 * 6.5 * 1.5) = 348 positions. Export one decoder with **352**
  positions (next multiple of 16) and use it for all languages. Stop at `maxNewTokens` and report the window as capped;
  a capped window is a bug to fix, not a normal outcome.

## 2. Window output

Each window `k` gives `start`, `end` (seconds in the recording) and its words in order. A word is:

- `text`: one timed unit as written, with the untimed text that follows it (punctuation) attached, without leading or
  trailing whitespace.
- `start`, `end`: seconds in the recording (window offset added), 10 ms resolution.
- `space`: whether the window's transcript has a space before this word.

Concatenating a window's words, with a space before each word whose `space` is true (except the first), must give the
window's transcript exactly.

How to build the words from a Cohere v2 window (other models: same shape, their own timed units):

1. Timed units are the word timestamp aligner's words: tokenizer pieces grouped at `▁` (word start) in spaced
   languages, one piece each in Chinese and Japanese.
2. **Byte pieces** (`<0xE6>` style) are joined to the unit before them until they form whole UTF-8 characters; the
   joined unit spans from the first piece's start to the last piece's end. (One kanji can be three byte pieces, each
   timed on its own.)
3. Pieces that get no time (punctuation-only units such as `。`, `、`, `-`) are appended to the previous word, with a
   space if the piece starts with `▁`. Untimed pieces before the first timed word are prefixed to it.
4. If a window's aligner fails, re-time it with the CTC head alone (`timestamp_mode="ctc"`). A window with text but no
   times at all is an error to report, not something to merge.

## 3. The merge

Parameters: `cutMargin = 1.0` s, `edgeMargin = 0.5` s, `minimumWordSeconds = 0.02` s.

Definitions:

- `center(w) = (w.start + w.end) / 2`.
- Windows are given in time order. At most two windows cover any moment.
- **Clamp** first: drop words whose text is empty after trimming whitespace; `start = min(max(start, window.start),
  window.end)`, `end = min(max(end, start), window.end)`.
- **Inner edge**: an edge a window shares with a neighbour (the left edge of every window but the first, the right edge
  of every window but the last).
- **trust(w)** of a word in window `k`: distance from `center(w)` to the nearest inner edge of `k` (infinity if `k` has
  none).
- **conflict(a, b)**: widen each word shorter than `minimumWordSeconds` to that length around its center;
  `shared = min(a.end, b.end) - max(a.start, b.start)`; conflict if `shared > 0` and `shared >= min(length(a),
  length(b)) / 2`. Two words in conflict are the same stretch of speech.

### 3.1 One cut per pair of neighbours

For windows `A` (earlier) and `B` (later): overlap is `[lo, hi] = [B.start, A.end]`.

- No overlap (`hi <= lo`): `cut = (A.end + B.start) / 2`.
- `m = (lo + hi) / 2`. The cut zone is `[lo + cutMargin, hi - cutMargin]`. If it is empty or a single point, `cut = m`.
- Candidates: `m`, then every `start` and `end` of A's words, then of B's words (in that order), that lies inside the
  zone (bounds included).
- `split(t)` = sum over A's words then B's words of `max(0, min(t - w.start, w.end - t))`: how many seconds of words
  the cut would slice through.
- Pick the candidate with the smallest `split`; ties go to the one closest to `m`, then the earliest.

So the cut prefers a pause or a word boundary both windows agree on, and keeps at least `cutMargin` of context on each
side.

### 3.2 Each window keeps its own stretch

Window `k` owns `[cut[k-1], cut[k])` (minus infinity before the first cut, plus infinity after the last). It keeps the
words whose center falls in it. This is "the window where the word sits furthest from an edge".

### 3.3 Repair each cut, in order (cut 0 first)

1. **Heard twice.** While the last kept word of A and the first kept word of B conflict: drop the one with the lower
   trust (on equal trust, drop B's).
2. **Heard once.** Leftovers: A's words not kept with `center >= cut`, and B's words not kept with `center < cut`.
   Ignore those with `trust < edgeMargin` (likely cut off by the window edge). Sort by trust, highest first (ties: A
   before B, then word order). Add each one that conflicts with no word currently kept by A or B.

This handles words straddling the cut (taken from the side their center is on), words both windows heard (kept once),
and words only one window heard (put back), including a window that returned nothing.

### 3.4 Retry windows (speech no window wrote down)

A decoder can skip a sentence in the middle of a window (seen on 2026-12-02: Cohere v2 2B skipped all of FLEURS ja
clip 23 in `longB_ja`, window 150-180 s, while its CTC head heard it). The word times show where that happened:

1. **Gaps**: after 3.1-3.3, a gap is any stretch of at least `minimumGapSeconds = 2.0` with no kept word: from the
   first window's start to the first word, between consecutive kept words (`previous.end` to `next.start`), from the
   last word to the last window's end (the whole span when nothing was kept). Its owner is the window whose stretch
   (3.2) holds the gap's middle.
2. **Speech check** (runtime side, needs the model): count the owner window's CTC frames (80 ms) whose argmax is not
   blank and whose center lies in `[gap.start + 0.24, gap.end - 0.24]`. 4 or more means speech was skipped. (The
   2B model's CTC head is blank on silence; the 0.5B model's often is not, so with it most gaps get a retry, which
   comes back empty over silence and changes nothing.)
3. **Retry**: decode exactly the gap, `[gap.start, gap.end]` (at most `maxWindowSeconds` around its middle), as a
   retry window. Do not add context on either side: with 1 s of context the 2B model skipped the same sentence again,
   on the gap alone it wrote it down.
4. **Merge of retry windows**, after 3.3: for each retry window in time order, for each word in order: keep it if its
   center is at least `edgeMargin` inside the retry window (an edge at the start or end of the recording does not
   count) and it conflicts with no kept word (including retry words already kept).
5. **Rounds**: after merging the retries, look for gaps again and repeat steps 2-4 once more (two rounds in all). A
   gap with exactly the same start and end as one already checked is not checked again. (The 0.5B model can stop after
   the first sentence of a retry window; the second round picks up the rest.)

Retry windows are numbered after the main windows (`window` in the output is their index in `windows + retries`).

### 3.5 Order

All kept words, sorted by center; ties by window index, then word index.

## 4. Text

Walk the ordered words. For each word after the first, let `previous` be the word before it.

- **Same window, next word** (same window, word index one more): put a space before it if its `space` is true.
- **A join** (anything else):
  - **Case**: look in `previous`'s window for a copy of this word: a word in conflict with it whose `fold` is equal
    (`fold` = full lowercase, then keep only characters of Unicode categories L, M and N). If there is a copy, give this
    word's first letter (first character of category L) the case of the copy's first letter (uppercase if the copy's
    letter equals its uppercase and differs from its lowercase, lowercase the other way round, otherwise unchanged).
    With no copy: if `previous` ends a sentence, uppercase this word's first letter. Otherwise leave it.
    The window before the join saw the left context of this word, which is what decides its case.
  - **Ends a sentence**: the last character of `previous`, after skipping characters of category Pe or Pf and `"` and
    `'`, is one of `. ! ? … 。 ！ ？ ． ؟`.
  - **Space**: a space unless the last character of `previous` or the first character of this word is in an unspaced
    script: U+3000-303F, U+3040-30FF, U+31F0-31FF, U+3400-4DBF, U+4E00-9FFF, U+F900-FAFF, U+FF00-FFEF,
    U+20000-2FA1F.

Punctuation at a join needs no other rule: the word before the cut comes from the window that saw past it, with its own
punctuation, and words carry their punctuation with them.

## 5. Output

- `text`: the assembled text.
- `words`: each kept word with its final `text` (after the case rule), `start`, `end`, and `window`.

## 6. Shared cases file

`Tests/FluidAudioTests/ASR/LongAudio/cases.jsonl`, UTF-8, one JSON object per line:

```json
{"id": "...", "source": "...", "windows": [{"start": 0.0, "end": 34.85, "words": [{"text": "Hello,", "start": 0.54,
 "end": 0.79, "space": false}]}], "retries": [], "expected": {"text": "...", "words": [{"text": "Hello,",
 "start": 0.54, "end": 0.79, "window": 0}]}}
```

- `retries` may be missing (no retry windows).
- Every runtime runs every line with the default parameters and must reproduce `expected.text` exactly and
  `expected.words` exactly (times compared to 1e-9).
- Three kinds of case: hand-written edge cases (`source` says what they test), seams cut from real Cohere ASR v2
  windows on FLEURS test clips (`source` names the file, the seam and the model; FLEURS is CC-BY 4.0), and two whole
  FLEURS ja files with their retry windows. Real seams keep every word within 4 s of the overlap; words further out
  cannot change the result.

## 7. Results that set these rules (2026-12-02)

Cohere ASR v2 2B, PyTorch reference, windows from section 1. FLEURS: 12 or 13 test clips joined with 0.5 s of silence
(the #1140 recipe, 112-203 s per file). Error against the FLEURS transcripts: CER for ja and zh (#1140 normalisation),
WER otherwise. See `CohereV2Plan.md` for the table; in short:

- The time merge stays within a point of the short-clip error, where the old text merge doubled words at every
  Japanese and Chinese seam.
- One pass over the whole file (no windows) loses most of the speech: the model is trained on 35 s.
- Retry windows (3.4) put back the one sentence the decoder skipped.
