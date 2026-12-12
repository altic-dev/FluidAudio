"""Package only the files consumed by the 2B Metal network and the shared host."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile

revision = "e317dfd3fbb332e2478a9d8f6672a5a73731ce6b"
folder = "cohere-asr-v2-2b-metal-q4b16"
model, core, out = map(Path, sys.argv[1:])
manifest = json.loads((core / "cohere_v2.json").read_text())
index = json.loads((model / "index.json").read_text())
cfg = index["config"]
if (manifest["size"], cfg["revision"], cfg["encoder_quant"], cfg["decoder_quant"]) != ("2b", revision, "q4b16", "q8"):
    raise ValueError("Expected the pinned 2B snapshot, q4b16 encoder, q8 decoder and matching Core ML host")
if sum(entry["dtype"] == "q4b16" for entry in index["tensors"].values()) != 48 * 8:
    raise ValueError("Incomplete compact encoder")
for source, target in (("ctc_layer", "timestamp_layer"), ("boundary_layer", "boundary_layer"),
                       ("classes", "ctc_classes"), ("blank", "blank")):
    if cfg["align"][source] != manifest["timing"][target]:
        raise ValueError(f"Timing mismatch for {source}")
manifest["engine"] = "metal"
manifest["metal"] = {
    "weights": "weights.bin", "index": "index.json", "encoder_weights": "q4b16",
    "decoder_weights": "q8", "source": f"CohereLabs/cohere-transcribe-2.0 {revision} with word timing heads",
}
(model / "cohere_v2.json").write_text(json.dumps(manifest, indent=2) + "\n")
out.mkdir(parents=True, exist_ok=False)
archive = out / (folder + ".tar")
with tarfile.open(archive, "x", format=tarfile.USTAR_FORMAT) as tar:
    for item in (model / "cohere_v2.json", core / "ctc_vocab.json", model / "index.json", core / "mel_filters.bin",
                 core / "tokenizer.json", core / "tokenizer_config.json", model / "weights.bin"):
        info = tarfile.TarInfo(folder + "/" + item.name)
        info.size = item.stat().st_size
        with item.open("rb") as data:
            tar.addfile(info, data)
with archive.open("rb") as data:
    print(archive.stat().st_size, hashlib.file_digest(data, "sha256").hexdigest())
