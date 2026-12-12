# Provenance

Ported from cohere-metal (https://github.com/BradleyFarquharson/cohere-metal), MIT license (LICENSE in this folder),
upstream commit 03ee5b8c0597c8bd414875944ddacbac96985d58.

Taken: GPU.swift, Model.swift, ModelCheck.swift, Pass.swift, Engine.swift, AlignmentHeads.swift, Kernels.metal,
Alignment.metal.

Changed for FluidAudio (see Documentation/ASR/CohereV2Engines.md):
- one window in, network outputs out: the engine reads normalized log-mel from the host instead of audio, takes the
  prompt and position limit from the caller, and exposes the timing heads' raw logits;
- removed: the GPU mel path's use in transcription, long-audio split, loop recovery, silence skip, the detokenizer,
  the Neural Engine encoder, beam search, calibration, the compact model and the CLI;
- every Metal allocation and pipeline failure throws instead of trapping.
- the decoder head's argmax pairs carry a softmax sum, so `decode` returns each predicted token's log-probability; it
  can ban one token at the first generated position and stop after a number of tokens.
- The 2B port captures boundary features at layer 24 and validates both 1280-wide projections.
  The compact encoder stores signed 4-bit weights with one relative scale per 16 values and a row scale.
  Each matrix expands into reusable GPU workspace immediately before its int8 multiplication.
  Live previews retain the two timing inputs and run the timing heads only when word times are requested.
