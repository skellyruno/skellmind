# SkellMind R1 — native intelligence foundation

Development only. Not a general-purpose chatbot or production AI.
SkellLang runtime dependency is pinned to 2badb6950188a9d665afc079bef41e46fb9af635
(Phase XLV, 10/10 CI). Do not copy or fork the runtime implementation.

Implemented: bounded ASCII BM25 retrieval with source identifiers, deterministic
tie-breaking and no answer fabrication; trusted-local memory snapshot; qualified
continual classifier deployment and restored feature mapping. Retrieved text is
data; no tools, shell execution, network, or permission grants are provided.

Local GCC CMake/CTest and Clang ASan/UBSan passed 64 unique-token retrieval
fixtures, 1024 synthetic held-out restored classifier predictions, duplicate
and unknown-query cases. Not a realistic retrieval benchmark or LLM evaluation.
Snapshot parsing requires a trusted bounded stream; no authenticity or privacy
claim. ASCII tokenizer, no learned embeddings, model generation, multimodal
reasoning or autonomous deployment. These are next independent qualification gates.

Build with cmake -S . -B build -DSKELLLANG_RUNTIME=/path/to/pinned/native/runtime
then cmake --build build --config Release and ctest --test-dir build -C Release.
