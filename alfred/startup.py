"""Load the models required for chat and speech before accepting input."""


def preload_components(decider, llm, audio_engine, ocr_engine=None, vision=None):
    # The LLM adapts its GPU layers to the free memory, so the models of fixed size load before it.
    components = [
        ("Decider", decider.warmup),
        ("OmniVoice and session voice", audio_engine.warmup_tts),
    ]
    if vision is not None:
        components.append(("Vision model", vision.start))
    components.append(("Language model", llm.start))
    if ocr_engine is not None:
        components.append(("Document OCR", ocr_engine.warmup))
    for name, load in components:
        print(f"[START] Loading {name}...")
        load()
        print(f"[START] {name} ready.")
