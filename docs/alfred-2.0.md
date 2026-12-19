# Alfred 2.0: how it works

This document describes the model backends, the streaming voice pipeline, GPU memory handling and the benchmarks. For everyday use, see the [README](../README.md).

No speed or accuracy figures are given here, because none have been measured yet. Run the [benchmarks](#benchmarks) to get them for your computer.

## Upgrading an existing installation

1. Run `setup_models.bat`. It installs `onnx-asr` without touching other packages and downloads what is missing. Weights that Ollama already has are reused.
2. Start Alfred with `start_alfred_core.bat` as before.
3. If you use Vane, start it and the Alfred core, then run `.venv\Scripts\python.exe scripts\configure_vane.py` once. Vane then uses the model that llama.cpp has already loaded.

`setup_models.bat --check` lists installed components without downloading anything. `--only llm asr` limits the download to some of them.

Alfred starts even if you skip step 1. Each component falls back to the previously installed version and says so in the log:

| Component | Preferred | Fallback |
|---|---|---|
| LLM | Gemma 4 12B QAT in llama.cpp with MTP | llama.cpp without MTP, then Ollama |
| Decisions | Decider 4B v3 Q4_K_M | Decider 4B v2.1 Q4_K_M |
| Speech recognition | GigaAM v4 RNN-T, int8, CPU | Whisper `small` |
| Images | FLUX.2 Klein 4B | Z-Image-Turbo |
| Vane embeddings | `qwen3-embedding:0.6b` | `nomic-embed-text` |
| Speech synthesis | OmniVoice | none |

To return to the old setup, set `ALFRED_LLM_BACKEND=ollama`, `ALFRED_DECIDER_GGUF_FILE=decider-4b-v2.1-Q4_K_M.gguf`, `ALFRED_ASR_BACKEND=whisper` and `ALFRED_IMAGE_BACKEND=zimage`.

## From speech to speech

```text
microphone -> Silero VAD -> ASR -> addressing (Decider) -> routing (Decider)
                                                               |
             speakers <- OmniVoice <- segments <- LLM tokens <-+-> actions, web, images
```

The stages after routing overlap. While one segment is playing, the next is being synthesized and the LLM is still writing.

1. `alfred/llm` streams tokens from llama.cpp or Ollama.
2. `ReasoningFilter` removes reasoning. Replies that look like JSON or code are not spoken.
3. `SpeechSegmenter` cuts the text at sentence ends. The first segment is short, so that speech starts early. Later ones are longer and sound more natural.
4. `ReplyStream` passes segments to the speaker in order. It is bounded: if speech falls far behind, reading from the LLM pauses.
5. `AudioEngine.play_reply_stream` synthesizes ahead by two segments (`ALFRED_TTS_PREFETCH`) and plays them through one output stream, with one voice and one gain for the whole reply.

This is synthesis by phrase. OmniVoice itself does not stream audio within a phrase.

**Checking before speaking.** For ordinary conversation, Decider sees the opening words before they are spoken. If the draft is unsure of a fact, Alfred says nothing and searches the web instead. If doubt appears only later in the reply, he adds a checked answer afterwards. Action results are spoken only after the action has run.

**Interruption.** Each accepted request starts a new turn and cancels the previous one. The cancellation stops token generation on the server, pending synthesis and playback. It never cancels an action that is already running. A task of several steps is described under [Long tasks](#long-tasks).

**End of a phrase.** Recognition starts during the pause. If the text reads as a finished sentence, the turn ends after `ALFRED_FAST_END_SILENCE_SECONDS`. Otherwise Alfred waits for the full `ALFRED_END_SILENCE_SECONDS`. If you continue speaking, the early text is discarded.

**Partial text** is displayed in the voice window and tells the core that someone is speaking. It is never sent to the agent, so it cannot trigger an action.

**Context.** Every reply and every planned step sees two kinds of context:

- *The current session:* the last 24 messages (the planner gets 12), a running summary, and the last ten things Alfred opened, changed or started, with their paths and links. That is what "close it" or "the same again" refers to. Of form fields and the clipboard, only the fact that they were used is noted.
- *What you and Alfred share:* all facts about you (projects, habits, agreements, what you mean by a name), each with its date, and the last four conversations. The end of the latest one is shown in more detail, so you can go on after a restart. Alfred can search all older ones with `recall_conversations`. Nothing is selected by matching words.

Facts are learned from what was really done, so a misheard name is replaced by the right one. Everything is stored in `.alfred_state` and read only by the local model. If a task is offered to Codex, its text may contain such details; you hear it before you agree.

**Memory.** Fact extraction and conversation compaction run in the pauses between requests instead of before each reply. A new request interrupts them, and they are repeated later.

**Thinking.** The planner chooses each step without long reasoning and uses it only after two failures or objections in a row. Spoken conversation does not use it, because it delays the first word. `ALFRED_CHAT_THINKING=1` turns it on.

## Long tasks

`ComputerActionRunner.run` works in a loop: plan one action, run it, look at the result, plan the next one.

- **Understanding.** The planner sees all actions at once, the conversation, what Alfred remembers about you, and a snapshot of the computer: installed apps and games, your folders, open windows and the time (`alfred/surroundings.py`). With these it works out misheard names and what you left out. It asks only if a wrong guess would do harm. The snapshot is read from Windows for each request and goes only to the local model. If a task is offered to Codex, names from it may appear in the task text that you hear before you agree.

- **Failures** go back to the planner together with the action that failed, so it can try another way. The same is true for an action you confirmed. If you say that the wrong thing opened, Alfred does not do the same step again.
- **Browser tabs.** Alfred can list the tabs of your own browser and close exactly the ones you mean, without touching the others (`alfred/browser_window.py`). He asks first if it is more than one. The next page of a site replaces the one that he opened there before, so a new song does not play together with the old one. Say it if you want both.
- **Review.** Before the final reply is spoken, Decider compares it with the steps that were really performed. If the task is unfinished, or Alfred gives up too early, he continues. He is told to look up the method online or to combine the actions differently. If Codex is installed, giving up leads to an [offer to ask Codex](#help-from-codex) instead. Only a confident objection (0.8) prolongs a task, at most three times, and never twice without a new step in between.
- **Limits.** A task ends after 20 steps, 300 seconds or five failures in a row. The time is checked between steps. Alfred then says what is done and what is missing.
- **Speaking meanwhile.** Decider judges each new message. "Stop" or a correction ends the task before its next step. Anything else is answered when the task is finished.
- **Your browser.** A page opens in a new tab or replaces the one in the current tab of a browser window, for example for the next video. For that Alfred brings the window to the front and enters the address in its address bar (`alfred/browser_window.py`); nothing is typed if the address bar does not have the focus. A video that was already opened in this session is not opened again.
- **Boundaries.** Alfred can use only the actions in `alfred/action_catalog.json`. He does not write scripts himself; for that he can ask [Codex](#help-from-codex), whose scripts he can run again later. Confirmations work as before, also in the middle of a task, and something you said before the question was asked does not count as consent. Opening a script or program file always asks first, also when it was found by name.

The log shows each step as `[ACTIONS]` with its duration, so a step that hangs is visible.

## Learned skills

There are no prepared skills or command phrases. Alfred learns every skill from a request that he fulfilled.

After a task that Decider judged as finished, Alfred saves its successful steps as a skill in `.alfred_state/skills`, one readable JSON file each.

1. **Saving.** The literal steps are stored at once. Process numbers and other values that expire are never stored.
2. **Generalizing.** While Alfred is idle, the LLM turns the steps into a template. Parts of the request become inputs ("a video about **cats**"), and values that must be found anew, such as a link from search results, are marked `$decide`. The template is accepted only if it gives exactly the steps that worked. Otherwise the literal steps stay.
3. **Recognizing.** Decider looks for a skill with the same goal and then decides how well it fits:
   - *same*, or only other input values: the steps run without planning. The LLM reads the new values and plans only `$decide` values.
   - *similar*: the old steps are given to the planner as a recipe, and it adapts them.
   - *different*, or no skill: normal planning.

   The planner also sees all learned skills, so it finds the right one if this quick choice missed it.
4. **Correcting.** If a skill does not work, normal planning takes over, and the way that worked replaces it. A skill that fails twice is forgotten. If you say that the last task was not really done, what was learned from it is forgotten at once, and Alfred looks for another way.

A request that makes sense only in its conversation, such as "the next one", is not saved.

A skill gives no extra rights: every step passes the same checks, and confirmations are asked each time. Tasks that fill in web forms are not learned, because the text may be a password. Answers to plain questions are not learned either.

Ask "what have you learned?" or "forget that skill", or delete the file while Alfred is closed. `ALFRED_SKILLS=0` turns skills off. Alfred keeps 60 learned skills and drops those unused for longest.

## Getting used to your voice

The speech recognition model itself does not change. Alfred learns around it (`alfred/hearing.py`):

1. **Before acting**, Decider judges whether a part of a spoken request was misheard. It sees the words that GigaAM was unsure of and similar earlier mistakes. Only if it finds one, the LLM puts that part right, with your apps, folders, the conversation and what Alfred remembers. The log shows `[HEARING] Recognized «…», understood «…»`. Typed text is never changed, and neither is an answer to "shall I do it?": consent counts only as it was recognized.
2. **In the pauses**, the LLM compares the last phrases with how the conversation went on. If you repeated a request in other words, it stores what was misheard and what it meant in `.alfred_state/hearing.json`. The heard part must stand in your phrase, and the meaning in the conversation, the actions or the memory. A lesson that proves wrong is dropped.

**Recordings.** Requests that Alfred accepted as meant for him are saved in `.alfred_state/voice_samples` as Opus files, about 13 MB for an hour of speech, each with a text file that says what was recognized and what was really said. They are meant for training the recognition model on your voice later; no such training exists yet. Speech to other people, speech while Alfred is talking and phrases over 30 seconds are not saved. The files stay on this computer and out of Git. At 500 MB the oldest are deleted.

Ask "what have you learned about my voice?" or "delete the recordings of my voice", or delete the files yourself. `ALFRED_SAVE_VOICE=0` stops the recordings, `ALFRED_HEARING=0` turns all of this off.

## Help from Codex

Alfred offers to hand a task to Codex CLI in two cases:

- **At once**, when he knows no skill for the task and Decider is confident (0.8) that it is too complex for his own actions, such as converting media or processing many files. Answer "do it yourself" if you want him to try anyway. `ALFRED_CODEX_FIRST=0` turns this off.
- **After a failure**: he gives up, three steps in a row fail, or a limit is reached.

Simple tasks stay with Alfred, and so do tasks that delete or overwrite files, pay or send something, because he confirms each of their steps. He always reads out the exact text he would send, and nothing is sent before you agree. You can also ask for Codex directly.

- Codex works in its own console window, in the background. Alfred announces the result. "Stop Codex" ends it, and so does a limit of 15 minutes.
- Its commands run in Codex's sandbox, which can write only to `.alfred_state/codex` and the temporary folder. This needs the Windows sandbox to be set up in Codex (`[windows] sandbox` in `~/.codex/config.toml`); without it, the sandbox is read-only. Codex itself reviews requests to go beyond it (`--approve-for-me`).
- **Next time Alfred does it himself.** Codex is told to solve the task with a Python script whose inputs are parameters, and to describe it. Alfred keeps a copy in `.alfred_state/skills/scripts` as a skill. A similar request with other values then runs this script directly, without Codex and without internet, unless the script itself needs it.
- Alfred asks before each run and names the script, its files and every input that differs from the first time. All inputs are in the log. A folder or file may be given by its spoken name if it lies beside the one used before. Inputs that you do not mention keep their earlier value. The script runs with your rights and outside Codex's sandbox. Its name contains the hash of its content, so a changed file is not run. "Stop" ends it, and so does a limit of 15 minutes. If you ask something else meanwhile, the script goes on in the background and Alfred announces its result.
- If the script fails, Alfred tries his own actions and then offers Codex again. The new script replaces the old one.
- If Codex says that no script can do the task, Alfred remembers only whom to ask. Such a repetition goes to Codex.
- If you restart Alfred meanwhile, Codex continues, but the result is not announced.

This is separate from `run_codex`, which changes Alfred's own code without a sandbox and restarts him.

## Wake phrase

The knock listener starts Alfred when it hears "Тук-тук, Альфред" or "Knock knock, Alfred". It always runs on the CPU.

- `whisper` (default): Whisper Tiny transcribes all speech and looks for the phrase.
- `hybrid`: a very small openWakeWord network waits for the name "Alfred". Only then does Whisper check the last three seconds for the whole phrase.
- `openwakeword`: the network decides alone. Use it only with a model trained for the whole phrase. The supplied one reacts to the name by itself.

To turn on the hybrid mode:

```powershell
setup_models.bat --only wakeword
setx ALFRED_KNOCK_BACKEND hybrid
knock_listener\stop_knock_listener.bat
```

Then open a new console and run `knock_listener\start_knock_listener.bat`. The setup also installs the `openwakeword` package in the Python that runs the listener.

The `alfred` model is a community one, trained on English speech. If it misses the Russian "Альфред", the phrase does not work, because Whisper is never asked. `knock_listener/alfred_knock_listener.log` shows every detection with its score. Lower the threshold, or return to `whisper` with `setx ALFRED_KNOCK_BACKEND whisper`. If files or the package are missing, the listener uses Whisper by itself.

## GPU memory

Decider, OmniVoice and the LLM stay loaded. The LLM loads last, and llama.cpp places as many layers on the GPU as the free memory allows.

An image request states how much memory it needs (`alfred/resources.py`). If that much is not free, the LLM is moved out first and the voice second. The voice returns right after the job, and the LLM loads in the background. Requests that need it wait for it. Models return even if the job fails. Decider always stays.

Image models leave RAM after ten idle minutes. Set `ALFRED_RESIDENCY_LLM=pinned` or `ALFRED_RESIDENCY_TTS=pinned` to keep a model on the GPU during image generation.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `ALFRED_LLM_BACKEND` | `auto` | `auto`, `llamacpp` (both fall back to Ollama) or `ollama` |
| `ALFRED_LLM_CTX` | `16384` | llama.cpp context size |
| `ALFRED_LLM_GPU_LAYERS` | `auto` | a number fixes the layer count |
| `ALFRED_LLM_FLASH_ATTENTION` | `on` | |
| `ALFRED_LLM_KV_CACHE_TYPE` | `q8_0` | `f16` uses twice the memory |
| `ALFRED_MTP`, `ALFRED_MTP_DRAFT_DEPTH` | `1`, `3` | speculative decoding |
| `ALFRED_LLAMACPP_PORT` | `45772` | listens on 127.0.0.1 only |
| `ALFRED_LLAMACPP_EXE`, `_MODEL`, `_MMPROJ`, `_DRAFT` | pinned files | use your own files |
| `ALFRED_OLLAMA_NUM_CTX` | `0` | `0` keeps Ollama's default |
| `ALFRED_CHAT_THINKING` | `0` | reason before spoken replies |
| `ALFRED_DECIDER_SENSITIVE_PROBABILITY` | `0.8` | minimum certainty for confirmations; lower values are ignored |
| `ALFRED_ASR_BACKEND` | `gigaam-v4` | `gigaam-v4`, `gigaam-multilingual`, `whisper-turbo`, `whisper` |
| `ALFRED_ASR_THREADS`, `ALFRED_ASR_QUANTIZATION` | `4`, `int8` | GigaAM only |
| `ALFRED_ASR_LANGUAGE` | empty | fixes the language of `gigaam-multilingual` |
| `ALFRED_FAST_END_SILENCE_SECONDS` | `0.8` | `0` disables the early end |
| `ALFRED_PARTIAL_INTERVAL_SECONDS` | `1.0` | `0` disables partial text |
| `ALFRED_TTS_STEPS` | `16` | fewer is faster, more may sound better |
| `ALFRED_TTS_VOICE_CACHE_DIR` | `.alfred_state/voice` | delete the folder to get a new voice |
| `ALFRED_IMAGE_BACKEND` | `auto` | `auto`, `flux`, `zimage` |
| `ALFRED_FLUX_WIDTH`, `_HEIGHT`, `_STEPS` | `1024`, `1024`, `4` | `ALFRED_IMAGE_*` still applies to Z-Image |
| `ALFRED_FLUX_OFFLOAD` | `model` | `sequential` needs less GPU memory, `none` is fastest |
| `ALFRED_FLUX_REQUIRED_MB` | `10500` | free GPU memory requested before loading |
| `ALFRED_AGENT_MAX_STEPS`, `ALFRED_AGENT_MAX_SECONDS` | `20`, `300` | limits of one [long task](#long-tasks) |
| `ALFRED_SKILLS`, `ALFRED_SKILLS_DIR` | `1`, `.alfred_state/skills` | [learned skills](#learned-skills) |
| `ALFRED_HEARING`, `ALFRED_HEARING_PATH` | `1`, `.alfred_state/hearing.json` | [learning what is misheard](#getting-used-to-your-voice) |
| `ALFRED_SAVE_VOICE`, `ALFRED_VOICE_SAMPLES_DIR`, `ALFRED_VOICE_SAMPLES_MAX_MB` | `1`, `.alfred_state/voice_samples`, `500` | recordings for later training |
| `ALFRED_CODEX_FIRST` | `1` | offer [Codex](#help-from-codex) at once for new complex tasks |
| `ALFRED_VANE_EMBED_MODEL` | `qwen3-embedding:0.6b` | |
| `ALFRED_KNOCK_BACKEND` | `whisper` | `whisper`, `hybrid` or `openwakeword`, see [Wake phrase](#wake-phrase) |
| `ALFRED_KNOCK_WAKEWORD_MODELS` | `alfred.onnx` from setup | comma-separated `.onnx` files |
| `ALFRED_KNOCK_WAKEWORD_THRESHOLD` | `0.3` in hybrid mode, otherwise `0.5` | lower reacts more often |
| `ALFRED_MODELS_DIR` | `.local_services/models` | where setup stores weights |

## Benchmarks

Close Alfred, games and other programs that use the GPU. Each command loads only what it measures and saves JSON in `.local_services/benchmarks`.

```powershell
.venv\Scripts\python.exe scripts\benchmark.py llm --backend ollama
.venv\Scripts\python.exe scripts\benchmark.py llm --backend llamacpp
.venv\Scripts\python.exe scripts\benchmark.py decider --gguf-file decider-4b-v2.1-Q4_K_M.gguf
.venv\Scripts\python.exe scripts\benchmark.py decider
.venv\Scripts\python.exe scripts\benchmark.py pipeline --legacy-thinking
.venv\Scripts\python.exe scripts\benchmark.py compare OLD.json NEW.json
```

| Command | Measures |
|---|---|
| `llm` | cold start, first token, first speakable segment, tokens per second, valid JSON; for llama.cpp, each MTP draft depth |
| `decider` | intents, confirmations and addressing in Russian and English, latency, certainty of consent |
| `actions` | whether the first planned step is correct; nothing is executed |
| `record`, `asr` | your own recordings: word error rate, latency, cost and stability of partial text |
| `tts` | latency and real-time factor per step count; saves the audio so you can compare it by ear |
| `pipeline` | time to first audio by the old and new methods, and how fast generation stops |
| `image` | loading, generation and editing |
| `system` | hardware, package versions, installed models |

Results contain the median and p95. GPU memory is measured for the whole card.

Other LLMs can be compared without changing Alfred: `llm --backend ollama --model gemma4:26b`, or `llm --backend llamacpp --model D:\models\other.gguf`.

Choose `ALFRED_MTP_DRAFT_DEPTH` and `ALFRED_TTS_STEPS` from these results. The defaults come from upstream documentation and from the previous Alfred version.

### Check Decider v3 first

Version 3 is calibrated differently from 2.1 and reports lower probabilities. A confirmation needs at least 0.8, so a plain "yes" could be refused. That is safe, but annoying. In the `decider` report:

- `false_approvals` must be `0`;
- `consent not accepted` in `mistakes` means a real "yes" was refused.

If consent is refused, use v2.1, or the Q8_0 file that its author recommends (4.5 GB). The threshold cannot be lowered.

## Safety

- A confirmation applies to one exact action. The target is checked again before execution, and any other request cancels it.
- Text from web pages, files and screenshots is passed to the model as data. The planner is told not to follow instructions in it. Destructive actions need your confirmation regardless.
- `llama-server` listens on 127.0.0.1, refuses requests from web pages and stops together with Alfred.
- The LLM, the llama.cpp build and Decider have fixed versions and SHA-256 hashes. GigaAM weights are compared with the hashes on Hugging Face. A file that does not match is not installed.

## Known limits

- **Not benchmarked yet.** Automated tests use fake models. One real session on an RTX 5070 Ti confirmed that llama.cpp, MTP, Decider v3 and speech work together. In a second one Codex solved a task and Alfred saved the script, but he could not repeat it. The fixes for that have only been tested with fake models.
- **CUDA build.** The default llama.cpp build uses CUDA 13.5. If it does not start on your driver, Alfred uses Ollama. Try `setup_models.bat --only llm --cuda 12.4`.
- **Partial text** comes from recognizing the growing recording again. GigaAM's native streaming needs package versions that conflict with Alfred's environment.
- **Languages.** GigaAM v4 recognizes Russian and English. For others use `gigaam-multilingual` or `whisper-turbo`. Neither GigaAM model lists Ukrainian, so use Whisper for it.
- **Hotwords** (`ALFRED_ASR_HOTWORDS`) work only with Whisper.
- **Wake word.** No ready-made openWakeWord model knows "Тук-тук, Альфред", so Whisper Tiny remains the default. The hybrid mode has not been tried with a real voice.
- **Vane** uses a fixed similarity threshold and adds no query instruction, so `qwen3-embedding` may rank results differently there. Alfred checks answers against the sources either way.
- **Semantic memory.** `alfred/embeddings.py` contains an index that rebuilds itself when the embedding model changes. Alfred's memory does not use it: all facts fit into the context, and the LLM itself searches the old conversations.
- **An interrupted reply** stays in the conversation history as generated so far, which can be slightly more than was heard.
