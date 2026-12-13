"""Local speech-to-speech: mic or text -> voice isolator -> Kitten-ASR (with emotion marks) -> Qwen3.8-27B
(llama-server) -> KittenTTS 2 (an expressive voice the LLM's emotion tags steer) -> speakers.

  bash run.sh                      talk through the system mic (Ctrl-C quits); typed lines are answered too
  bash run.sh --headphones         same, and talking over the reply interrupts it (headphones: it must not hear itself)
  bash run.sh --aec                the same on speakers, with echo cancellation (experimental)
  bash run.sh IN.wav OUT.wav       one turn from a recording, with timings
  bash run.sh "question" OUT.wav   one turn from typed text
Env: S2S_VOICE, S2S_ASR and S2S_TTS (a model folder or Hugging Face repo id), S2S_LLM (chat-completions URL), S2S_MODEL,
     S2S_ASR_URL (chat-completions URL of a llama-server holding the ASR as GGUF: it transcribes instead of torch),
     S2S_TTS_URL (URL of a tts_server.py, the expressive voice on vLLM: it speaks instead of torch; run.sh sets it
     on Linux with an NVIDIA GPU) and S2S_ISOLATE=0 (skip the voice isolator).
     The fast fallback voice: S2S_TTS=models/kitten-tts-2-nano (its own default voice; emotion tags are removed).
"""
import base64, collections, io, itertools, json, math, os, queue, re, sys, threading, time
from pathlib import Path

import httpx, numpy as np, soundfile as sf

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "config.json").read_text())
ASR = os.environ.get("S2S_ASR") or str(ROOT / CFG["asr"]["path"])
ASR_URL = os.environ.get("S2S_ASR_URL")  # set: that server transcribes and the torch ASR is not loaded
TTS = os.environ.get("S2S_TTS") or str(ROOT / CFG["tts"]["path"])  # the one place the voice is picked; nano: "tts_fast"
TTS_URL = os.environ.get("S2S_TTS_URL")  # set: that server speaks for the expressive voice, which is not loaded here
VOICE = os.environ.get("S2S_VOICE")  # unset: the voice config.json names for the model loaded
LLM = os.environ.get("S2S_LLM", "http://127.0.0.1:8093/v1/chat/completions")
MODEL = os.environ.get("S2S_MODEL", "qwen3.8:27b")  # llama-server ignores the name; Ollama and LM Studio need one
LANGUAGE = "English"  # the bundled voice is English; telling the ASR saves it a guess
# The server caches the system prompt: any change to it (a new summary) costs one full re-read of the conversation.
SYSTEM = ("You are a voice assistant in a spoken conversation. You hear the user through speech recognition, so their "
          "words may contain small mistakes. The recognizer also marks how they spoke: a span like [Happy]...[/Happy] "
          "or [Whisper]...[/Whisper] gives the emotion or delivery of those words, ((word)) is emphasis, and tags like "
          "[laugh], [sigh] or [pause_long] are sounds and pauses. Read their mood from these marks; never repeat the "
          "marks back. Your reply is read aloud by an expressive voice. Begin every reply with exactly one of these "
          "tags to set its tone: [mundane] [joyful] [excited] [tender] [sad] [contemplative] [surprised] [nervous] "
          "[stern] [angry]. Where a person would, you may add <laugh>, <sigh>, <gasp>, <giggle> or <um>, "
          "and (((word))) to stress one word. Use them sparingly. Answer in two or three short spoken sentences, "
          "each under about fifteen words. No lists, no markdown, no emoji.")
# A user message, so it outranks the system prompt's style rules for this one answer. The notes have to begin with
# "The user" (compact() checks): asked more loosely, the LLM wrote "Marguerite lives in Lisbon" in one summary and
# "User lives in Lisbon" in the next, which lost the name in 12 of 48 of bench_context.py's conversations.
SUMMARIZE = ("Pause the conversation. For your own memory, write notes on everything above in under 80 words, "
             "beginning with the words \"The user\". Start from the summary in your instructions, if there is one, and "
             "keep every fact it holds about the user: their name and what they told you about themselves come first "
             "and are never dropped; old small talk may be. Then what they asked for, what was decided, their mood, "
             "and anything left open. Write the notes themselves, as plain sentences: no tags, no greeting, and do not "
             "address the user.")
KEEP = 4            # newest messages kept word for word when the rest is summarized
CTX_TOKENS = 2000   # above this the conversation is summarized when nobody is talking
CTX_MAX = 5000      # above this a new turn waits for the summary; keep well under run.sh's -c 8192
SUMMARY_TOKENS = 120
IDLE_S = 0.5        # the worker counts as idle after this long without a turn to answer
NOISY = 0.06        # the isolator runs when the turn's last 0.15 s is louder than this share of its overall level:
                    # there is background to remove; 0 = always
QUIET = 0.1         # if the isolator kept less than this share of the turn's level there was no voice in it
REFERENCE = True    # False: the big voice is about 20% faster, at some cost to how closely it keeps the voice
THREADS = 4         # CPU threads for the small ONNX models (turn detector, nano voice): more is not faster, and
                    # inside a container ONNX Runtime would start one per host core (128 on a 31-CPU quota: 8x slower)
# The big voice's markup (kittenml.kittentts2.text): one leading mood per call, inline events. Any other tag is spoken.
MOODS = {"mundane", "nervous", "tender", "angry", "excited", "stern", "sad", "contemplative", "surprised", "joyful"}
EVENTS = {"pause", "sigh", "gasp", "laugh", "giggle", "sob", "scoff", "growl", "um", "gulp"}
FIRST_WORDS = 4  # the reply's first chunk may end at a comma after this many words, so audio starts sooner; 0 = never
CLAUSE_WORDS = 6  # later chunks may end at a comma after this many words: a slow LLM takes seconds to finish a long
                  # sentence; 0 = only at sentence ends
PAUSE_S = 0.15   # silence after each spoken sentence (a third of it after a comma)

# Turn-taking knobs. Raise SOFT_S / DONE_S if it answers too eagerly, VAD_ON in a noisy room.
MIC_SR = 16000
BLOCK = 512                  # 32 ms: the only block size Silero VAD takes at 16 kHz
VAD_ON, VAD_OFF = 0.5, 0.35  # speech starts above ON and lasts until it drops below OFF (Silero's defaults)
MIN_SPEECH_S = 0.25          # shorter bursts (clicks, coughs) are not a turn
PRE_S = 0.3                  # audio kept from just before speech was detected
SOFT_S = 0.2                 # this much quiet and the reply is started in the background, on the bet that you are done
DONE_S, MORE_S = 0.8, 2.0    # quiet that ends your turn when you sound finished / unfinished
BARGE_S = 0.5                # this much speech over the reply interrupts it (--headphones)...
AEC_BARGE_S = 0.8            # ...more with --aec: leftover echo comes in shorter bursts than a real interruption...
GUARD_S = 0.3                # ...and never while the reply is only just starting
TAIL_S = 0.3                 # the room still echoes the reply for this long after it ends


def llm_tokens(messages, max_tokens=1000):
    # Qwen's sampling for replies without thinking. No presence penalty: it would punish the tags and full stops
    # this pipeline relies on.
    body = {"model": MODEL, "messages": messages, "stream": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},  # no thinking: llama.cpp's switch...
            "reasoning_effort": "none"}                          # ...and the one Ollama and others read
    # 300 s: a turn can queue behind a summary, or follow a full re-read of the conversation.
    with httpx.stream("POST", LLM, json=body, timeout=300) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                for choice in json.loads(line[6:]).get("choices") or []:
                    if tok := choice["delta"].get("content"):
                        yield tok


def size(messages):
    """Rough token count of a conversation.

    ponytail: 3 characters a token overestimates English, which errs towards summarizing early; the server's own
    token counts (usage.prompt_tokens) are the upgrade.
    """
    return sum(len(m["content"]) for m in messages) // 3


def clean(s, big):
    """What the voice is given of an LLM sentence: only the markup the big voice understands, none for the nano voice.

    Anything else in brackets would be read aloud ("[happy]" -> "Happy,", "((actually))" -> "(, actually,)").
    """
    s = re.sub(r"\[[^\[\]]*\]|[*_`#]", " ", s)  # every [tag] (reply() puts the mood back in front) and markdown
    # A kept event gets a space on both sides: glued to a word ("<gasp>Congratulations!") it garbles the voice.
    s = re.sub(r"<(/?\w+)>", lambda m: f" {m[0].lower()} " if big and m[1].lower() in EVENTS else " ", s)
    s = re.sub(r"\({2,}([^()]{1,80})\){2,}", "\ue000\\1\ue001" if big else r"\1", s)  # ((x)) or (((x))): emphasis
    # A span the comma split cut in half leaves strays; then the private-use sentinels become the voice's emphasis.
    s = re.sub(r"[()]", " ", s).replace("\ue000", "(((").replace("\ue001", ")))")
    s = re.sub(r"\s+([,.!?;:])", r"\1", s)  # "word ." once a tag between them is gone
    return re.sub(r"\s+", " ", s).strip()


def sentences(tokens):
    """Yield each sentence as soon as the LLM finishes it, so speech starts before the reply is done.

    The very first chunk may also end at a comma: a short opening clause gets audio out sooner. Later chunks may too,
    once the clause is CLAUSE_WORDS long, so the voice is not left waiting for the end of a long sentence.
    """
    buf, first = "", True
    for tok in tokens:
        buf += tok
        while True:
            words = FIRST_WORDS if first else CLAUSE_WORDS
            cut = next((m.end() for m in re.finditer(r"([.!?,;:])\s+", buf) if m[1] in ".!?"
                        or words and len(buf[:m.start()].split()) >= words), None)
            if cut is None:
                break
            if re.search(r"\w", buf[:cut]):  # a stray "." is not something to say
                yield buf[:cut].strip()
                first = False
            buf = buf[cut:]
    if re.search(r"\w", buf):
        yield buf.strip()


def turns(frames, complete=lambda audio: True, barge=0.0, soft=SOFT_S, done=DONE_S, more=MORE_S):
    """Turn-taking over (block, speech_probability, bot_is_speaking) frames. Yields
      ("soft", audio)   the user paused: start answering this audio in the background
      ("cancel", None)  ...but they kept talking: drop that attempt
      ("commit", None)  ...and they stayed quiet: let the answer play
      ("barge", None)   they talked over the bot for `barge` seconds: stop it (0: the bot cannot be interrupted)
    `complete(audio)` says whether the turn sounds finished, which picks the wait: `done` or `more` seconds of quiet.
    """
    n = lambda seconds: round(seconds * MIC_SR / BLOCK)
    pre = collections.deque(maxlen=n(PRE_S))
    buf = grace = None  # buf: the turn's blocks so far; grace: quiet blocks that end it, set once it has paused
    loud = quiet = bot = 0
    over = False        # the turn began while the bot was speaking
    for x, p, speaking in frames:
        bot = bot + 1 if speaking else 0
        if buf is None:  # idle: wait for speech
            pre.append(x)
            if p >= VAD_ON and (not speaking or barge and bot > n(GUARD_S)):
                buf, grace, loud, quiet, over = list(pre), None, 1, 0, speaking
            continue
        buf.append(x)
        over = over and speaking
        if grace is None:  # speech: wait for a pause
            loud, quiet = (loud + 1, 0) if p >= VAD_OFF else (loud, quiet + 1)
            if over and loud >= n(barge):
                yield "barge", None
                over = False
            if quiet < max(1, n(soft)):
                continue
            if over or loud < n(MIN_SPEECH_S):  # an "mm-hm" over the bot, or a click: not a turn
                buf = None
                pre.clear()
                continue
            audio = np.concatenate(buf)
            yield "soft", audio
            grace = n(done if complete(audio) else more)
        elif p >= VAD_ON:  # paused, but they kept talking
            yield "cancel", None
            grace, quiet, loud = None, 0, loud + 1
            continue
        else:
            quiet += 1
        if quiet >= grace:  # quiet for long enough: the turn is over
            yield "commit", None
            buf = None
            pre.clear()


def silero():
    """speech(block) -> the probability that a BLOCK-sample block of 16 kHz audio contains speech (Silero VAD)."""
    import torch
    threads = torch.get_num_threads()
    from silero_vad import load_silero_vad  # importing it sets torch to one thread, which would slow the ASR: undo
    torch.set_num_threads(threads)
    model = load_silero_vad(onnx=True)
    return lambda block: model(torch.from_numpy(np.ascontiguousarray(block)), MIC_SR).item()


def smart_turn():
    """complete(audio) -> whether a 16 kHz turn sounds finished, judged on its last 8 s by Smart Turn v3.2."""
    import onnxruntime as ort
    from transformers import WhisperFeatureExtractor
    features = WhisperFeatureExtractor(chunk_length=8)
    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    session = ort.InferenceSession(str(ROOT / CFG["turn"]["path"]), options, providers=["CPUExecutionProvider"])
    window = 8 * MIC_SR

    def complete(audio):
        audio = np.pad(audio[-window:], (max(0, window - len(audio)), 0))  # the model wants the silence in front
        x = features(audio, sampling_rate=MIC_SR, return_tensors="np", padding="max_length", max_length=window,
                     truncation=True, do_normalize=True).input_features.astype(np.float32)
        return float(session.run(None, {"input_features": x})[0].ravel()[0]) > 0.5
    return complete


def isolator():
    """isolate(audio, sr) -> the same audio with only the voice left (Inworld's voice isolator; cuda, mps or cpu)."""
    import torch
    from inworld import voice_isolation  # imported here: S2S_ISOLATE=0 runs without the package
    model = voice_isolation.VoiceIsolator(str(ROOT / CFG["isolate"]["path"]))

    def isolate(audio, sr=MIC_SR):
        try:
            return model.isolate(audio, sr)
        finally:  # also after running out of memory
            # Its activations are the pack's largest transient allocation, and torch would keep them cached: the LLM
            # server needs that memory more.
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif torch.backends.mps.is_available():
                torch.mps.empty_cache()
    return isolate


class Player:
    """One continuous output stream. Every reply attempt has a number; only the committed one is heard.

    Audio can be queued for an attempt before anyone knows whether the user has finished: it is held until
    commit(), dropped once a newer attempt exists, and cut off by flush().
    """

    def __init__(self, sr):
        self.sr, self.lock, self.q = sr, threading.Lock(), collections.deque()
        self.gen = 0            # the newest attempt; older ones are stale
        self.gate = None        # the attempt allowed to play
        self.committed = set()
        self.pending = set()    # attempts handed to the worker that it has not finished
        self.heard = {}         # attempt -> its sentences that reached the speakers, for said()
        self.lines = []         # (attempt, text) lines to print once the attempt is committed
        self.t_first = None     # when the committed attempt's first sample went out
        self.t_last = 0.0       # when the latest sample went out
        self.tail = np.zeros(0, np.float32)  # the fade-out of a sentence flush() cut short, still to play

    def push(self, gen, text, wav):
        with self.lock:
            self.q.append([gen, text, wav, 0])

    def say(self, gen, line):
        """Print a line belonging to an attempt: now if it is committed, otherwise when it is."""
        with self.lock:
            held = gen not in self.committed
            if held:
                self.lines.append((gen, line))
        if not held:
            print(line)

    def commit(self, gen):
        with self.lock:
            if gen in self.committed:
                return
            self.gate, self.t_first = gen, None
            self.committed.add(gen)
            lines, self.lines = [line for g, line in self.lines if g == gen], []
        for line in lines:
            print(line)

    def flush(self):
        with self.lock:
            if self.q and self.q[0][0] == self.gate and self.q[0][3]:  # mid-sentence: a hard stop clicks, fade it out
                _, _, wav, pos = self.q[0]
                tail = wav[pos:pos + self.sr // 100]                  # 10 ms
                self.tail = tail * np.linspace(1, 0, len(tail), dtype=np.float32)
            self.q.clear()
            self.gate = None

    def fill(self, out):
        """The audio callback: write the next len(out) samples, silence where nothing may play."""
        out[:] = 0
        with self.lock:
            i = j = min(len(out), len(self.tail))  # what is left of a fade-out goes first
            out[:i], self.tail = self.tail[:i], self.tail[i:]
            while i < len(out) and self.q:
                item = self.q[0]
                gen, _, wav, pos = item
                if gen != self.gate:
                    if gen >= self.gen:
                        break            # the newest attempt, not committed yet: hold it
                    self.q.popleft()     # stale
                    continue
                if pos == 0:
                    self.heard.setdefault(gen, []).append(item)
                k = min(len(out) - i, len(wav) - pos)
                out[i:i + k] = wav[pos:pos + k]
                item[3], i = pos + k, i + k
                if item[3] == len(wav):
                    self.q.popleft()
            if i:
                self.t_last = time.monotonic()
            if i > j:  # a fade-out belongs to the attempt that was cut, not to the one now committed
                self.t_first = self.t_first or self.t_last

    def speaking(self):
        """True while the committed reply is being generated or played, and for TAIL_S after its last sample."""
        with self.lock:
            busy = self.gate is not None and (self.gate in self.pending or any(i[0] == self.gate for i in self.q))
        return busy or time.monotonic() - self.t_last < TAIL_S

    def said(self, gen):
        """What was actually played of attempt `gen`.

        ponytail: the TTS gives no word timings, so an interrupted sentence is cut in proportion to its audio.
        """
        with self.lock:
            words = []
            for _, text, wav, pos in self.heard.pop(gen, []):
                w = text.split()
                k = len(w) if pos >= len(wav) else round(len(w) * pos / len(wav))
                words += w[:k] + ["—"] * (0 < k < len(w))
        return " ".join(words)


class RemoteTTS:
    """The expressive voice in another process (tts_server.py: kittenml's vLLM backend), with kittenml's generate()."""

    def __init__(self, url):
        self.url = url
        self.sample_rate = httpx.get(f"{url}/health", timeout=10).json()["sample_rate"]

    def generate(self, text, **kw):
        r = httpx.post(self.url, json={"text": text, **kw}, timeout=120)
        r.raise_for_status()
        return np.frombuffer(r.content, "<f4")


class S2S:
    """The models and the conversation so far.

        bot = S2S()                                  # needs the LLM server (run.sh starts one)
        for sentence, wav in bot.reply("Hello!"):    # or bot.reply((waveform, sample_rate))
            ...                                      # wav: float32 at bot.sample_rate
        bot.compact()                                # between turns: summarize the old part of a long conversation
    """

    def __init__(self, voice=VOICE, device=None):
        import torch
        from kittenml import KittenTTS
        from kittenml.kittenasr import KittenASR  # needs transformers<5 (kittenml 0.9.9 breaks on 5.x)
        from kittenml.repo import resolve_repo
        device = device or ("mps" if torch.backends.mps.is_available() else None)  # None: kittenml picks cuda or cpu
        # Half precision on the Apple GPU: same transcripts, about 20% faster.
        self.asr = None if ASR_URL else KittenASR(ASR, device=device, dtype=torch.float16 if device == "mps" else None)
        self.big = resolve_repo(TTS)[2].get("type") == "KITTEN2"  # KITTEN2_TINY: the nano voice, no markup
        if self.big and TTS_URL:
            try:
                self.tts = RemoteTTS(TTS_URL)
            except httpx.ConnectError:
                raise SystemExit(f"No voice server at {TTS_URL}: run.sh starts one, or unset S2S_TTS_URL.") from None
        elif self.big:
            decoder = ROOT / CFG["tts"]["decoder"]["path"]
            if decoder.exists():  # its one Hub call fetches this decoder: hand it the bundled copy, so it loads offline
                from kittenml.kittentts2 import vocoder
                vocoder.hf_hub_download = lambda **kw: str(decoder)
            # MLX on Apple Silicon, torch elsewhere. MLX arrays belong to the thread that made them: building the
            # model here and calling generate() from the worker thread is the combination that works.
            self.tts = KittenTTS(TTS, backend="auto")
        else:
            self.tts = KittenTTS(TTS)  # the nano voice refuses backend="auto"
            self.tts.threads = THREADS  # KittenTTS() does not pass it on; the first generate() reads it
        self.voice = voice or CFG["tts" if self.big else "tts_fast"]["voice"]  # the nano has no Claire
        self.sample_rate = self.tts.sample_rate
        self.isolate = None if os.environ.get("S2S_ISOLATE") == "0" else isolator()
        self.history = [{"role": "system", "content": SYSTEM}]
        # The first call of each model pays one-time setup (seconds for the TTS): pay it now, not mid-turn.
        self.speak("Ready.")
        try:
            self.hear(np.zeros(MIC_SR, np.float32))  # all zeros: isolated (NOISY) and never gated (QUIET)
        except httpx.ConnectError:
            raise SystemExit(f"No ASR server at {ASR_URL}: run.sh starts one from ASR_MODEL and ASR_MMPROJ.") from None
        try:
            for _ in llm_tokens(self.history + [{"role": "user", "content": "Hi"}], max_tokens=1):
                pass  # the server now has the system prompt cached
        except httpx.ConnectError:
            raise SystemExit(f"No LLM server at {LLM}: `bash run.sh` starts one, or point S2S_LLM at yours.") from None

    def hear(self, audio, sr=MIC_SR):
        """Speech (a float32 waveform) -> text with the ASR's marks of how it was said, or "" if it holds no words.

        A turn with background noise is isolated first; if the isolator keeps less than QUIET of it, it was only
        background and the ASR (which invents words on silence) is skipped. self.took: (isolation, ASR) seconds of
        the last call, isolation 0 if it was skipped.
        """
        from kittenml.kittenasr import plain_text
        from kittenml.kittenasr.enriched import ACCENT_RE
        rms = lambda x: np.sqrt(np.mean(np.square(x)))
        t0, iso = time.perf_counter(), 0.0
        level = rms(audio)
        # ponytail: the turn's last 0.15 s (the quiet that ended it) stands for its background, which misses
        # background that happens to pause there; a per-block noise estimate from the VAD's quiet blocks is the upgrade.
        if self.isolate and rms(audio[-int(0.15 * sr):]) >= NOISY * level:  # >=: all zeros still warm it up
            try:
                isolated = self.isolate(audio, sr)
            except RuntimeError as e:  # CUDA's OutOfMemoryError is one; MPS raises a plain one
                if "out of memory" not in str(e).lower():
                    raise
                print("[isolator skipped: not enough GPU memory next to the LLM and the voice. S2S_ISOLATE=0 turns it "
                      "off; S2S_TTS=models/kitten-tts-2-nano leaves room for it]")
                self.isolate = None  # for the rest of the session: no failing attempt each turn
            else:
                audio, iso = isolated, time.perf_counter() - t0
                if rms(audio) < QUIET * level:  # strict: all zeros are never gated
                    self.took = (iso, 0.0)
                    return ""
        t1 = time.perf_counter()
        if not ASR_URL:
            text = self.asr.transcribe_detailed((audio, sr), language=LANGUAGE)[0].enriched_text
        else:
            # The server is sent the prompt kittenml builds (system turn, audio, the language prefilled) and its answer
            # gets kittenml's own parsing, so both routes give the same marked text.
            # ponytail: the enriched checkpoint only; a plain Kitten-ASR GGUF wants an empty system turn.
            from kittenml.kittenasr import reference_context
            from kittenml.kittenasr.audio import parse_asr_output
            wav = io.BytesIO()
            sf.write(wav, audio, sr, format="WAV", subtype="PCM_16")
            messages = [{"role": "system", "content": reference_context()},
                        {"role": "user", "content": [{"type": "input_audio", "input_audio": {
                            "data": base64.b64encode(wav.getvalue()).decode(), "format": "wav"}}]},
                        {"role": "assistant", "content": f"language {LANGUAGE}<asr_text>"}]
            r = httpx.post(ASR_URL, json={"messages": messages, "temperature": 0, "max_tokens": 448}, timeout=60)
            r.raise_for_status()
            text = parse_asr_output(r.json()["choices"][0]["message"]["content"], LANGUAGE)[1]
        self.took = (iso, time.perf_counter() - t1)
        text = re.sub(r"\s+", " ", ACCENT_RE.sub("", text)).strip()  # the accent says nothing about this turn
        return text if re.search(r"\w", plain_text(text)) else ""  # a lone [breath] is not a turn

    def timing(self):
        """The last hear()'s times, for the console."""
        iso, asr = self.took
        if not self.isolate:
            return f"[ASR {asr:.2f}s]"
        return f"[isolation {f'{iso:.2f}s' if iso else 'skipped'}, ASR {asr:.2f}s]"

    def speak(self, text):
        """Text (with markup the voice understands, if it is the big one) -> float32 audio at self.sample_rate."""
        if not self.big:
            return self.tts.generate(text, voice=self.voice)
        # A single chunk otherwise gets a 1000-token budget, and short chunks are where the model is least stable.
        return self.tts.generate(text, voice=self.voice, max_new_tokens=max(200, 6 * len(text)),
                                 use_reference_prompt=REFERENCE)

    def tail(self):
        """Index where the newest KEEP messages start, moved forward to a user turn."""
        i = max(1, len(self.history) - KEEP)
        while i < len(self.history) and self.history[i]["role"] != "user":
            i += 1
        return i

    def compact(self, stop=lambda: False):
        """Fold everything before tail() into a summary kept in the system message.

        Returns False (and changes nothing) if it is not needed, `stop` cut it short, or the LLM's reply was not the
        notes it was asked for. The summary request is the whole conversation plus one question, so the server only
        reads the question, and an abandoned attempt costs the next turn nothing. The summary rolls: the previous one
        is part of what gets summarized.
        """
        i = self.tail()
        if i == 1 or size(self.history) <= CTX_TOKENS:
            return False
        toks = []
        for tok in llm_tokens(self.history + [{"role": "user", "content": SUMMARIZE}], SUMMARY_TOKENS):
            if stop():
                return False
            toks.append(tok)
        summary = clean("".join(toks), big=False)
        if not summary.startswith("The user"):  # a chat reply, or nothing: keep the history, try again after a turn
            return False
        was = size(self.history)
        self.history[:i] = [{"role": "system", "content": f"{SYSTEM}\n\nSummary of the conversation so far: {summary}"}]
        print(f"     [summarized: about {was} -> {size(self.history)} tokens]")
        for _ in llm_tokens(self.history + [{"role": "user", "content": "Hi"}], max_tokens=1):
            pass  # the server re-reads the shorter prompt now, not when the user next speaks
        return True

    def reply(self, x, stop=lambda: False):
        """Answer `x`: text, or speech as (waveform, sample_rate). Yields (sentence, wav) as each one is ready.

        Both sides of the exchange go into self.history. `stop` is polled so a caller can abandon the reply.
        Sentences keep the LLM's markup; the voice gets clean() of them, led by the reply's mood tag.
        """
        heard = x if isinstance(x, str) else self.hear(*x)
        if not heard or stop():
            return
        if size(self.history) > CTX_MAX:  # compact() was never called, or failed: one cut to the tail, not a sliding
            del self.history[1:self.tail()]  # trim, which would make the server re-read everything every turn
        self.history += [{"role": "user", "content": heard}, (bot := {"role": "assistant", "content": ""})]
        raw, mood = [], None
        tokens = itertools.takewhile(lambda _: not stop(), llm_tokens(self.history[:-1]))
        for s in sentences(raw.append(tok) or tok for tok in tokens):
            if stop():
                return
            if (m := re.match(r"\s*\[(\w+)\]", s)) and m[1].lower() in MOODS:
                mood = m[1].lower()  # the voice takes one mood per call: it leads every later sentence too
            text = clean(s, self.big)
            wav = np.zeros(0, np.float32)
            if re.search(r"\w", text):  # a bare "<laugh>." is still yielded, so it stays in what was said
                wav = self.speak(f"[{mood}] {text}" if self.big and mood else text)
            if stop():
                return
            bot["content"] = f"{bot['content']} {s}".strip()  # interrupted: what was synthesized
            pause = PAUSE_S if s[-1] in ".!?" else PAUSE_S / 3
            yield s, np.concatenate([wav, np.zeros(int(pause * self.sample_rate), np.float32)])
        if not stop():  # finished: token for token, so the next request re-renders it and the server's cache holds
            bot["content"] = "".join(raw).strip()


def converse(bot, frames, player, complete=lambda audio: True, barge=0.0, typed=None, **policy):
    """Hold a conversation over (block, speech_probability) frames until they end. Opens no audio devices.

    One worker thread does all the hearing, thinking and speaking, one attempt at a time. An attempt that is
    overtaken (player.gen moved on) stops at its next checkpoint; the ASR itself cannot be interrupted.
    """
    jobs = queue.Queue()

    def work():
        prev = before = tried = None  # the last attempt, the history as it was before it, and the last compact() try

        def settle():
            """Make the history final for the last attempt: gone if nobody heard it, cut to what was played if cut."""
            nonlocal prev
            if prev is None:
                return
            if prev not in player.committed:
                bot.history[:] = before  # nobody heard it: forget it
            elif bot.history[-1] is not before[-1]:  # it did add a reply (it adds nothing if it heard nothing)
                said, msg = player.said(prev), bot.history[-1]
                if said.split() != msg["content"].split():  # a reply heard out keeps its exact text, for the cache
                    msg["content"] = said  # remember only what was played
                if not msg["content"]:
                    bot.history.pop()
            prev = None

        while True:
            try:
                job = jobs.get(timeout=IDLE_S)
            except queue.Empty:  # idle: once the last reply has been heard out, history is final and may be summarized
                if prev is None or prev in player.committed and not player.speaking():
                    settle()
                    if tried != len(bot.history):  # one try per state of the conversation
                        tried = len(bot.history)
                        try:  # a new turn abandons the summary, unless the conversation is too long to go on without
                            bot.compact(stop=lambda: not jobs.empty() and size(bot.history) <= CTX_MAX)
                        except Exception as e:
                            print(f"[summary failed: {e!r}]")
                continue
            if job is None:
                break
            gen, x = job
            settle()  # settle the last attempt before starting another
            if gen == player.gen:  # otherwise the user kept talking: already stale
                prev, before = gen, list(bot.history)
                try:
                    heard = x if isinstance(x, str) else bot.hear(x)
                    if not isinstance(x, str):
                        player.say(gen, f"you: {heard}  {bot.timing()}")
                    for s, wav in bot.reply(heard, stop=lambda: gen != player.gen):
                        if player.sr != bot.sample_rate:
                            from scipy.signal import resample_poly
                            g = math.gcd(player.sr, bot.sample_rate)
                            wav = resample_poly(wav, player.sr // g, bot.sample_rate // g).astype(np.float32)
                        player.say(gen, f"bot: {s}")
                        player.push(gen, s, wav)
                except Exception as e:  # one failed turn must not end the conversation
                    print(f"[turn failed: {e!r}]")
            player.pending.discard(gen)

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    t_end = None  # when the user stopped talking, until the reply to it has started

    def attempt(x):
        """Start answering `x`. Whatever was playing or in the works is over."""
        player.gen += 1
        player.flush()
        player.pending.add(player.gen)
        jobs.put((player.gen, x))

    def tagged():
        nonlocal t_end
        for x, p in frames:
            while typed is not None and not typed.empty():  # a typed line is a finished turn
                attempt(typed.get())
                player.commit(player.gen)
            if t_end and player.gate == player.gen and player.t_first:  # this turn's reply has started
                print(f"     [first audio {player.t_first - t_end:.2f}s after you stopped]")
                t_end = None
            yield x, p, player.speaking()

    for event, audio in turns(tagged(), complete, barge, **policy):
        if event == "soft":
            attempt(audio)
            t_end = time.monotonic() - policy.get("soft", SOFT_S)
        elif event == "commit":
            player.commit(player.gen)
        else:  # cancel, barge: the attempt in the works is stale
            player.gen += 1
            if event == "barge":
                player.flush()
                print("     [interrupted]")
    jobs.put(None)
    worker.join()


def mic_blocks():
    import sounddevice as sd
    with sd.InputStream(samplerate=MIC_SR, channels=1, dtype="float32", blocksize=BLOCK) as mic:
        dead = 0
        while True:
            x = mic.read(BLOCK)[0][:, 0]
            dead = 0 if x.any() else dead + 1
            if dead * BLOCK >= MIC_SR:  # a full second of exact zeros is a blocked mic, not a quiet room
                sys.exit("The mic gives pure silence: allow microphone access for this terminal app in "
                         "System Settings > Privacy & Security > Microphone, then restart the app.")
            yield x


def cancelled(pairs, delay_ms=0):
    """Echo-cancelled mic blocks from (mic, played) pairs of 16 kHz audio, each a multiple of 10 ms long."""
    from pywebrtc_audio import EchoCanceller  # WebRTC's canceller, the one browsers use for calls
    aec, buf = EchoCanceller(MIC_SR, stream_delay_ms=delay_ms), np.zeros(0, np.float32)
    for near, far in pairs:
        buf = np.concatenate([buf, aec.process(near, far)])
        while len(buf) >= BLOCK:
            yield buf[:BLOCK]
            buf = buf[BLOCK:]


def duplex_blocks(player):
    """Mic blocks with the reply's own echo removed (--aec): mic and speakers share one 16 kHz stream, so the
    canceller is told exactly what was played.

    ponytail: 16 kHz playback costs the voice its top octave; run the stream at 48 kHz and decimate the mic to fix it.
    """
    import sounddevice as sd
    pairs = queue.Queue()

    def callback(mic, out, n, t, status):
        player.fill(out[:, 0])
        pairs.put((mic[:, 0].copy(), out[:, 0].copy()))

    with sd.Stream(samplerate=MIC_SR, blocksize=480, channels=1, dtype="float32", callback=callback) as stream:
        yield from cancelled(iter(pairs.get, None), round(1000 * sum(stream.latency)))


def main():
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    args = [a for a in sys.argv[1:] if a not in flags]
    if len(args) not in (0, 2) or flags - {"--headphones", "--aec"}:
        sys.exit(__doc__)
    print("loading models...")
    bot = S2S()

    if args:  # one turn: a recording or a typed question in, a wav out
        src, dst = args
        spoken = os.path.isfile(src)
        if spoken:
            audio, sr = sf.read(src, dtype="float32")
            audio = audio.mean(1) if audio.ndim > 1 else audio  # stereo -> mono
            bot.hear(np.zeros(sr, np.float32), sr)  # a new sample rate sets up a resampler once: not this turn's cost
        t0 = time.perf_counter()
        heard = bot.hear(audio, sr) if spoken else src
        print(f"you: {heard}" + (f"  {bot.timing()}" if spoken else ""))
        chunks = []
        for s, wav in bot.reply(heard):
            if not chunks:
                print(f"     [first audio {time.perf_counter() - t0:.2f}s after the input ended]")
            print(f"bot: {s}")
            chunks.append(wav)
        if chunks:
            sf.write(dst, np.concatenate(chunks), bot.sample_rate)
            print(f"-> {dst}")
        return

    import sounddevice as sd
    typed = queue.Queue()
    threading.Thread(target=lambda: [typed.put(line.strip()) for line in sys.stdin if line.strip()],
                     daemon=True).start()
    speech, complete = silero(), smart_turn()
    print("ready. Talk, or type a line and press Enter; Ctrl-C quits.")
    if "--aec" in flags:
        player = Player(MIC_SR)
        converse(bot, ((x, speech(x)) for x in duplex_blocks(player)), player, complete, barge=AEC_BARGE_S, typed=typed)
        return
    player = Player(bot.sample_rate)
    # A fixed block size: left to PortAudio, Mac speakers get a 14-sample buffer and this Python callback must win the
    # GIL every 0.6 ms; each time the mic's VAD holds it longer, a cycle is dropped and the reply clicks.
    with sd.OutputStream(samplerate=player.sr, channels=1, dtype="float32", blocksize=1024,
                         callback=lambda out, n, t, status: player.fill(out[:, 0])):
        converse(bot, ((x, speech(x)) for x in mic_blocks()), player, complete,
                 barge=BARGE_S if "--headphones" in flags else 0, typed=typed)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
