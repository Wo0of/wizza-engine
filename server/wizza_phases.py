"""Request-scoped DFlash2 hints and native token arrival measurements."""
from __future__ import annotations

import array
import os
import re
import sys
from pathlib import Path

# Only extra draft candidates. No text is appended to the prompt or the target logits.
_TERMS = {
    "python": """OrderedDict defaultdict deque namedtuple Counter TypedDict Iterable Iterator Generator Callable
        Optional Mapping Sequence Protocol overload functools lru_cache dataclass pydantic BaseModel unittest
        TestCase assertEqual assertRaises assertTrue assertFalse assertIsNone assertIn assertNotEqual assertLess
        assertAlmostEqual subTest setUp tearDown pytest fixture parametrize asyncio gather await TimeoutError
        KeyError ValueError TypeError IndexError NotImplementedError StopIteration RuntimeError isinstance
        hasattr setattr getattr __init__ __iter__ __repr__ __len__ __getitem__ __enter__ __exit__
        __name__ __main__ classmethod staticmethod super enumerate zip kwargs args lambda yield extend append
        popitem move_to_end maxsize capacity evict cache invalidate pathlib argparse requests traceback contextlib
        AbstractContextManager BytesIO TextIOWrapper StringIO MappingProxyType frozen slots asdict field List Tuple
        GeneratorType ThreadPoolExecutor multiprocessing subprocess shutil defaultdict heappush heappop heapq
        bisect_left bisect_right itertools combinations permutations product chain zip_longest reduce cached_property
        fromisoformat timedelta timezone datetime JSONDecodeError dumps loads read_text write_text __post_init__""",
    "web": """useState useEffect useRef useMemo useCallback useContext useReducer useLayoutEffect createContext
        ReactNode ReactElement JSX HTMLElement HTMLDivElement HTMLInputElement ChangeEvent FormEvent MouseEvent
        CSSProperties FC forwardRef className onClick onChange onSubmit onKeyDown onMouseEnter preventDefault
        stopPropagation addEventListener removeEventListener querySelector querySelectorAll getElementById
        createElement appendChild textContent innerHTML dataset localStorage sessionStorage JSON stringify parse
        Promise resolve reject fetch AbortController AbortSignal Request Response NextResponse NextRequest
        Metadata NextPage getServerSideProps NextConfig express middleware readonly interface Partial Record Omit
        keyof infer unknown extends implements undefined optional constructor instanceof require exports module
        ArrayBuffer Uint8Array forEach Object entries reduce includes substring trim setTimeout clearTimeout
        backgroundColor borderRadius alignItems justifyContent Tailwind viewport transform transition overflow
        display grid flex absolute relative padding opacity animation translateX requestAnimationFrame WebGL""",
    "native": """std vector unordered_map unordered_set unique_ptr shared_ptr make_shared make_unique emplace_back
        push_back nullptr noexcept constexpr typename template namespace inline static_cast reinterpret_cast
        uint8_t uint16_t uint32_t uint64_t int32_t int64_t size_t mutex lock_guard atomic thread chrono
        cudaMalloc cudaMemcpy cudaStream cudaFree cudaDeviceSynchronize blockIdx threadIdx blockDim __global__
        __device__ __shared__ __syncthreads Result Option Some None Vec HashMap HashSet String unwrap iter
        collect derive impl struct trait match println panic fmt Println Errorf context WaitGroup goroutine
        defer chan package public private static final void return StringBuilder ArrayList HashMap Override""",
    "common": """function return import export async await class interface abstract constructor get set put cache
        input output index length data result error message values items keys params options args config
        initialize validate parse encode decode serialize deserialize request response callback handler setup
        update insert remove delete create find contains exists empty count first last parent child next previous
        priority queue stack linked nodes edge cases expected actual example tests test main TODO FIXME
        SELECT FROM WHERE JOIN GROUP ORDER INSERT UPDATE DELETE PRIMARY KEY UNIQUE INTEGER VARCHAR DATETIME
        npm install package.json Dockerfile docker-compose localhost http https Content-Type application/json
        try catch finally throw exception null true false None True False -> => :: != == === <= >= && ||"""
}
_MATCH = [
    ("python", re.compile(r"\b(python\d*|pytests?|django|fastapi|unittest|numpy|pandas|flask|pip|def\s+\w+)\b|\.py\b", re.I)),
    ("web", re.compile(r"\b(javascript|typescript|react(?:js)?|tsx?|jsx?|node\.?js|next\.?js|vue|svelte|html|css|tailwind|express\.?js)\b", re.I)),
    ("native", re.compile(r"\b(cpp|rust|cuda|golang|java|csharp|kotlin|swift|std::\w+)\b|c\+\+|c#|\.cu\b", re.I)),
]
_CODE = re.compile(r"\x60\x60\x60|\b(coding|programming|implement|refactor|debug|sql|bash|powershell|pseudocode|unit tests?|codebase|algorithm)\b|\b(write|generate|fix|review|output|return|produce|only)\b.{0,35}\bcode\b|โค้ด|เขียนโปรแกรม|เขียนฟังก์ชัน|แก้บั๊ก|เขียนเว็บ", re.I)
_IDENT = re.compile(r"\b[A-Za-z_][A-Za-z_0-9]{2,47}\b")


def language(text):
    for name, pattern in _MATCH:
        if pattern.search(text):
            return name
    return "common" if _CODE.search(text) else None


class CodeRows:
    """Map language primitives and spelling variants into unused context rows."""
    def __init__(self, tokenizer, path):
        self.tokenizer = tokenizer
        self.base = set()
        self.banks = {}
        if not path:
            return
        try:
            file = Path(path)
            size = file.stat().st_size
            if not size or size % 4 or size > tokenizer.vocab_size * 4:
                return
            ids = array.array("i", file.read_bytes())
            if sys.byteorder != "little":
                ids.byteswap()
            if min(ids) < 0 or max(ids) >= tokenizer.vocab_size:
                return
            self.base = set(ids) | set(tokenizer.special_tokens.values())
            self.banks = {key: self._variants(words.split()) for key, words in _TERMS.items()}
        except OSError:
            return

    def _variants(self, words):
        encode = self.tokenizer.encode
        ids = {}
        for word in words:
            for prefix in ("", " ", ".", "_"):
                for i in encode(prefix + word, allow_special=False):
                    if i not in self.base:
                        ids[i] = None
        return tuple(ids)

    def select(self, text, lang):
        if not self.banks or lang is None:
            return ()
        # Never cache user identifiers. Keep the most recent names on long prompts.
        names = list(dict.fromkeys(reversed(_IDENT.findall(text[-4096:]))))[:36]
        dynamic = self._variants(names)
        return tuple(dict.fromkeys((*dynamic, *self.banks[lang], *self.banks["common"])))[:256]


class PhaseMeter:
    """Per logical request. Exclude prefill, delimiters and gaps between recovery passes."""
    def __init__(self, thinking, end_id, eos=()):
        self.thinking = thinking
        self.end_id = end_id
        self.eos = set(eos)
        self.started = None
        self.first_answer = None
        self.record = None
        self.count = [0, 0]
        self.first = [None, None]
        self.last = [None, None]

    def start(self, now, thinking):
        if self.started is None:
            self.started = now
        self.thinking = thinking

    def token(self, tid, now):
        if tid in self.eos:
            return
        if self.thinking and tid == self.end_id:
            self.thinking = False
            return
        index = 0 if self.thinking else 1
        if self.first[index] is None:
            self.first[index] = now
            if index == 1:
                self.first_answer = round(now - self.started, 3)
        self.last[index] = now
        self.count[index] += 1

    def finish_pass(self, rec, decode_ms, now, history):
        """Publish one row per API request, even if the engine resumed after a hold."""
        prev = self.record
        rec["decode_ms"] = decode_ms
        if prev is not None:
            # A different request may have run between passes. Never merge by queue position.
            for i, existing in enumerate(history):
                if existing is prev:
                    del history[i]
                    break
            for key in ("prompt_total", "prompt_tokens", "prompt_read", "reused",
                        "prompt_ms", "first_engine_token_s"):
                rec[key] = prev[key]
            rec["output_tokens"] += prev["output_tokens"]
            rec["decode_ms"] += prev["decode_ms"]
            rec["duration_s"] = round(now - self.started, 3)
            rec["reasoning_recoveries"] = prev["reasoning_recoveries"] + 1
            if rec["decode_ms"] > 0:
                rec["decode_tok_s"] = round(1000 * rec["output_tokens"] / rec["decode_ms"], 2)
        self.record = rec
        history.appendleft(rec)

    def rate(self, i):
        if self.count[i] < 2:
            return None
        span = self.last[i] - self.first[i]
        # Native speculative windows arrive in bursts. Don't display a microsecond spike.
        return round((self.count[i]-1)/span, 2) if span >= .05 else None

    def snapshot(self):
        return dict(thinking_tokens=self.count[0], answer_tokens=self.count[1],
                    thinking_tok_s=self.rate(0), answer_tok_s=self.rate(1),
                    first_answer_s=self.first_answer)


def draft_keys(engine, text, thinking, end_id, draft):
    if not engine.phase_supported or draft == "mtp":
        return ""
    def enabled(key):
        return engine.env_cfg.get(key, os.getenv(key, "1")) != "0"
    lang = language(text[-8192:])
    keys = []
    if enabled("WIZZA_DF2_PHASE"):
        if thinking and end_id > 0:
            keys.append(f"wz_end={int(end_id)}")
        if lang:
            keys.append("wz_code=1")
    if lang and engine.code_rows and enabled("WIZZA_DF2_CODE_ROWS"):
        ids = engine.code_rows.select(text, lang)
        if ids:
            keys.append("wz_rows=" + ",".join(map(str, ids)))
    return "".join(" " + key for key in keys)
