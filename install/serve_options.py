"""The `splash serve` options: validation, help, defaults and Rust CLI mapping.

Standard library only so the launcher can validate before creating its venv.
"""

import argparse
import copy
import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path

from . import origins

REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
# The targets' native window, the most context without --max-context, and
# the most context --max-context takes, which YaRN stretches the native window
# to and Qwen validates (QwenTargetDimensions::nativeContextTokens,
# yarnContextTokens).
MAX_CONTEXT_TOKENS = 262144
MAX_YARN_CONTEXT_TOKENS = 1010000
# The suffixes of a --max-context: K, 1024 tokens, and M, a million.
_CONTEXT_UNITS = {"K": 1024, "M": 1000000}
DEFAULT_MAX_REQUEST_BYTES = 128 * 1024 * 1024
DEFAULT_QUEUE_SIZE = 8
DEFAULT_CONCURRENT_REQUESTS = 4
MAX_CONCURRENT_REQUESTS = 4
# The lowest duty the engine takes: below it even a short prompt would take
# longer than a person waits (kMinimumPrefillDutyPercent).
MINIMUM_PREFILL_DUTY = 10
DEFAULT_THERMAL_POLICY = "auto"


@dataclass(frozen=True)
class ThermalPolicy:
    """What a --thermal-policy asks the engine for.

    Pacing prefill is what makes a Mac quiet: prefill is the one command that
    pins the GPU for seconds at a time, so bounding the share of the wall time
    it may use bounds the heat its fans answer, at the price of a prompt's
    prefill taking about 100/duty as long. Decoding keeps its speed either
    way, and a lower duty also backs off further as the Mac's thermal state
    rises.
    """

    # The share of wall time prefill may keep the GPU busy.
    prefill_duty: float


# The ladder a person picks from, loudest first: the levels of the desktop
# app's fixed heat-and-noise mode, and what --thermal-policy names, so both
# speak of the same rungs. `auto` is not a choice of its own: it passes no
# duty at all, so the engine paces nothing and the Mac's own thermal
# management decides the fans, which is what a server started without
# --prefill-duty does. The app's `smart` mode is not a rung here: it holds no
# fixed duty, so the app computes one from the fans and temperatures and
# pushes it to a running engine through /v1/thermal.
THERMAL_POLICIES = {
    "auto": ThermalPolicy(prefill_duty=100.0),
    "balanced": ThermalPolicy(prefill_duty=68.0),
    "moderate": ThermalPolicy(prefill_duty=48.0),
    "quiet": ThermalPolicy(prefill_duty=33.0),
}
# What the engine does without --prefill-duty: the default policy's duty, which
# the engine's own command line therefore leaves off.
DEFAULT_PREFILL_DUTY = THERMAL_POLICIES[DEFAULT_THERMAL_POLICY].prefill_duty
# The port both commands serve on unless --port names another, or for the
# launcher SPLASH_PORT does.
DEFAULT_PORT = 8000
MIN_PIXELS = 65_536
MAX_PIXELS = 4_194_304
MAX_THINKING_END_TOKENS = 64
SAMPLING_FIELDS = (
    "temperature",
    "top_p",
    "top_k",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "min_p",
)
_MIN_FLOAT32_SUBNORMAL = float.fromhex("0x1p-149")
_FLOAT32_MAX = float.fromhex("0x1.fffffep127")
_SAMPLING_NUMBERS = {
    "temperature": (lambda value: 0 <= value <= 2, "a number in [0, 2]"),
    "top_p": (
        lambda value: _MIN_FLOAT32_SUBNORMAL <= value <= 1,
        "a number in (0, 1]",
    ),
    "presence_penalty": (lambda value: -2 <= value <= 2, "a number in [-2, 2]"),
    "frequency_penalty": (lambda value: -2 <= value <= 2, "a number in [-2, 2]"),
    "repetition_penalty": (
        lambda value: _MIN_FLOAT32_SUBNORMAL <= value <= _FLOAT32_MAX,
        "a positive number",
    ),
    "min_p": (lambda value: 0 <= value <= 1, "a number in [0, 1]"),
}
_SIZE_UNITS = {
    unit + suffix: 1024**power
    for power, unit in enumerate(("K", "M", "G"), 1)
    for suffix in ("", "B", "IB")
}
# A size's number: whole, or with a fraction before a unit (2.5G).
_SIZE_NUMBER = re.compile(r"\d+(\.\d+)?")
# A model ID, as --model takes it: OWNER/REPO, a Hugging Face repository ID
# by the Hub's rule, then optionally :VARIANT, which names the GGUF to serve,
# such as UD-Q4_K_M.
REPO_ID = re.compile(
    r"[A-Za-z0-9_](?:[A-Za-z0-9._-]*[A-Za-z0-9_])?/"
    r"[A-Za-z0-9_](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9_])?"
)
VARIANT_SEPARATOR = ":"
VARIANT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def check_repo_id(value):
    """`value`, if it is a full Hugging Face repository ID; ValueError
    otherwise."""
    if (
        not isinstance(value, str)
        or not REPO_ID.fullmatch(value)
        or "--" in value
        or ".." in value
        or value.endswith(".git")
    ):
        raise ValueError("model must be a full Hugging Face repository ID (owner/repo)")
    return value


def split_model_id(value):
    """A model ID's repository ID and variant, None without one; ValueError
    for a value that is no model ID."""
    if not isinstance(value, str):
        raise ValueError("model must be a full Hugging Face repository ID (owner/repo)")
    repo_id, separator, variant = value.partition(VARIANT_SEPARATOR)
    check_repo_id(repo_id)
    if not separator:
        return repo_id, None
    if not VARIANT.fullmatch(variant) or ".." in variant:
        raise ValueError(
            "model variant must be a short name such as UD-Q4_K_M "
            f"(owner/repo{VARIANT_SEPARATOR}VARIANT)"
        )
    return repo_id, variant


def parse_model_id(value):
    try:
        split_model_id(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None
    return value


def parse_max_context(value):
    """'auto' (None), or a token count with an optional _CONTEXT_UNITS suffix,
    up to MAX_YARN_CONTEXT_TOKENS: the engine serves one past the native
    window with YaRN."""
    normalized = value.strip().upper()
    if normalized == "AUTO":
        return None
    number, multiplier = normalized, 1
    if normalized[-1:] in _CONTEXT_UNITS:
        number, multiplier = normalized[:-1], _CONTEXT_UNITS[normalized[-1]]
    try:
        tokens = int(number) * multiplier
    except ValueError:
        tokens = 0
    if not 1 <= tokens <= MAX_YARN_CONTEXT_TOKENS:
        raise argparse.ArgumentTypeError(
            "must be 'auto' or a token count up to 1010000, such as 100K or 1M "
            "(K = 1024 tokens, M = 1000000 tokens)"
        )
    return tokens


def parse_max_memory(value):
    """'auto' (None), or a byte count with an optional K, M or G suffix; a
    count with a suffix may have a fraction (2.5G), rounded down to whole
    bytes."""
    normalized = value.strip().upper()
    if normalized == "AUTO":
        return None
    multiplier = 1
    for suffix in sorted(_SIZE_UNITS, key=len, reverse=True):
        if normalized.endswith(suffix):
            normalized, multiplier = normalized[: -len(suffix)], _SIZE_UNITS[suffix]
            break
    number = _SIZE_NUMBER.fullmatch(normalized)
    size = 0
    if number and (multiplier > 1 or not number.group(1)):
        size = int(Decimal(normalized) * multiplier)
    if not 1 <= size <= 2**63 - 1:
        raise argparse.ArgumentTypeError(
            "must be 'auto' or a positive byte count such as 32G or 2.5G"
        )
    return size


def parse_max_cache_disk(value):
    """'auto' (None), 0 for no SSD cache, or a byte count with an optional K, M
    or G suffix."""
    if value.strip() == "0":
        return 0
    try:
        return parse_max_memory(value)
    except argparse.ArgumentTypeError:
        raise argparse.ArgumentTypeError(
            "use auto, 0 to disable, or a size such as 16G"
        ) from None


def parse_max_cache_disk_writes(value):
    """0 for no write budget, or a byte count a day with an optional K, M or G
    suffix."""
    if value.strip() == "0":
        return 0
    try:
        size = parse_max_memory(value)
    except argparse.ArgumentTypeError:
        size = None
    if size is None:
        raise argparse.ArgumentTypeError("use 0 for no limit, or a size such as 200G")
    return size


def parse_cache_eviction_protect(value):
    """How many touches put a cached object in the protected tier, 0 for
    none."""
    try:
        count = int(value, 10)
    except ValueError:
        raise argparse.ArgumentTypeError("use a whole number from 0 to 8") from None
    if not 0 <= count <= 8:
        raise argparse.ArgumentTypeError("use a whole number from 0 to 8")
    return count


def _memory_size(value, example, choices):
    """'auto' (None), one of `choices` as given in lowercase, or a byte count
    with an optional K, M or G suffix: the memory of a store the engine plans
    when it is auto. The engine refuses a size below the store's smallest."""
    normalized = value.strip().lower()
    if normalized == "auto":
        return None
    if normalized in choices:
        return normalized
    try:
        return parse_max_memory(value)
    except argparse.ArgumentTypeError:
        options = ", ".join(("auto", *choices))
        raise argparse.ArgumentTypeError(
            f"use {options}, or a size such as {example}"
        ) from None


def parse_ple_memory(value):
    return _memory_size(value, "2G", ("off",))


def parse_expert_memory(value):
    return _memory_size(value, "16G", ("off",))


def parse_sparse_kv_memory(value):
    return _memory_size(value, "1200M", ())


def parse_cache_dir(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("must name a directory")
    return Path(value).expanduser().absolute()


def parse_request_size(value):
    try:
        size = parse_max_memory(value)
    except argparse.ArgumentTypeError:
        size = None
    if size is None:
        raise argparse.ArgumentTypeError("must be a positive byte count such as 128M")
    return size


# The units a duration takes after its number; seconds without one.
_DURATION_UNITS = {"s": 1, "m": 60, "h": 3600}


def _duration_seconds(value):
    """A duration in seconds, written as seconds or with an s, m or h suffix;
    None unless positive and finite."""
    text = value.strip().lower()
    unit = _DURATION_UNITS.get(text[-1:])
    try:
        seconds = float(text[:-1]) * unit if unit else float(text)
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds > 0 else None


def parse_request_timeout(value):
    if (seconds := _duration_seconds(value)) is None:
        raise argparse.ArgumentTypeError(
            "must be a positive duration such as 30m, 2h or 3600"
        )
    return seconds


def parse_idle_release(value):
    """--idle-release or --cache-idle-spill in seconds, math.inf for off."""
    if value.strip().lower() == "off":
        return math.inf
    if (seconds := _duration_seconds(value)) is None:
        raise argparse.ArgumentTypeError(
            "must be off or a positive duration such as 30m, 2h or 600"
        )
    return seconds


def idle_release_text(seconds):
    """--idle-release, or --cache-idle-spill, as the server's and the engine's
    command lines spell it."""
    return "off" if math.isinf(seconds) else str(seconds)


def parse_queue_size(value):
    try:
        size = int(value)
    except ValueError:
        size = 0
    if size <= 0:
        raise argparse.ArgumentTypeError(
            "must be a positive number of requests such as 8"
        )
    return size


def parse_concurrent_requests(value):
    try:
        requests = int(value)
    except ValueError:
        requests = 0
    if not 1 <= requests <= MAX_CONCURRENT_REQUESTS:
        raise argparse.ArgumentTypeError(
            f"must be a whole number from 1 to {MAX_CONCURRENT_REQUESTS}"
        )
    return requests


def parse_decode_share(value):
    try:
        share = float(value)
    except ValueError:
        share = math.nan
    if not math.isfinite(share) or share < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative number such as 0.5")
    return share


# What a duty outside the range is told, from the command line and from the
# control endpoint alike.
_PREFILL_DUTY_RANGE = f"must be a percentage from {MINIMUM_PREFILL_DUTY:.0f} to 100"


def prefill_duty(value):
    """The duty `value` names, from the command line or a control request.

    Raises ValueError when it is not a percentage from MINIMUM_PREFILL_DUTY to
    100: the engine paces prefill by the share of wall time it may keep the GPU
    busy, and below the minimum a prompt takes longer than a person waits.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(_PREFILL_DUTY_RANGE)
    try:
        duty = float(value)
    except ValueError:
        raise ValueError(_PREFILL_DUTY_RANGE) from None
    if not math.isfinite(duty) or not MINIMUM_PREFILL_DUTY <= duty <= 100:
        raise ValueError(_PREFILL_DUTY_RANGE)
    return duty


def parse_prefill_duty(value):
    try:
        return prefill_duty(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def parse_prefill_slice(value):
    """The longest one unopposed prefill command may aim for, in milliseconds.

    A positive value slices long prefill commands so other GPU work and the
    system can run between them; leaving the option off keeps the engine's
    chunk behavior.
    """
    try:
        milliseconds = float(value)
    except ValueError:
        milliseconds = math.nan
    if not math.isfinite(milliseconds) or not 1 <= milliseconds <= 10_000:
        raise argparse.ArgumentTypeError(
            "must be a number of milliseconds from 1 to 10000"
        )
    return milliseconds


def parse_thermal_policy(value):
    if value not in THERMAL_POLICIES:
        raise argparse.ArgumentTypeError("must be " + ", ".join(THERMAL_POLICIES))
    return value


def thermal_policy(arguments) -> ThermalPolicy:
    """The policy `arguments` name, with an explicit --prefill-duty overriding
    the value the policy would set."""
    policy = THERMAL_POLICIES[arguments.thermal_policy]
    duty = (
        policy.prefill_duty
        if arguments.prefill_duty is None
        else arguments.prefill_duty
    )
    return replace(policy, prefill_duty=duty)


def parse_max_image_pixels(value):
    try:
        pixels = int(value)
    except ValueError:
        pixels = 0
    if not MIN_PIXELS <= pixels <= MAX_PIXELS:
        raise argparse.ArgumentTypeError(
            f"must be between {MIN_PIXELS} and {MAX_PIXELS} pixels"
        )
    return pixels


def parse_served_model_name(value):
    if (
        not isinstance(value, str)
        or not value
        or any(not c.isprintable() or c.isspace() or c in "\\%?#" for c in value)
        or any(part in ("", ".", "..") for part in value.split("/"))
    ):
        raise argparse.ArgumentTypeError(
            "model alias must be a non-empty name without whitespace or URL delimiters"
        )
    return value


def parse_sampling_default(value):
    """A --sampling-default NAME=VALUE accepted by the Rust request API."""
    name, separator, number = value.partition("=")
    if not separator or name not in SAMPLING_FIELDS:
        raise argparse.ArgumentTypeError(
            f"must be NAME=VALUE, NAME one of {', '.join(SAMPLING_FIELDS)}"
        )
    try:
        parsed = int(number) if name == "top_k" else float(number)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{name} must be {'an integer' if name == 'top_k' else 'a number'}"
        ) from None
    refusal = None
    if name == "top_k":
        if isinstance(parsed, bool) or parsed < -1:
            refusal = "top_k must be 0 or -1 (disabled) or a positive integer"
    elif name not in _SAMPLING_NUMBERS:
        refusal = f"{name} is not a sampling option"
    else:
        accepts, requirement = _SAMPLING_NUMBERS[name]
        if not math.isfinite(parsed) or not accepts(parsed):
            refusal = f"{name} must be {requirement}"
    if refusal is not None:
        raise argparse.ArgumentTypeError(refusal)
    return name, parsed


def parse_allowed_origin(value):
    """An --allowed-origin value as the server compares Origin headers with it."""
    try:
        return origins.parse_allowed_origin(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _origin_text(origin):
    """A parsed --allowed-origin value as parse_allowed_origin reads it back."""
    if origin == origins.ANY_ORIGIN:
        return origin
    scheme, host, port = origin
    authority = f"[{host}]" if ":" in host else host
    return f"{scheme}://{authority}" + ("" if port is None else f":{port}")


def parse_api_key(value):
    if not value or any(ord(char) <= 32 or ord(char) >= 127 for char in value):
        raise argparse.ArgumentTypeError(
            "API key must contain only visible ASCII characters"
        )
    return value


def parse_reasoning_effort(value):
    if value not in REASONING_EFFORTS:
        raise argparse.ArgumentTypeError(
            f"must be one of {', '.join(REASONING_EFFORTS)}"
        )
    return value


def parse_thinking_token_budget(value):
    try:
        tokens = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a nonnegative integer") from None
    if tokens < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return tokens


def parse_compact_at(value):
    if value == "auto":
        return "auto"
    try:
        fraction = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "must be auto or a fraction in (0,1)"
        ) from None
    if not 0.0 < fraction < 1.0:
        raise argparse.ArgumentTypeError("must be auto or a fraction in (0,1)")
    return fraction


def parse_compact_keep(value):
    try:
        tokens = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a positive integer") from None
    if tokens <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return tokens


# The help's option groups, in the order `splash serve --help` lists them:
# each group's key and title. The launcher's own model options and --port
# join "model" and "network".
GROUPS = (
    ("model", "model"),
    ("network", "network and access"),
    ("memory", "memory and context"),
    ("cache", "SSD cache"),
    ("thermal", "heat and noise"),
    ("api", "API"),
    ("requests", "requests"),
)


@dataclass(frozen=True)
class ServeOption:
    """An option of both commands, and how the launcher passes it on."""

    flag: str
    # The key of the help group that lists it (GROUPS).
    group: str
    # add_argument's keywords, help included.
    options: dict
    # The environment variable that gives the default.
    environment: str | None = None
    # A secret reaches the server in its environment variable, never on its
    # command line, where other processes can read it.
    secret: bool = False
    # A parsed value as the server's command line spells it.
    text: Callable[[object], str] = str

    @property
    def dest(self):
        return self.flag.removeprefix("--").replace("-", "_")

    def default(self):
        if self.environment is not None:
            return os.environ.get(self.environment)
        return self.options.get("default")


SERVE_OPTIONS = (
    ServeOption(
        "--host",
        "network",
        dict(
            default="127.0.0.1",
            metavar="ADDRESS",
            help="HTTP bind address (default: 127.0.0.1; 0.0.0.0 for all IPv4 "
            "interfaces); clients use an IP address, localhost or a name given "
            "with --allowed-host",
        ),
    ),
    ServeOption(
        "--allowed-host",
        "network",
        dict(
            action="append",
            default=[],
            metavar="HOST",
            help="additional HTTP Host name to accept, e.g. mymac.local; does not "
            "change the bind address (repeatable)",
        ),
    ),
    ServeOption(
        "--allowed-origin",
        "network",
        dict(
            action="append",
            default=[],
            type=parse_allowed_origin,
            metavar="ORIGIN",
            help="origin whose pages may call the API from a browser or webview, "
            "e.g. tauri://localhost; '*' for any (repeatable)",
        ),
        text=_origin_text,
    ),
    ServeOption(
        "--api-key",
        "network",
        dict(
            type=parse_api_key,
            metavar="KEY",
            help="require this key as a bearer token or x-api-key on every route "
            "but the chat page, /health and /ready (default: SPLASH_API_KEY)",
        ),
        environment="SPLASH_API_KEY",
        secret=True,
    ),
    ServeOption(
        "--no-webui",
        "network",
        dict(action="store_true", default=False, help="disable the chat page"),
    ),
    ServeOption(
        "--max-memory",
        "memory",
        dict(
            type=parse_max_memory,
            default=None,
            metavar="SIZE",
            help="Metal memory budget, e.g. 28G; it can only lower the automatic "
            "budget (default: auto)",
        ),
    ),
    ServeOption(
        "--max-context",
        "memory",
        dict(
            type=parse_max_context,
            default=None,
            metavar="TOKENS",
            help="context token limit, e.g. 100K or 1M (K = 1024 tokens, M = "
            "1000000 tokens), up to 1010000; past the model's 256K native window "
            "it turns on YaRN, which is static and changes answers at every "
            "length, so pass more than 256K only when a request needs it "
            "(default: auto, the native window when memory holds it)",
        ),
    ),
    ServeOption(
        "--ple-memory",
        "memory",
        dict(
            type=parse_ple_memory,
            default=None,
            metavar="SIZE",
            help="RAM row cache of the PLE n-gram table of a Qwen3.8-Flash-Next "
            "GGUF, e.g. 2G, which streams the rest from the SSD; off loads the "
            "whole table, tens of GB (default: auto, which streams it where "
            "memory cannot hold it)",
        ),
    ),
    ServeOption(
        "--expert-memory-grow",
        "memory",
        dict(
            choices=("on", "off"),
            default=None,
            help="a sized --expert-memory may still grow into spare memory, "
            "with the size it was given as its floor, instead of keeping "
            "exactly that (default: off, a size fixes the store)",
        ),
    ),
    ServeOption(
        "--expert-memory",
        "memory",
        dict(
            type=parse_expert_memory,
            default=None,
            metavar="SIZE",
            help="RAM slots of the routed experts of a MoE model, e.g. 16G, which "
            "reads the others from the SSD when a token routes them; off loads "
            "every expert (default: auto, which loads them all where memory "
            "holds them and otherwise gives them what the context leaves)",
        ),
    ),
    ServeOption(
        "--sparse-kv-memory",
        "memory",
        dict(
            type=parse_sparse_kv_memory,
            default=None,
            metavar="SIZE",
            help="RAM cache of the KV blocks a block-sparse model such as "
            "Qwen3.8-Flash-Next reads of requests whose KV is on the SSD, e.g. "
            "1200M; never below its floor (default: auto, its floor)",
        ),
    ),
    ServeOption(
        "--kv-format",
        "memory",
        dict(
            choices=("int8", "int4", "k8v4", "bf16"),
            default="int8",
            help="target KV cache storage (default: int8); int4 packs two "
            "dimensions per byte at half of int8's page, k8v4 keeps int8 keys "
            "and packs only the values (three quarters of int8's page), bf16 "
            "uses more memory",
        ),
    ),
    ServeOption(
        "--state-format",
        "memory",
        dict(
            choices=("fp32", "bf16"),
            default="fp32",
            help="recurrent state storage (default: fp32); bf16 halves each "
            "state, so memory and the SSD cache hold about twice as many",
        ),
    ),
    ServeOption(
        "--idle-release",
        "memory",
        dict(
            type=parse_idle_release,
            default=None,
            metavar="DURATION",
            help="time without a request before the engine unwires its memory and "
            "frees the weights: seconds, or with an s, m or h suffix, e.g. 30m "
            "(default: 10m); off keeps them, though POST /v1/memory/release "
            "still frees the weights. The cached prefixes spill on their own "
            "timer, --cache-idle-spill",
        ),
        text=idle_release_text,
    ),
    ServeOption(
        "--residency-keepalive",
        "memory",
        dict(
            type=parse_idle_release,
            default=None,
            metavar="DURATION",
            help="how long every buffer stays wired after the last command, "
            "apart from --idle-release, which frees the weights: seconds, or "
            "with an s, m or h suffix; off keeps them wired while the engine "
            "runs (default: follow --idle-release)",
        ),
        text=idle_release_text,
    ),
    ServeOption(
        "--cache-idle-spill",
        "cache",
        dict(
            type=parse_idle_release,
            default=None,
            metavar="DURATION",
            help="time without a request before the engine writes the cached "
            "prefixes to disk and releases their memory, or evicts them when "
            "the SSD cache is off: seconds, or with an s, m or h suffix, e.g. "
            "2m (default: 5m); off keeps them. Its own "
            "timer, apart from --idle-release's, which moves only the weights",
        ),
        text=idle_release_text,
    ),
    ServeOption(
        "--cache-idle-evict",
        "cache",
        dict(
            choices=("on", "off"),
            default=None,
            help="an idle pass that finds no writable disk tier evicts the "
            "cached prefixes rather than leaving them, so memory does not stay "
            "at its ceiling while nothing is asked of the server, at the cost "
            "of computing the next request's prompt again; off keeps them in "
            "memory (default: on, the behavior serving without a disk cache "
            "has always had)",
        ),
    ),
    ServeOption(
        "--max-cache-disk",
        "cache",
        dict(
            type=parse_max_cache_disk,
            default=None,
            metavar="SIZE",
            help="SSD quota for cached KV pages and states: auto follows the "
            "volume, a quarter of its free space beyond a floor of 10G (5%% of "
            "a volume under 200G), at most 64G; a size such as 16G is held as "
            "given while the volume keeps that floor; 0 disables (default: auto)",
        ),
    ),
    ServeOption(
        "--max-cache-disk-writes",
        "cache",
        dict(
            type=parse_max_cache_disk_writes,
            default=0,
            metavar="SIZE",
            help="the most the SSD cache writes a day, e.g. 200G; the state a "
            "conversation resumes from and KV pages pass it (default: 0, no "
            "limit)",
        ),
    ),
    ServeOption(
        "--persistent-cache",
        "cache",
        dict(
            action="store_true",
            default=False,
            help="keep the SSD cache across restarts",
        ),
    ),
    ServeOption(
        "--cache-dir",
        "cache",
        dict(
            type=parse_cache_dir,
            default=None,
            metavar="DIRECTORY",
            help="where --persistent-cache keeps its files; needs "
            "--persistent-cache (default: ~/Library/Caches/Splash/prefix-cache)",
        ),
    ),
    ServeOption(
        "--cache-eviction",
        "cache",
        dict(
            choices=("lru", "fifo", "lfu", "largest"),
            default="lru",
            help="how a reclaim orders cached KV and states: lru by last use, "
            "fifo by entry, lfu by touches, largest by memory held (default: lru)",
        ),
    ),
    ServeOption(
        "--cache-eviction-protect",
        "cache",
        dict(
            type=parse_cache_eviction_protect,
            default=0,
            metavar="COUNT",
            help="touches that put a cached object in a protected tier a "
            "reclaim gives up only after every unprotected one; 0 disables "
            "(default: 0)",
        ),
    ),
    ServeOption(
        "--served-model-name",
        "api",
        dict(
            action="append",
            default=[],
            type=parse_served_model_name,
            metavar="NAME",
            help="additional API model name (repeatable); responses report the "
            "loaded model ID unless --announce-served-name",
        ),
    ),
    ServeOption(
        "--announce-served-name",
        "api",
        dict(
            action="store_true",
            default=False,
            help="report the first --served-model-name in API responses and list "
            "it first in /v1/models; /status keeps the loaded model ID (needs "
            "--served-model-name)",
        ),
    ),
    ServeOption(
        "--sampling-default",
        "api",
        dict(
            action="append",
            default=[],
            type=parse_sampling_default,
            metavar="NAME=VALUE",
            help="the value of a sampling parameter for requests that set "
            "none (repeatable): "
            + ", ".join(SAMPLING_FIELDS)
            + " (default: the value that leaves the logits unchanged)",
        ),
        text=lambda item: f"{item[0]}={item[1]}",
    ),
    ServeOption(
        "--default-reasoning-effort",
        "api",
        dict(
            type=parse_reasoning_effort,
            metavar="EFFORT",
            help="effort of Chat and Responses requests that set none: "
            + ", ".join(REASONING_EFFORTS[:-1])
            + f" or {REASONING_EFFORTS[-1]} (default: "
            "SPLASH_DEFAULT_REASONING_EFFORT, else the model template's)",
        ),
        environment="SPLASH_DEFAULT_REASONING_EFFORT",
    ),
    ServeOption(
        "--thinking-token-budget",
        "api",
        dict(
            type=parse_thinking_token_budget,
            metavar="N",
            help="thinking tokens of a thinking request that sets no "
            "thinking_token_budget, after which its thinking closes (default: "
            "SPLASH_THINKING_TOKEN_BUDGET, else no cap)",
        ),
        environment="SPLASH_THINKING_TOKEN_BUDGET",
    ),
    ServeOption(
        "--loop-guard",
        "api",
        dict(
            action="store_true",
            default=False,
            help="end a thinking block that repeats a short token cycle, so "
            "a reasoning loop does not run to the output limit",
        ),
    ),
    ServeOption(
        "--compact-at",
        "api",
        dict(
            type=parse_compact_at,
            default=None,
            metavar="auto|FRACTION",
            help="compact a conversation whose prompt would leave no room for "
            "the reply: older turns become a note (default: off)",
        ),
    ),
    ServeOption(
        "--compact-keep",
        "api",
        dict(
            type=parse_compact_keep,
            default=None,
            metavar="TOKENS",
            help="tokens of the newest turns a compaction keeps word for word "
            "(default: a quarter of the window, at most 20000); needs "
            "--compact-at",
        ),
    ),
    ServeOption(
        "--compact-memory",
        "api",
        dict(
            type=parse_cache_dir,
            default=None,
            metavar="DIRECTORY",
            help="keep compaction notes here, one per conversation, so a "
            "repeated compaction reuses its note; needs --compact-at",
        ),
    ),
    ServeOption(
        "--thinking-end-text",
        "api",
        dict(
            metavar="TEXT",
            help="text that ends thinking where a thinking budget runs out, such "
            "as a sentence that turns to the answer, then </think> as its last "
            f"token; at most {MAX_THINKING_END_TOKENS} tokens (default: "
            "SPLASH_THINKING_END_TEXT, else </think> alone)",
        ),
        environment="SPLASH_THINKING_END_TEXT",
    ),
    ServeOption(
        "--max-request-size",
        "requests",
        dict(
            type=parse_request_size,
            default=DEFAULT_MAX_REQUEST_BYTES,
            metavar="SIZE",
            help="maximum HTTP request body size, e.g. 128M (default: 128M); "
            "shared input budget is max(512M, twice this limit)",
        ),
    ),
    ServeOption(
        "--max-image-pixels",
        "requests",
        dict(
            type=parse_max_image_pixels,
            default=MAX_PIXELS,
            metavar="PIXELS",
            help=f"maximum resized pixels per image, {MIN_PIXELS}–"
            f"{MAX_PIXELS} (default: {MAX_PIXELS}); bounds the "
            "vision scratch one image needs",
        ),
    ),
    ServeOption(
        "--request-timeout",
        "requests",
        dict(
            type=parse_request_timeout,
            default=None,
            metavar="DURATION",
            help="time before a queued or in-flight request expires with 504: "
            "seconds, or with an s, m or h suffix, e.g. 30m (default: none)",
        ),
    ),
    ServeOption(
        "--queue-size",
        "requests",
        dict(
            type=parse_queue_size,
            default=DEFAULT_QUEUE_SIZE,
            metavar="REQUESTS",
            help="requests admitted at once, running or waiting; more get 503 "
            f"(default: {DEFAULT_QUEUE_SIZE})",
        ),
    ),
    ServeOption(
        "--max-concurrent-requests",
        "requests",
        dict(
            type=parse_concurrent_requests,
            default=DEFAULT_CONCURRENT_REQUESTS,
            metavar="REQUESTS",
            help=f"maximum requests decoding at once, 1 to {MAX_CONCURRENT_REQUESTS} "
            f"(default: {DEFAULT_CONCURRENT_REQUESTS})",
        ),
    ),
    ServeOption(
        "--decode-share",
        "requests",
        dict(
            type=parse_decode_share,
            default=None,
            metavar="SHARE",
            help="decode time owed per unit of prefill time while other requests "
            "decode (default: 0.5; 0 alternates one command each)",
        ),
    ),
    ServeOption(
        "--prefill-slice-ms",
        "requests",
        dict(
            type=parse_prefill_slice,
            default=None,
            metavar="MS",
            help="the longest one unopposed prefill command may aim for, in "
            "milliseconds; it leaves the GPU between commands for other work, "
            "at a small prefill cost (default: the engine's chunk size)",
        ),
    ),
    ServeOption(
        "--thermal-policy",
        "thermal",
        dict(
            type=parse_thermal_policy,
            default=DEFAULT_THERMAL_POLICY,
            metavar="POLICY",
            help="how hard prefill may drive the Mac, as the percent of the wall "
            "time it may keep the GPU busy: "
            + ", ".join(
                f"{name} {policy.prefill_duty:.0f}"
                for name, policy in THERMAL_POLICIES.items()
                if name != DEFAULT_THERMAL_POLICY
            )
            + "; a lower rung is quieter and backs off further while the thermal "
            f"state is above nominal. {DEFAULT_THERMAL_POLICY}, the default, paces "
            "nothing and leaves the Mac's own thermal management in charge",
        ),
    ),
    ServeOption(
        "--prefill-duty",
        "thermal",
        dict(
            type=parse_prefill_duty,
            default=None,
            metavar="PERCENT",
            help="the share of wall time prefill may keep the GPU busy, in percent "
            f"from {MINIMUM_PREFILL_DUTY:.0f} to 100, whatever the thermal policy "
            "says",
        ),
    ),
    ServeOption(
        "--disable-ane-mixer",
        "requests",
        dict(
            action="store_true",
            default=False,
            help="run the prefill mixers' projections on the GPU alone "
            "(default: their long prompts also use the Neural Engine)",
        ),
    ),
    ServeOption(
        "--disable-ane",
        "requests",
        dict(
            action="store_true",
            default=False,
            help="prefill on the GPU alone (default: a dense model's long "
            "prompts also use the Neural Engine when that is faster)",
        ),
    ),
    ServeOption(
        "--recalibrate-ane",
        "requests",
        dict(
            action="store_true",
            default=False,
            help="calibrate the Neural Engine's share of long prompts again at "
            "this start instead of taking the one this Mac kept",
        ),
    ),
    ServeOption(
        "--verify-rows",
        "requests",
        dict(
            choices=("auto", "all"),
            default="auto",
            help="rows of each draft block decode verifies: all verifies every "
            "row, so a MoE model's greedy and seeded outputs repeat as a dense "
            "model's do (default: auto, where a verify budget learned from "
            "earlier cycles chooses a MoE model's rows, which is faster but "
            "lets those outputs differ from run to run)",
        ),
    ),
    ServeOption(
        "--allow-idle-sleep",
        "requests",
        dict(
            action="store_true",
            default=False,
            help="let the Mac sleep automatically while requests run (default: it "
            "stays awake until they finish; the display may still sleep)",
        ),
    ),
)


def option_groups(parser):
    """The help groups of `parser`, by key, created in GROUPS order. The
    server's parser leaves "model" empty, and help omits an empty group."""
    return {key: parser.add_argument_group(title) for key, title in GROUPS}


def add_serve_arguments(parser, groups=None):
    """Add every shared option to its group of `parser`, from
    option_groups(parser) unless the caller made them. Defaults from the
    environment are read now, and checked like a value given on the command
    line; a list default is copied, so no parse returns the table's own
    list."""
    if groups is None:
        groups = option_groups(parser)
    for option in SERVE_OPTIONS:
        groups[option.group].add_argument(
            option.flag, **{**option.options, "default": copy.copy(option.default())}
        )


def check_serve_arguments(parser, args):
    """The checks of the shared options that involve more than one."""
    if args.announce_served_name and not args.served_model_name:
        parser.error("--announce-served-name needs --served-model-name")
    if args.compact_keep is not None and args.compact_at is None:
        parser.error("--compact-keep needs --compact-at")
    if args.compact_memory is not None and args.compact_at is None:
        parser.error("--compact-memory needs --compact-at")
    if args.persistent_cache and args.max_cache_disk == 0:
        parser.error(
            "--persistent-cache needs the SSD cache --max-cache-disk 0 turns off"
        )
    if args.max_cache_disk_writes and args.max_cache_disk == 0:
        parser.error(
            "--max-cache-disk-writes needs the SSD cache --max-cache-disk 0 turns off"
        )
    if args.cache_dir is not None and not args.persistent_cache:
        parser.error("--cache-dir needs --persistent-cache")
    if args.recalibrate_ane and args.disable_ane:
        parser.error(
            "--recalibrate-ane needs the Neural Engine --disable-ane turns off"
        )


def serve_argv(args):
    """The server's command line for the shared options `args` sets to other
    than their defaults; the server reads the defaults itself."""
    argv = []
    for option in SERVE_OPTIONS:
        value = getattr(args, option.dest)
        if option.secret or value == option.default():
            continue
        if option.options.get("action") == "store_true":
            argv.append(option.flag)
        elif option.options.get("action") == "append":
            for item in value:
                argv.extend((option.flag, option.text(item)))
        else:
            argv.extend((option.flag, option.text(value)))
    return argv


def serve_environment(args):
    """The environment the server reads the shared secrets from."""
    return {
        option.environment: getattr(args, option.dest)
        for option in SERVE_OPTIONS
        if option.secret and getattr(args, option.dest) is not None
    }
