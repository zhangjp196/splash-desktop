"""Tokenizer contract and cached token-level output constraints."""

import threading
from concurrent.futures import Future, wait

from llguidance import LLExecutor, LLMatcher, LLParserLimits, LLTokenizer, grammar_from
from llguidance.numpy import (
    allocate_token_bitmask,
    fill_next_token_bitmask_par,
    fill_next_token_bitmask_par_with_draft_tokens,
)

from . import runtime as engine_runtime
from .chat_format import THINK_END, THINK_START, TOOL_CALL_OPEN
from .errors import APIError, ConstraintError
from .fast_tokenizer import guidance_tokenizer
from .lru import LRUCache


class TokenConstraint:
    # A mask request simulates at most the engine's target verify rows
    # (ExecutionLimits::targetVerifyRows, 8: the pending anchor and seven
    # draft proposals) and takes a mask before and after each.
    MAX_ROWS = 9

    def __init__(self, matcher, executor, chat_format):
        self.matcher = matcher
        self.executor = executor
        self.chat_format = chat_format
        # The model's vocabulary, which each mask covers, and the engine's
        # stop tokens, which end a grammar's output.
        self.vocabulary = chat_format.vocabulary
        self.eos_tokens = chat_format.stop_ids
        self.bitmask = allocate_token_bitmask(self.MAX_ROWS, self.vocabulary)
        # Generated batches the grammar has not consumed yet. The reader
        # thread commits them; the mask thread consumes them before the next
        # mask, so reading the native stream never waits for the grammar.
        self._lock = threading.Lock()
        self._committed: list[tuple[int, ...]] = []

    def commit(self, token_ids):
        if any(not 0 <= token < self.vocabulary for token in token_ids):
            raise ConstraintError("generated token is out of range")
        with self._lock:
            self._committed.append(tuple(token_ids))

    def finish(self):
        """Checks the tokens generated after the last mask."""
        self._consume_committed()

    def clone(self):
        """Another constraint over the same grammar, for another choice of
        one request: the compiled matcher is deep-copied, so the choices
        consume it independently."""
        return TokenConstraint(
            self.matcher.deep_copy(), self.executor, self.chat_format
        )

    def masks(self, simulation_tokens):
        self._consume_committed()
        if len(simulation_tokens) >= self.MAX_ROWS:
            raise ConstraintError("too many simulation tokens")
        in_range = next(
            (
                index
                for index, token in enumerate(simulation_tokens)
                if not 0 <= token < self.vocabulary
            ),
            len(simulation_tokens),
        )
        valid_count = self.matcher.validate_tokens(list(simulation_tokens[:in_range]))
        valid_tokens = simulation_tokens[:valid_count]
        if valid_tokens:
            fill_next_token_bitmask_par_with_draft_tokens(
                self.executor,
                [(self.matcher, 0, list(valid_tokens))],
                self.bitmask,
            )
        else:
            fill_next_token_bitmask_par(
                self.executor, [(self.matcher, 0)], self.bitmask
            )
        rows = len(simulation_tokens) + 1
        valid_rows = valid_count + 1
        if valid_rows < rows:
            self.bitmask[valid_rows:rows] = self.bitmask[valid_rows - 1]
        if not self.bitmask[:valid_rows].any(axis=1).all():
            raise ConstraintError("output grammar has no valid token")
        return self.bitmask[:rows].tobytes()

    def _consume_committed(self):
        with self._lock:
            batches, self._committed = self._committed, []
        for token_ids in batches:
            # LLGuidance's bulk API rejects EOS after a NoExtension stop.
            stopped_eos = (
                len(token_ids) == 1
                and token_ids[0] in self.eos_tokens
                and not self.matcher.is_error()
                and self.matcher.is_stopped()
                and self.matcher.is_accepting()
            )
            valid = (
                self.matcher.consume_token(token_ids[0])
                if stopped_eos
                else self.matcher.consume_tokens(token_ids)
            )
            if not valid:
                # The lines after the first dump the parser state, output
                # included.
                error = self.matcher.get_error()
                raise ConstraintError(
                    error.splitlines()[0] if error else "invalid token"
                )


class TokenizerContractError(ValueError):
    """The model's tokenizer does not encode the tags its chat format reads
    the model's output by, or the text the engine stops it at, as the format
    has them. The fork's original checks raise EngineUnhealthy; the checks
    added with Inkling 2 raise this, as upstream does."""


def _upstream_format(chat_format):
    """Whether a format states its tags and stop texts as upstream does,
    instead of the fork's fixed tags and (text, id) stop pairs."""
    return bool(chat_format.visible_tags) or any(
        isinstance(stop, str) for stop in chat_format.stop_tokens
    )


def _validate_upstream_tags(tokenizer, chat_format):
    """The checks a format that names its own tags needs, which the fork's
    single-token ones do not: a reasoning opening of several tokens, the
    visible tags and the stop texts each of one token."""
    expected = {
        chat_format.think_close: (chat_format.think_end_id,),
        chat_format.call_syntax.call_tag: (chat_format.call_open_id,),
    }
    if chat_format.think_start_ids:
        expected[chat_format.think_open] = chat_format.think_start_ids
    for text, token_ids in expected.items():
        if tokenizer.encode(text, add_special_tokens=False) != list(token_ids):
            native = (
                f"native token {token_ids[0]}"
                if len(token_ids) == 1
                else f"native tokens {list(token_ids)}"
            )
            raise TokenizerContractError(
                f"tokenizer must encode {text!r} as {native}"
            )
    for tag in chat_format.visible_tags:
        if len(tokenizer.encode(tag, add_special_tokens=False)) != 1:
            raise TokenizerContractError(
                f"tokenizer must encode the tag {tag!r} as one token"
            )
    for stop in chat_format.stop_texts:
        if len(tokenizer.encode(stop, add_special_tokens=False)) != 1:
            raise TokenizerContractError(
                f"tokenizer must encode the stop text {stop!r} as one token"
            )


def validate_tokenizer(tokenizer, chat_format):
    """Before the engine starts, refuse a tokenizer that does not encode the
    tags chat_format reads the model's output by as that format has them. A
    format that names its own tags gets upstream's checks (multi-token think
    opening, visible tags, stop texts); the fork's Qwen and Flint keep their
    fixed single-token tags, (text, id) stops and EngineUnhealthy errors."""
    vocabulary = tokenizer.get_vocab()
    if not vocabulary or any(
        type(token_id) is not int or not 0 <= token_id < chat_format.vocabulary
        for token_id in vocabulary.values()
    ):
        raise engine_runtime.EngineUnhealthy(
            "tokenizer vocabulary does not fit the native model"
        )
    if _upstream_format(chat_format):
        _validate_upstream_tags(tokenizer, chat_format)
        if tokenizer.eos_token_id not in chat_format.stop_ids:
            raise TokenizerContractError(
                "tokenizer EOS token does not match the native model"
            )
        return
    expected = {
        **dict(chat_format.stop_tokens),
        THINK_END: chat_format.think_end_id,
        TOOL_CALL_OPEN: chat_format.call_open_id,
    }
    if chat_format.think_start_id is not None:
        expected[THINK_START] = chat_format.think_start_id
    for token, token_id in expected.items():
        if vocabulary.get(token) != token_id or tokenizer.encode(
            token, add_special_tokens=False
        ) != [token_id]:
            raise engine_runtime.EngineUnhealthy(
                f"tokenizer must encode {token!r} as native token {token_id}"
            )
    if tokenizer.eos_token_id not in chat_format.stop_ids:
        raise engine_runtime.EngineUnhealthy(
            "tokenizer EOS token does not match the native model"
        )


def stop_token_ids(tokenizer, chat_format):
    """The tokens the tokenizer encodes the chat format's stop texts as, one
    each (validate_tokenizer), which the engine's Ready must state too."""
    return tuple(
        tokenizer.encode(stop, add_special_tokens=False)[0]
        for stop in chat_format.stop_texts
    )


def check_capabilities(tokenizer, chat_format, ready):
    """Once the engine is Ready, refuse a tokenizer that does not fit what it
    serves: its vocabulary must fit the engine's, its stop texts encode as
    exactly the engine's stop tokens, its EOS be one of them, and, where the
    engine serves images, the format's image placeholder be one token."""
    vocabulary = tokenizer.get_vocab()
    if not vocabulary or any(
        type(token_id) is not int or not 0 <= token_id < ready.vocabulary_size
        for token_id in vocabulary.values()
    ):
        raise TokenizerContractError(
            "tokenizer vocabulary does not fit the native model"
        )
    stops = stop_token_ids(tokenizer, chat_format)
    if sorted(stops) != sorted(ready.stop_token_ids):
        raise TokenizerContractError(
            f"the tokenizer encodes the stop texts {chat_format.stop_texts} as "
            f"tokens {stops}, but the native model stops at {ready.stop_token_ids}"
        )
    if tokenizer.eos_token_id not in ready.stop_token_ids:
        raise TokenizerContractError(
            "tokenizer EOS token does not match the native model"
        )
    if ready.vision:
        pad = chat_format.image_pad
        if pad is None:
            raise TokenizerContractError(
                "the native model serves images, but its chat template has no "
                "image placeholder"
            )
        if len(tokenizer.encode(pad, add_special_tokens=False)) != 1:
            raise TokenizerContractError(
                f"tokenizer must encode the image placeholder {pad!r} as one token"
            )


def _grammar_error(error):
    # A compiler panic carries a backtrace rather than a reason, and the lines
    # after the first echo the grammar source with every schema it holds.
    if error.startswith("panic"):
        return APIError(400, "tool or output schema is too large to compile")
    return APIError(400, f"unsupported output schema: {error.splitlines()[0]}")


# The parser limits every matcher is built with. llguidance admits 2,000
# items in a row by default, and a call offers every parameter name of its
# tool at once: about a thousand names reach that row, so a strict tool as
# wide as a generated argument object or an MCP catalog's could not be
# served at all. Matchers are built with room for about ten thousand names;
# a tool wider still is generated with free arguments instead of failing the
# request (frontend._tool_constraint), and the grammar cache bounds what the
# wider rows cost to build.
PARSER_LIMITS = LLParserLimits(max_items_in_row=20_000)


class ToolTooWide(APIError):
    """Strict tools whose call opening the compiled grammar cannot admit,
    as one with far more parameter names than a parser row takes cannot.
    The frontend regenerates their arguments freely rather than refusing
    the request; escaped, this is still an invalid request."""

    def __init__(self, tools):
        self.tools = tuple(tools)
        super().__init__(
            400, f"tool {self.tools[0]} has too many parameters to constrain"
        )


def grammar_for_source(format, source):
    """A request's own grammar or regex as the grammar `ConstraintFactory`
    compiles: GBNF and regex go through llguidance's own converters. A source
    the converter refuses is the request's error, not the server's."""
    try:
        return grammar_from(format, source)
    except Exception as error:
        reason = str(error).splitlines()[0] if str(error) else type(error).__name__
        raise APIError(400, f"unsupported {format} grammar: {reason}") from error


class ConstraintFactory:
    CACHE_SIZE = 32
    CACHE_SOURCE_BYTES = 8 * 1024 * 1024

    @staticmethod
    def table(tokenizer, chat_format, vocabulary):
        """llguidance's table of `tokenizer`, which every grammar's masks
        cover: the model's vocabulary, which the fork also uses to bound
        logit_bias, and the chat format's stop tokens, one each. Built once
        while the engine loads its weights."""
        return guidance_tokenizer(
            tokenizer,
            n_vocab=vocabulary,
            eos_token=list(stop_token_ids(tokenizer, chat_format)),
            slices=LLTokenizer.json_slices(),
        )

    def __init__(self, tokenizer, chat_format):
        self.chat_format = chat_format
        self.tokenizer = guidance_tokenizer(
            tokenizer,
            n_vocab=chat_format.vocabulary,
            eos_token=list(chat_format.stop_ids),
            slices=LLTokenizer.json_slices(),
        )
        self.executor = LLExecutor()
        # Compiled matchers by grammar, within a budget of grammar bytes.
        self.cache = LRUCache(self.CACHE_SOURCE_BYTES, self.CACHE_SIZE)
        self.lock = threading.Lock()
        self.pending = {}
        self.hits = 0
        self.misses = 0

    def create(self, grammar, *, timeout=None, prefixes=None):
        """`prefixes`, called when the grammar is compiled, returns pairs of
        a tool's name and the tokens its output must be able to begin with. A
        grammar can compile and still exceed the parser's limits where
        generation reaches a construct, after the whole prompt has been
        processed, so the calls it admits are checked here; a tool whose
        opening it cannot admit raises ToolTooWide rather than failing the
        request mid-generation."""
        matcher = self._matcher(grammar, timeout, prefixes)
        return TokenConstraint(matcher.deep_copy(), self.executor, self.chat_format)

    def _matcher(self, grammar, timeout, prefixes):
        # Compilation uses the frontend's bounded preparation slots. Share
        # identical misses without blocking unrelated immutable templates.
        with self.lock:
            cached = self.cache.get(grammar)
            if cached is not None:
                self.hits += 1
                return cached
            pending = self.pending.get(grammar)
            owner = pending is None
            if owner:
                pending = self.pending[grammar] = Future()
        if not owner:
            if not wait((pending,), timeout=timeout).done:
                raise APIError(504, "request timed out", "request_timeout")
            matcher = pending.result()
            with self.lock:
                # The shared matcher, if kept, is now the most recently used.
                self.cache.get(grammar)
                self.hits += 1
            return matcher
        try:
            error = LLMatcher.validate_grammar(
                grammar, self.tokenizer, limits=PARSER_LIMITS
            )
            if error:
                raise _grammar_error(error)
            matcher = LLMatcher(
                self.tokenizer, grammar, log_level=0, limits=PARSER_LIMITS
            )
            if matcher.is_error():
                raise _grammar_error(matcher.get_error())
            too_wide = []
            for name, tokens in prefixes() if prefixes else ():
                if not matcher.deep_copy().consume_tokens(tokens):
                    too_wide.append(name)
            if too_wide:
                raise ToolTooWide(too_wide)
            size = len(grammar.encode())
            # Oversized grammars remain usable without displacing the cache.
            # This bounds source bytes; LLGuidance bounds compiler complexity.
            with self.lock:
                self.misses += 1
                self.cache.put(grammar, matcher, size)
            pending.set_result(matcher)
            return matcher
        except BaseException as error:
            pending.set_exception(error)
            raise
        finally:
            with self.lock:
                del self.pending[grammar]

    def stats(self):
        with self.lock:
            return {
                "entries": len(self.cache),
                "capacity": self.cache.capacity,
                "source_bytes": self.cache.bytes,
                "source_budget_bytes": self.cache.budget_bytes,
                "hits": self.hits,
                "misses": self.misses,
            }
