//! The chat format of each model family Splash serves: how its model
//! frames reasoning and lays out tool calls, which the server reads its
//! output by and constrains it to, and the tokens it shares with the
//! engine and the tokenizer. Ported from `server/chat_format.py`.

/// The tags every family's template frames reasoning and calls with, each
/// one token of its tokenizer: a think block, and a call's opening and
/// close.
pub const THINK_START: &str = "\u{003c}\u{0074}\u{0068}\u{0069}\u{006e}\u{006b}\u{003e}";
pub const THINK_END: &str = "\u{003c}\u{002f}\u{0074}\u{0068}\u{0069}\u{006e}\u{006b}\u{003e}";
pub const TOOL_CALL_OPEN: &str = "\u{003c}\u{0074}\u{006f}\u{006f}\u{006c}\u{005f}\u{0063}\u{0061}\u{006c}\u{006c}\u{003e}";
pub const TOOL_CALL_CLOSE: &str = "\u{003c}\u{002f}\u{0074}\u{006f}\u{006f}\u{006c}\u{005f}\u{0063}\u{0061}\u{006c}\u{006c}\u{003e}";

/// How a family's chat template lays a tool call out between
/// TOOL_CALL_OPEN and TOOL_CALL_CLOSE: name_open, the function's name and
/// name_close, then each argument, then arguments_close. An argument is
/// key_open, its name and key_close, then value_open, its value and
/// value_close. Grammars write calls that way, and the projector reads
/// them that way.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallSyntax {
    pub name_open: &'static str,
    pub name_close: &'static str,
    pub key_open: &'static str,
    pub key_close: &'static str,
    pub value_open: &'static str,
    pub value_close: &'static str,
    pub arguments_close: &'static str,
    /// The tag a call opens with where the family frames it as a message (a
    /// call of the "json" kind); empty where TOOL_CALL_OPEN opens it.
    pub call_tag: &'static str,
    /// The tag that closes a call of the "json" kind; empty where the
    /// arguments' close and TOOL_CALL_CLOSE do.
    pub call_close: &'static str,
    /// How the arguments are laid out: as argument tags (Qwen's, Flint's),
    /// or as one JSON object (Inkling 2's), whose keys name the function and
    /// its arguments.
    pub arguments: ArgumentLayout,
    /// Whether each of its tags is a token of the family's tokenizer, as
    /// TOOL_CALL_OPEN and TOOL_CALL_CLOSE are in every family's, which
    /// grammars then write as that token; otherwise they write the tags as
    /// text.
    pub tags_are_tokens: bool,
}

/// How a call's arguments are laid out between the call's tags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArgumentLayout {
    /// Each argument is key_open, its name and key_close, then value_open,
    /// the value and value_close.
    Tags,
    /// The arguments are one JSON object, `{"<name_key>":NAME,"<arguments_key>":{...}}`,
    /// streamed as written.
    Json {
        name_key: &'static str,
        arguments_key: &'static str,
    },
}

impl ToolCallSyntax {
    /// Whether the call's arguments are one JSON object.
    pub fn is_json(&self) -> bool {
        matches!(self.arguments, ArgumentLayout::Json { .. })
    }

    /// The text a call opens with, up to its function's name.
    pub fn call_open(&self) -> String {
        if self.call_tag.is_empty() {
            format!("{TOOL_CALL_OPEN}{}", self.name_open)
        } else {
            self.call_tag.to_string()
        }
    }

    /// What follows TOOL_CALL_OPEN in a call of tool `name`, up to its
    /// arguments.
    pub fn function_opening(&self, name: &str) -> String {
        format!("{}{name}{}", self.name_open, self.name_close)
    }

    /// The character a function's name ends at: the first of name_close,
    /// or where it has none, of the tags that follow the name, each of
    /// which opens with it.
    pub fn name_end(&self) -> char {
        let candidate = if self.name_close.is_empty() {
            self.key_open
        } else {
            self.name_close
        };
        candidate.chars().next().unwrap_or('\0')
    }

    /// The tags that may follow an argument: the next one's opening, the
    /// arguments' close without the space its layout sets around it, and
    /// the call's close a model may write without the arguments'.
    pub fn argument_tags(&self) -> Vec<&'static str> {
        [self.key_open, self.arguments_close.trim(), TOOL_CALL_CLOSE]
            .into_iter()
            .filter(|tag| !tag.is_empty())
            .collect()
    }

    /// Where a value ends: at its close where a tag that may follow an
    /// argument follows it, so a value may hold the tags in any other
    /// order.
    pub fn value_ends(&self) -> Vec<String> {
        self.argument_tags()
            .iter()
            .map(|tag| format!("{}{tag}", self.value_close))
            .collect()
    }
}

/// Qwen3-Coder's XML, as Qwen's templates lay a call out: a tag around the
/// function and around each parameter, on lines of their own.
pub const QWEN_XML: ToolCallSyntax = ToolCallSyntax {
    name_open: "\n<function=",
    name_close: ">\n",
    key_open: "<parameter=",
    key_close: ">",
    value_open: "\n",
    value_close: "\n</parameter>\n",
    arguments_close: "</function>\n",
    call_tag: "",
    call_close: "",
    arguments: ArgumentLayout::Tags,
    tags_are_tokens: false,
};

/// GLM-4.7's argument tags, as Flint's template lays a call out: the
/// function's name right after TOOL_CALL_OPEN, then a key tag and a value
/// tag for each argument, with nothing between the tags, each tag one
/// token. The tags are Unicode group separators U+11D3..U+11D6.
pub const GLM_ARGS: ToolCallSyntax = ToolCallSyntax {
    name_open: "",
    name_close: "",
    key_open: "<arg_key>",
    key_close: "</arg_key>",
    value_open: "<arg_value>",
    value_close: "</arg_value>",
    arguments_close: "",
    call_tag: "",
    call_close: "",
    arguments: ArgumentLayout::Tags,
    tags_are_tokens: true,
};

/// Inkling 2's JSON call: the model's message tagged for the function, then
/// the call as one JSON object, `{"name":NAME,"args":{...}}`, closed by the
/// message end; each tag is a token. Ported from `INKLING2_JSON`.
pub const INKLING2_JSON: ToolCallSyntax = ToolCallSyntax {
    name_open: "",
    name_close: "<|content_invoke_tool_json|>",
    key_open: "",
    key_close: "",
    value_open: "",
    value_close: "",
    arguments_close: "",
    call_tag: "<|message_model|>",
    call_close: "<|end_message|>",
    arguments: ArgumentLayout::Json { name_key: "name", arguments_key: "args" },
    tags_are_tokens: true,
};

/// What the server reads, writes and checks in a family's tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatFormat {
    /// The model's vocabulary, the rows of its logits that a constraint's
    /// masks cover: its target layout's vocabularySize, which may exceed
    /// its tokenizer's.
    pub vocabulary: u32,
    /// The engine's stop tokens, each with the text its tokenizer encodes
    /// as that token; the tokenizer's EOS is one.
    pub stop_tokens: Vec<(&'static str, u32)>,
    /// The text that opens a reasoning block and the one that closes it.
    pub think_open: &'static str,
    pub think_close: &'static str,
    /// The token of THINK_END, which closes the reasoning.
    pub think_end_id: u32,
    /// A token the model may emit to enter a reasoning block after ordinary
    /// generation begins; absent when the prompt itself controls the block.
    pub think_block_start_id: Option<u32>,
    /// The token of THINK_START where the model opens its reasoning
    /// itself, as its first token; `None` where the generation prompt
    /// opens it, as Qwen's do by the request's reasoning effort.
    pub think_start_id: Option<u32>,
    /// The tokens of think_open where the model opens its reasoning itself,
    /// as a template without a thinking switch leaves it to (Flint's), or
    /// may open it again after text (Inkling 2's).
    pub think_start_ids: Vec<u32>,
    /// Whether a request's reasoning effort or enable_thinking reaches the
    /// model's template (Qwen's and Inkling 2's), or the model decides each
    /// turn (Flint's).
    pub reasoning_switch: bool,
    /// Whether the model may open a reasoning block again after text, where
    /// reasoning returns (Inkling 2's); otherwise only the output's start
    /// reasons.
    pub reasoning_returns: bool,
    /// The texts that open a block of the answer's text, each closed by
    /// text_close, which the answer's text leaves out.
    pub text_frames: Vec<&'static str>,
    pub text_close: Option<&'static str>,
    /// Whether the model opens each of its messages itself (Inkling 2's), so
    /// the generation prompt appends no message opening.
    pub opens_own_message: bool,
    /// The tags the model writes that are not its text: a call's and a
    /// message's blocks, which the answer keeps whole or drops.
    pub visible_tags: Vec<&'static str>,
    /// The tokens a chat prompt's turns open with, and the text an image's
    /// placeholder tokens stand for; empty where the family has none.
    pub turn_openings: Vec<&'static str>,
    pub image_pad: Option<&'static str>,
    /// The image preprocessing contract the native engine expects for this
    /// family; Qwen's processors are unrelated to its placeholder text.
    pub image_processor: crate::protocol::ImageProcessor,
    /// The token of TOOL_CALL_OPEN.
    pub call_open_id: u32,
    pub call_syntax: ToolCallSyntax,
    /// Whether a call's opening also ends the reasoning where a call may
    /// follow (Qwen's); false where the model opens its reasoning itself and
    /// closes it before it calls one (Flint's, Inkling 2's).
    pub calls_end_reasoning: bool,
    /// The template's special token after which prompt tokenization
    /// reuses a cached prompt's tokens.
    pub message_boundary: &'static str,
}

impl ChatFormat {
    pub fn stop_ids(&self) -> Vec<u32> {
        self.stop_tokens.iter().map(|(_text, id)| *id).collect()
    }

    /// Whether a request turns the model's reasoning on and off: its
    /// reasoning effort or enable_thinking opens the think block in the
    /// generation prompt, or leaves it out. A model that opens its
    /// reasoning itself decides each turn whether to reason, whatever the
    /// request says.
    pub fn reasoning_switch(&self) -> bool {
        self.reasoning_switch
    }

    /// Whether a call's opening also ends the reasoning where a call may
    /// follow. A Qwen model may call a tool in the think block its
    /// generation prompt opened, without closing it; a model that opens
    /// its reasoning itself closes it before it calls one, so there a
    /// call's opening is reasoning, as Flint's own parser reads it.
    pub fn calls_end_reasoning(&self) -> bool {
        self.calls_end_reasoning
    }
}

/// The Qwen families': a padded vocabulary, the think close and the turn
/// end as stop tokens, and a generation prompt that opens the think block
/// when the request thinks.
/// The Qwen families' format.
pub fn qwen() -> ChatFormat {
    ChatFormat {
    vocabulary: 248320,
    stop_tokens: vec![
        ("\u{003c}\u{002f}\u{0074}\u{0068}\u{0069}\u{006e}\u{006b}\u{003e}", 248044),
        ("<|im_end|>", 248046),
    ],
    think_open: THINK_START,
    think_close: THINK_END,
    think_end_id: 248069,
    think_block_start_id: None,
    think_start_id: None,
    think_start_ids: Vec::new(),
    reasoning_switch: true,
    reasoning_returns: false,
    text_frames: Vec::new(),
    text_close: None,
    opens_own_message: false,
    visible_tags: Vec::new(),
    turn_openings: vec!["<|im_start|>user", "<|im_start|>assistant"],
    image_pad: Some("<|image_pad|>"),
    image_processor: crate::protocol::ImageProcessor::Qwen,
    call_open_id: 248058,
    call_syntax: QWEN_XML,
    calls_end_reasoning: true,
    message_boundary: "<|im_end|>",
    }
}

/// Flint's: a vocabulary its tokenizer fills, the end-of-text and the role
/// tokens as stop tokens, and a generation prompt that leaves reasoning to
/// the model. Every chat prompt ends with the assistant's role token.
/// Flint's format.
pub fn flint() -> ChatFormat {
    ChatFormat {
    vocabulary: 150144,
    stop_tokens: vec![
        ("<|end_of_text|>", 150001),
        ("\u{003c}\u{0074}\u{0068}\u{0069}\u{006e}\u{006b}\u{003e}", 150003),
        ("\u{003c}\u{002f}\u{0074}\u{0068}\u{0069}\u{006e}\u{006b}\u{003e}", 150005),
        ("<|developer|>", 150018),
    ],
    think_open: THINK_START,
    think_close: THINK_END,
    think_end_id: 150007,
    think_block_start_id: Some(150006),
    think_start_id: Some(150006),
    think_start_ids: vec![150006],
    reasoning_switch: false,
    reasoning_returns: false,
    text_frames: Vec::new(),
    text_close: None,
    opens_own_message: false,
    visible_tags: Vec::new(),
    turn_openings: vec!["<|user|>", "<|assistant|>", "<|observation|>"],
    image_pad: None,
    image_processor: crate::protocol::ImageProcessor::Qwen,
    call_open_id: 150010,
    call_syntax: GLM_ARGS,
    calls_end_reasoning: false,
    message_boundary: "\u{003c}\u{0074}\u{0068}\u{0069}\u{006e}\u{006b}\u{003e}",
    }
}

/// Inkling 2's: the model opens each of its messages itself, the reasoning
/// (`<|content_thinking|>`) may return after text, the answer's text and a
/// call error are framed by `<|content_text|>` and `<|content_tool_error|>`,
/// and a call is one JSON object. A turn ends with
/// `<|content_model_end_sampling|>`, the family's EOS. Ported from
/// `INKLING2` in `server/chat_format.py`.
pub fn inkling2() -> ChatFormat {
    ChatFormat {
        vocabulary: 201024,
        stop_tokens: vec![("<|content_model_end_sampling|>", 200006)],
        think_open: "<|message_model|><|content_thinking|>",
        think_close: "<|end_message|>",
        think_end_id: 200010,
        think_block_start_id: Some(200008),
        think_start_id: Some(200001),
        think_start_ids: vec![200001, 200008],
        reasoning_switch: true,
        reasoning_returns: true,
        text_frames: vec![
            "<|message_model|><|content_text|>",
            "<|message_model|><|content_tool_error|>",
            "<|message_model|><|content_invoke_tool_text|>",
        ],
        text_close: Some("<|end_message|>"),
        opens_own_message: true,
        visible_tags: vec![
            "<|message_model|>",
            "<|content_thinking|>",
            "<|content_text|>",
            "<|content_tool_error|>",
            "<|content_invoke_tool_text|>",
            "<|content_invoke_tool_json|>",
            "<|end_message|>",
        ],
        turn_openings: vec!["<|message_user|>", "<|message_model|>", "<|message_tool|>"],
        image_pad: Some("<|content_image|>"),
        image_processor: crate::protocol::ImageProcessor::Inkling,
        call_open_id: 200001,
        call_syntax: INKLING2_JSON,
        calls_end_reasoning: false,
        message_boundary: "<|end_message|>",
    }
}
