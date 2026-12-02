//! The output's reasoning and its answer, as the output arrives. Ported
//! from `server/output.py`'s `ReasoningSplitter`.

use crate::chat_format::{ChatFormat, THINK_END, THINK_START};
use crate::output::stop::hold_partial;

/// What one `put` decided: the reasoning and the content it released.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReasoningPart {
    Reasoning(String),
    Content(String),
}

/// The output's reasoning and its answer, as the output arrives, in the
/// blocks of its chat format. The reasoning starts the output where the
/// generation prompt opened it (`thinking`), and where the model opens its
/// reasoning itself (`think_start_ids`), it follows the format's think_open
/// that starts the output, which is dropped; where the format's reasoning
/// returns after text (`reasoning_returns`), each think_open in the answer
/// starts it again. It ends at the format's think_close, which is dropped
/// too, and where a call may follow (`tool_calls`) and a call's opening
/// ends it (`calls_end_reasoning`), at a call's opening, which begins the
/// answer. The tags that frame the answer's text (`text_frames`,
/// `text_close`) are dropped from it, and where they are, a call, from its
/// call_tag through its call_close, is the answer's as it is written, for
/// the projector to read. A text completion, which has no chat format,
/// reasons only where `thinking` says so, and calls no tool.
pub struct ReasoningSplitter {
    reasoning: bool,
    /// Whether the new text may yet open its reasoning: until it shows
    /// whether it starts with think_open. A format whose reasoning returns
    /// opens it wherever its answer holds think_open (content_tags).
    opening: bool,
    pending: String,
    /// Whether the newlines after the reasoning's close, which set the
    /// answer apart in the chat template's layout of a turn, are still to
    /// be dropped.
    separator: bool,
    think_open: String,
    think_close: String,
    ends: Vec<String>,
    /// The tags the answer holds that are not its text: those that frame
    /// its text, think_open where reasoning returns after text, and a
    /// call's call_tag where the answer's text is framed, whose call stays
    /// whole through its call_close.
    content_tags: Vec<String>,
    call_tag: Option<String>,
    call_close: Option<String>,
    in_call: bool,
}

impl ReasoningSplitter {
    pub fn new(
        thinking: bool,
        chat_format: Option<&ChatFormat>,
        tool_calls: bool,
    ) -> ReasoningSplitter {
        let (think_open, think_close) = match chat_format {
            Some(format) => (format.think_open.to_string(), format.think_close.to_string()),
            None => (THINK_START.to_string(), THINK_END.to_string()),
        };
        let opening = !thinking
            && chat_format
                .map(|format| !format.think_start_ids.is_empty() && !format.reasoning_returns)
                .unwrap_or(false);
        let mut ends = vec![think_close.clone()];
        if let Some(format) = chat_format {
            if tool_calls && format.calls_end_reasoning() {
                ends.push(format.call_syntax.call_open());
            }
        }
        let mut content_tags: Vec<String> = Vec::new();
        let mut call_tag = None;
        let mut call_close = None;
        if let Some(format) = chat_format {
            content_tags.extend(format.text_frames.iter().map(|tag| (*tag).to_string()));
            if let Some(close) = format.text_close {
                content_tags.push(close.to_string());
            }
            if format.reasoning_returns {
                content_tags.push(think_open.clone());
            }
            if !format.text_frames.is_empty() {
                call_tag = Some(format.call_syntax.call_tag.to_string());
                call_close = Some(format.call_syntax.call_close.to_string());
                content_tags.push(format.call_syntax.call_tag.to_string());
            }
        }
        ReasoningSplitter {
            reasoning: thinking,
            opening,
            pending: String::new(),
            separator: false,
            think_open,
            think_close,
            ends,
            content_tags,
            call_tag,
            call_close,
            in_call: false,
        }
    }

    /// Whether the output so far ends inside its reasoning.
    pub fn in_reasoning(&self) -> bool {
        self.reasoning
    }

    /// The text as it arrives, split into the reasoning and the content it
    /// released.
    pub fn put(&mut self, text: &str) -> Vec<ReasoningPart> {
        let mut text = text.to_string();
        if self.opening {
            self.pending.push_str(&text);
            if self.pending.len() < self.think_open.len()
                && self.think_open.starts_with(&self.pending)
            {
                return Vec::new();
            }
            self.opening = false;
            text = std::mem::take(&mut self.pending);
            if text.starts_with(&self.think_open) {
                self.reasoning = true;
                text = text[self.think_open.len()..].to_string();
            }
        }
        if !self.reasoning {
            return self.content(text);
        }
        self.reasoning_content(text)
    }

    /// The text as the reasoning it is, up to its close or a call's
    /// opening.
    fn reasoning_content(&mut self, text: String) -> Vec<ReasoningPart> {
        self.pending.push_str(&text);
        let mut found: Vec<(usize, String)> = self
            .ends
            .iter()
            .filter_map(|marker| {
                self.pending
                    .find(marker.as_str())
                    .map(|index| (index, marker.clone()))
            })
            .collect();
        found.sort();
        if let Some((end, marker)) = found.into_iter().next() {
            let reasoning = self.pending[..end].to_string();
            // The close is dropped; a call's opening begins the answer,
            // so it stays in the content.
            let mut content = self.pending[end..].to_string();
            let is_close = marker == self.think_close;
            if is_close {
                content = content[self.think_close.len()..].to_string();
            }
            self.pending.clear();
            self.reasoning = false;
            self.separator = is_close;
            let mut output = Vec::new();
            if !reasoning.is_empty() {
                output.push(ReasoningPart::Reasoning(reasoning));
            }
            output.extend(self.content(content));
            return output;
        }
        let markers: Vec<&str> = self.ends.iter().map(|marker| marker.as_str()).collect();
        let pending = std::mem::take(&mut self.pending);
        let (ready, held) = hold_partial(&pending, &markers);
        self.pending = held.to_string();
        if ready.is_empty() {
            Vec::new()
        } else {
            vec![ReasoningPart::Reasoning(ready.to_string())]
        }
    }

    fn content(&mut self, mut text: String) -> Vec<ReasoningPart> {
        if self.separator {
            text = text.trim_start_matches('\n').to_string();
            if text.is_empty() {
                return Vec::new();
            }
            self.separator = false;
        }
        if self.content_tags.is_empty() {
            return if text.is_empty() {
                Vec::new()
            } else {
                vec![ReasoningPart::Content(text)]
            };
        }
        self.pending.push_str(&text);
        let mut output = Vec::new();
        loop {
            if self.in_call {
                let close = self.call_close.clone().unwrap_or_default();
                match self.pending.find(&close) {
                    None => {
                        let pending = self.pending.clone();
                        let (ready, held) = hold_partial(&pending, &[close.as_str()]);
                        self.pending = held.to_string();
                        if !ready.is_empty() {
                            output.push(ReasoningPart::Content(ready.to_string()));
                        }
                        return output;
                    }
                    Some(end) => {
                        let end = end + close.len();
                        output.push(ReasoningPart::Content(self.pending[..end].to_string()));
                        self.pending = self.pending[end..].to_string();
                        self.in_call = false;
                        continue;
                    }
                }
            }
            // The answer without its tags: the earliest tag the text
            // holds, and the longest where several start at once. A tag
            // that a longer one begins, at the text's end, waits for the
            // text that tells them apart.
            let mut found: Option<(usize, usize, usize)> = None;
            for (index, tag) in self.content_tags.iter().enumerate() {
                let Some(start) = self.pending.find(tag.as_str()) else {
                    continue;
                };
                let length = tag.len();
                found = match found {
                    Some((best_start, best_length, _))
                        if start > best_start
                            || (start == best_start && length <= best_length) =>
                    {
                        found
                    }
                    _ => Some((start, length, index)),
                };
            }
            let Some((start, _, tag_index)) = found else {
                let tags: Vec<&str> =
                    self.content_tags.iter().map(|tag| tag.as_str()).collect();
                let pending = self.pending.clone();
                let (ready, held) = hold_partial(&pending, &tags);
                self.pending = held.to_string();
                if !ready.is_empty() {
                    output.push(ReasoningPart::Content(ready.to_string()));
                }
                return output;
            };
            let tag = self.content_tags[tag_index].clone();
            if start != 0 {
                output.push(ReasoningPart::Content(self.pending[..start].to_string()));
            }
            self.pending = self.pending[start..].to_string();
            if self
                .content_tags
                .iter()
                .any(|longer| longer.len() > tag.len() && longer.starts_with(&self.pending))
            {
                return output;
            }
            self.pending = self.pending[tag.len()..].to_string();
            if tag == self.think_open {
                self.reasoning = true;
                let text = std::mem::take(&mut self.pending);
                output.extend(self.reasoning_content(text));
                return output;
            }
            if Some(&tag) == self.call_tag.as_ref() {
                // A call, its tag and its text, as it is written.
                output.push(ReasoningPart::Content(tag));
                self.in_call = true;
            }
        }
    }

    /// The pending text as the output ends: the reasoning's or the
    /// answer's, whichever was open.
    pub fn finish(&mut self) -> Vec<ReasoningPart> {
        if self.pending.is_empty() {
            return Vec::new();
        }
        let kind = if self.reasoning {
            ReasoningPart::Reasoning
        } else {
            ReasoningPart::Content
        };
        let text = std::mem::take(&mut self.pending);
        vec![kind(text)]
    }
}
