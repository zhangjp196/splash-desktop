//! The tool-call projector's tests, ported from the Python tests that
//! drive `StreamingToolCallProjector` (`dev/tests/tool_output.py`'s
//! `project` and `dev/tests/server/test_partial_tool_output.py`'s cases),
//! each expectation checked against the Python's own output.

use std::collections::{BTreeMap, HashMap};

use splash_server::chat_format::{inkling2, qwen, ArgumentLayout, ChatFormat, TOOL_CALL_OPEN};
use splash_server::output::{
    convert_value, ProjectorEvent, ReasoningPart, ReasoningSplitter, StaticTypes,
    StreamingToolCallProjector, ToolCall, Types,
};

fn types(names: &[&str]) -> Types {
    names.iter().map(|name| name.to_string()).collect()
}

/// The provider of a request that offers `run_tests` with a string path
/// and an integer count, as the Python test's policy reads.
fn run_tests_types() -> StaticTypes {
    let mut tools = BTreeMap::new();
    let mut parameters = HashMap::new();
    parameters.insert("path".to_string(), types(&["string"]));
    parameters.insert("count".to_string(), types(&["integer"]));
    tools.insert("run_tests".to_string(), (parameters, None));
    StaticTypes { tools }
}

fn projector() -> StreamingToolCallProjector {
    StreamingToolCallProjector::new(
        Box::new(run_tests_types()),
        7,
        &qwen(),
        false,
    )
}

/// The call the Python's projector produces for the whole output.
fn expected_call() -> ToolCall {
    ToolCall {
        id: "call_7_0".into(),
        name: "run_tests".into(),
        arguments: r#"{"path":"src/main.rs","count":3}"#.into(),
    }
}

#[test]
fn a_call_projects_into_argument_deltas() {
    let mut projector = projector();
    let output = format!(
        "{TOOL_CALL_OPEN}\n<function=run_tests>\n<parameter=path>\nsrc/main.rs\n</parameter>\n<parameter=count>\n3\n</parameter>\n</function>\n"
    );
    let mut events = projector.put(&output);
    let (content, calls, owed) = projector.finish(false);
    events.extend(owed);
    // The whitespace that only framed the call is dropped.
    assert_eq!(content, "");
    assert_eq!(calls, vec![expected_call()]);
    // The stream: the call's opening, then the arguments in deltas.
    assert_eq!(
        events[0],
        ProjectorEvent::ToolCall {
            index: 0,
            id: "call_7_0".into(),
            name: "run_tests".into(),
        }
    );
    let deltas: Vec<String> = events
        [1..]
        .iter()
        .filter_map(|event| match event {
            ProjectorEvent::ToolDelta { chunk, .. } => Some(chunk.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(
        deltas.concat(),
        r#"{"path":"src/main.rs","count":3}"#,
        "the deltas assemble the arguments"
    );
    // The string value streams as it is written; the integer converts at
    // its end.
    assert!(deltas.contains(&&"src/main.rs".to_string()));
    assert!(deltas.contains(&&r#","count":3"#.to_string()));
}

#[test]
fn a_call_cut_short_keeps_its_arguments() {
    let mut projector = projector();
    let output = format!(
        "{TOOL_CALL_OPEN}\n<function=run_tests>\n<parameter=path>\nsrc/ma"
    );
    projector.put(&output);
    let (content, calls, _owed) = projector.finish(true);
    // Cut output keeps the open call with the arguments it has, and no
    // call whose name it cut; the content is what the stream published.
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].arguments, r#"{"path":"src/ma"#);
    assert!(content.contains("src/ma") || content.is_empty());
}

#[test]
fn without_a_policy_a_call_opening_is_text() {
    let mut projector = StreamingToolCallProjector::without_policy(1, &qwen());
    let mut events = projector.put("hello ");
    events.extend(projector.put(&format!(
        "{TOOL_CALL_OPEN}\n<function=run_tests>\n"
    )));
    events.extend(projector.put(&format!("{} tail", "\u{003c}\u{002f}\u{0074}\u{0068}\u{0069}\u{006e}\u{006b}\u{003e}")));
    let (content, calls, _owed) = projector.finish(false);
    // Without a tool policy the output has no calls: a call's opening is
    // text, and only the reasoning's closes are dropped.
    assert!(calls.is_empty());
    assert_eq!(
        content,
        format!(
            "hello {TOOL_CALL_OPEN}\n<function=run_tests>\n tail"
        )
    );
    let texts: Vec<String> = events
        .iter()
        .filter_map(|event| match event {
            ProjectorEvent::Content(text) => Some(text.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(texts.concat(), content);
}

#[test]
fn a_repeated_parameter_keeps_its_first_value() {
    let mut projector = projector();
    let output = format!(
        "{TOOL_CALL_OPEN}\n<function=run_tests>\n<parameter=path>\nfirst\n</parameter>\n<parameter=path>\nsecond\n</parameter>\n</function>\n"
    );
    projector.put(&output);
    let (_content, calls, _owed) = projector.finish(false);
    assert_eq!(calls[0].arguments, r#"{"path":"first"}"#);
}

#[test]
fn values_convert_by_their_declared_types() {
    // A string value reads as the text; an integer as the JSON it spells.
    assert_eq!(
        convert_value("src/main.rs", &types(&["string"])),
        serde_json::json!("src/main.rs")
    );
    assert_eq!(convert_value("3", &types(&["integer"])), serde_json::json!(3));
    // A number declared reads an integer too.
    assert_eq!(convert_value("3", &types(&["number"])), serde_json::json!(3));
    // Empty types never reach convert_value in production (the value
    // streams); the function itself reads the JSON the text spells.
    assert_eq!(convert_value("3", &Types::new()), serde_json::json!(3));
    // A boolean declared without a string may be spelled as Python does.
    assert_eq!(
        convert_value("True", &types(&["boolean"])),
        serde_json::json!(true)
    );
    // Text that spells no JSON of a declared type is its text.
    assert_eq!(
        convert_value("not json", &types(&["integer"])),
        serde_json::json!("not json")
    );
}

// Inkling 2's calls, a JSON object in the model's message named for the
// function, read in pieces as they arrive, through the splitter and the
// projector as a request reads them. Ported from `InklingCallReadingTests`.
const MODEL: &str = "<|message_model|>";
const THINKING: &str = "<|content_thinking|>";
const TEXT: &str = "<|content_text|>";
const END: &str = "<|end_message|>";

/// A block of Inkling 2's output: the model's message of `kind`.
fn block(kind: &str, text: &str) -> String {
    format!("{MODEL}{kind}{text}{END}")
}

/// A call as Inkling 2's template writes it: the model's message named for
/// the function, then the call's JSON object, compact.
fn inkling2_call(name: &str, arguments: &str) -> String {
    let quoted = serde_json::to_string(name).expect("a name as JSON");
    let raw = quoted.trim_matches('"');
    format!("{MODEL}{raw}<|content_invoke_tool_json|>{{\"name\":{quoted},\"args\":{arguments}}}{END}")
}

/// `text` in pieces of `size` characters.
fn pieces(text: &str, size: usize) -> Vec<String> {
    let characters: Vec<char> = text.chars().collect();
    if characters.is_empty() {
        return Vec::new();
    }
    characters
        .chunks(size)
        .map(|chunk| chunk.iter().collect())
        .collect()
}

/// The reasoning, the content and the calls a request reads from `text` in
/// pieces of `size` characters, and the events it streamed.
fn read_inkling(
    format: &ChatFormat,
    text: &str,
    size: usize,
    incomplete: bool,
) -> (String, String, Vec<ToolCall>, Vec<ProjectorEvent>) {
    let mut splitter = ReasoningSplitter::new(false, Some(format), true);
    let mut projector = StreamingToolCallProjector::new(
        Box::new(StaticTypes {
            tools: BTreeMap::new(),
        }),
        7,
        format,
        false,
    );
    let mut reasoning = String::new();
    let mut events = Vec::new();
    let mut parts = Vec::new();
    for piece in pieces(text, size) {
        parts.extend(splitter.put(&piece));
    }
    parts.extend(splitter.finish());
    for part in parts {
        match part {
            ReasoningPart::Reasoning(text) => reasoning.push_str(&text),
            ReasoningPart::Content(text) => events.extend(projector.put(&text)),
        }
    }
    let (content, calls, owed) = projector.finish(incomplete);
    events.extend(owed);
    (reasoning, content, calls, events)
}

fn streamed_arguments(events: &[ProjectorEvent]) -> String {
    events
        .iter()
        .filter_map(|event| match event {
            ProjectorEvent::ToolDelta { chunk, .. } => Some(chunk.clone()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .concat()
}

fn calls_read(calls: &[ToolCall]) -> Vec<(String, String)> {
    calls
        .iter()
        .map(|call| (call.name.clone(), call.arguments.clone()))
        .collect()
}

#[test]
fn inkling_calls_text_and_reasoning_read_in_any_pieces() {
    let format = inkling2();
    let weather = inkling2_call("weather", r#"{"city":"Paris","days":3}"#);
    let time = inkling2_call("time", "{}");
    let text = format!(
        "{}{}{}{}",
        block(THINKING, "Look it up."),
        block(TEXT, "Let me look."),
        weather,
        time
    );
    for size in 1..=text.chars().count() + 1 {
        let (reasoning, content, calls, events) = read_inkling(&format, &text, size, false);
        assert_eq!(
            (reasoning.as_str(), content.as_str()),
            ("Look it up.", "Let me look."),
            "size {size}"
        );
        assert_eq!(
            calls_read(&calls),
            vec![
                (
                    "weather".to_string(),
                    r#"{"city":"Paris","days":3}"#.to_string()
                ),
                ("time".to_string(), "{}".to_string()),
            ],
            "size {size}"
        );
        // The arguments streamed are the arguments read.
        assert_eq!(
            streamed_arguments(&events),
            r#"{"city":"Paris","days":3}{}"#,
            "size {size}"
        );
    }
}

#[test]
fn inkling_json_call_with_whitespace_after_wrapper_close() {
    let format = inkling2();
    let call = inkling2_call("weather", r#"{"city":"Paris"}"#);
    let call = call.strip_suffix(END).expect("a call ends at END");
    let text = format!("{call} {END}");
    let expected = r#"{"city":"Paris"}"#;
    for size in [1, text.chars().count()] {
        let (_, content, calls, events) = read_inkling(&format, &text, size, false);
        assert_eq!(content, "", "size {size}");
        assert_eq!(calls[0].arguments, expected, "size {size}");
        assert_eq!(streamed_arguments(&events), expected, "size {size}");
    }
}

#[test]
fn inkling_a_cut_call_keeps_the_arguments_it_has() {
    let format = inkling2();
    let text = inkling2_call("weather", r#"{"city":"Paris","days":3}"#);
    let cut = &text[..text.find("days").expect("the call names days")];
    let (_, _, calls, _) = read_inkling(&format, cut, 4, true);
    assert_eq!(
        calls_read(&calls),
        vec![("weather".to_string(), "{\"city\":\"Paris\",\"".to_string())]
    );
}

#[test]
fn inkling_an_object_laid_out_otherwise_is_read_whole() {
    let format = inkling2();
    let text = format!(
        "{MODEL}weather<|content_invoke_tool_json|>{{ \"args\": {{\"city\": \"Paris\"}}, \"name\": \"weather\" }}{END}"
    );
    for size in [1, 5, text.chars().count()] {
        let (_, _, calls, _) = read_inkling(&format, &text, size, false);
        let arguments: serde_json::Value =
            serde_json::from_str(&calls[0].arguments).expect("arguments are JSON");
        assert_eq!(
            arguments,
            serde_json::json!({"city": "Paris"}),
            "size {size}"
        );
    }
}

#[test]
fn inkling_json_call_s_object_takes_the_keys_its_syntax_states() {
    let mut format = inkling2();
    format.call_syntax.arguments = ArgumentLayout::Json {
        name_key: "function",
        arguments_key: "arguments",
    };
    let header = format!("{MODEL}weather<|content_invoke_tool_json|>");
    for body in [
        // Streamed after the object's name, and laid out otherwise, read
        // whole.
        r#"{"function":"weather","arguments":{"city":"Paris"}}"#,
        r#"{ "arguments": {"city": "Paris"}, "function": "weather" }"#,
    ] {
        let text = format!("{header}{body}{END}");
        for size in [1, 5, text.chars().count()] {
            let (_, _, calls, _) = read_inkling(&format, &text, size, false);
            let arguments: serde_json::Value =
                serde_json::from_str(&calls[0].arguments).expect("arguments are JSON");
            assert_eq!(
                arguments,
                serde_json::json!({"city": "Paris"}),
                "body {body:?}, size {size}"
            );
        }
    }
}
