//! Strumenti (tool calling): conversazioni con strumenti, chiamate e risultati nel formato
//! di ogni modello, e lettura delle chiamate nel testo generato.
//!
//! Formati (dai modelli di conversazione dei GGUF):
//! - Hermes (Qwen3, Qwen2.5 e gli altri ChatML): strumenti in `<tools></tools>` nel blocco
//!   system, chiamate `<tool_call>\n{"name": …, "arguments": {…}}\n</tool_call>`, risultati
//!   in un turno `user` con `<tool_response>`.
//! - XML di Qwen4: chiamate `<tool_call>\n<function=nome>\n<parameter=p>\nvalore\n</parameter>
//!   \n</function>\n</tool_call>`, risultati nel ruolo `tool`.
//! - Muse-Glimmer: messaggi a destinatario (`to=self`, `to=commentary`, `to=nome`, `to=user`),
//!   chiamate in blocchi `<atem:function_calls>`, una per messaggio, risultati
//!   `<|start|>tool nome<|message|><tool_output …>`.
//!
//! I valori dei parametri scritti come testo (XML di Qwen4 e Muse) prendono il tipo dallo
//! schema dello strumento (stringa, numero, booleano, oggetto o lista in JSON).

use crate::json::{self, Json};
use crate::tokenizer::Tokenizer;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// Una chiamata a uno strumento.
#[derive(Clone, Debug)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// Argomenti (di solito un oggetto).
    pub args: Json,
}

/// Un messaggio della conversazione.
#[derive(Clone, Debug, Default)]
pub struct Msg {
    pub role: String,
    pub content: String,
    /// Chiamate fatte dall'assistente in questo messaggio.
    pub calls: Vec<ToolCall>,
    /// Risultato di uno strumento: chiamata a cui risponde e nome dello strumento.
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
    /// Ragionamento dell'assistente in questo messaggio (se il client lo rimanda).
    pub reasoning: String,
}

/// Livello di ragionamento chiesto dal client (`reasoning_effort` di OpenAI, `think` di
/// Ollama). Off: risposta diretta.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Effort {
    #[default]
    Off,
    Low,
    Medium,
    High,
    XHigh,
}

impl Effort {
    pub fn parse(s: &str) -> Effort {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "none" | "minimal" | "off" | "false" | "no" => Effort::Off,
            "low" => Effort::Low,
            "high" => Effort::High,
            "xhigh" | "max" | "maximum" => Effort::XHigh,
            _ => Effort::Medium,
        }
    }
}

impl Msg {
    pub fn new(role: &str, content: &str) -> Msg {
        Msg { role: String::from(role), content: String::from(content), ..Default::default() }
    }
}

/// Formato degli strumenti del modello.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    Hermes,
    QwenXml,
    Muse,
    /// Llama 3.1: {"name": …, "parameters": …}.
    Llama,
}

pub fn format_of(arch: &str) -> Format {
    match arch {
        "qwen4exp" => Format::QwenXml,
        "muse-glimmer" => Format::Muse,
        a if a.starts_with("llama") => Format::Llama,
        _ => Format::Hermes,
    }
}

/// Funzione di uno strumento nel formato di OpenAI ({"type": "function", "function": {...}})
/// o direttamente la funzione.
fn function_of(tool: &Json) -> &Json {
    tool.get("function").unwrap_or(tool)
}

fn tool_name(tool: &Json) -> &str {
    function_of(tool).get("name").and_then(Json::as_str).unwrap_or("")
}

/// Schema dei parametri dello strumento `name`.
fn params_of<'a>(tools: &'a [Json], name: &str) -> Option<&'a Json> {
    tools.iter().find(|t| tool_name(t) == name).and_then(|t| function_of(t).get("parameters"))
}

// ------------------------------------------------------------------ conversazioni

/// Conversazione nel formato del modello, con gli strumenti (vuoto = nessuno) e il livello
/// di ragionamento, pronta per la risposta dell'assistente.
pub fn chat_prompt(arch: &str, msgs: &[Msg], tools: &[Json], effort: Effort) -> String {
    match arch {
        "muse-glimmer" => muse_prompt(msgs, tools, effort),
        "qwen4exp" => qwen4_prompt(msgs, tools, effort),
        a if a.starts_with("llama") => llama_prompt(msgs, tools),
        a => chatml_prompt(a, msgs, tools, effort),
    }
}

const HERMES_HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";

fn hermes_tools(tools: &[Json]) -> String {
    let mut s = String::from(HERMES_HEAD);
    for t in tools {
        s.push('\n');
        s.push_str(&t.dump());
    }
    s.push_str("\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
    s
}

/// Argomenti come li scrivono i modelli di conversazione (testo JSON).
fn args_text(a: &Json) -> String {
    match a {
        Json::Str(s) => s.clone(),
        a => a.dump(),
    }
}

/// ChatML con gli strumenti Hermes (Qwen3, Qwen2.5, ...).
fn chatml_prompt(arch: &str, msgs: &[Msg], tools: &[Json], effort: Effort) -> String {
    let mut p = String::new();
    let mut rest = msgs;
    if !tools.is_empty() {
        p.push_str("<|im_start|>system\n");
        if let Some(m) = msgs.first().filter(|m| m.role == "system") {
            p.push_str(&m.content);
            p.push_str("\n\n");
            rest = &msgs[1..];
        }
        p.push_str(&hermes_tools(tools));
        p.push_str("<|im_end|>\n");
    }
    let mut i = 0;
    while i < rest.len() {
        let m = &rest[i];
        match m.role.as_str() {
            "assistant" => {
                p.push_str("<|im_start|>assistant\n");
                p.push_str(&m.content);
                for (k, c) in m.calls.iter().enumerate() {
                    if k > 0 || !m.content.is_empty() {
                        p.push('\n');
                    }
                    p.push_str("<tool_call>\n{\"name\": \"");
                    p.push_str(&c.name);
                    p.push_str("\", \"arguments\": ");
                    p.push_str(&args_text(&c.args));
                    p.push_str("}\n</tool_call>");
                }
                p.push_str("<|im_end|>\n");
            }
            "tool" => {
                // Risultati consecutivi in un solo turno user.
                p.push_str("<|im_start|>user");
                while i < rest.len() && rest[i].role == "tool" {
                    p.push_str("\n<tool_response>\n");
                    p.push_str(&rest[i].content);
                    p.push_str("\n</tool_response>");
                    i += 1;
                }
                p.push_str("<|im_end|>\n");
                continue;
            }
            r => {
                p.push_str("<|im_start|>");
                p.push_str(if r == "developer" { "system" } else { r });
                p.push('\n');
                p.push_str(&m.content);
                p.push_str("<|im_end|>\n");
            }
        }
        i += 1;
    }
    p.push_str("<|im_start|>assistant\n");
    if arch == "qwen3" && effort == Effort::Off {
        // Risposta diretta, senza la fase di "ragionamento".
        p.push_str("<think>\n\n</think>\n\n");
    }
    p
}

/// Qwen4: primo blocco system con il livello di ragionamento e gli strumenti.
fn qwen4_prompt(msgs: &[Msg], tools: &[Json], effort: Effort) -> String {
    let level = match effort {
        Effort::Off => "off",
        Effort::Low => "low",
        Effort::Medium | Effort::High => "high",
        Effort::XHigh => "xhigh",
    };
    let mut p = format!("<|im_start|>system\nReasoning effort is set to {}.", level);
    if !tools.is_empty() {
        p.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for t in tools {
            // Nel formato di OpenAI così com'è, altrimenti avvolto.
            if t.get("type").and_then(Json::as_str) == Some("function") && t.get("function").is_some() {
                p.push_str(&t.dump());
            } else {
                let f = function_of(t).clone();
                p.push_str(&Json::Obj(alloc::vec![(String::from("type"), Json::Str(String::from("function"))), (String::from("function"), f)]).dump());
            }
            p.push('\n');
        }
        p.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    }
    p.push_str("<|im_end|>\n");
    for m in msgs {
        match m.role.as_str() {
            "assistant" => {
                p.push_str("<|im_start|>assistant\n<think>");
                p.push_str(m.reasoning.trim());
                p.push_str("</think>");
                p.push_str(m.content.trim());
                for c in &m.calls {
                    p.push_str("<tool_call>\n<function=");
                    p.push_str(&c.name);
                    p.push_str(">\n");
                    if let Some(o) = c.args.as_obj() {
                        for (k, v) in o {
                            p.push_str("<parameter=");
                            p.push_str(k);
                            p.push_str(">\n");
                            match v {
                                Json::Str(s) => p.push_str(s),
                                v => p.push_str(&v.dump()),
                            }
                            p.push_str("\n</parameter>\n");
                        }
                    }
                    p.push_str("</function>\n</tool_call>");
                }
                p.push_str("<|im_end|>\n");
            }
            "tool" => {
                p.push_str("<|im_start|>tool\n");
                p.push_str(&m.content);
                p.push_str("\n<|im_end|>\n");
            }
            r => {
                p.push_str("<|im_start|>");
                p.push_str(if r == "developer" { "system" } else { r });
                p.push('\n');
                p.push_str(&m.content);
                p.push_str("<|im_end|>\n");
            }
        }
    }
    p.push_str("<|im_start|>assistant\n<think>");
    if effort == Effort::Off {
        p.push_str("</think>");
    }
    p
}

/// Llama 3. Con gli strumenti il formato di Llama 3.1 (modello di conversazione ufficiale):
/// "Environment: ipython" e data nel sistema, strumenti nel primo messaggio dell'utente,
/// chiamate {"name": …, "parameters": …}, risultati nel ruolo ipython.
fn llama_prompt(msgs: &[Msg], tools: &[Json]) -> String {
    let mut p = String::from("<|begin_of_text|>");
    if !tools.is_empty() {
        let (system, mut rest) = match msgs.first() {
            Some(m) if m.role == "system" => (m.content.trim(), &msgs[1..]),
            _ => ("", msgs),
        };
        p.push_str("<|start_header_id|>system<|end_header_id|>\n\nEnvironment: ipython\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n");
        p.push_str(system);
        p.push_str("<|eot_id|>");
        p.push_str("<|start_header_id|>user<|end_header_id|>\n\nGiven the following functions, please respond with a JSON for a function call with its proper arguments that best answers the given prompt.\n\nRespond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.Do not use variables.\n\n");
        for t in tools {
            p.push_str(&t.dump_indent(4));
            p.push_str("\n\n");
        }
        if let Some(m) = rest.first() {
            p.push_str(m.content.trim());
            rest = &rest[1..];
        }
        p.push_str("<|eot_id|>");
        for m in rest {
            if let Some(c) = m.calls.first() {
                p.push_str(&format!("<|start_header_id|>assistant<|end_header_id|>\n\n{{\"name\": \"{}\", \"parameters\": {}}}<|eot_id|>", c.name, c.args.dump()));
            } else if m.role == "tool" || m.role == "ipython" {
                // Per il modello di conversazione anche una stringa è "iterable": va in JSON.
                let mut q = String::new();
                json::quote(&m.content, &mut q);
                p.push_str(&format!("<|start_header_id|>ipython<|end_header_id|>\n\n{}<|eot_id|>", q));
            } else {
                p.push_str(&format!("<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>", m.role, m.content.trim()));
            }
        }
        p.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
        return p;
    }
    for m in msgs {
        let role = if m.role == "tool" { "ipython" } else { m.role.as_str() };
        p.push_str("<|start_header_id|>");
        p.push_str(role);
        p.push_str("<|end_header_id|>\n\n");
        p.push_str(&m.content);
        for c in &m.calls {
            p.push_str("<tool_call>\n{\"name\": \"");
            p.push_str(&c.name);
            p.push_str("\", \"arguments\": ");
            p.push_str(&args_text(&c.args));
            p.push_str("}\n</tool_call>");
        }
        p.push_str("<|eot_id|>");
    }
    p.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    p
}

/// Muse-Glimmer: testo dell'utente senza sequenze di controllo ("<|" spezzato).
fn esc(s: &str) -> String {
    s.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
}

fn esc_header(s: &str) -> String {
    esc(s).replace(['\r', '\n'], " ")
}

fn esc_attr(s: &str) -> String {
    esc_header(s).replace('&', "&amp;").replace('"', "&quot;").replace('\'', "&#39;").replace('<', "&lt;").replace('>', "&gt;")
}

const MUSE_TOOLS_HEAD: &str = "In this environment you have access to a set of tools you can use to answer the user's question.\n\nYou can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\nString and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\nHere are the functions available in JSONSchema format:\n";

const MUSE_TOOLS_TAIL: &str = "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\nto=example_tool_name_1.example_function_name_1\n\n<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\nto=example_tool_name_2.example_function_name_2\n\n<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\nTool Use Constraints:\nYou can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";

/// Muse-Glimmer: descrizione degli strumenti (funzioni; niente spazi dei nomi).
fn muse_tool_defs(tools: &[Json]) -> String {
    let mut s = String::from(MUSE_TOOLS_HEAD);
    s.push_str("// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas");
    for t in tools {
        let f = function_of(t);
        let name = f.get("name").and_then(Json::as_str).unwrap_or("");
        let desc = f.get("description").and_then(Json::as_str).unwrap_or("");
        let params = match f.get("parameters") {
            None | Some(Json::Null) => String::from("{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}"),
            Some(Json::Obj(o)) if o.is_empty() => String::from("{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}"),
            Some(p @ Json::Obj(o)) if !o.iter().any(|(k, _)| k == "additionalProperties") => {
                let d = p.dump();
                format!("{}, \"additionalProperties\": false}}", &d[..d.len() - 1])
            }
            Some(p) => p.dump(),
        };
        let mut nq = String::new();
        json::quote(name, &mut nq);
        let mut dq = String::new();
        json::quote(desc, &mut dq);
        s.push_str(&format!("\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}", esc(&nq), esc(&dq), esc(&params)));
    }
    s.push_str(MUSE_TOOLS_TAIL);
    s.trim().into()
}

fn muse_recipients(tools: &[Json]) -> String {
    let mut s = String::from("Use the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    let mut list = String::from("\"self\", \"commentary\"");
    if let Some(first) = tools.first() {
        s.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
        list.push_str(&format!(", \"{}\"", esc_header(&format!("[func_name] (e.g., {})", tool_name(first)))));
    }
    s.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    list.push_str(", \"user\"");
    s.push_str(&format!("\n# Valid recipients: {}.", list));
    s
}

/// Muse-Glimmer (modello di conversazione del GGUF, funzioni senza spazi dei nomi):
/// istruzioni del primo messaggio system, livello di ragionamento (8 "low" senza
/// ragionamento, poi 32, 256, 512), destinatari. Senza strumenti né ragionamento la
/// risposta si apre già verso l'utente (`to=user`); altrimenti il destinatario lo sceglie il
/// modello (`to=self` per il ragionamento).
fn muse_prompt(msgs: &[Msg], tools: &[Json], effort: Effort) -> String {
    let strength = match effort {
        Effort::Off | Effort::Low => 8,
        Effort::Medium => 32,
        Effort::High => 256,
        Effort::XHigh => 512,
    };
    let mut parts: Vec<String> = alloc::vec![
        String::from("You are an open source large language model trained by Meta Superintelligence Labs"),
        String::from("Knowledge cutoff: 2026-02-28."),
    ];
    let (instructions, rest) = match msgs.first() {
        Some(m) if m.role == "system" || m.role == "developer" => (
            Some(
                esc(&m.content)
                    .replace("Reasoning effort", "Reasoning strength")
                    .replace("Reasoning Effort", "Reasoning Strength")
                    .replace("reasoning effort", "reasoning strength")
                    .replace("REASONING EFFORT", "REASONING STRENGTH"),
            ),
            &msgs[1..],
        ),
        _ => (None, msgs),
    };
    let has_strength = instructions.as_ref().is_some_and(|i| i.to_lowercase().contains("reasoning strength:"));
    if let Some(i) = instructions.filter(|i| !i.is_empty()) {
        parts.push(i);
    }
    if !tools.is_empty() {
        parts.push(muse_tool_defs(tools));
    }
    if !has_strength {
        parts.push(format!("Reasoning strength: {}.", strength));
    }
    parts.push(muse_recipients(tools));
    let mut p = String::from("<|start|>system<|message|>");
    p.push_str(&parts.join("\n\n"));
    p.push_str("<|eot|>");
    for (i, m) in rest.iter().enumerate() {
        let next_same = rest.get(i + 1).is_some_and(|n| n.role == m.role);
        match m.role.as_str() {
            "system" | "developer" => {
                p.push_str(&format!("<|start|>{}<|message|>{}<|eot|>", m.role, esc(&m.content)));
            }
            "tool" => {
                let name = m
                    .name
                    .clone()
                    .or_else(|| {
                        let id = m.tool_call_id.as_deref()?;
                        rest.iter().flat_map(|x| x.calls.iter()).find(|c| c.id == id).map(|c| c.name.clone())
                    })
                    .unwrap_or_else(|| m.tool_call_id.clone().unwrap_or_default());
                p.push_str(&format!(
                    "<|start|>tool {}<|message|><tool_output name=\"{}\">\n{}\n</tool_output><|eot|>",
                    esc_header(&name),
                    esc_attr(&name),
                    esc(&m.content)
                ));
            }
            "assistant" => {
                let body = esc(&m.content);
                if !m.reasoning.is_empty() {
                    p.push_str(&format!("<|start|>assistant to=self<|message|>{}<|eom|>", esc(&m.reasoning)));
                }
                if !m.calls.is_empty() {
                    if !body.is_empty() {
                        p.push_str(&format!("<|start|>assistant to=commentary<|message|>{}<|eom|>", body));
                    }
                    for (k, c) in m.calls.iter().enumerate() {
                        p.push_str(&format!("<|start|>assistant to={}<|message|>", esc_header(&c.name)));
                        p.push_str(&format!("<atem:function_calls>\n<atem:invoke name=\"{}\">\n", esc_attr(&c.name)));
                        if let Some(o) = c.args.as_obj() {
                            for (k2, v) in o {
                                let val = match v {
                                    Json::Bool(b) => String::from(if *b { "true" } else { "false" }),
                                    Json::Null => String::from("null"),
                                    Json::Str(s) => esc(s),
                                    v @ (Json::Obj(_) | Json::Arr(_)) => esc(&v.dump()),
                                    v => esc(&v.dump()),
                                };
                                p.push_str(&format!("<atem:parameter name=\"{}\">{}</atem:parameter>\n", esc_attr(k2), val));
                            }
                        }
                        p.push_str("</atem:invoke>\n</atem:function_calls>");
                        let last = k + 1 == m.calls.len();
                        p.push_str(if last && !next_same { "<|eot|>" } else { "<|eom|>" });
                    }
                } else if !body.is_empty() || m.reasoning.is_empty() {
                    p.push_str(&format!("<|start|>assistant to=user<|message|>{}<|eot|>", body));
                }
            }
            _ => {
                p.push_str(&format!("<|start|>user<|message|>{}<|eot|>", esc(&m.content)));
            }
        }
    }
    p.push_str(if tools.is_empty() && effort == Effort::Off { "<|start|>assistant to=user<|message|>" } else { "<|start|>assistant" });
    p
}

// ------------------------------------------------------------------ uscita del modello

/// Valore di un parametro scritto come testo, con il tipo dello schema.
fn typed(value: &str, schema: Option<&Json>) -> Json {
    let ty = schema.and_then(|s| s.get("type")).and_then(Json::as_str);
    let t = value.trim();
    match ty {
        Some("string") => Json::Str(String::from(value)),
        Some("integer") | Some("number") => t.parse::<f64>().map(Json::Num).unwrap_or_else(|_| Json::Str(String::from(value))),
        Some("boolean") => match t {
            "true" | "True" => Json::Bool(true),
            "false" | "False" => Json::Bool(false),
            _ => Json::Str(String::from(value)),
        },
        Some("null") if t == "null" => Json::Null,
        _ => json::parse(t).unwrap_or_else(|_| Json::Str(String::from(value))),
    }
}

/// Toglie le entità XML dagli attributi (`&quot;` ecc.).
fn unescape_attr(s: &str) -> String {
    s.replace("&quot;", "\"").replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
}

/// Legge il testo generato man mano: separa il ragionamento (Qwen: fino a `</think>`;
/// Muse: messaggi `to=self`) dal testo per l'utente (anche a flusso) e alla fine dà le
/// chiamate agli strumenti.
pub struct OutParser {
    fmt: Format,
    tools: Vec<Json>,
    /// Qwen3/Qwen4 con il ragionamento: ancora dentro il ragionamento, suo testo trattenuto
    /// (la coda potrebbe essere l'inizio di "</think>") e già passato; Qwen3 lo apre con
    /// "<think>" (da togliere).
    in_think: bool,
    think_buf: String,
    think_shown: usize,
    think_tag: bool,
    /// Dopo il ragionamento si tolgono gli a capo iniziali del testo.
    lead_ws: bool,
    /// Testo generato dopo il ragionamento (token speciali compresi).
    raw: String,
    /// Byte di `raw` già passati come testo visibile (Hermes, XML di Qwen4, Llama).
    shown: usize,
    /// Muse con il destinatario scelto dal modello (strumenti o ragionamento): posizione in
    /// `raw` del prossimo messaggio, byte del messaggio in corso già passati, testo già dato.
    muse_open: bool,
    muse_at: usize,
    muse_shown: usize,
    muse_any: bool,
    done: bool,
    seed: u64,
    pub calls: Vec<ToolCall>,
}

const TC_OPEN: &str = "<tool_call>";

/// Lunghezza della coda di `s` che potrebbe essere l'inizio di `tag` (da trattenere).
fn partial_tail(s: &str, tag: &str) -> usize {
    let mut k = 0;
    for n in 1..tag.len() {
        if s.len() >= n && s.is_char_boundary(s.len() - n) && s.ends_with(&tag[..n]) {
            k = n;
        }
    }
    k
}

impl OutParser {
    /// `tools` vuoto: niente chiamate; `effort` diverso da Off: il modello ragiona prima di
    /// rispondere (Qwen3, Qwen4, Muse). `seed` per gli id delle chiamate.
    pub fn new(arch: &str, tools: &[Json], effort: Effort, seed: u64) -> OutParser {
        let fmt = format_of(arch);
        let qwen_think = effort != Effort::Off && matches!(arch, "qwen4exp" | "qwen3");
        OutParser {
            fmt,
            tools: tools.to_vec(),
            in_think: qwen_think,
            think_buf: String::new(),
            think_shown: 0,
            think_tag: arch == "qwen3",
            lead_ws: qwen_think,
            raw: String::new(),
            shown: 0,
            muse_open: fmt == Format::Muse && (!tools.is_empty() || effort != Effort::Off),
            muse_at: 0,
            muse_shown: 0,
            muse_any: false,
            done: false,
            seed,
            calls: Vec::new(),
        }
    }

    fn active(&self) -> bool {
        !self.tools.is_empty()
    }

    /// Fine della generazione con il token `t` (Muse con il destinatario scelto dal modello
    /// continua fino a `<|eot|>`: i messaggi intermedi finiscono con `<|eom|>`).
    pub fn is_end(&self, tok: &Tokenizer, t: u32) -> bool {
        if self.muse_open {
            return Some(t) == tok.eos || tok.token_bytes(t) == b"<|eot|>";
        }
        // Llama 3.1: <|python_tag|> è un token di controllo ma apre una chiamata a uno
        // strumento (la legge il parser), non chiude la risposta.
        if tok.token_bytes(t) == b"<|python_tag|>" {
            return false;
        }
        tok.is_end(t)
    }

    /// La risposta è finita anche senza un token di fine (Muse: messaggio all'utente chiuso).
    pub fn done(&self) -> bool {
        self.done
    }

    fn new_id(&mut self) -> String {
        self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        format!("call_{:016x}", self.seed)
    }

    /// Aggiunge il testo di un token; restituisce (testo da mostrare ora, ragionamento).
    pub fn push(&mut self, text: &str) -> (String, String) {
        if self.muse_open {
            self.raw.push_str(text);
            return self.muse_step();
        }
        let mut reasoning = String::new();
        let mut text = String::from(text);
        if self.in_think {
            self.think_buf.push_str(&text);
            text.clear();
            if self.think_tag {
                // Qwen3: "<think>" in testa (se manca, niente ragionamento).
                let t = self.think_buf.trim_start();
                if t.len() >= 7 || !"<think>".starts_with(t) {
                    if let Some(r) = t.strip_prefix("<think>") {
                        self.think_buf = String::from(r.trim_start_matches('\n'));
                        self.think_tag = false;
                    } else if !"<think>".starts_with(t) {
                        self.in_think = false;
                        self.lead_ws = false;
                        text = core::mem::take(&mut self.think_buf);
                    }
                }
                if self.think_tag {
                    return (String::new(), String::new());
                }
            }
            if self.in_think {
                // Niente spazi all'inizio del ragionamento.
                if self.think_shown == 0 {
                    let lead = self.think_buf.len() - self.think_buf.trim_start().len();
                    self.think_buf.drain(..lead);
                }
                match self.think_buf.find("</think>") {
                    Some(p) => {
                        reasoning.push_str(self.think_buf[self.think_shown.min(p)..p].trim_end());
                        text = String::from(&self.think_buf[p + 8..]);
                        self.in_think = false;
                    }
                    None => {
                        // Si trattengono anche gli spazi finali (prima di "</think>" spariscono).
                        let mut end = self.think_buf.len() - partial_tail(&self.think_buf, "</think>");
                        while end > self.think_shown && self.think_buf[..end].ends_with(char::is_whitespace) {
                            end = self.think_buf[..end].trim_end().len().max(self.think_shown);
                        }
                        if end > self.think_shown {
                            reasoning.push_str(&self.think_buf[self.think_shown..end]);
                            self.think_shown = end;
                        }
                        return (String::new(), reasoning);
                    }
                }
            }
        }
        if self.lead_ws {
            let t = text.trim_start();
            if t.is_empty() {
                return (String::new(), reasoning);
            }
            text = String::from(t);
            self.lead_ws = false;
        }
        if !self.active() {
            return (text, reasoning);
        }
        self.raw.push_str(&text);
        let end = match self.fmt {
            Format::Llama => {
                // Una chiamata è un JSON (o <|python_tag|>) all'inizio: si trattiene tutto.
                let t = self.raw.trim_start();
                if t.starts_with('{') || t.starts_with("<|python_tag|>") || (t.is_empty() || "<|python_tag|>".starts_with(t)) {
                    self.shown
                } else {
                    self.raw.len()
                }
            }
            // Visibile: tutto prima del primo "<tool_call>", trattenendo la coda che potrebbe
            // esserne l'inizio.
            _ => match self.raw.find(TC_OPEN) {
                Some(p) => p,
                None => self.raw.len() - partial_tail(&self.raw, TC_OPEN),
            },
        };
        let out = if end > self.shown {
            let s = String::from(&self.raw[self.shown..end]);
            self.shown = end;
            s
        } else {
            String::new()
        };
        (out, reasoning)
    }

    /// Muse: messaggi " to=X<|message|>corpo<|eom|><|start|>assistant to=Y…": `user` e
    /// `commentary` visibili, `self` ragionamento, gli altri chiamate.
    fn muse_step(&mut self) -> (String, String) {
        let (mut out, mut reasoning) = (String::new(), String::new());
        loop {
            let rest = &self.raw[self.muse_at..];
            let Some(hm) = rest.find("<|message|>") else { break };
            let header = rest[..hm].trim().trim_start_matches("<|start|>").trim_start_matches("assistant").trim();
            let recipient = String::from(header.strip_prefix("to=").unwrap_or(header).trim());
            let body_start = self.muse_at + hm + "<|message|>".len();
            let body_all = &self.raw[body_start..];
            let (body, closed) = match (body_all.find("<|eom|>"), body_all.find("<|eot|>")) {
                (Some(a), Some(b)) => (&body_all[..a.min(b)], Some(a.min(b) + 7)),
                (Some(a), None) | (None, Some(a)) => (&body_all[..a], Some(a + 7)),
                (None, None) => (body_all, None),
            };
            let visible = recipient == "user" || recipient == "commentary";
            // Messaggio ancora aperto: si trattiene la coda che potrebbe essere l'inizio della
            // sua fine (<|eom|> o <|eot|>).
            let mut safe = body.len();
            if closed.is_none() {
                safe = body.len() - partial_tail(body, "<|eom|>").max(partial_tail(body, "<|eot|>"));
            }
            let body = &body[..safe];
            if (visible || recipient == "self") && body.len() > self.muse_shown {
                if visible {
                    if self.muse_shown == 0 && self.muse_any {
                        out.push_str("\n\n");
                    }
                    out.push_str(&body[self.muse_shown..]);
                    self.muse_any = true;
                } else {
                    reasoning.push_str(&body[self.muse_shown..]);
                }
                self.muse_shown = body.len();
            }
            match closed {
                Some(n) => {
                    let body = String::from(body);
                    if !visible && recipient != "self" && self.active() {
                        self.muse_call(&recipient, &body);
                    }
                    if recipient == "user" {
                        self.done = true;
                    }
                    self.muse_at = body_start + n;
                    self.muse_shown = 0;
                }
                None => break,
            }
        }
        (out, reasoning)
    }

    fn muse_call(&mut self, recipient: &str, body: &str) {
        let name = body
            .find("<atem:invoke name=\"")
            .and_then(|p| {
                let s = &body[p + 19..];
                s.find('"').map(|e| unescape_attr(&s[..e]))
            })
            .unwrap_or_else(|| String::from(recipient));
        let schema = params_of(&self.tools, &name).and_then(|p| p.get("properties")).cloned();
        let mut args: Vec<(String, Json)> = Vec::new();
        let mut rest = body;
        while let Some(p) = rest.find("<atem:parameter name=\"") {
            let s = &rest[p + 22..];
            let Some(e) = s.find("\">") else { break };
            let key = unescape_attr(&s[..e]);
            let v = &s[e + 2..];
            let end = v.find("</atem:parameter>").unwrap_or(v.len());
            let val = typed(&v[..end], schema.as_ref().and_then(|sc| sc.get(&key)));
            args.push((key, val));
            rest = &v[end.min(v.len())..];
        }
        let id = self.new_id();
        self.calls.push(ToolCall { id, name, args: Json::Obj(args) });
    }

    /// Fine: (testo visibile rimasto, ragionamento rimasto); le chiamate in `calls`.
    pub fn finish(&mut self) -> (String, String) {
        if self.muse_open {
            // Un messaggio a uno strumento non chiuso conta lo stesso.
            let r = self.muse_step();
            let rest = String::from(&self.raw[self.muse_at..]);
            if let Some(hm) = rest.find("<|message|>") {
                let header = rest[..hm].trim().trim_start_matches("<|start|>").trim_start_matches("assistant").trim();
                let recipient = String::from(header.strip_prefix("to=").unwrap_or(header).trim());
                if self.active() && !matches!(recipient.as_str(), "user" | "commentary" | "self") && !recipient.is_empty() {
                    self.muse_call(&recipient, &rest[hm + 11..]);
                }
            }
            return r;
        }
        let mut reasoning = String::new();
        if self.in_think {
            // Ragionamento senza fine: è tutto ragionamento.
            reasoning.push_str(&self.think_buf[self.think_shown.min(self.think_buf.len())..]);
            self.in_think = false;
            return (String::new(), reasoning);
        }
        if !self.active() {
            return (String::new(), reasoning);
        }
        let mut out = String::new();
        if self.fmt == Format::Llama {
            let t = String::from(self.raw.trim().trim_start_matches("<|python_tag|>").trim());
            if !(t.starts_with('{') && self.llama_call(&t)) {
                out.push_str(&self.raw[self.shown..]);
            }
            self.shown = self.raw.len();
            return (out, reasoning);
        }
        let first = self.raw.find(TC_OPEN).unwrap_or(self.raw.len());
        if first > self.shown {
            out.push_str(&self.raw[self.shown..first]);
            self.shown = first;
        }
        let mut rest = String::from(&self.raw[first..]);
        while let Some(p) = rest.find(TC_OPEN) {
            let after = &rest[p + TC_OPEN.len()..];
            let end = after.find("</tool_call>").unwrap_or(after.len());
            let block = String::from(&after[..end]);
            match self.fmt {
                Format::QwenXml => self.xml_call(&block),
                _ => self.hermes_call(&block),
            }
            rest = String::from(&after[(end + 12).min(after.len())..]);
        }
        (out, reasoning)
    }

    /// Llama 3.1: {"name": …, "parameters": {…}} (anche "arguments"); true se è una chiamata.
    fn llama_call(&mut self, t: &str) -> bool {
        let Ok(j) = json::parse(t) else { return false };
        let Some(name) = j.get("name").and_then(Json::as_str) else { return false };
        let name = String::from(name);
        let args = match j.get("parameters").or_else(|| j.get("arguments")) {
            Some(Json::Str(s)) => json::parse(s).unwrap_or(Json::Str(s.clone())),
            Some(a) => a.clone(),
            None => Json::Obj(Vec::new()),
        };
        let id = self.new_id();
        self.calls.push(ToolCall { id, name, args });
        true
    }

    fn hermes_call(&mut self, block: &str) {
        let Ok(j) = json::parse(block.trim()) else { return };
        let name = String::from(j.get("name").and_then(Json::as_str).unwrap_or(""));
        let args = match j.get("arguments").or_else(|| j.get("parameters")) {
            Some(Json::Str(s)) => json::parse(s).unwrap_or(Json::Str(s.clone())),
            Some(a) => a.clone(),
            None => Json::Obj(Vec::new()),
        };
        let id = self.new_id();
        self.calls.push(ToolCall { id, name, args });
    }

    fn xml_call(&mut self, block: &str) {
        let Some(p) = block.find("<function=") else { return };
        let s = &block[p + 10..];
        let Some(e) = s.find('>') else { return };
        let name = String::from(s[..e].trim());
        let schema = params_of(&self.tools, &name).and_then(|p| p.get("properties")).cloned();
        let mut args: Vec<(String, Json)> = Vec::new();
        let mut rest = &s[e + 1..];
        while let Some(p) = rest.find("<parameter=") {
            let s2 = &rest[p + 11..];
            let Some(e2) = s2.find('>') else { break };
            let key = String::from(s2[..e2].trim());
            let v = &s2[e2 + 1..];
            let end = v.find("</parameter>").unwrap_or(v.len());
            let mut val = &v[..end];
            val = val.strip_prefix('\n').unwrap_or(val);
            val = val.strip_suffix('\n').unwrap_or(val);
            args.push((key.clone(), typed(val, schema.as_ref().and_then(|sc| sc.get(&key)))));
            rest = &v[end.min(v.len())..];
        }
        let id = self.new_id();
        self.calls.push(ToolCall { id, name, args: Json::Obj(args) });
    }
}
