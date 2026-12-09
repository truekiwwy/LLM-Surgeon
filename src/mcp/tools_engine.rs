//! MCP tools of the supervised mistral.rs engine (`serve::engine`): `surgeon_select_model`
//! plans the VRAM/RAM placement of a model and (re)starts the engine on it,
//! `surgeon_engine` reports, reloads or stops it, `surgeon_chat` asks it. A write by
//! surgeon_apply, surgeon_restore and the other weight writers reloads it on its own.

use std::path::PathBuf;
use std::time::Duration;

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Value};

use super::tools::{schema_value, tool, ToolContext};
use crate::app::{exit, CoreResult, Outcome};
use crate::serve::{engine, placement};

pub const TOOL_SELECT: &str = "surgeon_select_model";
pub const TOOL_ENGINE: &str = "surgeon_engine";
pub const TOOL_CHAT: &str = "surgeon_chat";
pub(super) const NAMES: [&str; 3] = [TOOL_SELECT, TOOL_ENGINE, TOOL_CHAT];

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SelectToolArgs {
    #[schemars(description = "SafeTensors folder or GGUF file (a split GGUF by its first part).")]
    pub model: PathBuf,
    #[serde(default)]
    #[schemars(
        description = "Context the KV cache is sized for. Default 32768, trimmed to 16384 then 8192 when that keeps the whole model on the GPU."
    )]
    pub max_seq_len: Option<usize>,
    #[serde(default)]
    #[schemars(description = "In-situ quantization of a SafeTensors model (Q4K, Q8_0...).")]
    pub isq: Option<String>,
    #[serde(default)]
    #[schemars(description = "Only compute the placement; the engine is left as it is.")]
    pub plan_only: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
pub enum EngineAction {
    Status,
    Reload,
    Stop,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EngineToolArgs {
    #[schemars(description = "status, reload (re-read the weights from disk) or stop.")]
    pub action: EngineAction,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChatToolArgs {
    #[serde(default)]
    #[schemars(description = "One user message (or give messages).")]
    pub prompt: Option<String>,
    #[serde(default)]
    #[schemars(
        description = "OpenAI chat messages: [{\"role\": \"user\", \"content\": \"...\"}]."
    )]
    pub messages: Option<Vec<Value>>,
    #[serde(default)]
    #[schemars(description = "Default 256.")]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    #[schemars(description = "Default 0 (greedy).")]
    pub temperature: Option<f64>,
}

pub(super) fn definitions() -> Vec<Value> {
    let write = json!({ "readOnlyHint": false, "destructiveHint": false, "idempotentHint": true });
    vec![
        tool(
            TOOL_SELECT,
            crate::i18n::pick("Serve a model", "Servir un modèle"),
            crate::i18n::pick(
                "Starts (or restarts) the supervised mistral.rs on a model, on its loopback \
             port: the layers go to the GPU while the free VRAM holds them with their KV cache \
             at max_seq_len, the rest to the RAM (-n 0:N), the CPU when no layer fits. data \
             gives the format, parameters, layer split and memory budget. Every later weight \
             write on this model (surgeon_apply, surgeon_restore...) reloads it. plan_only: \
             the placement alone.",
                "Démarre (ou redémarre) le mistral.rs supervisé sur un modèle, sur son port \
             local : les couches vont au GPU tant que la VRAM libre les tient avec leur cache \
             KV à max_seq_len, le reste en RAM (-n 0:N), le CPU quand aucune couche ne tient. \
             data donne le format, les paramètres, la répartition des couches et le budget \
             mémoire. Toute écriture ultérieure des poids de ce modèle (surgeon_apply, \
             surgeon_restore...) le recharge. plan_only : le placement seul.",
            ),
            schema_value::<SelectToolArgs>(),
            write.clone(),
        ),
        tool(
            TOOL_ENGINE,
            crate::i18n::pick("Engine", "Moteur"),
            crate::i18n::pick(
                "The supervised mistral.rs: status (model, placement, load time, history of \
             weight writes and reloads), reload (re-reads the weights from disk) or stop.",
                "Le mistral.rs supervisé : status (modèle, placement, temps de chargement, \
             historique des écritures de poids et rechargements), reload (relit les poids sur \
             le disque) ou stop.",
            ),
            schema_value::<EngineToolArgs>(),
            write,
        ),
        tool(
            TOOL_CHAT,
            crate::i18n::pick("Ask the served model", "Interroger le modèle servi"),
            crate::i18n::pick(
                "One chat completion from the model the supervised mistral.rs serves (greedy \
             by default): content, finish reason, token usage and decode speed. Read only.",
                "Une complétion de chat du modèle que sert le mistral.rs supervisé (glouton \
             par défaut) : contenu, raison d'arrêt, tokens et vitesse de décodage. Lecture \
             seule.",
            ),
            schema_value::<ChatToolArgs>(),
            json!({ "readOnlyHint": true, "destructiveHint": false, "idempotentHint": false }),
        ),
    ]
}

fn invalid(kind: &str, message: impl std::fmt::Display) -> Outcome {
    Outcome::fail(exit::INVALID_INPUT, message).with_kind(kind)
}

fn failed(message: impl std::fmt::Display) -> Outcome {
    Outcome::fail(exit::GENERAL, message).with_kind("engine_error")
}

fn parse<T: serde::de::DeserializeOwned>(arguments: Value) -> Result<T, Outcome> {
    serde_json::from_value(arguments).map_err(|e| {
        invalid(
            "invalid_arguments",
            tr!("invalid arguments: {e}", "arguments invalides : {e}"),
        )
    })
}

pub(super) fn call(
    name: &str,
    arguments: Value,
    ctx: &mut ToolContext,
) -> (&'static str, CoreResult) {
    match name {
        TOOL_SELECT => ("select_model", select(arguments, ctx)),
        TOOL_ENGINE => ("engine", engine_action(arguments)),
        _ => ("chat", chat(arguments)),
    }
}

fn select(arguments: Value, ctx: &mut ToolContext) -> CoreResult {
    let args: SelectToolArgs = parse(arguments)?;
    let sandbox = &ctx.cfg.sandbox;
    let model = sandbox
        .resolve_read("model", &args.model, sandbox.base())
        .map_err(|e| invalid("path_not_allowed", e))?;
    let max_seq_len = args.max_seq_len.unwrap_or(engine::DEFAULT_MAX_SEQ_LEN);
    let probe = ctx.deps.probe.as_ref();
    if args.plan_only {
        let footprint = placement::footprint(&model).map_err(|e| invalid("model_error", e))?;
        let vram = engine::free_vram(probe);
        let ram = probe.system_ram().map_err(failed)?.available_bytes;
        let plan = placement::plan(
            &footprint,
            vram.map(|v| v.0),
            ram,
            max_seq_len,
            args.isq.as_deref(),
        )
        .map_err(|e| invalid("does_not_fit", e))?;
        let human = plan.describe();
        return Ok(Outcome::ok(
            json!({
                "model": model,
                "footprint": footprint,
                "placement": plan,
                "layout": human,
                "vram_total": vram.map(|v| v.1),
            }),
            human,
        ));
    }
    let options = engine::SelectOptions {
        max_seq_len,
        isq: args.isq,
    };
    let status = engine::with(|s| s.select(&model, options, probe))
        .and_then(|r| r)
        .map_err(failed)?;
    let human = status["engine"]["layout"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    Ok(Outcome::ok(status, human))
}

fn engine_action(arguments: Value) -> CoreResult {
    let args: EngineToolArgs = parse(arguments)?;
    let status = engine::with(|s| match args.action {
        EngineAction::Status => Ok(s.status()),
        EngineAction::Reload => s.reload("surgeon_engine"),
        EngineAction::Stop => {
            s.stop();
            Ok(s.status())
        }
    })
    .and_then(|r| r)
    .map_err(failed)?;
    Ok(Outcome::ok(status, String::new()))
}

fn chat(arguments: Value) -> CoreResult {
    let args: ChatToolArgs = parse(arguments)?;
    let messages = match (args.messages, args.prompt) {
        (Some(messages), None) => messages,
        (None, Some(prompt)) => vec![json!({ "role": "user", "content": prompt })],
        _ => {
            return Err(invalid(
                "invalid_arguments",
                crate::i18n::pick(
                    "give either prompt or messages",
                    "donnez prompt ou messages, pas les deux",
                ),
            ))
        }
    };
    let running = engine::with(|s| s.is_running()).map_err(failed)?;
    if !running {
        return Err(failed(crate::i18n::pick(
            "no engine is running: call surgeon_select_model first",
            "aucun moteur ne tourne : appelez d'abord surgeon_select_model",
        )));
    }
    let request = json!({
        "model": "default",
        "messages": messages,
        "max_tokens": args.max_tokens.unwrap_or(256),
        "temperature": args.temperature.unwrap_or(0.0),
    });
    let (status, body) = crate::eval::http::request(
        engine::proxy_port(),
        "POST",
        "/v1/chat/completions",
        None,
        Some(&request.to_string()),
        Duration::from_secs(600),
    )
    .map_err(failed)?;
    let text = body.text().map_err(failed)?;
    let reply: Value = serde_json::from_str(&text).map_err(|e| failed(format!("{e}: {text}")))?;
    if status != 200 {
        return Err(failed(format!("mistral.rs answered {status}: {text}")));
    }
    let choice = &reply["choices"][0];
    let content = choice["message"]["content"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    Ok(Outcome::ok(
        json!({
            "content": content,
            "finish_reason": choice["finish_reason"],
            "usage": reply["usage"],
        }),
        content,
    ))
}
