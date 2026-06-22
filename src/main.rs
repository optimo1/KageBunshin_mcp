// KageBunshin MCP Server
// Entry point — async stdin/stdout JSON-RPC loop
// All engineering logs go to stderr via tracing. Only JSON-RPC responses go to stdout.

use std::io::{self, BufRead, Write};
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() {
    // Initialize tracing subscriber — all output goes to stderr
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .with_writer(io::stderr)
        .init();

    info!("KageBunshin MCP server starting — STDIO transport layer active");

    // Print the MCP server manifest to stdout (this is the protocol handshake response)
    // Only this one stdout write is permitted — everything else goes to stderr.
    let manifest = serde_json::json!({
        "name": "kagebunshin-mcp",
        "version": "0.1.0",
        "description": "Deterministic computer vision engine for UI layout analysis",
        "tools": [
            {
                "name": "analyze_ui_replica",
                "description": "Analyze a UI screenshot image and return a structured layout tree with design tokens",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "image_path": {
                            "type": "string",
                            "description": "Absolute path to the screenshot image file"
                        }
                    },
                    "required": ["image_path"]
                }
            }
        ]
    });

    // Write the JSON-RPC initialize response
    println!("{}", serde_json::to_string(&manifest).expect("manifest serialization"));
    info!("Capability manifest emitted to stdout");

    // Main JSON-RPC read loop over stdin
    let stdin = io::stdin();
    let reader = stdin.lock();

    for line in reader.lines() {
        match line {
            Ok(raw) => {
                let trimmed = raw.trim().to_string();
                if trimmed.is_empty() {
                    continue;
                }

                trace_request(&trimmed);

                match kagebunshin_mcp::mcp_router::route_request(&trimmed).await {
                    Ok(response) => {
                        println!("{}", response);
                        io::stdout().flush().ok();
                    }
                    Err(e) => {
                        error!("Request routing failed: {}", e);
                        // Try to recover the request id so the client can correlate the error.
                        let id = serde_json::from_str::<serde_json::Value>(&trimmed)
                            .ok()
                            .and_then(|v| v.get("id").cloned())
                            .unwrap_or(serde_json::Value::Null);
                        let error_response = serde_json::json!({
                            "jsonrpc": "2.0",
                            "error": {
                                "code": -32603,
                                "message": format!("Internal error: {}", e)
                            },
                            "id": id
                        });
                        println!("{}", serde_json::to_string(&error_response).unwrap());
                        io::stdout().flush().ok();
                    }
                }
            }
            Err(e) => {
                warn!("stdin read error: {}", e);
                break;
            }
        }
    }

    info!("KageBunshin MCP server shutting down");
}

/// Trace incoming JSON-RPC request — redacts payload length for privacy
fn trace_request(raw: &str) {
    let preview = if raw.len() > 120 {
        format!("{}... [{} bytes]", &raw[..120], raw.len())
    } else {
        raw.to_string()
    };
    info!("Incoming request: {}", preview);
}
