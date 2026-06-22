// mcp_router.rs — JSON-RPC request validation, tool mapping, and response construction
//
// Routes incoming JSON-RPC method calls to the appropriate vision pipeline handlers.
// All operational logs are emitted to stderr via `tracing` — never to stdout.

use serde::{Deserialize, Serialize};
use std::path::Path;
use tracing::{debug, error, info, warn};

use crate::vision::analyze_ui_full_pipeline;

/// Represents an incoming JSON-RPC request after deserialization.
#[derive(Debug, Deserialize)]
pub struct JsonRpcRequest {
    #[serde(default)]
    pub jsonrpc: String,
    #[serde(default)]
    pub id: Option<serde_json::Value>,
    #[serde(default)]
    pub method: String,
    #[serde(default)]
    pub params: Option<serde_json::Value>,
}

/// Represents a successful JSON-RPC response.
#[derive(Debug, Serialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: String,
    pub id: serde_json::Value,
    pub result: serde_json::Value,
}

/// Represents a JSON-RPC error response.
#[derive(Debug, Serialize)]
pub struct JsonRpcErrorResponse {
    pub jsonrpc: String,
    pub id: serde_json::Value,
    pub error: JsonRpcError,
}

#[derive(Debug, Serialize)]
pub struct JsonRpcError {
    pub code: i32,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}

/// Route an incoming JSON-RPC request string and return the JSON response string.
pub async fn route_request(raw: &str) -> Result<String, Box<dyn std::error::Error>> {
    let request: JsonRpcRequest = serde_json::from_str(raw)
        .map_err(|e| format!("Failed to parse JSON-RPC request: {}", e))?;

    debug!("Routing method: {} (id={:?})", request.method, request.id);

    match request.method.as_str() {
        "initialize" | "mcp.initialize" => {
            handle_initialize(request).await
        }
        "tools/list" | "mcp.tools.list" => {
            handle_tools_list(request).await
        }
        "tools/call" | "mcp.tools.call" | "analyze_ui_replica" => {
            handle_analyze_ui(request).await
        }
        "ping" | "mcp.ping" => {
            handle_ping(request).await
        }
        _ => {
            warn!("Unknown method called: {}", request.method);
            handle_method_not_found(request).await
        }
    }
}

/// Handle the `initialize` handshake request.
async fn handle_initialize(request: JsonRpcRequest) -> Result<String, Box<dyn std::error::Error>> {
    info!("MCP initialize handshake received");

    let result = serde_json::json!({
        "protocolVersion": "2024-11-05",
        "capabilities": {
            "tools": {}
        },
        "serverInfo": {
            "name": "kagebunshin-mcp",
            "version": "0.1.0"
        }
    });

    build_success_response(request.id.unwrap_or(serde_json::Value::Null), result)
}

/// Handle the `tools/list` request — returns the available tool manifest.
async fn handle_tools_list(request: JsonRpcRequest) -> Result<String, Box<dyn std::error::Error>> {
    debug!("Tools list requested");

    let result = serde_json::json!({
        "tools": [
            {
                "name": "analyze_ui_replica",
                "description": "Analyze a UI screenshot and return a structured layout tree with design tokens. The engine performs: (1) upward directory search for project config, (2) image preprocessing (bilateral filter + Otsu threshold), (3) RETR_TREE contour extraction, (4) inner-60% K-Means color profiling, (5) nearest-neighbor design token snapping.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "image_path": {
                            "type": "string",
                            "description": "Absolute file system path to the UI screenshot image"
                        }
                    },
                    "required": ["image_path"]
                }
            }
        ]
    });

    build_success_response(request.id.unwrap_or(serde_json::Value::Null), result)
}

/// Handle the `analyze_ui_replica` tool call — the core vision pipeline.
async fn handle_analyze_ui(request: JsonRpcRequest) -> Result<String, Box<dyn std::error::Error>> {
    info!("analyze_ui_replica tool called");

    let request_id = request.id.clone().unwrap_or(serde_json::Value::Null);

    // Extract image_path from params.
    // MCP `tools/call` nests arguments under params.arguments,
    // while a direct `analyze_ui_replica` call may place them in params directly.
    let params = match request.params.as_ref() {
        Some(p) => p,
        None => {
            return build_error_response(
                request_id,
                -32602,
                "Missing params in tool call".to_string(),
                None,
            );
        }
    };

    let image_path = match params
        .get("arguments")
        .and_then(|args| args.get("image_path"))
        .or_else(|| params.get("image_path"))
        .and_then(|v| v.as_str())
    {
        Some(p) => p,
        None => {
            return build_error_response(
                request_id,
                -32602,
                "Missing or invalid 'image_path' argument".to_string(),
                None,
            );
        }
    };

    let path = Path::new(image_path);

    if !path.exists() {
        error!("Image path does not exist: {}", image_path);
        return build_error_response(
            request_id,
            -32000,
            format!("Image file not found: {}", image_path),
            None,
        );
    }

    // Execute the full vision analysis pipeline
    match analyze_ui_full_pipeline(path) {
        Ok(result) => {
            let analysis_json = serde_json::to_value(&result)
                .map_err(|e| format!("Failed to serialize analysis result: {}", e))?;

            let response = serde_json::json!({
                "content": [
                    {
                        "type": "text",
                        "text": serde_json::to_string_pretty(&analysis_json)
                            .unwrap_or_else(|_| "{}".to_string())
                    }
                ]
            });

            build_success_response(request_id, response)
        }
        Err(e) => {
            error!("Analysis pipeline failed: {}", e);
            build_error_response(
                request_id,
                -32001,
                format!("Analysis failed: {}", e),
                None,
            )
        }
    }
}

/// Handle a `ping` request (health check).
async fn handle_ping(request: JsonRpcRequest) -> Result<String, Box<dyn std::error::Error>> {
    debug!("Ping received");
    build_success_response(
        request.id.unwrap_or(serde_json::Value::Null),
        serde_json::json!({ "status": "ok", "timestamp": chrono_now() }),
    )
}

/// Handle unknown method calls.
async fn handle_method_not_found(request: JsonRpcRequest) -> Result<String, Box<dyn std::error::Error>> {
    build_error_response(
        request.id.unwrap_or(serde_json::Value::Null),
        -32601,
        format!("Method not found: {}", request.method),
        None,
    )
}

/// Build a successful JSON-RPC response string.
fn build_success_response(
    id: serde_json::Value,
    result: serde_json::Value,
) -> Result<String, Box<dyn std::error::Error>> {
    let response = JsonRpcResponse {
        jsonrpc: "2.0".to_string(),
        id,
        result,
    };
    Ok(serde_json::to_string(&response)?)
}

/// Build a JSON-RPC error response string.
fn build_error_response(
    id: serde_json::Value,
    code: i32,
    message: String,
    data: Option<serde_json::Value>,
) -> Result<String, Box<dyn std::error::Error>> {
    let response = JsonRpcErrorResponse {
        jsonrpc: "2.0".to_string(),
        id,
        error: JsonRpcError { code, message, data },
    };
    Ok(serde_json::to_string(&response)?)
}

/// Fallback timestamp for ping responses — avoids pulling in chrono.
fn chrono_now() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    format!("{}", dur.as_secs())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_initialize_request() {
        let raw = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#;
        let req: JsonRpcRequest = serde_json::from_str(raw).unwrap();
        assert_eq!(req.method, "initialize");
        assert_eq!(req.id, Some(serde_json::Value::Number(1.into())));
    }

    #[test]
    fn test_parse_tool_call_request() {
        let raw = r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"analyze_ui_replica","arguments":{"image_path":"/tmp/test.png"}}}"#;
        let req: JsonRpcRequest = serde_json::from_str(raw).unwrap();
        assert_eq!(req.method, "tools/call");
        assert!(req.params.is_some());
    }

    #[test]
    fn test_build_success_response() {
        let result = serde_json::json!({"status": "ok"});
        let json = build_success_response(serde_json::Value::Number(1.into()), result).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed["jsonrpc"], "2.0");
        assert_eq!(parsed["id"], 1);
        assert_eq!(parsed["result"]["status"], "ok");
    }

    #[test]
    fn test_build_error_response() {
        let json = build_error_response(
            serde_json::Value::Null,
            -32601,
            "Method not found".to_string(),
            None,
        ).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed["error"]["code"], -32601);
        assert_eq!(parsed["error"]["message"], "Method not found");
    }

    #[test]
    fn test_route_initialize() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let raw = r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#;
        let response = rt.block_on(route_request(raw)).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&response).unwrap();
        assert!(parsed.get("result").is_some());
        assert_eq!(parsed["id"], 1);
    }

    #[test]
    fn test_route_ping() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let raw = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
        let response = rt.block_on(route_request(raw)).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&response).unwrap();
        assert_eq!(parsed["result"]["status"], "ok");
    }

    #[test]
    fn test_route_unknown_method() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let raw = r#"{"jsonrpc":"2.0","id":1,"method":"unknown_method"}"#;
        let response = rt.block_on(route_request(raw)).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&response).unwrap();
        assert!(parsed.get("error").is_some());
        assert_eq!(parsed["error"]["code"], -32601);
    }

    #[test]
    fn test_route_invalid_json() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let result = rt.block_on(route_request("not valid json"));
        assert!(result.is_err());
    }

    #[test]
    fn test_route_missing_image_path() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let raw = r#"{"jsonrpc":"2.0","id":1,"method":"analyze_ui_replica","params":{}}"#;
        let response = rt.block_on(route_request(raw)).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&response).unwrap();
        assert!(parsed.get("error").is_some());
        assert_eq!(parsed["error"]["code"], -32602);
        assert_eq!(parsed["id"], 1);
    }

    #[test]
    fn test_route_tools_call_with_arguments() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        // Standard MCP tools/call format: arguments nested under params.arguments
        let raw = r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"analyze_ui_replica","arguments":{"image_path":"/nonexistent/path.png"}}}"#;
        let response = rt.block_on(route_request(raw)).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&response).unwrap();
        // Should reach the file-not-found check, not fail at argument extraction
        assert!(parsed.get("error").is_some());
        assert_eq!(parsed["error"]["code"], -32000);
        assert_eq!(parsed["id"], 3);
    }

    #[test]
    fn test_route_direct_method_with_image_path() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        // Direct method call: image_path at params root
        let raw = r#"{"jsonrpc":"2.0","id":4,"method":"analyze_ui_replica","params":{"image_path":"/nonexistent/path.png"}}"#;
        let response = rt.block_on(route_request(raw)).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&response).unwrap();
        assert!(parsed.get("error").is_some());
        assert_eq!(parsed["error"]["code"], -32000);
        assert_eq!(parsed["id"], 4);
    }

    #[test]
    fn test_route_nonexistent_image() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let raw = r#"{"jsonrpc":"2.0","id":1,"method":"analyze_ui_replica","params":{"image_path":"/nonexistent/path.png"}}"#;
        let response = rt.block_on(route_request(raw)).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&response).unwrap();
        assert!(parsed.get("error").is_some());
        assert_eq!(parsed["error"]["code"], -32000);
    }
}
