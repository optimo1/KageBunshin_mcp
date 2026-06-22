// KageBunshin MCP Server — Library crate
//
// This lib.rs exports all modules for use by integration tests and binary.
// All analysis modules are accessible via `kagebunshin_mcp::vision::*`,
// `kagebunshin_mcp::discovery::*`, etc.

pub mod discovery;
pub mod mcp_router;
pub mod vision;
