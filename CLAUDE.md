# KageBunshin MCP Server — Claude Code Operational Guide

## Build & Test Commands

```bash
# Build the project
cargo build

# Run all tests
cargo test

# Run a specific test
cargo test test_name

# Run unit tests only
cargo test --lib

# Run integration tests only
cargo test --test integration

# Build release binary
cargo build --release

# Check compilation without full build (faster)
cargo check
```

## Code Standards

### STDOUT/STDERR Hygiene
- **CRITICAL**: `println!` is **FORBIDDEN** in all core library and vision paths.
- All operational logging, trace events, and warnings MUST use the `tracing` crate configured to output to stderr.
- Only `main.rs` may use `println!` or direct stdout writes for JSON-RPC responses.
- Use `eprintln!` for one-off debugging only; never commit `println!` to any core module.

### Error Handling
- All fallible functions must return `Result<T, Box<dyn std::error::Error>>` or a custom error type.
- Use `anyhow`-style pattern with `Box<dyn Error>` where appropriate.
- Never unwrap or expect in production code paths — propagate errors upwards.

### Module Structure
```
kagebunshin-mcp/
├── Cargo.toml
├── CLAUDE.md
└── src/
    ├── main.rs              # Entry point, async stdin/stdout loop
    ├── discovery.rs         # Upward directory crawler & config parser
    ├── mcp_router.rs        # JSON-RPC request validation & tool mapping
    └── vision/
        ├── mod.rs           # Vision module declarations
        ├── preprocess.rs    # Image loading, downscaling, bilateral filter, Otsu
        ├── kage.rs          # RETR_TREE contour extraction & hierarchy
        ├── colors.rs        # K-Means color clustering & gradient tracing
        └── bunshin.rs       # Nearest-neighbor snapping & fallback protocol
```

### Testing Requirements
- Every module must have unit tests covering public functions.
- Integration tests must validate end-to-end flows.
- All tests must pass before declaring a phase complete.
- Test with `cargo test` — no silent failures.
