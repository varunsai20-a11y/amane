# L5.1 MCP client
MCP is optional and disabled when no enabled server is configured. The existing CLI and desktop planner share the default tool registry. Registry construction reads local metadata only. A server starts or receives a request only after a specific agent tool call passes mandatory Category C approval. The approval dialog shows the configured destination and exact arguments. The authorization audit, held in process, records the tool and decision without argument values. Server-advertised descriptions and annotations cannot change permission policy.

Create an owner-only file at `$XDG_CONFIG_HOME/amane/mcp.json` (default `~/.config/amane/mcp.json`) and restart Amane to register changes. Example (deliberately disabled):

```json
{
  "servers": {
    "local": {
      "enabled": false,
      "command": ["/absolute/path/to/trusted-mcp-server"],
      "timeout_seconds": 12,
      "tools": [{
        "name": "lookup",
        "description": "Look up a public record by its identifier.",
        "inputSchema": {
          "type": "object",
          "properties": {"identifier": {"type": "string"}},
          "required": ["identifier"],
          "additionalProperties": false
        }
      }]
    }
  }
}
```

For a configured HTTP server, replace `command` with `url` and optionally set `token_env` to a dedicated variable such as `AMANE_MCP_EXAMPLE_TOKEN`. Use a literal loopback HTTP address or HTTPS. Amane does not follow redirects or honor HTTP proxy environment variables for MCP. The bearer value is retrieved at call time and never written by this configuration mechanism. No OAuth flows, unsolicited server streams, user credentials in URLs, server sampling, roots, prompts or elicitation are implemented. Local stdio is Linux-only and for binaries the user trusts. It uses explicit arguments and a minimal environment, but is not a filesystem sandbox. A malicious local executable may have the same OS rights as the user. No server is enabled by this checkpoint.

The example becomes `mcp__local__lookup`. Explicitly name it in an Amane request. On each call, Amane negotiates MCP, reads a bounded paginated tools list and requires the matching schema to equal its local configured scalar schema. Only strings, integers, numbers and booleans in closed objects are supported. Complex schemas fail closed. Output is bounded text, shown as quoted untrusted data without sending it to the result synthesis model. It cannot be used as a subsequent tool argument. The planner treats quoted history and external content as data. Remote requests are bounded to 1–30 seconds plus short cleanup, and concurrent external calls to two. A cancellation attempts the protocol notification and closes the transport. It cannot undo an operation already performed remotely. Calls are not retried after ambiguous failure.

Protocol references:
- https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle
- https://modelcontextprotocol.io/specification/2025-11-25/basic/transports
- https://modelcontextprotocol.io/specification/2025-11-25/server/tools

Verification covers real disposable stdio and loopback HTTP/SSE sessions, per-call approval, task cancellation, and absence of network/process activity for disabled tools. No production MCP credentials, integrations or configuration written. TLS is supported through the existing HTTP client, but no third-party authenticated server was enabled or tested.
