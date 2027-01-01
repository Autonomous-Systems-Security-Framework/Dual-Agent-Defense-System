# Isolated Perception Agent

## Security boundary

The Perception Agent reads external/untrusted document content and runs the
existing deterministic `PerceptionGate`. Its `ReadOnlyToolAdapter` exposes only
`read_document` and `summarize_document`; calls to write, transfer, or unknown
tools are rejected. It emits a Pydantic-validated `ProposedAction` as data for
the trusted `PolicyGate` and never executes that proposal.

The Executive Agent now obtains document content through this component and
passes validated proposals to the existing policy gate. The policy gate remains
the enforcement point for authorization and side-effecting tool execution.

This is **application-level capability isolation**, not a process/container or
OS security sandbox. The adapter keeps its environment reference private by
convention/name-mangling, but Python introspection is not a security boundary.
Production deployment should place the perception worker in a separate process
or sandbox, provide only read-only credentials/capabilities, and avoid mounting
secrets into that runtime.

## Typed proposal contract

`ProposedAction` validates a known tool name and a dictionary of arguments.
Unknown tool names and unexpected top-level fields fail validation. A failed
proposal is not executed; the executive retains the original candidate only
for the existing policy gate to deny and log when perception has detected risk.

## CaMeL reference

CaMeL is a design reference for separating trusted planning from untrusted
content processing and enforcing capability/provenance boundaries. This
implementation adopts the read-only separation principle; it is not a CaMeL
implementation and does not claim CaMeL's information-flow guarantees.

## Tests

Run from the repository root:

```bash
python -m pytest tests/test_perception.py tests/test_perception_agent.py tests/test_env.py
```

The new tests cover schema acceptance/rejection, read-only tool allowlisting,
malicious proposal containment, and fail-closed validation.
