# Lightforest Runtime

Lightforest Runtime is the home of the runtime and SDK for Lightforest Nodes.

The SDK will let authors define a Node and describe its inputs and outputs.
The runtime will run the Node and provide access to the resources it can use.

The project is in design. The Node API, available libraries, and permissions
are still open questions.

## Hello world

Install Rust with Cargo and a C++ compiler. The first build downloads LibTorch
by default, so it needs network access.

```sh
cargo run --locked
```

Rust uses `tch` to sum a tensor, then passes the result to Luau through
`mlua`. The Luau script prints the greeting.

```text
Hello, world! 1 + 2 + 3 = 6
```
