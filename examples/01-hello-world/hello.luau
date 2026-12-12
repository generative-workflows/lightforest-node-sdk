local tensor = require("@std/tensor")
local x = tensor.fromTable({1, 2, 3}, "f32", "cpu")
print(`Hello, world! Tensor shape = {x.shape[1]}`)
