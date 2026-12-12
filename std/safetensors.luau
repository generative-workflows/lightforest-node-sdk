export type File = Weights

type Native = {
    map: (string, string) -> File,
}

local native: Native = ...
return native
