# The index of a code library: what the loader needs to fill its slots and bind its functions,
# written next to the library by the build (StaticCompiler's `save_code_library`).
#
# A serialized named tuple. Everything that names a Julia object is serialized on its own, per
# slot and per function, so that a name this process can't resolve costs only what uses it:
#   format   INDEX_FORMAT
#   julia    the Julia version that compiled the code (the only one that may load it)
#   triple   the target triple
#   slots    per slot: (global's name, serialized name of its target, packages it needs)
#            the target is `(:C, symbol, offset)` for a word at a C global of the runtime
#   deps     per dependency, once per library: (kind, key, fingerprint, ref) (`dep_closure`)
#   fns      per function: (; label, kind, invoke, spec, deps, calls, slots, packages, blob)
#            kind :specsig, :japi1 or :none; invoke and spec the exported names of its
#            entry points; deps, calls (library functions it calls) and slots as indices;
#            packages it needs; blob the serialized (; mi, rettype, exctype, effects, edges,
#            returns), returns the result types its code relies on for calls it left to dynamic
#            dispatch

"The format of the index that this version of the loader reads and the build writes."
const INDEX_FORMAT = 3

"""
    write_index(path, index)

Write a code library's index (a named tuple, see `index.jl`) to `path`.
"""
write_index(path::AbstractString, index) = open(io -> serialize(io, index), path, "w")

"""
    read_index(path)

Read a code library's index, refusing one of another format or for another Julia version.
"""
function read_index(path::AbstractString)
    idx = open(deserialize, path)
    get(idx, :format, 0) == INDEX_FORMAT ||
        error("$path: index format $(get(idx, :format, "?")), this loader reads $INDEX_FORMAT")
    idx.julia == string(VERSION) || error("$path: code compiled by Julia $(idx.julia), this is $VERSION")
    return idx
end
