# The index of a code library: what the loader needs to fill its slots and bind its functions,
# written next to the library by the build (StaticCompiler's `save_code_library`).
#
# A serialized named tuple. Everything that names a Julia object is serialized on its own, per
# slot and per function, so that a name this process can't resolve costs only what uses it:
#   format   INDEX_FORMAT
#   julia    the Julia version that compiled the code (the only one that may load it)
#   triple   the target triple
#   slots    per slot: (global's name, serialized name of its target, packages it needs)
#            the target is `(:C, symbol, offset)` for a word at a C global of the runtime, or
#            `(:X, mi, rettype)` for the entry point of this process's own code for `mi`
#            (`ImageCode`: code the library calls instead of carrying)
#   deps     per dependency, once per library: (kind, key, fingerprint, ref) -- methods, globals
#            and the callees whose code functions relied on, a graph (`DepGraph`)
#   fns      per function: (; label, kind, invoke, spec, deps, calls, slots, packages, blob)
#            kind :specsig, :japi1 or :none; invoke and spec the exported names of its
#            entry points; deps, calls (library functions it calls) and slots as indices;
#            packages it needs; blob the serialized (; mi, rettype, exctype, effects, edges,
#            returns), as numbers of names, returns the result types its code relies on for calls
#            it left to dynamic dispatch
#   names    the table of names, in groups: (packages they need, serialized names) (`NameTable`)
#   name_at  per name: its group and place there

"The format of the index that this version of the loader reads and the build writes."
const INDEX_FORMAT = 12

"""
    write_index(path, index)

Write a code library's index (a named tuple, see `index.jl`) to `path`.
"""
write_index(path::AbstractString, index) = open(io -> serialize(io, convert(Index, index)), path, "w")

# the index's type, for this format: the loader's code is then inferred, and precompiled, in full
const FnEntry = @NamedTuple{label::String, kind::Symbol, invoke::String, spec::String, deps::Vector{Int},
                            calls::Vector{Int}, slots::Vector{Int}, packages::Vector{Tuple{String,String}},
                            blob::Vector{UInt8}}
const Index = @NamedTuple{format::Int, julia::String, triple::String,
                          slots::Vector{Tuple{String,Vector{UInt8},Vector{Tuple{String,String}}}},
                          deps::Vector{Tuple{Symbol,String,String,Vector{UInt8}}}, fns::Vector{FnEntry},
                          names::Vector{Tuple{Vector{Tuple{String,String}},Vector{UInt8}}},
                          name_at::Vector{Tuple{Int32,Int32}}}
# a function's `blob`, and the ref of a node of inlined code (`node!`)
const FnData = @NamedTuple{mi::Int32, rettype::Int32, exctype::Int32, effects::UInt32,
                           edges::Vector{Int32}, returns::Vector{Tuple{Int32,Int32}}}
const NodeRef = Union{Tuple{Int32,Nothing,Vector{Int},Bool}, Tuple{Int32,Vector{Int32},Vector{Int},Bool}}

# What is read back is asserted to be of these types, not converted, and anything else is looked
# at by a dynamic call: code inferred on a value of unknown type relies on the methods that match
# it when the loader is precompiled, so the methods packages add (`convert`, `iterate`, ...) would
# throw the loader's precompiled code out when it loads after them, as it does.

"""
    read_index(path)

Read a code library's index, refusing one of another format or for another Julia version.
"""
function read_index(path::AbstractString)
    idx = open(io -> DESERIALIZE[](io), path)
    (idx isa Index && idx.format == INDEX_FORMAT) ||
        error(path, ": index format ", Base.invokelatest(index_format, idx), ", this loader reads ", INDEX_FORMAT)
    idx.julia == string(VERSION) || error("$path: code compiled by Julia $(idx.julia), this is $VERSION")
    return idx
end
index_format(@nospecialize idx) = idx isa NamedTuple && haskey(idx, :format) ? string(idx.format) : "?"
