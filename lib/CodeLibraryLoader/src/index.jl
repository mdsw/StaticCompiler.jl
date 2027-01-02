# The index of a code library: what the loader needs to fill its slots and bind its functions,
# written next to the library by the build (StaticCompiler's `save_code_library`).
#
# A named tuple (`Index`), written field by field (`write_index`) after a magic number and the
# format; the values in it that name Julia objects in the format of `codec.jl`.
# Everything that names a Julia object is serialized on its own, per slot and per function, so
# that a name this process can't resolve costs only what uses it:
#   format   INDEX_FORMAT
#   julia    the Julia version that compiled the code (the only one that may load it)
#   triple   the target triple
#   slots    per slot: (global's name, serialized name of its target, packages it needs)
#            the target is `(:C, symbol, offset)` for a word at a C global of the runtime, or
#            `(:X, mi, rettype)` for the entry point of this process's own code for `mi`
#            (`ImageCode`: code the library calls instead of carrying)
#   deps     per dependency, once per library: (kind, key, fingerprint, ref) -- methods, globals
#            and the callees whose code functions relied on, a graph (`DepGraph`)
#   fns      per function: (; label, mi, kind, invoke, spec, deps, calls, slots, packages, blob)
#            mi the number of its method instance's name (as in blob), so that the functions of
#            a method instance are found without reading each one's blob (`method_instances`);
#            kind :specsig, :japi1 or :none; invoke and spec the exported names of its
#            entry points; deps, calls (library functions it calls) and slots as indices;
#            packages it needs; blob the serialized (; mi, rettype, exctype, effects, edges,
#            returns), as numbers of names, returns the result types its code relies on for calls
#            it left to dynamic dispatch
#   names    the table of names, in groups: (packages they need, serialized names) (`NameTable`)
#   name_at  per name: its group and place there

"The format of the index that this version of the loader reads and the build writes."
const INDEX_FORMAT = 14
const INDEX_MAGIC = 0x4c43_4c4a # "JLCL"

"""
    write_index(path, index)

Write a code library's index (a named tuple, see `index.jl`) to `path`.
"""
function write_index(path::AbstractString, index)
    idx = convert(Index, index)
    w = Writer()
    pairs = Dict{Tuple{String,String},Int}()
    write(w.io, INDEX_MAGIC, Int32(INDEX_FORMAT))
    write_str(w, idx.julia); write_str(w, idx.triple)
    write_uv(w, length(idx.slots))
    for (n, b, p) in idx.slots
        write_str(w, n); write_blob(w, b); write_pkgs(w, pairs, p)
    end
    write_uv(w, length(idx.deps))
    for (k, key, fp, ref) in idx.deps
        write_sym(w, k); write_str(w, key); write_str(w, fp); write_blob(w, ref)
    end
    write_uv(w, length(idx.fns))
    for f in idx.fns
        write_str(w, f.label); write_uv(w, f.mi); write_sym(w, f.kind); write_str(w, f.invoke); write_str(w, f.spec)
        write_ints(w, f.deps); write_ints(w, f.calls); write_ints(w, f.slots)
        write_pkgs(w, pairs, f.packages); write_blob(w, f.blob)
    end
    write_uv(w, length(idx.names))
    for (p, b) in idx.names
        write_pkgs(w, pairs, p); write_blob(w, b)
    end
    write_typed(w, Vector{Tuple{Int32,Int32}}, idx.name_at)
    write(path, take!(w.io))
    return
end
write_blob(w::Writer, b::Vector{UInt8}) = (write_uv(w, length(b)); write(w.io, b); nothing)
write_ints(w::Writer, v::Vector{Int}) = (write_uv(w, length(v)); foreach(x -> write_uv(w, x), v))
# lists of packages, (uuid, name), each written once and then by number
function write_pkgs(w::Writer, pairs::Dict{Tuple{String,String},Int}, v::Vector{Tuple{String,String}})
    write_uv(w, length(v))
    for p in v
        k = get(pairs, p, 0)
        write_uv(w, k)
        k == 0 && (write_str(w, p[1]); write_str(w, p[2]); pairs[p] = length(pairs) + 1)
    end
end

# the index's type, for this format: the loader's code is then inferred, and precompiled, in full
const FnEntry = @NamedTuple{label::String, mi::Int32, kind::Symbol, invoke::String, spec::String, deps::Vector{Int},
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
    r = Reader(read(path))
    (length(r.b) >= 8 && read_word(r, UInt32) == INDEX_MAGIC) || error("$path: not a code library's index")
    f = read_word(r, Int32)
    f == INDEX_FORMAT || error("$path: index format $f, this loader reads $INDEX_FORMAT")
    julia = read_str(r)
    julia == string(VERSION) || error("$path: code compiled by Julia $julia, this is $VERSION")
    triple = read_str(r)
    pairs = Tuple{String,String}[]
    slots = Vector{Tuple{String,Vector{UInt8},Vector{Tuple{String,String}}}}(undef, read_uv(r))
    for i in eachindex(slots)
        slots[i] = (read_str(r), read_blob(r), read_pkgs(r, pairs))
    end
    deps = Vector{Tuple{Symbol,String,String,Vector{UInt8}}}(undef, read_uv(r))
    for i in eachindex(deps)
        deps[i] = (read_sym(r), read_str(r), read_str(r), read_blob(r))
    end
    fns = Vector{FnEntry}(undef, read_uv(r))
    for i in eachindex(fns)
        fns[i] = (; label = read_str(r), mi = Int32(read_uv(r)), kind = read_sym(r), invoke = read_str(r), spec = read_str(r),
                  deps = read_ints(r), calls = read_ints(r), slots = read_ints(r),
                  packages = read_pkgs(r, pairs), blob = read_blob(r))
    end
    names = Vector{Tuple{Vector{Tuple{String,String}},Vector{UInt8}}}(undef, read_uv(r))
    for i in eachindex(names)
        names[i] = (read_pkgs(r, pairs), read_blob(r))
    end
    name_at = read_typed(r, Vector{Tuple{Int32,Int32}})::Vector{Tuple{Int32,Int32}}
    r.p == length(r.b) + 1 || error("$path: $(length(r.b) - r.p + 1) bytes after the index")
    return (; format = Int(f), julia, triple, slots, deps, fns, names, name_at)::Index
end
read_blob(r::Reader) = read_bytes(r, read_uv(r))
function read_ints(r::Reader)
    v = Vector{Int}(undef, read_uv(r))
    for i in eachindex(v)
        v[i] = read_uv(r)
    end
    return v
end
function read_pkgs(r::Reader, pairs::Vector{Tuple{String,String}})
    v = Vector{Tuple{String,String}}(undef, read_uv(r))
    for i in eachindex(v)
        k = read_uv(r)
        if k == 0
            push!(pairs, (read_str(r), read_str(r)))
            k = length(pairs)
        end
        v[i] = pairs[k]
    end
    return v
end
