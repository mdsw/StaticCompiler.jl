# The loader runs at a program's start, before anything else is compiled: its own code is
# compiled ahead, in the package image, so that loading a library doesn't wait on the JIT.
let L = LoadedLibrary, S = Vector{Tuple{String,String}}
    precompile(read_index, (String,))
    precompile(Core.kwcall, (@NamedTuple{cache::String, log::String}, typeof(load), String))
    precompile(Core.kwcall, (@NamedTuple{index::String, cache::String, log::String}, typeof(load), String))
    precompile(load, (String,))
    precompile(read_cache!, (L,))
    precompile(write_cache_and_log, (L,))
    precompile(fill_slots!, (L,))
    precompile(check_function, (L, Int))
    precompile(dep_result, (L, Int))
    precompile(dep_now, (Symbol, String, Vector{UInt8}))
    precompile(bind_functions!, (L, Vector{Int}))
    precompile(bind_function!, (L, Int, Ptr{Cvoid}, UInt, UInt))
    precompile(bind!, (L, Core.MethodInstance))
    precompile(method_instances, (L,))
    precompile(save_checks, (L,))
    precompile(fill_slot!, (L, Int))
    precompile(bind!, (L,))
    precompile(bind!, (Module,))
    precompile(bind_on_load!, (L,))
    precompile(counts, (L,))
    precompile(isbound, (Core.MethodInstance,))
    precompile(code_origin, (Core.MethodInstance,))
    precompile(deser, (Vector{UInt8},))
    precompile(deser_or, (Vector{UInt8},))
    precompile(fn_data, (FnEntry,))
    precompile(dec, (Any,))
    precompile(resolve_module, (Tuple{Vararg{Symbol}},))
    precompile(find_method, (Any,))
    precompile(ready, (S,))
    precompile(needs_main, (S,))
    precompile(package_loaded, (Tuple{String,String},))
    precompile(dispatch_problems, (Core.SimpleVector,))
    precompile(dispatch_problems, (Vector{Any},))
    precompile(return_problems, (Vector{Tuple{Any,Any}},))
    precompile(name, (L, Int32))
    precompile(node_result, (L, Int, String, Vector{UInt8}))
    precompile(method_print, (Method,))
    precompile(method_key, (Method,))
    precompile(platform_folder, ())
end

# a small workload: an index written and read, and names of each kind made and resolved
let path = tempname()
    try
        name(x) = ser(enc(x))
        idx = (; format = INDEX_FORMAT, julia = string(VERSION), triple = "",
               slots = [("s", name(Base), Tuple{String,String}[]), ("t", name(Vector{Int}), Tuple{String,String}[])],
               deps = [(:M, "k", "f", UInt8[])],
               fns = [(; label = "", mi = Int32(0), kind = :none, invoke = "", spec = "", deps = Int[], calls = Int[],
                       slots = Int[], packages = Tuple{String,String}[], blob = UInt8[])],
               names = [(Tuple{String,String}[], ser(Any[enc(Base)]))], name_at = [(Int32(1), Int32(1))])
        write_index(path, convert(Index, idx))
        read_index(path)
        m = which(+, (Int, Int))
        mi = Base.specializations(m) isa Core.MethodInstance ? Base.specializations(m) :
             first(x for x in Base.specializations(m) if x isa Core.MethodInstance)
        for x in (Base, Base.Iterators, Vector{Int}, :s, "s", 1, nothing, m, mi, Base.stdout, Vararg{Int},
                  Int.name, getfield(Base, :+), Union{Int,String}, Tuple{}, Tuple{Vararg{Int}}, Val{1.5},
                  Vector, @NamedTuple{a::Int, b::Vector{UInt8}}, Dict{Symbol,Any}, Array{T,1} where T<:Real,
                  Core.svec(Int, :x), 'c', Int32(1), (1, :a, "b"), Pair{String,Int}, typeof(Union{}))
            dec(deser(name(x)))
        end
    catch
    finally
        rm(path; force = true)
    end
    empty!(COPIES)
end
