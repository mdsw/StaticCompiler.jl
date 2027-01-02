# Loading a code library and binding its functions to Julia's own cache.
#
# Binding is per package: `bind!` binds every function of a library whose names resolve now (the
# packages it needs are loaded) and that isn't bound yet. A function that needs a package that
# isn't loaded is pending, and the next `bind!` binds it: call it from a package's `__init__`, or
# have `bind_on_load!` call it whenever a package is loaded. Calling it again, or for a function
# that has code already (bound by another loader, or in the system image), does nothing.

const C = Base.Compiler

ci_field(name) = fieldoffset(Core.CodeInstance, findfirst(==(name), fieldnames(Core.CodeInstance)))
const OFF_INVOKE = ci_field(:invoke)
const OFF_SPECPTR = ci_field(:specptr)
const OFF_FLAGS = ci_field(:flags)

"""
    FunctionState

What became of a library function: `PENDING` (it needs a package that isn't loaded yet, or code
of `Main` that isn't defined yet), `BOUND` (Julia runs the library's code for it), `SKIPPED` (its
code doesn't fit this process, see the log; Julia compiles it as usual), or `PRESENT` (Julia had
code for it already from another shared library: another code library, or a package image).
"""
@enum FunctionState PENDING BOUND SKIPPED PRESENT

@enum SlotState UNFILLED FILLED UNRESOLVED

"""
    LoadedLibrary

A code library loaded into this process (by [`load`](@ref)): the library and its index, the state
of each slot and function ([`FunctionState`](@ref)), why each skipped function was skipped, and
the method instances bound to its code.
"""
mutable struct LoadedLibrary
    library::String
    index_path::String
    index::Index
    handle::Ptr{Cvoid}
    stamp::String
    slots::Vector{SlotState}
    functions::Vector{FunctionState}
    why::Dict{Int,String}           # function => why it was skipped
    slot_why::Dict{Int,String}      # slot => why it doesn't resolve
    checked::BitVector              # passed the check (now, or cached from an earlier run)
    deps::Vector{Union{Nothing,String}} # per dependency: unchecked, "" if it is the same here, else what differs
    bound::IdDict{Core.MethodInstance,Ptr{Cvoid}}
    roots::Vector{Any}              # the objects the slots point at, kept alive
    cache::Union{Nothing,String}
    log::Union{Nothing,String}
    lock::ReentrantLock
    on_load::Bool                   # `bind_on_load!` registered
    times::Dict{Symbol,Float64}     # ms
    groups::Vector{Any}             # per group of the table of names: its names, once read
    names::Vector{Any}              # per name: its object, once resolved (`NONAME`: not yet)
    by_mi::IdDict{Core.MethodInstance,Int} # method instance => its function, as resolved so far
    unmapped::Vector{Int}           # functions whose method instance didn't resolve yet
    mapped_at::Int                  # `length(Base.loaded_modules)` when they were last tried
    unsaved::Bool                   # checks made since the cache was written
end

const NONAME = Ref(:noname) # (a name not resolved yet)

# Each function the library's others call has a flag (see the build's `library_thunk!`): 0,
# they call its library code; 1, they call it through Julia. All are set at load, and cleared
# as each function is bound: a function is bound without waiting for the ones it calls, and
# a skipped one is called through Julia for good.
const SKIP_FLAG_PREFIX = "jlskip_"
function set_flag!(lib::LoadedLibrary, i::Int, v::UInt8)
    f = lib.index.fns[i]
    isempty(f.spec) && return
    t = symbol_table(lib.handle)
    name = SKIP_FLAG_PREFIX * f.spec
    p = t === nothing ? dlsym(lib.handle, name; throw_error = false) : get(t, name, nothing)
    p === nothing || p == C_NULL || unsafe_store!(Ptr{UInt8}(p), v) # (none: nothing calls it)
    return
end
function skip!(lib::LoadedLibrary, i::Int, why::AbstractString)
    lib.functions[i] = SKIPPED
    lib.why[i] = why
    set_flag!(lib, i, 0x01)
    return
end

# a name of the index's table (see `NameTable`), resolved here; `NamePending` if the packages it
# needs aren't all loaded yet
function name(lib::LoadedLibrary, i::Integer)
    v = lib.names[i]
    v === NONAME || return v
    g, p = lib.index.name_at[i]
    grp = lib.groups[g]
    if grp === nothing
        pk, bytes = lib.index.names[g]
        all(package_loaded, pk) || throw(NamePending())
        grp = lib.groups[g] = deser(bytes)::Vector{Any}
    end
    v = dec(grp[p])
    lib.names[i] = v
    return v
end

const LIBRARIES = Dict{String,LoadedLibrary}()
const BOUND_BY = IdDict{Core.MethodInstance,LoadedLibrary}() # method instance => the library bound to it
const REGISTRY = ReentrantLock()

Base.show(io::IO, lib::LoadedLibrary) =
    print(io, "LoadedLibrary(", repr(lib.library), ": ", count(==(BOUND), lib.functions), " of ",
          length(lib.functions), " functions bound, ", count(==(PENDING), lib.functions), " pending, ",
          count(==(SKIPPED), lib.functions), " skipped)")

ms_since(t) = (time_ns() - t) / 1e6

"""
    load(library; index, cache, log) -> LoadedLibrary

Load the code library at `library` (a shared library) with its index (by default next to it, with
the extension `.index`), without binding anything yet (see [`bind!`](@ref)). Loading it again
gives the same `LoadedLibrary`.

The results of the check are kept in `cache` (by default next to the library, with the extension
`.bindcheck`; `nothing` for none), valid for this library, index, Julia version and machine; the
functions skipped are listed with the reason in `log` (`.bindcheck.log`; `nothing` for none).
"""
function load(library::AbstractString; index::AbstractString = splitext(library)[1] * ".index",
              cache::Union{Nothing,AbstractString} = splitext(library)[1] * ".bindcheck",
              log::Union{Nothing,AbstractString} = splitext(library)[1] * ".bindcheck.log")
    key = realpath(library)
    @lock REGISTRY begin
        haskey(LIBRARIES, key) && return LIBRARIES[key]
        t0 = time_ns()
        idx = read_index(index)
        # its undefined symbols resolve in the process's global scope, which must have
        # libjulia-internal (Windows resolves them through the import libraries it was linked with)
        Sys.iswindows() || dlopen("libjulia-internal", RTLD_NOLOAD | RTLD_GLOBAL)
        handle = dlopen(library)
        stamp = string(VERSION, " ", Sys.MACHINE, " ", string(Base._crc32c(read(index)); base = 16),
                       " ", string(Base._crc32c(read(library)); base = 16))
        n = length(idx.fns)
        lib = LoadedLibrary(key, index, idx, handle, stamp, fill(UNFILLED, length(idx.slots)),
                            fill(PENDING, n), Dict{Int,String}(), Dict{Int,String}(), falses(n),
                            Union{Nothing,String}[nothing for _ in idx.deps],
                            IdDict{Core.MethodInstance,Ptr{Cvoid}}(), Any[], cache, log,
                            ReentrantLock(), false, Dict{Symbol,Float64}(),
                            Any[nothing for _ in idx.names], Any[NONAME for _ in idx.name_at],
                            IdDict{Core.MethodInstance,Int}(), collect(1:n), -1, false)
        t1 = time_ns()
        for i in 1:n; set_flag!(lib, i, 0x01); end
        lib.times[:flags] = ms_since(t1)
        read_cache!(lib)
        lib.times[:load] = ms_since(t0)
        LIBRARIES[key] = lib
        return lib
    end
end

# --- the cache of the check: only what can't change in this process --------------------------

function read_cache!(lib::LoadedLibrary)
    (lib.cache === nothing || !isfile(lib.cache)) && return
    lines = readlines(lib.cache)
    (isempty(lines) || lines[1] != lib.stamp) && return
    for l in lines[2:end]
        p = split(l, '\t'; limit = 3)
        k = parse(Int, p[2])
        if p[1] == "ok"
            lib.checked[k] = true
        elseif p[1] == "skip"
            skip!(lib, k, p[3])
        elseif p[1] == "slot"
            lib.slots[k] = UNRESOLVED
            lib.slot_why[k] = p[3]
        end
    end
    lib.times[:cached] = 1.0
end

function write_cache_and_log(lib::LoadedLibrary)
    lib.unsaved = false
    idx = lib.index
    if lib.cache !== nothing
        open(lib.cache, "w") do io
            println(io, lib.stamp)
            foreach(i -> println(io, "ok\t", i, "\t"), findall(lib.checked))
            foreach(i -> println(io, "skip\t", i, "\t", replace(lib.why[i], '\n' => ' ')), sort!(collect(keys(lib.why))))
            foreach(k -> println(io, "slot\t", k, "\t", replace(lib.slot_why[k], '\n' => ' ')), sort!(collect(keys(lib.slot_why))))
        end
    end
    if lib.log !== nothing
        open(lib.log, "w") do io
            println(io, "library ", lib.library, " for ", idx.triple, ", checked on ", Sys.MACHINE, " with Julia ", VERSION)
            println(io, length(lib.why), " of ", length(idx.fns), " functions skipped; they run on the JIT here")
            for i in sort!(collect(keys(lib.why)))
                println(io, idx.fns[i].label, "\n    ", lib.why[i])
            end
        end
    end
end

# --- the check -------------------------------------------------------------------------------

fn_data(f) = deser(f.blob)::FnData
deser_or(b) = try deser(b) catch; nothing end
needs_main(pkgs) = any(p -> p == ("", "Main"), pkgs)
ready(pkgs) = all(package_loaded, pkgs)

# a dependency's result: "" if it is the same here, what differs, or :pending (code of `Main` that
# isn't defined yet)
function dep_result(lib::LoadedLibrary, d::Int)
    r = lib.deps[d]
    r === nothing || return r
    kind, key, fp, ref = lib.index.deps[d]
    kind === :D && return node_result(lib, d, key, ref)
    now = dep_now(kind, key, ref)
    if now != fp && startswith(key, "Main") && startswith(now, "no such")
        return :pending
    end
    r = now == fp ? "" : string(kind === :M ? "method " : "global ", key, ": ", fp, " -> ", now)
    lib.deps[d] = r
    return r
end

# a callee's node (see `DepGraph`): "" if the code relied on here still holds -- this process has
# valid code for its method instance (Julia checks that, and all it relies on), or its own calls
# still dispatch as they did and its dependencies hold; :pending if it names a package not loaded
function node_result(lib::LoadedLibrary, d::Int, key::String, ref::Vector{UInt8})
    lib.deps[d] = "" # (while it's checked: a cycle back to it holds)
    mi, edges, deps, img = try
        m, es, ds, im = deser(ref)::NodeRef
        name(lib, m)::Core.MethodInstance, es === nothing ? nothing : Any[name(lib, e) for e in es], ds::Vector{Int}, im::Bool
    catch err
        lib.deps[d] = nothing
        err isa NamePending && return :pending
        msg = sprint(showerror, err)
        (occursin("not loaded", msg) || err isa KeyError) && return :pending
        return lib.deps[d] = string("inlined code: names that don't resolve here: ", first(msg, 200))
    end
    native_ci(mi) === nothing || return ""
    # (the label only for a message: printing a type is slow, as it looks for aliases)
    edges === nothing && return lib.deps[d] = string("inlined ", mi.specTypes, ": no code here to check it against")
    p = dispatch_problems(edges)
    if !isempty(p)
        return lib.deps[d] = string("inlined ", mi.specTypes, ": ", p[1], length(p) > 1 ? " (and $(length(p) - 1) more)" : "")
    end
    for c in deps
        r = dep_result(lib, c)
        r === :pending && (lib.deps[d] = nothing; return :pending)
        isempty(r) || return lib.deps[d] = string("inlined ", mi.specTypes, ", relies on ", r)
    end
    return ""
end

# The address of `name` in the library: through its table of names (`jl_symbol_table`, pairs
# of a name and an address, ending in a null name), where it has one -- a Windows library of
# more names than a DLL can export -- or as the library exports it.
const SYMBOL_TABLES = Dict{Ptr{Cvoid},Union{Nothing,Dict{String,Ptr{Cvoid}}}}()
function symbol_table(h::Ptr{Cvoid})
    get!(SYMBOL_TABLES, h) do
        t = dlsym(h, "jl_symbol_table"; throw_error = false)
        t === nothing && return nothing
        d = Dict{String,Ptr{Cvoid}}()
        p = Ptr{Ptr{Cvoid}}(t)
        while (n = unsafe_load(p)) != C_NULL
            d[unsafe_string(Ptr{UInt8}(n))] = unsafe_load(p, 2)
            p += 2 * sizeof(Ptr{Cvoid})
        end
        d
    end
end
function libsym(lib, name::AbstractString)
    t = symbol_table(lib.handle)
    return t === nothing ? dlsym(lib.handle, name) : t[name]
end

# whether Julia can run a method instance the library's code invokes: a generated function's
# generator runs only for types it can be run for (Julia's own code calls such a function
# through dispatch instead)
invokable(mi::Core.MethodInstance) =
    !(mi.def isa Method && isdefined(mi.def, :generator)) || Base.may_invoke_generator(mi)

# fill the slots whose packages are loaded
fill_slots!(lib::LoadedLibrary) = foreach(k -> fill_slot!(lib, k), eachindex(lib.index.slots))

# fill slot `k`, if its packages are loaded. (What a slot's name resolves to is never wrapped in
# a value of its own type, as `Some(o)` would: that is a new method instance for each type of
# object the slots point at, thousands of them, each compiled, or interpreted, once.)
function fill_slot!(lib::LoadedLibrary, k::Int)
    lib.slots[k] == UNFILLED || return
    name, b, pkgs = lib.index.slots[k]
    e = deser_or(b)
    if e isa Tuple && e[1] === :C
        unsafe_store!(Ptr{UInt}(libsym(lib, name)), slot_word(e[2], e[3]))
        lib.slots[k] = FILLED
        return
    end
    ready(pkgs) || return
    box = Any[nothing]
    why = try
        e === nothing && error("doesn't deserialize")
        box[1] = dec(e)
        nothing
    catch err
        needs_main(pkgs) && return # may be defined later
        first(sprint(showerror, err), 200)
    end
    if why === nothing
        o = box[1]
        if o isa ImageCode
            # a word, not an object: the entry point of this process's own code
            ci = native_code_instance(o.mi, o.rettype)
            if ci === nothing
                why = first(string("no compiled code here for ", o.mi.specTypes, " returning ", o.rettype), 200)
            else
                push!(lib.roots, ci)
                unsafe_store!(Ptr{Ptr{Cvoid}}(libsym(lib, name)), ci.specptr)
            end
        elseif o isa Core.MethodInstance && !invokable(o)
            why = first(string("invokes a generated function at types it can't be generated for: ", o.specTypes), 200)
        else
            push!(lib.roots, box)
            unsafe_store!(Ptr{Ptr{Cvoid}}(libsym(lib, name)), unsafe_load(Ptr{Ptr{Cvoid}}(pointer(box))))
        end
    end
    if why === nothing
        lib.slots[k] = FILLED
    else
        lib.slots[k] = UNRESOLVED
        lib.slot_why[k] = why
    end
    return
end

# whether function `i` fits this process: :ok, :pending or the reason it doesn't
function check_function(lib::LoadedLibrary, i::Int)
    f = lib.index.fns[i]
    ready(f.packages) || return :pending
    why = String[]
    for d in f.deps
        r = dep_result(lib, d)
        r === :pending && return :pending
        isempty(r) || push!(why, r)
    end
    if !isempty(why)
        return why[1] * (length(why) > 1 ? " (and $(length(why) - 1) more)" : "")
    end
    for k in f.slots
        lib.slots[k] == UNFILLED && return :pending
        lib.slots[k] == UNRESOLVED && return "a slot that doesn't resolve here: " * lib.index.slots[k][1] *
                                             " (" * get(lib.slot_why, k, "") * ")"
    end
    try
        d = fn_data(f)
        name(lib, d.mi)
        dp = dispatch_problems(Any[name(lib, e) for e in d.edges])
        append!(dp, return_problems(Tuple{Any,Any}[(name(lib, s), name(lib, t)) for (s, t) in d.returns]))
        isempty(dp) || return dp[1] * (length(dp) > 1 ? " (and $(length(dp) - 1) more)" : "")
    catch err
        err isa NamePending && return :pending
        needs_main(f.packages) && return :pending
        return "names that don't resolve here: " * first(sprint(showerror, err), 200)
    end
    return :ok
end

# --- binding ---------------------------------------------------------------------------------

# the shared library a code address lies in, or `nothing` (JIT memory)
@static if Sys.iswindows()
    function module_of(p::Ptr{Cvoid})
        h = Ref{Ptr{Cvoid}}(C_NULL)
        # GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT
        ok = ccall((:GetModuleHandleExW, "kernel32"), stdcall, Cint, (UInt32, Ptr{Cvoid}, Ptr{Ptr{Cvoid}}), 0x6, p, h)
        return ok == 0 ? nothing : Libdl.dlpath(h[])
    end
else
    struct DlInfo
        fname::Cstring
        fbase::Ptr{Cvoid}
        sname::Cstring
        saddr::Ptr{Cvoid}
    end
    function module_of(p::Ptr{Cvoid})
        info = Ref{DlInfo}()
        ccall(:dladdr, Cint, (Ptr{Cvoid}, Ptr{DlInfo}), p, info) == 0 && return nothing
        info[].fname == C_NULL && return nothing
        return unsafe_string(info[].fname)
    end
end

const SYSIMAGE = Base.OncePerProcess{String}(() -> normpath(unsafe_string(Base.JLOptions().image_file)))
# libjulia-codegen: an entry point there is no method's code of its own (an interpreter's, or a
# stub that runs the method in tier 0 until it has code), so it counts as none
const CODEGEN = Base.OncePerProcess{Union{Nothing,String}}() do
    h = Libdl.dlopen("libjulia-codegen", Libdl.RTLD_NOLOAD; throw_error = false)
    h === nothing ? nothing : normpath(Libdl.dlpath(h))
end
same_file(a, b) = try samefile(a, b) catch; normpath(a) == normpath(b) end

"""
    code_origin(mi)

Where the native code that Julia has for the method instance `mi`, valid now, comes from:
`nothing` (none), `:jit` (compiled in this process), `:image` (the system image), or the path
of the shared library that has it (a code library, bound by this loader or another, or a
package image).
"""
function code_origin(mi::Core.MethodInstance)
    c = isdefined(mi, :cache) ? mi.cache : nothing
    origin = nothing
    while c !== nothing
        if c.owner === nothing && c.max_world == typemax(UInt)
            p = Ptr{UInt8}(pointer_from_objref(c))
            code = unsafe_load(Ptr{Ptr{Cvoid}}(p + OFF_SPECPTR))
            code == C_NULL && (code = unsafe_load(Ptr{Ptr{Cvoid}}(p + OFF_INVOKE)))
            m = code == C_NULL ? nothing : module_of(code)
            if code != C_NULL && !(m !== nothing && CODEGEN() !== nothing && same_file(m, CODEGEN()::String))
                o = m === nothing ? :jit : same_file(m, SYSIMAGE()) ? :image : m
                o isa String && return o
                origin = origin === :jit ? :jit : o
            end
        end
        c = isdefined(c, :next) ? c.next : nothing
    end
    return origin
end

"""
    isbound(mi) -> Bool

Whether a code library loaded by this loader bound the method instance `mi`. See also
[`code_origin`](@ref), which tells where any code Julia has for it comes from.
"""
isbound(mi::Core.MethodInstance) = @lock REGISTRY haskey(BOUND_BY, mi)

"""
    bind!(lib::LoadedLibrary) -> NamedTuple
    bind!(library::AbstractString; kwargs...)
    bind!(mod::Module)

Bind the functions of a code library whose names resolve now and that aren't bound yet: fill the
slots, check each function (the fingerprints of the methods and globals its code depends on, the
methods its calls reach, the result types of the calls it left to dynamic dispatch), and give each
that passes a `CodeInstance` that runs the library's code. A function that fails the check is
skipped, with the functions that call it, and Julia compiles them as usual. A function that needs
a package not loaded yet is left for a later `bind!`. A method instance that has code from
another shared library already (another code library, bound by this loader or another, or a
package image) keeps it; code from the system image or the JIT is replaced.

With a path, the library is loaded first ([`load`](@ref), which takes the keyword arguments).
With a module, the library of that module's package for this system: `<name>.<dlext>` in the
package's `codelib/<system>-<arch>` folder (for example `codelib/linux-x86_64`), if there is one;
for a package's `__init__`:

    __init__() = CodeLibraryLoader.bind!(@__MODULE__)

Called from the package's `__init__`, it binds once Julia has registered the package, just after
`__init__` returns (and returns `nothing`).

Returns the counts: `bound`, `present`, `skipped` and `pending` functions, after this call.
"""
function bind!(lib::LoadedLibrary)
    @lock lib.lock begin
        t0 = time_ns()
        fill_slots!(lib)
        t1 = time_ns()
        idx = lib.index
        changed = false
        candidates = Set{Int}()
        for i in eachindex(idx.fns)
            lib.functions[i] == PENDING || continue
            if !lib.checked[i]
                r = check_function(lib, i)
                r === :pending && continue
                if r === :ok
                    lib.checked[i] = true
                else
                    skip!(lib, i, r)
                end
                changed = true
            end
            if lib.checked[i] && ready(idx.fns[i].packages) && all(k -> lib.slots[k] == FILLED, idx.fns[i].slots)
                push!(candidates, i)
            end
        end
        # (a function that calls one not bound yet calls it through Julia till it is: `set_flag!`)
        t2 = time_ns()
        bind_functions!(lib, sort!(collect(candidates)))
        t3 = time_ns()
        (changed || lib.unsaved) && write_cache_and_log(lib)
        lib.times[:slots] = get(lib.times, :slots, 0.0) + (t1 - t0) / 1e6
        lib.times[:check] = get(lib.times, :check, 0.0) + (t2 - t1) / 1e6
        lib.times[:bind] = get(lib.times, :bind, 0.0) + (t3 - t2) / 1e6
        return counts(lib)
    end
end

counts(lib::LoadedLibrary) = (; bound = count(==(BOUND), lib.functions), present = count(==(PRESENT), lib.functions),
                              skipped = count(==(SKIPPED), lib.functions), pending = count(==(PENDING), lib.functions))

function bind_functions!(lib::LoadedLibrary, fns::Vector{Int})
    isempty(fns) && return
    # (`jl_fptr_args` itself is exported only on Windows; Julia exports its address everywhere)
    fptr_args = unsafe_load(cglobal(:jl_fptr_args_addr, Ptr{Cvoid}))
    world = Base.get_world_counter()
    typeinf_world = unsafe_load(cglobal(:jl_typeinf_world, UInt))
    for i in fns
        bind_function!(lib, i, fptr_args, world, typeinf_world)
    end
end

# bind function `i` (checked, its slots filled): its `CodeInstance`, or `nothing` if it was
# skipped or has code from another shared library already
function bind_function!(lib::LoadedLibrary, i::Int, fptr_args::Ptr{Cvoid}, world::UInt, typeinf_world::UInt)
    f = lib.index.fns[i]
    f.kind === :none && (skip!(lib, i, "no entry point"); return nothing)
    d = fn_data(f)
    mi, edges, rettype, exctype = try
        name(lib, d.mi)::Core.MethodInstance, Core.svec(Any[name(lib, e) for e in d.edges]...),
        name(lib, d.rettype), name(lib, d.exctype)
    catch err
        skip!(lib, i, "names that don't resolve here: " * first(sprint(showerror, err), 200))
        return nothing
    end
    # code from another shared library (another code library, or a package image) is kept;
    # the system image's and the JIT's are replaced, as the library has the code its
    # callees need too, where the image's may call out to code that isn't compiled yet
    if isbound(mi) || code_origin(mi) isa String
        lib.functions[i] = PRESENT
        set_flag!(lib, i, 0x00)
        return nothing
    end
    spec = libsym(lib, f.spec)
    invoke, flags = f.kind === :specsig ? (libsym(lib, f.invoke), 0b011) : (fptr_args, 0b010)
    ci = Core.CodeInstance(mi, nothing, rettype, exctype, nothing, nothing, Int32(0),
                           world, typemax(UInt), d.effects, nothing, nothing, edges)
    p = Ptr{UInt8}(pointer_from_objref(ci))
    unsafe_store!(Ptr{Ptr{Cvoid}}(p + OFF_SPECPTR), spec)
    unsafe_store!(p + OFF_FLAGS, UInt8(flags))
    unsafe_store!(Ptr{Ptr{Cvoid}}(p + OFF_INVOKE), invoke)
    ccall(:jl_mi_cache_insert, Cvoid, (Any, Any), mi, ci)
    Base.invoke_in_world(typeinf_world, C.store_backedges, ci, edges)
    lib.functions[i] = BOUND
    set_flag!(lib, i, 0x00)
    lib.bound[mi] = invoke
    @lock REGISTRY BOUND_BY[mi] = lib
    return ci
end

# --- binding one function at a time -------------------------------------------------------------

"""
    method_instances(lib::LoadedLibrary) -> Vector{Core.MethodInstance}

The method instances the library has a function for, of those whose names resolve now (the
packages they need are loaded). Each call adds the ones that resolve since the last, once more
packages have been loaded. With [`bind!(lib, mi)`](@ref), for a program that binds each function
when it is first needed (a JIT or an interpreter that asks for code) rather than all at once.
"""
function method_instances(lib::LoadedLibrary)
    @lock lib.lock begin
        if !isempty(lib.unmapped) && lib.mapped_at != length(Base.loaded_modules)
            lib.mapped_at = length(Base.loaded_modules)
            left = Int[]
            for i in lib.unmapped
                f = lib.index.fns[i]
                if f.mi == 0 || !ready(f.packages)
                    f.mi == 0 || push!(left, i)
                    continue
                end
                mi = try
                    name(lib, f.mi)
                catch err
                    err isa NamePending || needs_main(f.packages) ? (push!(left, i); continue) : continue
                end
                mi isa Core.MethodInstance && (lib.by_mi[mi] = i)
            end
            lib.unmapped = left
        end
        return collect(Core.MethodInstance, keys(lib.by_mi))
    end
end

"""
    bind!(lib::LoadedLibrary, mi::Core.MethodInstance) -> Union{Core.CodeInstance,Nothing}

Bind the library's function for `mi` alone, as [`bind!(lib)`](@ref) binds each: fill the slots its
code uses, check it (or take the check from the cache of an earlier run), and give it a
`CodeInstance` that runs the library's code. Returns that `CodeInstance`, or `nothing` if the
library has no function for `mi` (see [`method_instances`](@ref)), it is skipped or pending, or
`mi` has code from another shared library already. The functions it calls are bound when they are
asked for: till then its code calls them through Julia. New results of the check are written to
the cache by [`save_checks`](@ref), which is registered to run at exit.
"""
function bind!(lib::LoadedLibrary, mi::Core.MethodInstance)
    @lock lib.lock begin
        i = get(lib.by_mi, mi, 0)
        if i == 0
            isempty(lib.unmapped) && return nothing
            method_instances(lib)
            i = get(lib.by_mi, mi, 0)
            i == 0 && return nothing
        end
        lib.functions[i] == PENDING || return nothing
        f = lib.index.fns[i]
        foreach(k -> fill_slot!(lib, k), f.slots)
        if !lib.checked[i]
            r = check_function(lib, i)
            r === :pending && return nothing
            r === :ok ? (lib.checked[i] = true) : skip!(lib, i, r)
            if !lib.unsaved
                lib.unsaved = true
                atexit(() -> save_checks(lib))
            end
            r === :ok || return nothing
        end
        all(k -> lib.slots[k] == FILLED, f.slots) || return nothing
        fptr_args = unsafe_load(cglobal(:jl_fptr_args_addr, Ptr{Cvoid}))
        return bind_function!(lib, i, fptr_args, Base.get_world_counter(), unsafe_load(cglobal(:jl_typeinf_world, UInt)))
    end
end

"""
    save_checks(lib::LoadedLibrary)

Write the results of the checks made since the cache was last written (see [`load`](@ref)), so
that the next run of the program takes them from there.
"""
save_checks(lib::LoadedLibrary) = @lock lib.lock (lib.unsaved && write_cache_and_log(lib); nothing)

bind!(library::AbstractString; kwargs...) = bind!(load(library; kwargs...))

"""
    platform_folder()

The folder of a package's `codelib` that holds its library for this system, as
`<system>-<arch>`: `windows-x86_64`, `linux-x86_64`, `linux-aarch64`, `macos-aarch64`, ...
"""
platform_folder() = string(Sys.iswindows() ? "windows" : Sys.isapple() ? "macos" : Sys.islinux() ? "linux" :
                           Sys.isfreebsd() ? "freebsd" : "other", "-", Sys.ARCH === :arm64 ? :aarch64 : Sys.ARCH)

function bind!(mod::Module)
    dir = pkgdir(mod)
    dir === nothing && return nothing
    library = joinpath(dir, "codelib", platform_folder(), string(nameof(mod), ".", Libdl.dlext))
    isfile(library) || return nothing # no library for this system: Julia compiles as usual
    id = Base.PkgId(Base.moduleroot(mod))
    if !Base.root_module_exists(id)
        # in the package's own `__init__`: its types can't be found by name until Julia has
        # registered it, just after; bind then
        done = Ref(false)
        push!(Base.package_callbacks, function (pkg)
            (done[] || pkg != id) && return
            done[] = true
            try
                bind!(library)
            catch err
                @error "Binding $library failed" exception = (err, catch_backtrace())
            end
        end)
        return nothing
    end
    return bind!(library)
end

"""
    bind_on_load!(lib::LoadedLibrary)
    bind_on_load!(library::AbstractString; kwargs...)

Bind the library's functions now ([`bind!`](@ref)) and again after each package is loaded, so
that each is bound as soon as the packages it needs are. Registered once per library.
"""
function bind_on_load!(lib::LoadedLibrary)
    r = bind!(lib)
    @lock lib.lock begin
        lib.on_load && return r
        lib.on_load = true
    end
    push!(Base.package_callbacks, function (_)
        lib.on_load || return
        try
            bind!(lib)
        catch err
            @error "Binding $(lib.library) after a package was loaded failed" exception = (err, catch_backtrace())
        end
    end)
    return r
end
bind_on_load!(library::AbstractString; kwargs...) = bind_on_load!(load(library; kwargs...))
