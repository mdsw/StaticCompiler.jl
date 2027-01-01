# Names that travel: a Julia object that compiled code refers to, encoded as a structural name
# by the build, and resolved again by the loading process. Types go through Serialization,
# which writes them by module path and name.

"""
    enc(x) -> Tuple

The name of the object `x` that travels with a code library (the build side): a module by its
path, a type as itself (Serialization writes it by name), a method instance by its method and
types, a method by its signature, a binding or method table by its module and name, a singleton
by its type, an object a constant global holds by that global, a bits value as itself. Anything
else is copied, losing its identity (counted in `COPIES`).
"""
function enc(@nospecialize o)
    o isa Module && return (:M, fullname(o))
    o isa Symbol && return (:V, o)
    o isa String && return (:V, o)
    o isa Type && return (:T, o)
    o isa Core.MethodInstance && return (:MI, enc(o.def), o.specTypes, o.sparam_vals)
    o isa Core.CodeInstance && return enc(Base.Compiler.get_ci_mi(o))
    o isa Method && return (:Meth, o.sig)
    o isa Core.Binding && return (:B, fullname(o.globalref.mod), o.globalref.name)
    o isa Core.MethodTable && return (:MT, fullname(o.module), o.name)
    o isa ImageCode && return (:X, enc(o.mi), enc(o.rettype))
    # `Vararg` and `Vararg{T,N}`: not types, and Serialization can't make one again
    # a type's name: Serialization would make a new type with it
    o isa Core.TypeName && return (:TN, o.wrapper)
    o isa Core.TypeofVararg && return (:VA, isdefined(o, :T) ? o.T : nothing, isdefined(o, :N) ? o.N : nothing)
    T = typeof(o)
    isdefined(T, :instance) && T.instance === o && return (:I, T)
    b = find_binding(o)
    b === nothing || return (:G, b...)
    # a regular expression (a literal's object) is made again from its pattern: it holds the
    # PCRE code compiled in the building process
    o isa Regex && return (:RX, o.pattern, o.compile_options, o.match_options)
    # a copy of anything else that holds an address (other than null) would point into the
    # building process: it can't be made here, and the code that uses it isn't bound
    o isa Ptr && o != C_NULL && return (:NC, string(T))
    o isa Ptr || !has_pointers(T) || return (:NC, string(T))
    isbits(o) && return (:V, o)
    push!(COPIES, o)
    return (:V, o) # a copy: identity is lost
end

const COPIES = Any[]

# --- the library's table of names ------------------------------------------------------------
# Every name the index's records use (a method instance, a type, a method, a binding...) is
# written once, in a table; a record holds its number. The table is in groups, one per set of
# packages its names need, each serialized on its own: a group is read only once its packages
# are loaded (reading a type of a package that isn't loaded fails).

"""
    NameTable()

The names of a library being built: `intern!(table, encoded)` gives a name's number.
"""
mutable struct NameTable
    items::Vector{Any}
    ix::Dict{Any,Int32}
    packages::Vector{Vector{Tuple{String,String}}}
end
NameTable() = NameTable(Any[], Dict{Any,Int32}(), Vector{Tuple{String,String}}[])

function intern!(T::NameTable, @nospecialize(e))
    return get!(T.ix, e) do
        push!(T.items, e)
        push!(T.packages, sort!(collect(packages_of_name(e))))
        Int32(length(T.items))
    end
end
# an object a record names: an edge's, a result type
intern_object!(T::NameTable, @nospecialize(x)) = intern!(T, x isa Int ? (:V, x) : enc(x))

# the table as the index holds it: its groups (packages, serialized names) and, per name, its
# group and place there
function name_groups(T::NameTable)
    gix = Dict{Vector{Tuple{String,String}},Int}()
    members = Vector{Int}[]
    at = Vector{Tuple{Int32,Int32}}(undef, length(T.items))
    for (i, p) in enumerate(T.packages)
        g = get!(gix, p) do
            push!(members, Int[]); length(members)
        end
        push!(members[g], i)
        at[i] = (Int32(g), Int32(length(members[g])))
    end
    pk = Vector{Vector{Tuple{String,String}}}(undef, length(members))
    for (p, g) in gix
        pk[g] = p
    end
    groups = [(pk[g], ser(Any[T.items[i] for i in members[g]])) for g in eachindex(members)]
    return groups, at
end

# thrown for a name whose packages aren't loaded yet
struct NamePending <: Exception end

# whether a value of type `T` may hold an address: a `Ptr` field, in it or a field's type
const POINTERS = IdDict{Any,Bool}()
function has_pointers(@nospecialize T)
    T isa DataType && isconcretetype(T) || return T isa DataType && T <: Ptr
    # (Serialization makes arrays, their memory and strings again here: their addresses are new)
    (T <: Array || T <: GenericMemory || T <: GenericMemoryRef || T <: String) && return false
    # (and writes types, modules and the like by name: here they are this process's own)
    (T <: Type || T <: Core.TypeName || T <: Module || T <: Symbol || T === TypeVar ||
     T <: Core.TypeofVararg || T <: Method || T <: Core.MethodInstance || T <: Core.MethodTable) && return false
    return get!(POINTERS, T) do
        POINTERS[T] = false # (a type that holds itself)
        T <: Ptr || any(has_pointers, fieldtypes(T))
    end
end

# a const global holding exactly this object, in a loaded module
function find_binding(@nospecialize o)
    for m in Base.loaded_modules_array()
        r = find_binding(o, m, Set{Module}())
        r === nothing || return r
    end
    return nothing
end
function find_binding(@nospecialize(o), m::Module, seen::Set{Module})
    m in seen && return nothing
    push!(seen, m)
    for n in names(m; all = true)
        isdefined(m, n) && isconst(m, n) || continue
        v = getglobal(m, n)
        v === o && return (fullname(m), n)
        if v isa Module && parentmodule(v) === m && v !== m
            r = find_binding(o, v, seen)
            r === nothing || return r
        end
    end
    return nothing
end

# the loaded module at a path, or an error
function resolve_module(@nospecialize fn)
    fn = fn::Tuple{Vararg{Symbol}}
    root = nothing
    for m in Base.loaded_modules_array()
        nameof(m) === fn[1] && (root = m; break)
    end
    root === nothing && fn[1] === :Main && (root = Main)
    root === nothing && fn[1] === nameof(Base.Compiler) && (root = Base.Compiler)
    root === nothing && error("module not loaded: $(join(fn, '.'))")
    for n in fn[2:end]
        root = getglobal(root, n)
    end
    return root
end

function find_method(@nospecialize sig)
    world = Base.get_world_counter()
    # (a method's own signature is, mostly, dispatched to that method: one lookup, not a list)
    r = ccall(:jl_gf_invoke_lookup, Any, (Any, Any, UInt), sig, nothing, world)
    r isa Method && r.sig == sig && return r
    ms = Base._methods_by_ftype(sig, -1, world)
    ms isa Vector || error("no methods for $sig")
    for m in ms
        m.method.sig == sig && return m.method
    end
    error("no method with signature $sig")
end

"""
    dec(name)

The object in this process that the name `name` (from [`enc`](@ref)) names, or an error.
"""
function dec(@nospecialize e)
    k = e[1]
    k === :M && return resolve_module(e[2])
    k === :V && return e[2]
    k === :T && return e[2]
    k === :I && return e[2].instance
    k === :G && return getglobal(resolve_module(e[2]), e[3])
    k === :Meth && return find_method(e[2])
    k === :MI && return ccall(:jl_specializations_get_linfo, Ref{Core.MethodInstance},
                              (Any, Any, Any), dec(e[2]), e[3], e[4])
    k === :B && return ccall(:jl_get_module_binding, Ref{Core.Binding}, (Any, Any, Cint),
                             resolve_module(e[2]), e[3], 1)
    k === :MT && return getglobal(resolve_module(e[2]), e[3])
    k === :X && return ImageCode(dec(e[2])::Core.MethodInstance, dec(e[3]))
    k === :TN && return Base.unwrap_unionall(e[2]).name
    k === :RX && return Regex(e[2], e[3], e[4])
    k === :NC && error("a copy of a $(e[2]), which holds addresses of the process that built the library")
    k === :VA && return e[2] === nothing ? Vararg : e[3] === nothing ? Vararg{e[2]} : Vararg{e[2], e[3]}
    error("unknown name kind $k")
end

# --- the packages a name needs ---------------------------------------------------------------
# A name is resolved only once every package it names is loaded: deserializing a type of a
# package that isn't loaded fails (or would load it). The build lists them per slot and function
# as (uuid or "", name).

# (Julia 1.14's `Base.Compiler` is in the system image, always, but is named as the Compiler
# package, which isn't loaded unless a program loads its own copy)
const ALWAYS = (Base.PkgId(Core), Base.PkgId(Base), Base.PkgId(Base.Compiler))

pkg_key(m::Module) = (id = Base.PkgId(Base.moduleroot(m)); (id.uuid === nothing ? "" : string(id.uuid), id.name))

"""
    packages_of(x, out = Set{Tuple{String,String}}())

The packages (as `(uuid or "", name)`) whose modules the name or object `x` refers to: modules,
the modules that define its types and their parameters, recursively. `Core` and `Base` aren't
listed.
"""
function packages_of(@nospecialize(x), out = Set{Tuple{String,String}}(), seen = IdSet{Any}())
    if x isa Tuple || x isa Core.SimpleVector
        foreach(y -> packages_of(y, out, seen), x)
        return out
    elseif x isa AbstractVector{Any} # (a Vector{Any}'s or Memory{Any}'s unassigned places skipped)
        for i in eachindex(x)
            isassigned(x, i) && packages_of(x[i], out, seen)
        end
        return out
    end
    (x isa Symbol || x isa String || x isa Number || x isa Char || x === nothing) && return out
    x in seen && return out
    push!(seen, x)
    add(m::Module) = (id = Base.PkgId(Base.moduleroot(m)); id in ALWAYS || push!(out, pkg_key(m)))
    if x isa Module
        add(x)
    elseif x isa DataType
        add(x.name.module)
        foreach(p -> packages_of(p, out, seen), x.parameters)
    elseif x isa UnionAll
        packages_of(x.var, out, seen)
        packages_of(x.body, out, seen)
    elseif x isa Union
        packages_of(x.a, out, seen)
        packages_of(x.b, out, seen)
    elseif x isa TypeVar
        packages_of(x.lb, out, seen)
        packages_of(x.ub, out, seen)
    elseif x isa Core.MethodInstance
        packages_of(x.def, out, seen)
        packages_of(x.specTypes, out, seen)
    elseif x isa Method
        add(x.module)
        packages_of(x.sig, out, seen)
    elseif x isa Core.Binding
        add(x.globalref.mod)
    elseif x isa Core.MethodTable
        add(x.module)
    elseif x isa Type && !(x isa Core.TypeofBottom) && hasfield(typeof(x), :T)
        # Julia 1.14's kinds of type made from another, `T`: `Type{T}` (a TypeEq), the type of
        # an argument that is `T` itself (a TypeEgal)
        packages_of(getfield(x, :T), out, seen)
    elseif x isa Core.TypeofVararg
        isdefined(x, :T) && packages_of(x.T, out, seen)
    elseif !(x isa Type)
        # an object copied whole: its type, and what its fields hold (a `Vector{Any}`, a
        # `Dict{Any,Any}`: their elements)
        T = typeof(x)
        packages_of(T, out, seen)
        if !(x isa GenericMemory) && !isbitstype(T)
            for i in 1:nfields(x)
                isdefined(x, i) && packages_of(getfield(x, i), out, seen)
            end
        end
    end
    return out
end

# the packages of a name made by `enc`: module paths name a package by their first component
function packages_of_name(@nospecialize(e), out = Set{Tuple{String,String}}())
    k = e[1]
    if k === :M || k === :G || k === :B || k === :MT
        m = try resolve_module(e[2]) catch; nothing end
        m === nothing || packages_of(m, out)
        k === :G && m !== nothing && isdefined(m, e[3]) && packages_of(getglobal(m, e[3]), out)
    elseif k === :X
        packages_of_name(e[2], out)
        packages_of_name(e[3], out)
    elseif k === :MI
        packages_of_name(e[2], out)
        packages_of(e[3], out)
        packages_of(e[4], out)
    else
        packages_of(e[2], out)
    end
    return out
end

# whether a package `(uuid or "", name)` is loaded in this process
function package_loaded((uuid, name)::Tuple{String,String})
    name == "Main" && uuid == "" && return true
    id = Base.PkgId(uuid == "" ? nothing : Base.UUID(uuid), name)
    # (a library built before `Base.Compiler` was counted as always there lists it)
    return id in ALWAYS || Base.root_module_exists(id)
end
