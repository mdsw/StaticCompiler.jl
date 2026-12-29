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
    isbits(o) && return (:V, o)
    push!(COPIES, o)
    return (:V, o) # a copy: identity is lost
end

const COPIES = Any[]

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
    root = nothing
    for m in Base.loaded_modules_array()
        nameof(m) === fn[1] && (root = m; break)
    end
    root === nothing && fn[1] === :Main && (root = Main)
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
    k === :VA && return e[2] === nothing ? Vararg : e[3] === nothing ? Vararg{e[2]} : Vararg{e[2], e[3]}
    error("unknown name kind $k")
end

# --- the packages a name needs ---------------------------------------------------------------
# A name is resolved only once every package it names is loaded: deserializing a type of a
# package that isn't loaded fails (or would load it). The build lists them per slot and function
# as (uuid or "", name).

const ALWAYS = (Base.PkgId(Core), Base.PkgId(Base))

pkg_key(m::Module) = (id = Base.PkgId(Base.moduleroot(m)); (id.uuid === nothing ? "" : string(id.uuid), id.name))

"""
    packages_of(x, out = Set{Tuple{String,String}}())

The packages (as `(uuid or "", name)`) whose modules the name or object `x` refers to: modules,
the modules that define its types and their parameters, recursively. `Core` and `Base` aren't
listed.
"""
function packages_of(@nospecialize(x), out = Set{Tuple{String,String}}(), seen = IdSet{Any}())
    if x isa Tuple || x isa Core.SimpleVector || x isa AbstractVector{Any}
        foreach(y -> packages_of(y, out, seen), x)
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
    elseif !(x isa Type)
        packages_of(typeof(x), out, seen)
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
    return Base.root_module_exists(id)
end
