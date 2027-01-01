# What a code library's functions depend on, and whether the loading process still has it.
# Used by the build (StaticCompiler's `save_code_library`) and by the check before binding.
#
# A function's code depends on every method its code instance's edges reach, inlined callees
# included, and on the globals those read. Each dependency is kept once per library as
# (kind, key, fingerprint, ref):
#   :M  a method: key "Mod.path name sig", fingerprint its file, line and lowered-code hash,
#       ref its signature, serialized (to find it again on the target)
#   :B  a global: key "Mod.path.name", fingerprint its value (a type as the type itself), ref ""
# On the target each fingerprint is computed again; a function whose closure has one that
# differs, or a call that dispatches to another method there, is skipped.


# a method, by where it is defined and its lowered code (`@static` and platform-only definitions
# change one or the other)
# a module's package's folder (`pkgdir` looks for it in the environment's manifests: once each)
const PACKAGE_ROOTS = IdDict{Module,Union{Nothing,String}}()
package_root(m::Module) = (r = Base.moduleroot(m); get!(() -> pkgdir(r), PACKAGE_ROOTS, r))

function method_print(m::Method)
    code = try
        # (a `foreigncall` prints its method's file path, which differs between machines)
        # (and `@warn`, `@__DIR__` and the like put the source's path in the code: where the
        # package, or Julia, is installed differs too)
        c = replace(string(Base.uncompressed_ast(m).code), r" @ [^,]*:[0-9]+," => " @ ,")
        for (root, as) in ((package_root(m.module), "<package>"), (dirname(Sys.BINDIR), "<julia>"))
            root === nothing && continue
            c = replace(c, escape_string(root) => as, root => as, replace(root, '\\' => '/') => as)
        end
        c
    catch
        "?"
    end
    return string(m.module, ":", basename(replace(string(m.file), '\\' => '/')), ":", m.line, ":", hash(code))
end

method_key(m::Method) = string(join(fullname(m.module), "."), " ", m.name, " ", m.sig)

# a global's value: plain values as they print, a type as the type itself (`Clong` is `Int32` on
# Windows and `Int64` elsewhere), a module by its path, anything else by its type's name
function value_print(@nospecialize v)
    v isa Union{Symbol,Number,String,Char} && return repr(v)
    v isa Type && return string("type ", v)
    v isa Module && return string("module ", join(fullname(v), "."))
    T = typeof(v)
    return string("a ", T isa DataType ? nameof(T) : "value")
end

function binding_print(mod::Module, name::Symbol)
    isdefined(mod, name) || return "undefined"
    isconst(mod, name) || return "not constant"
    return value_print(getglobal(mod, name))
end

ser(@nospecialize x) = (io = IOBuffer(); serialize(io, fresh_vars(x)); take!(io))
deser(b::Vector{UInt8}) = DESERIALIZE[](IOBuffer(b))
# `deserialize`, called dynamically: Serialization's own code has calls on values of unknown type
# (`read!(io, ::Vector)` of an array of any element type), so packages that add methods (LibGit2,
# which Pkg loads, has a `cconvert` of a `Vector`) throw out the code of what it is inferred into.
# Through this, that is only Serialization's, and not the loader's that calls it.
# (a `Ref{Any}`: a constant function would be known to inference all the same)
const DESERIALIZE = Ref{Any}(deserialize)

# A method's signature can bind the type variable of a type's own definition: the `N` of
# `Tuple{Type{HasShape{N}} where N}` is that of `HasShape{N} where N`. Serialization writes
# `HasShape{N}` with that variable as the definition's, and reads it back as the definition's
# variable here -- not the one the `where` binds, so the `where` vanishes and the signature
# (`Tuple{Type{HasShape{N}}}`) matches nothing. So the types the index holds are written with
# each `where` binding a variable of its own.
const FRESH = IdDict{Any,Any}() # (a build writes the same types many times)
function fresh_vars(@nospecialize x)
    x isa Type && return (Base.has_free_typevars(x) || x isa UnionAll || x isa DataType && !isempty(x.parameters) ?
                          get!(() -> fresh_type(x), FRESH, x) : x)
    x isa Tuple && return map(fresh_vars, x)
    x isa Vector{Any} && return Any[fresh_vars(y) for y in x]
    x isa Core.SimpleVector && return Core.svec(Any[fresh_vars(y) for y in x]...)
    x isa NamedTuple && return NamedTuple{keys(x)}(map(fresh_vars, Tuple(x)))
    return x
end

function fresh_type(@nospecialize t)
    if t isa UnionAll
        u = Base.rename_unionall(t)::UnionAll
        return UnionAll(u.var, fresh_type(u.body))
    elseif t isa Union
        return Union{fresh_type(t.a), fresh_type(t.b)}
    elseif t isa Core.TypeofVararg
        isdefined(t, :T) || return t
        return isdefined(t, :N) ? Vararg{fresh_type(t.T), t.N} : Vararg{fresh_type(t.T)}
    elseif t isa DataType || typeof(t) === typeof(Type{Int})
        ps = try t.parameters::Core.SimpleVector catch; return t end
        any(p -> p isa Type && Base.has_free_typevars(p) || p isa UnionAll, ps) || return t
        new = Any[p isa Type ? fresh_type(p) : p for p in ps]
        typeof(t) === typeof(Type{Int}) && return Type{new[1]}
        return try Core.apply_type(t.name.wrapper, new...) catch; t end
    end
    return t
end

# --- build: the graph of what code relies on ---------------------------------------------------

# The dependencies of a library: methods (:M, their fingerprints), globals (:B) and inlined code
# (:D), in one table, each written and checked once.
#
# A function's code calls other code through slots the loader fills with this process's code
# for the callee: that can't be stale. But code inlined into it is a copy of the callee's code as
# it was where the library was built: it relies on the calls the callee's code made dispatching
# as they did then. Julia's own caches record that as an edge to the callee, whose code instance
# carries its own edges; here, each inlined callee (Julia lists them in the code's debug info) is
# a node with its code's edges (`node!`).
mutable struct DepGraph
    deps::Vector{Tuple{Symbol,String,String,Vector{UInt8}}}
    ix::Dict{Tuple{Symbol,String,String,Vector{UInt8}},Int}
    node::IdDict{Core.MethodInstance,Int}
    stop::Any # (unused: kept for the build's calls)
    memo::IdDict{Any,Any}
    names::NameTable
end
DepGraph(; stop = Returns(false), names = NameTable()) = DepGraph(Tuple{Symbol,String,String,Vector{UInt8}}[],
    Dict{Tuple{Symbol,String,String,Vector{UInt8}},Int}(), IdDict{Core.MethodInstance,Int}(), stop, IdDict{Any,Any}(), names)

dep_index!(G::DepGraph, d) = get!(() -> (push!(G.deps, d); length(G.deps)), G.ix, d)
method_index!(G::DepGraph, m::Method) = get!(() -> dep_index!(G, method_dep(m)), G.memo, m)::Int
packages_of!(G::DepGraph, @nospecialize(x), out) =
    union!(out, get!(() -> CodeLibraryLoader.packages_of(x), G.memo, (:packages, x))::Set{Tuple{String,String}})

# the method instances whose code was inlined into a code instance's (its debug info's tree)
function inlined(ci::Core.CodeInstance)
    out = IdSet{Core.MethodInstance}()
    isdefined(ci, :debuginfo) || return out
    todo = Any[ci.debuginfo]
    while !isempty(todo)
        d = pop!(todo)
        d isa Core.DebugInfo || continue
        d.def isa Core.MethodInstance && push!(out, d.def)
        append!(todo, d.edges)
    end
    delete!(out, Base.Compiler.get_ci_mi(ci))
    return out
end

"""
    direct_deps!(G, ci) -> (deps, mis, pkgs)

The dependencies of `ci`'s code, as indices into `G.deps`: its method, the methods and globals
its edges name, and the code inlined into it (with that code's method); the method instances its
edges name, and the packages all those name.
"""
function direct_deps!(G::DepGraph, ci::Core.CodeInstance)
    out, mis, pkgs = Set{Int}(), IdSet{Core.MethodInstance}(), Set{Tuple{String,String}}()
    mi = Base.Compiler.get_ci_mi(ci)
    mi.def isa Method && (push!(out, method_index!(G, mi.def)); packages_of!(G, mi, pkgs))
    for e in ci.edges
        if e isa Core.CodeInstance || e isa Core.MethodInstance
            m = e isa Core.CodeInstance ? Base.Compiler.get_ci_mi(e) : e
            push!(mis, m)
            m.def isa Method && (push!(out, method_index!(G, m.def)); packages_of!(G, m, pkgs))
        elseif e isa Method
            push!(out, method_index!(G, e)); packages_of!(G, e, pkgs)
        elseif e isa Core.Binding
            g = e.globalref
            push!(out, dep_index!(G, (:B, string(join(fullname(g.mod), "."), ".", g.name), binding_print(g.mod, g.name), UInt8[])))
            packages_of!(G, g.mod, pkgs)
        end
    end
    for m in inlined(ci)
        m.def isa Method || continue
        push!(out, method_index!(G, m.def)); packages_of!(G, m, pkgs)
        push!(out, node!(G, m, ci.owner))
    end
    return out, mis, pkgs
end

# the node of an inlined callee: (:D, "", "", ser((method instance, edges or nothing, image)))
# (names by number, `NameTable`)
# -- the edges of its code where the library was built (`nothing`: none found, so it holds only
# where this process has valid code for it); `image`: that code came from one of Julia's images
function node!(G::DepGraph, m::Core.MethodInstance, @nospecialize(owner))
    k = get(G.node, m, 0)
    k == 0 || return k
    c = native_ci(m)
    c === nothing && (c = owned_ci(m, owner))
    edges = c === nothing ? nothing : Int32[intern_object!(G.names, e) for e in c.edges]
    push!(G.deps, (:D, "", "", ser((intern!(G.names, enc(m)), edges, Int[], c !== nothing && in_image(c)))))
    return G.node[m] = length(G.deps)
end

# a code instance for `mi` valid now, of a given cache owner (the compiler that built the library)
function owned_ci(mi::Core.MethodInstance, @nospecialize(owner))
    w = Base.get_world_counter()
    c = isdefined(mi, :cache) ? mi.cache : nothing
    while c !== nothing
        c.owner === owner && getfield(c, :min_world, :monotonic) <= w <= getfield(c, :max_world, :monotonic) && return c
        c = isdefined(c, :next) ? getfield(c, :next, :monotonic) : nothing
    end
    return nothing
end
method_dep(m::Method) = (:M, method_key(m), method_print(m), ser(m.sig))

# whether a code instance came from one of Julia's images: a package's (flagged when loaded) or
# the system image (`jl_object_in_image`, which knows only that one)
in_image(c::Core.CodeInstance) = (c.flags & CI_FROM_IMAGE) != 0 || ccall(:jl_object_in_image, Cint, (Any,), c) != 0

# the code instance of Julia's own compiler for `mi` valid now (the one inference used)
function native_ci(mi::Core.MethodInstance)
    w = Base.get_world_counter()
    c = isdefined(mi, :cache) ? mi.cache : nothing
    while c !== nothing
        c.owner === nothing && getfield(c, :min_world, :monotonic) <= w <= getfield(c, :max_world, :monotonic) && return c
        c = isdefined(c, :next) ? getfield(c, :next, :monotonic) : nothing
    end
    return nothing
end

# --- target: the same fingerprints, now ---------------------------------------------------------

# (a signature with a `where` inside, such as `Tuple{Type{HasShape{N}} where N}`, comes back from
# serialization as a type that isn't `==` to the method's; its key still matches)
function method_by_sig(@nospecialize(sig), key::String)
    ms = Base._methods_by_ftype(sig, -1, Base.get_world_counter())
    ms isa Vector || return nothing
    for m in ms
        m.method.sig == sig && return m.method
    end
    # (the keys only when that fails: printing a signature is slow)
    for m in ms
        method_key(m.method) == key && return m.method
    end
    return nothing
end

function module_by_path(path)
    root = nothing
    for m in Base.loaded_modules_array()
        nameof(m) === path[1] && (root = m; break)
    end
    root === nothing && path[1] === :Main && (root = Main)
    for n in path[2:end]
        root isa Module && isdefined(root, n) || return nothing
        root = getglobal(root, n)
    end
    return root isa Module ? root : nothing
end

# the fingerprint of a dependency in this process
function dep_now(kind::Symbol, key::String, ref::Vector{UInt8})
    if kind === :M
        sig = try deser(ref) catch; return "no such method (a type it names isn't defined)" end
        m = method_by_sig(sig, key)
        return m === nothing ? "no such method" : method_print(m)
    else
        path = Symbol.(split(key, '.'))
        mod = module_by_path(path[1:end-1])
        return mod === nothing ? "no such module" : binding_print(mod, path[end])
    end
end

# whether each call the code made without dynamic dispatch would still reach the same method
# here (Julia's own edge format, as `Compiler.verify_method` reads it); returns the problems
function dispatch_problems(edges)
    out = String[]
    world = Base.get_world_counter()
    which_method(@nospecialize sig) = (m = Base._which(sig; world, raise = false); m === nothing ? nothing : m.method)
    as_method(@nospecialize x) = x isa Core.CodeInstance ? Base.Compiler.get_ci_mi(x).def :
                                 x isa Core.MethodInstance ? x.def : x
    j = 1
    while j <= length(edges)
        e = edges[j]
        if e isa Core.CodeInstance || e isa Core.MethodInstance
            mi = e isa Core.CodeInstance ? Base.Compiler.get_ci_mi(e) : e
            if mi.def isa Method
                if Base.isdispatchtuple(mi.specTypes)
                    m = which_method(mi.specTypes)
                    m === mi.def || push!(out, string("calls ", mi.specTypes, ": dispatches to ", m === nothing ? "nothing" : method_key(m), " here"))
                else
                    # an abstract call that one method answered: another method that matches
                    # part of it (an extension's, say) means it doesn't always reach that one
                    ms = Base._methods_by_ftype(mi.specTypes, -1, world)
                    (ms isa Vector && length(ms) == 1 && ms[1].method === mi.def) ||
                        push!(out, string("calls ", mi.specTypes, ": ", ms isa Vector ? length(ms) : "no", " methods match the abstract call here, 1 did"))
                end
            end
            j += 1
        elseif e isa Int
            sig, n = edges[j+1], abs(e)
            want = Set{Any}(as_method(edges[k]) for k in j+2:j+1+n)
            ms = Base._methods_by_ftype(sig, -1, world)
            got = ms isa Vector ? Set{Any}(m.method for m in ms) : Set{Any}()
            got == want || push!(out, string("calls ", sig, ": ", length(got), " methods match here, ", n, " did"))
            j += 2 + n
        elseif e isa Core.Binding
            j += 1
        elseif isdefined(Core, :PossiblyAmbiguous) && e isa Core.PossiblyAmbiguous
            j += 1 # (marks the next edge, whose methods are checked as a set here anyway)
        elseif e isa Type # an `invoke` edge: the signature it invoked, then the callee
            callee = edges[j+1]
            if !(callee isa Core.MethodTable)
                m = which_method(e)
                m === as_method(callee) || push!(out, string("invokes ", e, ": another method here"))
            end
            j += 2
        else
            push!(out, string("an edge not understood: ", typeof(e)))
            j += 1
        end
    end
    return out
end

# whether the loading process's own methods return what the library's code relies on, for each
# call it left to them (`returns`: signature and type); returns the problems
function return_problems(returns)
    out = String[]
    world = Base.get_world_counter()
    for (sig, T) in returns
        rt = Base.Compiler.return_type(sig, world)
        rt <: T || push!(out, string("calls ", sig, ": returns ", rt, " here, the code relies on ", T))
    end
    return out
end
