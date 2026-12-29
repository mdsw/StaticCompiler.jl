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
function method_print(m::Method)
    code = try
        # (a `foreigncall` prints its method's file path, which differs between machines)
        replace(string(Base.uncompressed_ast(m).code), r" @ [^,]*:[0-9]+," => " @ ,")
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

ser(@nospecialize x) = (io = IOBuffer(); serialize(io, x); take!(io))
deser(b::Vector{UInt8}) = deserialize(IOBuffer(b))

# --- build: the closure of a code instance's edges ---------------------------------------------

# every dependency of `ci`'s code (as (kind, key, fingerprint, ref) tuples), every method
# instance whose code it may call or inlined (to tie library functions to each other), and the
# packages those name (see `packages_of`)
function dep_closure(ci::Core.CodeInstance; skip = Returns(false))
    seen, todo = IdSet{Any}(), Any[ci]
    deps, mis = Set{Tuple{Symbol,String,String,Vector{UInt8}}}(), IdSet{Core.MethodInstance}()
    pkgs = Set{Tuple{String,String}}()
    while !isempty(todo)
        x = pop!(todo)
        (x in seen || skip(x)) && continue
        push!(seen, x)
        if x isa Core.CodeInstance
            mi = Base.Compiler.get_ci_mi(x)
            push!(mis, mi)
            mi.def isa Method && (push!(deps, method_dep(mi.def)); packages_of(mi, pkgs))
            append!(todo, x.edges)
        elseif x isa Core.MethodInstance
            push!(mis, x)
            x.def isa Method && (push!(deps, method_dep(x.def)); packages_of(x, pkgs))
        elseif x isa Method
            push!(deps, method_dep(x))
            packages_of(x, pkgs)
        elseif x isa Core.Binding
            g = x.globalref
            push!(deps, (:B, string(join(fullname(g.mod), "."), ".", g.name), binding_print(g.mod, g.name), UInt8[]))
            packages_of(g.mod, pkgs)
        end
    end
    return deps, mis, pkgs
end
method_dep(m::Method) = (:M, method_key(m), method_print(m), ser(m.sig))

# --- target: the same fingerprints, now ---------------------------------------------------------

# (a signature with a `where` inside, such as `Tuple{Type{HasShape{N}} where N}`, comes back from
# serialization as a type that isn't `==` to the method's; its key still matches)
function method_by_sig(@nospecialize(sig), key::String)
    ms = Base._methods_by_ftype(sig, -1, Base.get_world_counter())
    ms isa Vector || return nothing
    for m in ms
        (m.method.sig == sig || method_key(m.method) == key) && return m.method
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
                m = which_method(mi.specTypes)
                m === mi.def || push!(out, string("calls ", mi.specTypes, ": dispatches to ", m === nothing ? "nothing" : method_key(m), " here"))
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
