# Saving a code library: the shared library, linked for its target, and the index that
# CodeLibraryLoader binds it with.

# a DLL entry point that does nothing (no C runtime start-up is linked into a code library)
function dll_entry!(mod::LLVM.Module)
    haskey(LLVM.functions(mod), "DllMainCRTStartup") && return
    i32, ptr = LLVM.Int32Type(), LLVM.PointerType()
    dm = LLVM.Function(mod, "DllMainCRTStartup", LLVM.FunctionType(i32, [ptr, i32, ptr]))
    LLVM.@dispose builder = LLVM.IRBuilder() begin
        LLVM.position!(builder, LLVM.at_end(LLVM.BasicBlock(dm, "entry")))
        LLVM.ret!(builder, LLVM.ConstantInt(i32, 1))
    end
end

# for each global and function of the module, the functions whose code refers to it (through
# constant expressions too), so that a slot or a copy of a function can be traced to the library
# functions that use it
function referrers(mod::LLVM.Module)
    refs = Dict{String,Set{String}}()
    function users(v)
        out, todo, seen = Set{String}(), Any[v], Set{Any}()
        while !isempty(todo)
            for u in LLVM.uses(pop!(todo))
                usr = LLVM.user(u)
                if usr isa LLVM.Instruction
                    push!(out, LLVM.name(LLVM.parent(LLVM.parent(usr))))
                elseif usr isa LLVM.ConstantExpr && !(usr in seen)
                    push!(seen, usr); push!(todo, usr)
                end
            end
        end
        return out
    end
    foreach(g -> refs[LLVM.name(g)] = users(g), LLVM.globals(mod))
    foreach(f -> isempty(LLVM.blocks(f)) || (refs[LLVM.name(f)] = users(f)), LLVM.functions(mod))
    return refs
end

"""
    link_code_library(object, output, triple; julia_libdir = nothing)

Link the object file `object` of a code library into the shared library `output` for `triple`,
with `lld`. For Linux and macOS nothing is linked in: the library's undefined symbols (the Julia
runtime's, the C library's) are the loading process's. For Windows, against the import
libraries of the Julia runtime, from `julia_libdir` (the `lib` folder of a Windows Julia of the
same version; on Windows, this Julia's by default).
"""
function link_code_library(object::AbstractString, output::AbstractString, triple::AbstractString;
                           julia_libdir::Union{Nothing,AbstractString} = nothing)
    threads = lld_threads()
    sys = system_of(triple)
    arch = first(split(triple, '-'))
    if sys === :windows
        dir = something(julia_libdir, Sys.iswindows() ? normpath(Sys.BINDIR, "..", "lib") : nothing,
                        Some(nothing))
        dir === nothing && throw(ArgumentError("a code library for Windows is linked against the import libraries of a Windows Julia $VERSION: give `julia_libdir`, its `lib` folder"))
        machine = arch in ("x86_64", "amd64") ? "i386pep" : arch in ("aarch64", "arm64") ? "arm64pe" :
                  throw(ArgumentError("no machine of PE is known for $arch"))
        # openlibm: the C maths functions code generation calls (rint, for `round`), as the
        # system image's do
        libs = [joinpath(dir, "libjulia-internal.dll.a"), joinpath(dir, "libjulia.dll.a"),
                joinpath(dir, "julia", "libopenlibm.dll.a"), joinpath(dir, "julia", "libmsvcrt.a")]
        foreach(l -> isfile(l) || throw(ArgumentError("$l is missing")), libs)
        run(`$(lld()) -flavor gnu -m $machine $threads -shared --no-insert-timestamp -e DllMainCRTStartup -o $output $object $libs`)
    elseif sys === :macos
        a = arch in ("aarch64", "arm64") ? "arm64" : arch
        m = match(r"macosx?(\d+(?:\.\d+)*)", triple)
        minimum = m === nothing ? "11.0" : m.captures[1]
        run(`$(lld()) -flavor darwin $threads -dylib -arch $a -platform_version macos $minimum $minimum -undefined dynamic_lookup -install_name @rpath/$(basename(output)) -o $output $object`)
    else
        run(`$(lld()) -flavor gnu $threads -shared -soname $(basename(output)) -o $output $object`)
    end
    return output
end

library_extension(triple) = (s = system_of(triple); s === :windows ? "dll" : s === :macos ? "dylib" : "so")

"""
    save_code_library(dir, name, lib::CodeLibrary; julia_libdir = nothing) -> String

Write the code library `lib` into the folder `dir`: the shared library `<name>.<dll, so or
dylib>` for its target ([`link_code_library`](@ref), which takes `julia_libdir`), and the index
`<name>.index`, which `CodeLibraryLoader` loads it with. Returns the shared library's path.

For a package whose `__init__` binds its library (`CodeLibraryLoader.bind!(@__MODULE__)`), `dir`
is `codelib/<system>-<arch>` in the package and `name` the package's name.

The index names each Julia object the code refers to, and fingerprints what the code depends on:
the methods its code was compiled from, inlined callees included, and the globals they read.
The loading process checks these and binds only the functions that still fit it.
"""
function save_code_library(dir::AbstractString, name::AbstractString, lib::CodeLibrary;
                           julia_libdir::Union{Nothing,AbstractString} = nothing)
    L = CodeLibraryLoader
    mkpath(dir)
    output = joinpath(dir, name * "." * library_extension(lib.triple))
    if lib.object isa Vector{UInt8}
        object = joinpath(dir, name * ".o")
        write(object, lib.object)
        link_code_library(object, output, lib.triple; julia_libdir)
        rm(object)
    else
        # an object a function: listed in a response file for the linker
        odir = joinpath(dir, name * ".objects")
        mkpath(odir)
        rsp = joinpath(odir, "objects.rsp")
        open(rsp, "w") do io
            for (k, o) in enumerate(lib.object)
                p = joinpath(odir, "$k.o")
                write(p, o)
                println(io, '"', replace(p, '\\' => '/'), '"')
            end
        end
        link_code_library("@" * rsp, output, lib.triple; julia_libdir)
        rm(odir; recursive = true)
    end

    # the library functions each name of the module belongs to: the exported entry points are
    # theirs; an internal function or a slot belongs to every library function that reaches it
    fn_of = Dict{String,Int}()
    for (i, f) in enumerate(lib.functions)
        f.invoke === nothing || (fn_of[f.invoke] = i)
        f.specfunc === nothing || (fn_of[f.specfunc] = i)
    end
    function owners(n)
        out, todo, seen = Set{Int}(), collect(get(lib.uses, n, String[])), Set{String}()
        while !isempty(todo)
            m = pop!(todo)
            m in seen && continue
            push!(seen, m)
            haskey(fn_of, m) ? push!(out, fn_of[m]) : append!(todo, get(lib.uses, m, String[]))
        end
        return out
    end

    empty!(L.COPIES)
    slots = map(lib.slots) do r
        if r.target isa GPUCompiler.CGlobalRef
            (r.name, L.ser((:C, r.target.symbol, r.target.offset)), Tuple{String,String}[])
        else
            e = L.enc(r.target.value)
            (r.name, L.ser(e), collect(L.packages_of_name(e)))
        end
    end
    fn_slots = [Int[] for _ in lib.functions]
    for (k, r) in enumerate(lib.slots), i in owners(r.name)
        push!(fn_slots[i], k)
    end
    fn_calls = [Set{Int}() for _ in lib.functions] # library functions whose code (or a copy of it) each calls
    for (j, f) in enumerate(lib.functions), n in (f.invoke, f.specfunc)
        n === nothing && continue
        for i in owners(n)
            i == j || push!(fn_calls[i], j)
        end
    end
    mi_fn = IdDict{Core.MethodInstance,Int}(f.mi => i for (i, f) in enumerate(lib.functions))
    N = L.NameTable()
    G = L.DepGraph(; stop = mi -> haskey(mi_fn, mi), names = N)
    fns = map(enumerate(lib.functions)) do (i, f)
        d, mis, pkgs = L.direct_deps!(G, f.ci)
        ix = sort!(collect(d))
        for mi in mis
            j = get(mi_fn, mi, 0)
            j in (0, i) || push!(fn_calls[i], j)
        end
        # the result types its code relies on for calls left to the loading process, its own and
        # those of the code inlined into it
        returns = unique!(Any[r for mi in mis for r in get(lib.returns, mi, ())])
        edges = Int32[L.intern_object!(N, e) for e in f.ci.edges]
        L.packages_of(f.mi, pkgs)
        foreach(e -> union!(pkgs, N.packages[e]), edges)
        foreach(k -> union!(pkgs, slots[k][3]), fn_slots[i])
        returns = Tuple{Int32,Int32}[(L.intern!(N, (:V, s)), L.intern!(N, (:V, t))) for (s, t) in returns]
        foreach(r -> (union!(pkgs, N.packages[r[1]]); union!(pkgs, N.packages[r[2]])), returns)
        m = L.intern!(N, L.enc(f.mi))
        blob = L.ser((; mi = m, rettype = L.intern!(N, (:V, f.ci.rettype)),
                        exctype = L.intern!(N, (:V, f.ci.exctype)), effects = f.ci.ipo_purity_bits, edges, returns))
        (; label = string(f.mi.specTypes), mi = m, f.kind, f.invoke, spec = f.specfunc, deps = ix,
           calls = Int[], slots = fn_slots[i], packages = collect(pkgs), blob)
    end
    fns = [(; f..., calls = sort!(collect(fn_calls[i]))) for (i, f) in enumerate(fns)]
    groups, name_at = L.name_groups(N)
    L.write_index(joinpath(dir, name * ".index"),
                  convert(L.Index, (; format = L.INDEX_FORMAT, julia = string(VERSION), lib.triple, slots, deps = G.deps, fns,
                                    names = groups, name_at)))
    return output
end
