# Code libraries (`compile_code_library`): code for Julia's runtime, with slots for a loader

struct CLPoint
    x::Float64
    y::Float64
end
cl_norm2(p::CLPoint) = p.x^2 + p.y^2
cl_alloc(n::Int) = sum(cl_norm2(CLPoint(i, -i)) for i in collect(1:n)) # allocates
cl_throw(n::Int) = n < 0 ? throw(ArgumentError("negative: $n")) : n # throws, interpolates
cl_safe(s::String) = @ccall gc_safe = true strlen(s::Cstring)::Csize_t # sets gc_state around the call

@testset "Code libraries" begin
    mi(f, tt) = StaticCompiler.GPUCompiler.methodinstance(typeof(f), Base.to_tuple_type(tt))
    mis = [mi(cl_alloc, (Int,)), mi(cl_throw, (Int,)), mi(cl_safe, (String,))]
    ir = Ref("")
    lib = compile_code_library(mis; prefix = "cltest_", finish_module = mod -> (ir[] = string(mod)))
    @test lib isa CodeLibrary
    @test !isempty(lib.object)

    # the entries, and the functions they call, each once, with an exported entry point
    fmis = [f.mi for f in lib.functions]
    @test all(in(fmis), mis)
    @test allunique(fmis)
    @test all(f -> f.invoke !== nothing || f.specfunc !== nothing, lib.functions)
    @test all(f -> f.kind in (:specsig, :japi1, :none), lib.functions)
    @test [f.invoke for f in lib.functions if f.invoke !== nothing] ==
          ["cltest_invoke_$i" for (i, f) in enumerate(lib.functions) if f.invoke !== nothing]
    @test all(f -> f.ci.def === f.mi || Base.Compiler.get_ci_mi(f.ci) === f.mi, lib.functions)
    # one job for all the entries, which come first, in the order asked for
    @test fmis[1:length(mis)] == mis
    # edges as Julia's own inference records them: no overlay tables, so no edges to them.
    # (Julia's own `(signature, Core.methodtable)` is for a call that no method matches.)
    function overlay_edges(edges)
        n = count(e -> e isa Type && occursin("GPUToolbox", string(e)), edges)
        for j in 2:length(edges)
            edges[j] === Core.methodtable && edges[j-1] isa Type || continue
            isempty(Base._methods_by_ftype(edges[j-1], -1, Base.get_world_counter())) || (n += 1)
        end
        return n
    end
    @test sum(f -> overlay_edges(f.ci.edges), lib.functions) == 0

    # slots: Julia objects (the types that are allocated and thrown) and the runtime's C globals
    values = [r.target.value for r in lib.slots if r.target isa StaticCompiler.GPUCompiler.JuliaValueRef]
    @test ArgumentError in values
    @test any(r -> r.target isa StaticCompiler.GPUCompiler.CGlobalRef, lib.slots)
    @test allunique(r.name for r in lib.slots)

    # allocation pool offsets are slots, filled from the loading process's Julia, never constants
    # from the build machine's thread state
    CGlobalRef = StaticCompiler.GPUCompiler.CGlobalRef
    pools = [r for r in lib.slots if r.target isa CGlobalRef && startswith(String(r.target.symbol), "jl_gc_pool_offset_")]
    @test !isempty(pools)
    @test occursin("@ijl_gc_small_alloc(", ir[])
    @test !occursin(r"@j?l?_?gc_small_alloc\(ptr [^,]+, i32 [0-9]", ir[])
    for r in pools
        osize = parse(Int, last(split(String(r.target.symbol), '_')))
        o = Ref{Cint}(0)
        @test code_library_slot_word(r.target) ==
              ccall(:jl_gc_classify_pools, Cint, (Csize_t, Ptr{Cint}), osize - sizeof(Ptr{Cvoid}), o)
        @test o[] == osize
    end
    @test_throws "no allocation pool for 17-byte" code_library_slot_word(CGlobalRef(:jl_gc_pool_offset_17))
    # so is the offset of gc_state, which a GC-safe ccall sets: measured, not a constant
    @test any(r -> r.target == CGlobalRef(:jl_gc_state_offset), lib.slots)
    @test occursin("@jl_gc_state_offset", ir[])
    off = StaticCompiler.gc_state_offset()
    @test off % 64 == 0 && 64 <= off <= 512
    @test code_library_slot_word(CGlobalRef(:jl_gc_state_offset)) == off
    @test !occursin(Regex("getelementptr inbounds( nuw)? i8, ptr %ptls_load[0-9]*, i64 $off\\b"), ir[])
    @test code_library_slot_word(CGlobalRef(:jl_nothing)) == UInt(ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), nothing))
    # the loader fills the slots the same way, the thread-local offset included (a C global that
    # macOS's runtime doesn't export; code built on the target's architecture reads it)
    for s in (:jl_image_tls_offset, :jl_pgcstack_func_slot, :jl_gc_state_offset, :jl_gc_pool_offset_16, :jl_nothing)
        @test StaticCompiler.CodeLibraryLoader.slot_word(s, 0) == code_library_slot_word(CGlobalRef(s))
    end
    @test StaticCompiler.CodeLibraryLoader.slot_word(:jl_image_tls_offset, 0) ==
          reinterpret(UInt, unsafe_load(cglobal(:jl_tls_offset, Int)))

    # the object defines the exported names (a loader finds them by name)
    path = joinpath(mktempdir(), "codelib.o")
    write(path, lib.object)
    syms = String(read(path)) # (the symbol names are in the object's string table)
    @test all(f -> f.invoke === nothing || occursin(f.invoke, syms), lib.functions)
    @test all(r -> occursin(r.name, syms), lib.slots)
end

# A code library for another system than the build machine's: Julia made the IR by the build
# machine's rules, and `compile_code_library` makes it the target's
cl_guarded(n::Int) = try cl_throw(n) catch; 0 end # an exception handler saves its context
# `memcmp`, which Windows' Julia looks up in msvcrt (`==` on two `String`s calls `jl_egal__unboxed`)
cl_compare(a::String, b::String) = Base._memcmp(a, b, min(sizeof(a), sizeof(b)))
# a struct passed to C by value: its C ABI differs between architectures (the function needn't exist)
cl_byval(p::CLPoint) = ccall(:cl_no_such_function, Float64, (CLPoint,), p)
cl_byref(p::Base.RefValue{CLPoint}) = ccall(:cl_no_such_function, Float64, (Ref{CLPoint},), p)

@testset "Code libraries for another system" begin
    mi(f, tt) = StaticCompiler.GPUCompiler.methodinstance(typeof(f), Base.to_tuple_type(tt))
    arch = Sys.ARCH === :aarch64 ? "aarch64" : "x86_64"
    host = StaticCompiler.system_of(Sys.MACHINE)
    triple = host === :windows ? "$arch-unknown-linux-gnu" : "$arch-w64-windows-gnu"
    target = StaticCompiler.system_of(triple)
    ir = Ref("")
    lib = compile_code_library([mi(cl_guarded, (Int,)), mi(cl_compare, (String, String))];
                               target = StaticTarget(triple), finish_module = mod -> (ir[] = string(mod)))
    @test !isempty(lib.object)
    setjmp, _ = StaticCompiler.SETJMP[target]
    @test occursin("@$setjmp(", ir[])
    other = [n for (s, (n, _)) in StaticCompiler.SETJMP if s !== target]
    @test !any(n -> occursin("@$n(", ir[]), other)
    @test !occursin(r"c\"msvcrt|ccalllib_msvcrt", ir[])
    # looked up in every library loaded, as the target's Julia does (`memcmp` isn't in macOS's executable)
    host === :windows && @test occursin(r"load_and_lookup\(ptr null, ", ir[])
    @test !occursin(r"load_and_lookup\(ptr nonnull null", ir[])
    target === :windows || @test !occursin("dllimport", ir[])

    # a call into a library that only the build machine's system has is refused
    if host === :windows
        cl_tick() = ccall((:GetTickCount, "kernel32"), UInt32, ())
        @test_throws "only windows has" compile_code_library([mi(cl_tick, ())]; target = StaticTarget(triple))
    end
end

# A code library for the other architecture (AArch64 from an x86-64 build machine, x86-64 from an
# AArch64 one): made by Julia's LLVM if it has the code generator, else retargeted and compiled by
# an `llc` of Julia's LLVM version (`CODELIBRARY_TEST_LLC`), else refused
@testset "Code libraries for another architecture" begin
    mi(f, tt) = StaticCompiler.GPUCompiler.methodinstance(typeof(f), Base.to_tuple_type(tt))
    llc = get(ENV, "CODELIBRARY_TEST_LLC", nothing)
    mis = [mi(cl_guarded, (Int,)), mi(cl_compare, (String, String))]
    # (the triple, the object's format, and the machine it says it is for)
    other = Sys.ARCH === :aarch64 ?
        [("x86_64-unknown-linux-gnu", :elf, 62), ("x86_64-w64-windows-gnu", :coff, 0x8664)] :
        [("aarch64-unknown-linux-gnu", :elf, 183), ("arm64-apple-macosx11.0.0", :macho, 0x0100000c)]
    # a struct passed by value to C is refused for the other architecture, whether or not there is
    # an `llc` (Julia lowered its C ABI for the build machine's); by reference, and for the build
    # machine's architecture, it is not
    for (triple, _, _) in other
        @test_throws "by value" compile_code_library([mi(cl_byval, (CLPoint,))]; target = StaticTarget(triple; llc))
    end
    native = Sys.ARCH === :aarch64 ? "aarch64-unknown-linux-gnu" : "x86_64-unknown-linux-gnu"
    @test !isempty(compile_code_library([mi(cl_byval, (CLPoint,))]; target = StaticTarget(native)).object)
    @test StaticCompiler.c_abi_problems(compile_code_library([mi(cl_byref, (Base.RefValue{CLPoint},))];
                                                             target = StaticTarget(native)).functions,
                                        "x86_64", "aarch64") == String[]
    for (triple, format, machine) in other
        target = StaticTarget(triple; llc)
        if !StaticCompiler.can_emit_object(target)
            @test_throws ArgumentError compile_code_library(mis; target)
            @info "No llc for $triple: set CODELIBRARY_TEST_LLC to test it"
            continue
        end
        lib = compile_code_library(mis; target, prefix = "clarch_")
        o = lib.object
        @test machine == (format === :elf ? Int(reinterpret(UInt16, o[19:20])[1]) :
                          format === :macho ? Int(reinterpret(UInt32, o[5:8])[1]) :
                          Int(reinterpret(UInt16, o[1:2])[1]))
        syms = String(copy(o))
        @test all(f -> f.invoke === nothing || occursin(f.invoke, syms), lib.functions)
        @test all(r -> occursin(r.name, syms), lib.slots)
    end
end

# A call policy (`call_policy`): calls that ask the system answered for the target; methods that
# read the build machine's system or are defined differently on each left to the loading process,
# neither inlined, folded nor compiled into the library
cl_os() = Sys.iswindows() ? 1 : 2
cl_drive(p::String) = splitdrive(p)[1]

@testset "Code libraries: a call policy" begin
    mi(f, tt) = StaticCompiler.GPUCompiler.methodinstance(typeof(f), Base.to_tuple_type(tt))
    mis = [mi(cl_os, ()), mi(cl_drive, (String,))]
    named(lib, name) = any(f -> f.mi.def isa Method && f.mi.def.name === name, lib.functions)
    spec1(ir, prefix) = (ds = split(ir, "define"); ds[findfirst(d -> occursin(prefix * "spec_1", d), ds)])
    # without one: the build machine's answer is folded in, and `splitdrive` compiled in
    ir = Ref("")
    lib = compile_code_library(mis; prefix = "clfold_", finish_module = mod -> (ir[] = string(mod)))
    @test lib.functions[1].ci.rettype === Int && lib.functions[1].ci.rettype_const == (Sys.iswindows() ? 1 : 2)
    # (a function of its own only where it isn't inlined: Windows' regex match; elsewhere it's
    # `("", path)`, inlined into the caller)
    Sys.iswindows() && @test named(lib, :splitdrive)
    @test !occursin("apply_generic", spec1(ir[], "clfold_"))
    # dynamic: real calls, which the loading process dispatches to its own methods
    is_platform(m::Method) = (m.module === Base.Sys && m.name === :iswindows) || m.name === :splitdrive
    platform(caller, m, sig, rt) = is_platform(m) ? :dynamic : nothing
    lib = compile_code_library(mis; prefix = "cldyn_", finish_module = mod -> (ir[] = string(mod)), call_policy = platform)
    os = lib.functions[1]
    @test os.mi === mis[1] && os.ci.rettype === Int && !isdefined(os.ci, :rettype_const)
    @test !named(lib, :splitdrive) && !named(lib, :iswindows)
    @test count("apply_generic", ir[]) >= 2
    @test !any(e -> e isa Core.CodeInstance && is_platform(Base.Compiler.get_ci_mi(e).def), os.ci.edges)
    # a constant: the target's answer, folded in
    other = !Sys.iswindows()
    target(caller, m, sig, rt) = m === which(Sys.iswindows, ()) ? Some(other) : nothing
    lib = compile_code_library(mis[1:1]; prefix = "clconst_", call_policy = target)
    @test lib.functions[1].ci.rettype_const == (other ? 1 : 2)
    @test !named(lib, :iswindows)
    # dynamic, with the result type the policy vouches for (here the build machine's), and who
    # relies on it
    seen = []
    typed(caller, m, sig, rt) = m.name === :splitdrive ? (push!(seen, (caller, sig)); Base.Compiler.widenconst(rt)) : nothing
    lib = compile_code_library(mis[2:2]; prefix = "cltyped_", call_policy = typed)
    @test lib.functions[1].ci.rettype === String && !named(lib, :splitdrive)
    @test (mis[2], Tuple{typeof(splitdrive), String}) in seen
end

# The scheduler reads `next_task`, after `current_task` in the part of the thread state whose
# place differs between systems: a slot, measured by the loader
cl_wait() = (yield(); 1)

@testset "Code libraries: the scheduler's thread state" begin
    mi(f, tt) = StaticCompiler.GPUCompiler.methodinstance(typeof(f), Base.to_tuple_type(tt))
    CGlobalRef = StaticCompiler.GPUCompiler.CGlobalRef
    lib = compile_code_library([mi(cl_wait, ())])
    @test any(f -> f.mi.def isa Method && f.mi.def.name === :wait, lib.functions)
    @test any(r -> r.target == CGlobalRef(:jl_current_task_offset), lib.slots)
    off = StaticCompiler.current_task_offset()
    @test off > StaticCompiler.gc_state_offset()
    @test code_library_slot_word(CGlobalRef(:jl_current_task_offset)) == off
    @test unsafe_load(Ptr{Ptr{Cvoid}}(ccall(:jl_get_ptls_states, Ptr{UInt8}, ()) + off)) == pointer_from_objref(current_task())
end

# A package that ships a code library: saved, then bound by its own `__init__` in a fresh Julia
# (CodeLibraryLoader, lib/CodeLibraryLoader), per package: a function that needs a package not
# loaded yet waits for it
@testset "Code libraries: saved, and bound by a package" begin
    dir = mktempdir()
    loader = joinpath(pkgdir(StaticCompiler), "lib")
    for (name, src) in (("CLDep", """
            module CLDep
            struct T; v::Int; end
            end
            """),
            ("CLPkg", """
            module CLPkg
            using CodeLibraryLoader
            struct Box; v::Int; end
            twice(n::Int) = sum(i * 2 for i in collect(1:n))
            boxed(n::Int) = Box(n)
            throwing(n::Int) = n < 0 ? throw(ArgumentError("negative: \$n")) : n
            unpack(x) = x.v + 1
            __init__() = haskey(ENV, "CL_ONE_AT_A_TIME") || CodeLibraryLoader.bind!(@__MODULE__)
            end
            """))
        mkpath(joinpath(dir, name, "src"))
        write(joinpath(dir, name, "src", name * ".jl"), src)
    end
    sep = Sys.iswindows() ? ';' : ':'
    pushfirst!(LOAD_PATH, dir, loader)
    try
        @eval using CLPkg, CLDep
        mi(f, tt) = StaticCompiler.GPUCompiler.methodinstance(typeof(f), Base.to_tuple_type(tt))
        mis = [mi(CLPkg.twice, (Int,)), mi(CLPkg.boxed, (Int,)), mi(CLPkg.throwing, (Int,)), mi(CLPkg.unpack, (CLDep.T,))]
        lib = compile_code_library(mis)
        out = joinpath(dir, "CLPkg", "codelib", StaticCompiler.CodeLibraryLoader.platform_folder())
        path = save_code_library(out, "CLPkg", lib)
        @test isfile(path) && isfile(joinpath(out, "CLPkg.index"))

        script = """
            using CLPkg
            using CodeLibraryLoader: CodeLibraryLoader as L
            lib = only(values(L.LIBRARIES))
            mi(f, tt) = Base.method_instance(f, tt)
            println("bound_twice=", L.isbound(mi(CLPkg.twice, (Int,))))
            println("twice=", CLPkg.twice(Base.inferencebarrier(10)))
            println("boxed=", CLPkg.boxed(Base.inferencebarrier(4)).v)
            println("throws=", try CLPkg.throwing(-1); false catch e; e == ArgumentError("negative: -1") end)
            println("pending=", L.counts(lib).pending)
            println("again=", L.bind!(lib) == L.bind!(CLPkg) == L.counts(lib))
            L.bind_on_load!(lib)
            using CLDep
            println("pending_after=", L.counts(lib).pending)
            println("bound_unpack=", L.isbound(mi(CLPkg.unpack, (CLDep.T,))))
            println("unpack=", CLPkg.unpack(Base.inferencebarrier(CLDep.T(41))))
            println("skipped=", L.counts(lib).skipped)
            """
        cmd = addenv(`$(Base.julia_cmd()) --startup-file=no -e $script`,
                     "JULIA_LOAD_PATH" => join([dir, loader, "@stdlib"], sep))
        res = Dict(split(l, '='; limit = 2) for l in eachline(cmd) if occursin('=', l))
        @test res["bound_twice"] == "true"
        @test res["twice"] == "110"
        @test res["boxed"] == "4"
        @test res["throws"] == "true"
        @test parse(Int, res["pending"]) >= 1      # unpack(::CLDep.T) waits for CLDep
        @test res["again"] == "true"               # binding again changes nothing
        @test res["pending_after"] == "0"
        @test res["bound_unpack"] == "true"
        @test res["unpack"] == "42"
        @test res["skipped"] == "0"

        # one function at a time (`bind!(lib, mi)`), with the checks saved for the next run
        cache = joinpath(dir, "one.bindcheck")
        script = """
            using CLPkg
            using CodeLibraryLoader: CodeLibraryLoader as L
            lib = L.load($(repr(path)); cache = $(repr(cache)), log = nothing)
            mi(f, tt) = Base.method_instance(f, tt)
            ms = L.method_instances(lib)
            twice = mi(CLPkg.twice, (Int,))
            println("mapped=", twice in ms)
            println("ci=", L.bind!(lib, twice) isa Core.CodeInstance)
            println("bound_twice=", L.isbound(twice))
            println("bound_boxed=", L.isbound(mi(CLPkg.boxed, (Int,))))
            println("twice=", CLPkg.twice(Base.inferencebarrier(10)))
            println("again=", L.bind!(lib, twice) === nothing)
            println("none=", L.bind!(lib, mi(+, (Int, Int))) === nothing)
            L.save_checks(lib)
            println("saved=", count(startswith("ok"), readlines($(repr(cache)))))
            using CLDep
            println("mapped_later=", mi(CLPkg.unpack, (CLDep.T,)) in L.method_instances(lib))
            println("unpack=", L.bind!(lib, mi(CLPkg.unpack, (CLDep.T,))) isa Core.CodeInstance &&
                               CLPkg.unpack(Base.inferencebarrier(CLDep.T(41))) == 42)
            """
        cmd = addenv(`$(Base.julia_cmd()) --startup-file=no -e $script`,
                     "JULIA_LOAD_PATH" => join([dir, loader, "@stdlib"], sep), "CL_ONE_AT_A_TIME" => "1")
        res = Dict(split(l, '='; limit = 2) for l in eachline(cmd) if occursin('=', l))
        @test res["mapped"] == "true"
        @test res["ci"] == "true"
        @test res["bound_twice"] == "true"
        @test res["bound_boxed"] == "false"        # only the one asked for
        @test res["twice"] == "110"
        @test res["again"] == "true"               # bound already
        @test res["none"] == "true"                # not in the library
        @test parse(Int, res["saved"]) >= 1
        @test res["mapped_later"] == "true"        # once CLDep is loaded
        @test res["unpack"] == "true"
    finally
        filter!(p -> p != dir && p != loader, LOAD_PATH)
    end
end

@testset "Code libraries: calling the system image's code" begin
    dir = mktempdir()
    loader = joinpath(pkgdir(StaticCompiler), "lib")
    mkpath(joinpath(dir, "CLImg", "src"))
    write(joinpath(dir, "CLImg", "src", "CLImg.jl"), """
        module CLImg
        struct Word; text::String; n::Int; end
        function count_words(text::String)
            d = Dict{String,Int}()
            for w in split(text)
                d[w] = get(d, w, 0) + 1
            end
            ws = [Word(k, v) for (k, v) in d]
            sort!(ws; by = w -> (-w.n, w.text))
            io = IOBuffer()
            for w in ws
                println(io, rpad(w.text, 6), lpad(w.n, 3), " ", 1.5 * w.n)
            end
            return String(take!(io))
        end
        end
        """)
    sep = Sys.iswindows() ? ';' : ':'
    pushfirst!(LOAD_PATH, dir, loader)
    try
        @eval using CLImg
        mi = StaticCompiler.GPUCompiler.methodinstance(typeof(CLImg.count_words), Tuple{String})
        full = compile_code_library([mi])
        lib = compile_code_library([mi]; image_code = :call)
        @test isempty(full.image)
        @test !isempty(lib.image)
        @test length(lib.functions) < length(full.functions)
        @test any(f -> f.mi === mi, lib.functions)        # the entry is carried
        @test all(m -> !any(f -> f.mi === m, lib.functions), lib.image)
        @test_throws ArgumentError compile_code_library([mi]; image_code = :other)
        out = joinpath(dir, "out")
        path = save_code_library(out, "CLImg", lib)
        script = """
            using CLImg
            using CodeLibraryLoader: CodeLibraryLoader as L
            l = L.load($(repr(path)))
            L.bind!(l)
            println("bound=", L.isbound(Base.method_instance(CLImg.count_words, (String,))))
            println("out=", repr(CLImg.count_words(Base.inferencebarrier("b a b c b a"))))
            """
        cmd = addenv(`$(Base.julia_cmd()) --startup-file=no -e $script`,
                     "JULIA_LOAD_PATH" => join([dir, loader, "@stdlib"], sep))
        res = Dict(split(l, '='; limit = 2) for l in eachline(cmd) if occursin('=', l))
        @test res["bound"] == "true"
        @test res["out"] == repr("b       3 4.5\na       2 3.0\nc       1 1.5\n")
    finally
        filter!(p -> p != dir && p != loader, LOAD_PATH)
    end
end

# Julia 1.14's optimizer gives `Core._task` (a task's entry) the code instance it inferred for
# the task's function: the library's slot must hold what the builtin takes there
@testset "Code libraries: a task's entry" begin
    dir = mktempdir()
    loader = joinpath(pkgdir(StaticCompiler), "lib")
    mkpath(joinpath(dir, "CLTask", "src"))
    write(joinpath(dir, "CLTask", "src", "CLTask.jl"), """
        module CLTask
        spawned(n::Int) = fetch(@async n + 1)
        threaded(n::Int) = fetch(Threads.@spawn n * 2)
        both(n::Int) = spawned(n) + threaded(n)
        # the closure both a task's entry and called (`jl_invoke`): as DataFrames' `@spawn_or_run`
        function either(threads::Bool, n::Int)
            thunk = @noinline () -> n + 1
            if threads
                t = Task(thunk); t.sticky = false; schedule(t); fetch(t)
            else
                thunk()
            end
        end
        # two closures of no arguments: both entries are `Tuple{}`, one slot
        function either2(threads::Bool, n::Int)
            a = @noinline () -> n + 1
            b = @noinline () -> n + 2
            if threads
                t = Task(a); schedule(t); u = Task(b); schedule(u); fetch(t) + fetch(u)
            else
                a() + b()
            end
        end
        end
        """)
    sep = Sys.iswindows() ? ';' : ':'
    pushfirst!(LOAD_PATH, dir, loader)
    try
        @eval using CLTask
        mi(f, tt) = StaticCompiler.GPUCompiler.methodinstance(typeof(f), Base.to_tuple_type(tt))
        mis = [mi(CLTask.spawned, (Int,)), mi(CLTask.threaded, (Int,)), mi(CLTask.both, (Int,)), mi(CLTask.either, (Bool, Int)), mi(CLTask.either2, (Bool, Int))]
        for (kind, lib) in (("one", compile_code_library(mis; prefix = "cltask1_")),
                            ("each", StaticCompiler.compile_code_library_each(mis; prefix = "cltask2_")))
            out = joinpath(dir, "out-" * kind)
            path = save_code_library(out, "CLTask", lib)
            script = """
                using CLTask
                using CodeLibraryLoader: CodeLibraryLoader as L
                l = L.load($(repr(path)))
                L.bind!(l)
                println("bound=", L.isbound(Base.method_instance(CLTask.both, (Int,))))
                println("spawned=", CLTask.spawned(Base.inferencebarrier(41)))
                println("threaded=", CLTask.threaded(Base.inferencebarrier(21)))
                println("both=", CLTask.both(Base.inferencebarrier(1)))
                println("either=", CLTask.either(Base.inferencebarrier(true), 1), CLTask.either(Base.inferencebarrier(false), 2))
                println("either2=", CLTask.either2(Base.inferencebarrier(true), 1), " ", CLTask.either2(Base.inferencebarrier(false), 1))
                """
            cmd = addenv(`$(Base.julia_cmd()) --startup-file=no -e $script`,
                         "JULIA_LOAD_PATH" => join([dir, loader, "@stdlib"], sep))
            res = Dict(split(l, '='; limit = 2) for l in eachline(cmd) if occursin('=', l))
            @test res["bound"] == "true"
            @test res["spawned"] == "42"
            @test res["threaded"] == "42"
            @test res["both"] == "4"
            @test res["either"] == "23"
            @test res["either2"] == "5 5"
        end
    finally
        filter!(p -> p != dir && p != loader, LOAD_PATH)
    end
end
